/*
 * Copyright 2023-present the original author or authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.springframework.ai.agent.checkpointer;

import java.util.List;
import java.util.Map;

import org.jspecify.annotations.Nullable;
import tools.jackson.databind.JsonNode;

import org.springframework.ai.agent.AttributeKey;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ExecutionPipeline;
import org.springframework.ai.agent.Feature;
import org.springframework.ai.agent.ResumeHook;
import org.springframework.ai.agent.ResumeState;
import org.springframework.ai.agent.RunHook;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.chatclient.TurnHook;
import org.springframework.ai.agent.graph.NodeInterceptor;
import org.springframework.ai.agent.graph.NodeResumeState;
import org.springframework.ai.graph.Node;
import org.springframework.util.Assert;

/**
 * {@link Feature} that allows crash recovery of an agent run, persisting snapshots with a
 * {@link Checkpointer}.
 * <p>
 * A snapshot of the run, made of the conversation and storage of each nesting level and
 * of the name of the step to resume, is saved at each point an agent, top-level or
 * nested, can resume from:
 * <ul>
 * <li>for a {@link org.springframework.ai.agent.graph.GraphAgent GraphAgent}, after each
 * successful {@link #aroundNode node execution}, the step being the name of the
 * node;</li>
 * <li>for a {@link org.springframework.ai.agent.chatclient.ChatClientAgent
 * ChatClientAgent}, at each {@link #onTurnProgress turn progress}, after each round of
 * its tool loop.</li>
 * </ul>
 * When the run {@link #onRunStart starts}, the latest snapshot, if any, is restored so
 * that the agents resume from the persisted step. When the run {@link #onRunCompletion
 * completes}, its snapshots are deleted, so that running it again starts from scratch,
 * while the ones of a failed or interrupted run are kept to resume it.
 * <p>
 * When the run is interrupted by an
 * {@link org.springframework.ai.agent.InteractionRequiredException}, the feature also
 * {@link #saveInput persists its input}, so that it can be resumed with
 * {@link org.springframework.ai.agent.Agent#resumeResult(RunIdentification, Object)
 * resumeResult(runId, value)} or
 * {@link org.springframework.ai.agent.AgentRun#resume(Object)} without providing the
 * input again. The input of a resumable run must therefore be serializable to JSON.
 * <p>
 * The feature must be enabled on the top-level agent of a run: since the {@link RunHook
 * run hooks} of a sub agent are never invoked, it does nothing when enabled on a sub
 * agent only. Only one instance can be enabled on an agent: the run fails otherwise.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 */
public class CheckpointerFeature implements Feature, RunHook, ResumeHook, TurnHook, NodeInterceptor {

	/**
	 * The feature snapshotting the run, set on the root context of each run it restores,
	 * and inherited by the nested contexts.
	 */
	private static final AttributeKey<CheckpointerFeature> ACTIVE = AttributeKey
		.of(CheckpointerFeature.class.getName() + ".active", CheckpointerFeature.class);

	private final Checkpointer checkpointer;

	/**
	 * Create a feature persisting snapshots with the given checkpointer.
	 */
	public CheckpointerFeature(Checkpointer checkpointer) {
		this.checkpointer = checkpointer;
	}

	/**
	 * Create a feature persisting snapshots in memory, with an
	 * {@link InMemoryCheckpointer}.
	 */
	public CheckpointerFeature() {
		this.checkpointer = new InMemoryCheckpointer();
	}

	@Override
	public void install(ExecutionPipeline.Builder pipeline) {
		pipeline.installHook(this);
		pipeline.installInterceptor(this);
	}

	@Override
	public void onRunStart(ExecutionContext context) {
		Assert.state(context.getAttribute(ACTIVE) == null, "Only one CheckpointerFeature can be enabled on an agent");
		context.setAttribute(ACTIVE, this);
		ResumeState snapshot = this.checkpointer.getLatestSnapshot(context.getRunId());
		if (snapshot != null) {
			context.setResumeState(snapshot);
		}
	}

	@Override
	public void onRunCompletion(Object output, ExecutionContext context) {
		if (isActive(context)) {
			this.checkpointer.delete(context.getRunId());
		}
	}

	@Override
	public void saveInput(JsonNode input, ExecutionContext context) {
		if (isActive(context)) {
			this.checkpointer.saveInput(context.getRunId(), input);
		}
	}

	@Override
	public @Nullable JsonNode loadInput(RunIdentification runId) {
		return this.checkpointer.getInput(runId);
	}

	@Override
	public Object aroundNode(Joinpoint jp, Node<Object, Object> node, Object input, ExecutionContext context) {
		Object output = jp.proceed(node, input, context);
		if (isActive(context)) {
			persistSnapshotOfSuccessfulNodeExecution(node.getName(), output, context);
		}
		return output;
	}

	private void persistSnapshotOfSuccessfulNodeExecution(String nodeName, Object output, ExecutionContext context) {
		JsonNode serializedNodeValue = context.getJsonMapper().valueToTree(output);

		List<JsonNode> serializedConversation = context.getConversation().toSerializedForm(context.getJsonMapper());
		Map<String, JsonNode> serializedStorage = context.getStorage().toSerializedForm();
		ResumeState state = NodeResumeState.forLeaf(nodeName, serializedNodeValue, serializedConversation,
				serializedStorage, context.getUsage());
		while (context.getParent() != null) {
			// First, chop ending '/'
			String parentNodeName = context.getPath().substring(0, context.getPath().length() - 1);
			parentNodeName = parentNodeName.substring(parentNodeName.lastIndexOf('/') + 1);

			context = context.getParent();
			serializedConversation = context.getConversation().toSerializedForm(context.getJsonMapper());
			serializedStorage = context.getStorage().toSerializedForm();
			state = ResumeState.forNonLeaf(parentNodeName, serializedConversation, serializedStorage, state,
					context.getUsage());
		}
		this.checkpointer.save(context.getRunId(), state);
	}

	@Override
	public void onTurnProgress(String step, ExecutionContext context) {
		if (isActive(context)) {
			persistSnapshotOfTurnProgress(step, context);
		}
	}

	/**
	 * Whether this feature snapshots the run of the given context, which is the case if
	 * it is enabled on the top-level agent of the run.
	 */
	private boolean isActive(ExecutionContext context) {
		return context.getAttribute(ACTIVE) == this;
	}

	private void persistSnapshotOfTurnProgress(String step, ExecutionContext context) {
		List<JsonNode> serializedConversation = context.getConversation().toSerializedForm(context.getJsonMapper());
		Map<String, JsonNode> serializedStorage = context.getStorage().toSerializedForm();
		ResumeState state = ResumeState.forLeaf(step, serializedConversation, serializedStorage, context.getUsage());
		while (context.getParent() != null) {
			// First, chop ending '/'
			String parentContextName = context.getPath().substring(0, context.getPath().length() - 1);
			parentContextName = parentContextName.substring(parentContextName.lastIndexOf('/') + 1);

			context = context.getParent();
			serializedConversation = context.getConversation().toSerializedForm(context.getJsonMapper());
			serializedStorage = context.getStorage().toSerializedForm();
			state = ResumeState.forNonLeaf(parentContextName, serializedConversation, serializedStorage, state,
					context.getUsage());
		}
		this.checkpointer.save(context.getRunId(), state);
	}

}
