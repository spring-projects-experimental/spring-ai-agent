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

import tools.jackson.databind.JsonNode;

import org.springframework.ai.agent.AttributeKey;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ExecutionPipeline;
import org.springframework.ai.agent.Feature;
import org.springframework.ai.agent.ResumeState;
import org.springframework.ai.agent.RunHook;
import org.springframework.ai.agent.chatclient.TurnHook;
import org.springframework.ai.agent.graph.NodeInterceptor;
import org.springframework.ai.agent.graph.NodeResumeState;
import org.springframework.ai.graph.Node;
import org.springframework.util.Assert;

/**
 * {@link Feature} for checkpoint recovery through a {@link Checkpointer}.
 *
 * <p>
 * Saves a {@link ResumeState} after each successful graph node or completed chat client
 * tool round, including nested execution. Restores the latest snapshot when a run starts
 * and deletes snapshots on successful completion. Failed and interrupted runs retain
 * their snapshots for resumption.
 *
 * <p>
 * An interrupted run resumes from its latest snapshot, executing again the step that
 * interrupted it, so it can only be resumed if a graph node or a tool round completed
 * before the interruption.
 *
 * <p>
 * Enable exactly one instance on the top-level agent. Enabling this feature only on a
 * nested agent has no effect.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 * @see org.springframework.ai.agent.graph.NodeInterceptor
 * @see org.springframework.ai.agent.chatclient.TurnHook
 */
public class CheckpointerFeature implements Feature, RunHook, TurnHook, NodeInterceptor {

	/**
	 * The feature snapshotting the run, only set on the root context of each run it
	 * started.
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
		pipeline.resumable();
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
		if (startedRun(context)) {
			this.checkpointer.delete(context.getRunId());
		}
	}

	@Override
	public Object aroundNode(Joinpoint jp, Node<Object, Object> node, Object input, ExecutionContext context) {
		Object output = jp.proceed(node, input, context);
		if (startedRun(context)) {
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
		if (startedRun(context)) {
			persistSnapshotOfTurnProgress(step, context);
		}
	}

	/**
	 * Whether this feature started the run of the given context, and so snapshots it,
	 * which is the case if it is enabled on the top-level agent of the run. A nested
	 * agent with a feature of its own, whose run hooks are never invoked, leaves
	 * snapshotting to the one of the top-level agent, if any.
	 */
	private boolean startedRun(ExecutionContext context) {
		return context.getRoot().getAttribute(ACTIVE) == this;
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
