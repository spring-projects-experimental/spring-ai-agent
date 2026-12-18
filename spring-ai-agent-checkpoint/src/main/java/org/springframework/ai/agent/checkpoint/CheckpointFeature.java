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

package org.springframework.ai.agent.checkpoint;

import java.util.List;
import java.util.Map;

import tools.jackson.databind.JavaType;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import org.springframework.ai.agent.AttributeKey;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ExecutionPipeline;
import org.springframework.ai.agent.Feature;
import org.springframework.ai.agent.ParallelExecution;
import org.springframework.ai.agent.ResumeState;
import org.springframework.ai.agent.RunHook;
import org.springframework.ai.agent.SelectionPolicy;
import org.springframework.ai.agent.chatclient.TurnHook;
import org.springframework.ai.agent.graph.NodeInterceptor;
import org.springframework.ai.agent.graph.NodeResumeState;
import org.springframework.ai.graph.Node;
import org.springframework.util.Assert;

/**
 * {@link Feature} for checkpoint recovery through a {@link CheckpointStore}.
 *
 * <p>
 * Saves a {@link ResumeState} after each successful graph node or completed chat client
 * tool round, subgraphs and subagents included. Restores the latest snapshot when a run
 * starts and deletes it on successful completion. Failed and interrupted runs retain
 * their latest snapshot for resumption.
 *
 * <p>
 * An interrupted run resumes from its latest snapshot, executing again the step that
 * interrupted it, so it can only be resumed if a graph node or a tool round completed
 * before the interruption.
 *
 * <p>
 * {@link org.springframework.ai.agent.graph.builtins.AgentNodes#parallel(String, java.util.List, SelectionPolicy)
 * Parallel nodes} are atomic: no snapshot is saved within their branches, so they are
 * executed again as a whole on resume.
 *
 * <p>
 * Enable exactly one instance on the top-level agent: invoking a subagent with this
 * feature enabled fails, since its run hooks would not be invoked.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 * @see org.springframework.ai.agent.graph.NodeInterceptor
 * @see org.springframework.ai.agent.chatclient.TurnHook
 */
public class CheckpointFeature implements Feature, RunHook, TurnHook, NodeInterceptor {

	/**
	 * The feature snapshotting the run, only set on the root context of each run it
	 * started.
	 */
	private static final AttributeKey<CheckpointFeature> ACTIVE = AttributeKey
		.of(CheckpointFeature.class.getName() + ".active", CheckpointFeature.class);

	private final CheckpointStore checkpointStore;

	/**
	 * Create a feature persisting snapshots with the given checkpoint store.
	 */
	public CheckpointFeature(CheckpointStore checkpointStore) {
		this.checkpointStore = checkpointStore;
	}

	/**
	 * Create a feature persisting snapshots in memory, with an
	 * {@link InMemoryCheckpointStore}.
	 */
	public CheckpointFeature() {
		this.checkpointStore = new InMemoryCheckpointStore();
	}

	@Override
	public void install(ExecutionPipeline.Builder pipeline) {
		pipeline.installHook(this);
		pipeline.installInterceptor(this);
		pipeline.resumable();
	}

	@Override
	public void onRunStart(ExecutionContext context) {
		Assert.state(context.getAttribute(ACTIVE) == null, "Only one CheckpointFeature can be enabled on an agent");
		context.setAttribute(ACTIVE, this);
		ResumeState snapshot = this.checkpointStore.getLatestSnapshot(context.getRunId());
		if (snapshot != null) {
			context.setResumeState(snapshot);
		}
	}

	@Override
	public void onRunCompletion(Object output, ExecutionContext context) {
		if (startedRun(context)) {
			this.checkpointStore.delete(context.getRunId());
		}
	}

	@Override
	public Object aroundNode(Joinpoint jp, Node<Object, Object> node, Object input, ExecutionContext context) {
		Object output = jp.proceed(node, input, context);
		if (snapshots(context)) {
			persistSnapshotOfSuccessfulNodeExecution(node, output, context);
		}
		return output;
	}

	private void persistSnapshotOfSuccessfulNodeExecution(Node<Object, Object> node, Object output,
			ExecutionContext context) {
		JsonNode serializedNodeValue = serializedOutput(node, output, context.getJsonMapper());

		List<JsonNode> serializedConversation = context.getConversation().toSerializedForm(context.getJsonMapper());
		Map<String, JsonNode> serializedStorage = context.getStorage().toSerializedForm();
		JsonNode serializedContextInput = serializedInput(context);
		ResumeState state = NodeResumeState.forLeaf(node.getName(), serializedNodeValue, serializedConversation,
				serializedStorage, context.getUsage(), serializedContextInput);
		while (context.getParent() != null) {
			// First, chop ending '/'
			String parentNodeName = context.getPath().substring(0, context.getPath().length() - 1);
			parentNodeName = parentNodeName.substring(parentNodeName.lastIndexOf('/') + 1);

			context = context.getParent();
			serializedContextInput = serializedInput(context);
			serializedConversation = context.getConversation().toSerializedForm(context.getJsonMapper());
			serializedStorage = context.getStorage().toSerializedForm();
			state = ResumeState.forNonLeaf(parentNodeName, serializedConversation, serializedStorage, state,
					context.getUsage(), serializedContextInput);
		}
		this.checkpointStore.save(context.getRunId(), state);
	}

	@Override
	public void onTurnProgress(String step, ExecutionContext context) {
		if (snapshots(context)) {
			persistSnapshotOfTurnProgress(step, context);
		}
	}

	/**
	 * Whether this feature started the run of the given context, and so snapshots it,
	 * which is the case if it is enabled on the top-level agent of the run.
	 */
	private boolean startedRun(ExecutionContext context) {
		return context.getRoot().getAttribute(ACTIVE) == this;
	}

	/**
	 * Whether this feature snapshots the steps completed on the given context: if it
	 * {@link #startedRun started the run}, outside of parallel branches, which are
	 * executed again as a whole on resume.
	 */
	private boolean snapshots(ExecutionContext context) {
		return startedRun(context) && context.getAttribute(ParallelExecution.BRANCH) == null;
	}

	private void persistSnapshotOfTurnProgress(String step, ExecutionContext context) {
		List<JsonNode> serializedConversation = context.getConversation().toSerializedForm(context.getJsonMapper());
		Map<String, JsonNode> serializedStorage = context.getStorage().toSerializedForm();
		ResumeState state = ResumeState.forLeaf(step, serializedConversation, serializedStorage, context.getUsage(),
				serializedInput(context));
		while (context.getParent() != null) {
			// First, chop ending '/'
			String parentContextName = context.getPath().substring(0, context.getPath().length() - 1);
			parentContextName = parentContextName.substring(parentContextName.lastIndexOf('/') + 1);

			context = context.getParent();
			serializedConversation = context.getConversation().toSerializedForm(context.getJsonMapper());
			serializedStorage = context.getStorage().toSerializedForm();
			state = ResumeState.forNonLeaf(parentContextName, serializedConversation, serializedStorage, state,
					context.getUsage(), serializedInput(context));
		}
		this.checkpointStore.save(context.getRunId(), state);
	}

	/**
	 * Serialize the output of a node with its runtime type, specialized with the output
	 * type of the node it is read back with, so that the elements of a generic output,
	 * like a {@code List<Message>}, keep their polymorphic type ids.
	 */
	private static JsonNode serializedOutput(Node<Object, Object> node, Object output, JsonMapper jsonMapper) {
		JavaType type = jsonMapper.constructType(node.getOutputType().getType());
		if (!type.getRawClass().isInstance(output)) {
			return jsonMapper.valueToTree(output);
		}
		type = jsonMapper.getTypeFactory().constructSpecializedType(type, output.getClass());
		return jsonMapper.writerFor(type).valueToTree(output);
	}

	private static JsonNode serializedInput(ExecutionContext context) {
		Object input = context.getInputValue();
		return input != null ? context.getJsonMapper().valueToTree(input) : context.getJsonMapper().nullNode();
	}

}
