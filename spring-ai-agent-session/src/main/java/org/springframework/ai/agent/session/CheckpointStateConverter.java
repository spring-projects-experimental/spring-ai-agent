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

package org.springframework.ai.agent.session;

import java.util.ArrayDeque;
import java.util.Deque;
import java.util.List;
import java.util.Map;

import org.jspecify.annotations.Nullable;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;
import tools.jackson.databind.node.ArrayNode;
import tools.jackson.databind.node.ObjectNode;

import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ResumeState;
import org.springframework.ai.agent.conversation.Conversation;
import org.springframework.ai.agent.graph.NodeResumeState;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.session.SessionEvent;
import org.springframework.util.Assert;

/**
 * Converts the state to resume a run between a {@link ResumeState} and the form a
 * checkpoint stores.
 *
 * <p>
 * The stored form leaves out the messages the session holds already. The converter puts
 * them back when a checkpoint is read.
 *
 * <p>
 * The taxonomy used in this class. {@link RunJournal} has the other terms:
 * <ul>
 * <li><b>Stored state</b>: the serialized resume state without the left-out messages. It
 * is the state a checkpoint holds.
 * <li><b>Level</b>: one execution context on the way from the top-level agent down to the
 * step. A subgraph or a subagent adds a level. The resume state has one entry per level.
 * <li><b>Main conversation</b>: the conversation of the top-level agent. The session
 * holds it as message events. A level shares it, or has a private conversation.
 * <li><b>Inherited messages</b>: the messages at the start of a private conversation that
 * the level above has too. A subagent has them when its conversation starts from a copy
 * of the messages of its parent, as with the {@code DELEGATED} and {@code FORKED}
 * propagation modes.
 * </ul>
 *
 * <p>
 * What a level stores of its conversation:
 * <ul>
 * <li>A level that shares the main conversation stores no messages, and is marked as
 * such.
 * <li>A level with a private conversation stores the messages after its inherited ones,
 * and the number of the inherited ones.
 * </ul>
 *
 * <p>
 * The root level also stores how many messages the main conversation had. A level that
 * inherits messages from the main conversation is restored only while the session still
 * shows that many: a compaction or another writer may have changed them.
 *
 * <p>
 * Stateless: it reads nothing but what it is given.
 *
 * @author Christian Tzolov
 */
final class CheckpointStateConverter {

	/**
	 * Marks a level of a stored state whose conversation is the main one. The messages of
	 * that level are not stored: they are the active view of the session.
	 */
	private static final String MAIN_CONVERSATION_KEY = "mainConversation";

	/**
	 * On a level of a stored state with a private conversation: the number of its
	 * inherited messages. Those messages are not stored with the level.
	 */
	private static final String PARENT_MESSAGE_COUNT_KEY = "parentMessageCount";

	private static final String SERIALIZED_CONVERSATION_KEY = "serializedConversation";

	private static final String CHILD_KEY = "child";

	/**
	 * On a level of a stored state: the input the level was started with. On the root
	 * level it is the input of the run.
	 */
	private static final String SERIALIZED_INPUT_KEY = "serializedInputValue";

	/**
	 * The inherited message count of a level that shares the main conversation: it has
	 * all of its messages from there.
	 */
	private static final int SHARES_MAIN_CONVERSATION = -1;

	/**
	 * On the root level of a stored state: the number of messages the main conversation
	 * had when the state was stored.
	 */
	private static final String MAIN_MESSAGE_COUNT_KEY = "mainMessageCount";

	private CheckpointStateConverter() {
	}

	/**
	 * Convert the state to resume a run after a completed graph node to its stored form.
	 * @param nodeName the name of the completed node
	 * @param nodeOutput the output of the node
	 * @param context the context the node ran in
	 * @param storedRunInput what {@link #readRunInput} returned for the checkpoint the
	 * attempt goes on from, or {@code null} if it started from the beginning
	 * @return the stored state, from the root level down to the node
	 */
	static JsonNode toStoredNodeState(String nodeName, @Nullable Object nodeOutput, ExecutionContext context,
			@Nullable JsonNode storedRunInput) {

		JsonMapper jsonMapper = context.getJsonMapper();
		JsonNode serializedOutput = (nodeOutput != null) ? jsonMapper.valueToTree(nodeOutput) : jsonMapper.nullNode();

		return toStoredState(nodeName, serializedOutput, context, storedRunInput);
	}

	/**
	 * Convert the state to resume a client turn from the point it reported to its stored
	 * form.
	 * @param step the name of the step to resume
	 * @param context the context of the client turn
	 * @param storedRunInput what {@link #readRunInput} returned for the checkpoint the
	 * attempt goes on from, or {@code null} if it started from the beginning
	 * @return the stored state, from the root level down to the client turn
	 */
	static JsonNode toStoredClientTurnState(String step, ExecutionContext context, @Nullable JsonNode storedRunInput) {
		// A client turn has no node output.
		return toStoredState(step, null, context, storedRunInput);
	}

	/**
	 * Convert the state of a step that completed in the given context to its stored form.
	 * @param stepName the name of the step
	 * @param serializedNodeOutput the output of the step if it is a completed graph node,
	 * or {@code null} if it is a progress of a client turn
	 * @param context the context of the step
	 * @param storedRunInput the input of the run as an earlier checkpoint holds it, or
	 * {@code null} if the attempt started from the beginning
	 * @return the stored state, from the root level down to the step
	 */
	private static JsonNode toStoredState(String stepName, @Nullable JsonNode serializedNodeOutput,
			ExecutionContext context, @Nullable JsonNode storedRunInput) {

		JsonMapper jsonMapper = context.getJsonMapper();
		Conversation mainConversation = context.getRoot().getConversation();

		// 1. Count the inherited messages of every level, the root level first. They
		// are not stored again.
		List<Integer> inheritedMessageCounts = countInheritedMessagesPerLevel(context, mainConversation);
		int leafInheritedMessageCount = inheritedMessageCounts.get(inheritedMessageCounts.size() - 1);

		// 2. Collect what the run needs to resume after the step. Only a graph node
		// has an output.
		List<JsonNode> storedConversation = toStoredConversation(context, leafInheritedMessageCount, jsonMapper);
		Map<String, JsonNode> serializedStorage = context.getStorage().toSerializedForm();
		JsonNode serializedInput = serializeInput(context, jsonMapper);

		ResumeState leafState = (serializedNodeOutput != null)
				? NodeResumeState.forLeaf(stepName, serializedNodeOutput, storedConversation, serializedStorage,
						context.getUsage(), serializedInput)
				: ResumeState.forLeaf(stepName, storedConversation, serializedStorage, context.getUsage(),
						serializedInput);

		// 3. Wrap the state of the step in the states of the levels above it.
		ResumeState resumeState = wrapInParentLevels(leafState, context, inheritedMessageCounts, jsonMapper);

		// 4. Mark on every level which messages were left out.
		ObjectNode storedState = jsonMapper.valueToTree(resumeState);
		markLeftOutMessages(storedState, inheritedMessageCounts);

		// 5. A resume call has no input. Keep the input the run was started with, so
		// that every checkpoint of the run holds it.
		JsonNode runInput = storedState.get(SERIALIZED_INPUT_KEY);
		if (storedRunInput != null && (runInput == null || runInput.isNull())) {
			storedState.set(SERIALIZED_INPUT_KEY, storedRunInput);
		}

		// 6. Record the size of the main conversation, to check it when the state is
		// read.
		storedState.put(MAIN_MESSAGE_COUNT_KEY, mainConversation.getMessages().size());

		return storedState;
	}

	/**
	 * Count the inherited messages of every level, from the root level down to the level
	 * of the step.
	 * @param leafContext the context of the step
	 * @param mainConversation the conversation of the top-level agent
	 * @return one count per level, the root level first
	 */
	private static List<Integer> countInheritedMessagesPerLevel(ExecutionContext leafContext,
			Conversation mainConversation) {

		Deque<Integer> inheritedMessageCounts = new ArrayDeque<>();

		ExecutionContext levelContext = leafContext;
		while (levelContext != null) {
			inheritedMessageCounts.addFirst(countInheritedMessages(levelContext, mainConversation));
			levelContext = levelContext.getParent();
		}

		return List.copyOf(inheritedMessageCounts);
	}

	/**
	 * Wrap the state of a step in the states of the levels above it, up to the root.
	 * @param leafState the state to resume after the step
	 * @param leafContext the context of the step
	 * @param inheritedMessageCounts one count per level, the root level first
	 * @param jsonMapper the JSON mapper of the run
	 * @return the resume state of the root level
	 */
	private static ResumeState wrapInParentLevels(ResumeState leafState, ExecutionContext leafContext,
			List<Integer> inheritedMessageCounts, JsonMapper jsonMapper) {

		ResumeState resumeState = leafState;
		ExecutionContext levelContext = leafContext;
		int levelIndex = inheritedMessageCounts.size() - 1;

		while (levelContext.getParent() != null) {
			String childName = getContextName(levelContext);

			// Move one level up.
			levelContext = levelContext.getParent();
			levelIndex--;
			int inheritedMessageCount = inheritedMessageCounts.get(levelIndex);

			List<JsonNode> storedConversation = toStoredConversation(levelContext, inheritedMessageCount, jsonMapper);
			Map<String, JsonNode> serializedStorage = levelContext.getStorage().toSerializedForm();
			JsonNode serializedInput = serializeInput(levelContext, jsonMapper);

			resumeState = ResumeState.forNonLeaf(childName, storedConversation, serializedStorage, resumeState,
					levelContext.getUsage(), serializedInput);
		}

		return resumeState;
	}

	/**
	 * Mark on every level of a stored state which messages were not stored with it: all
	 * of them for a level that shares the main conversation, and the inherited ones for a
	 * level with a private conversation.
	 * @param storedState the stored state of the root level
	 * @param inheritedMessageCounts one count per level, the root level first
	 */
	private static void markLeftOutMessages(JsonNode storedState, List<Integer> inheritedMessageCounts) {
		JsonNode levelNode = storedState;
		for (int inheritedMessageCount : inheritedMessageCounts) {
			if (inheritedMessageCount == SHARES_MAIN_CONVERSATION) {
				((ObjectNode) levelNode).put(MAIN_CONVERSATION_KEY, true);
			}
			else if (inheritedMessageCount > 0) {
				((ObjectNode) levelNode).put(PARENT_MESSAGE_COUNT_KEY, inheritedMessageCount);
			}
			levelNode = levelNode.get(CHILD_KEY);
		}
	}

	/**
	 * Serialize the input the given context was started with. The node that runs a
	 * subgraph or a subagent gets it back on resume.
	 */
	private static JsonNode serializeInput(ExecutionContext context, JsonMapper jsonMapper) {
		Object contextInput = context.getInputValue();
		return (contextInput != null) ? jsonMapper.valueToTree(contextInput) : jsonMapper.nullNode();
	}

	/**
	 * Read the input a run was started with from one of its checkpoints.
	 * @param checkpoint a checkpoint of the run
	 * @param jsonMapper the JSON mapper of the run
	 * @return the serialized input, or {@code null} if the checkpoint holds none
	 */
	static @Nullable JsonNode readRunInput(SessionEvent checkpoint, JsonMapper jsonMapper) {
		Object checkpointState = checkpoint.getPayload().get(AgentEventTypes.PAYLOAD_STATE);
		Object storedInput = (checkpointState instanceof Map<?, ?> rootLevel) ? rootLevel.get(SERIALIZED_INPUT_KEY)
				: null;
		return (storedInput != null) ? jsonMapper.valueToTree(storedInput) : null;
	}

	/**
	 * Whether the input of a call is the input the run was started with.
	 * @param storedRunInput what {@link #readRunInput} returned for a checkpoint of the
	 * run
	 * @param callInput the input of the call
	 * @param jsonMapper the JSON mapper of the run
	 * @return {@code true} if both are the same JSON value
	 */
	static boolean isSameRunInput(JsonNode storedRunInput, Object callInput, JsonMapper jsonMapper) {
		// Both are read back from their JSON text. A tree made from a Java value and a
		// tree made from a stored payload can hold the same number as different types.
		JsonNode storedInputFromText = jsonMapper.readTree(jsonMapper.writeValueAsString(storedRunInput));
		JsonNode callInputFromText = jsonMapper.readTree(jsonMapper.writeValueAsString(callInput));
		return storedInputFromText.equals(callInputFromText);
	}

	/**
	 * Convert the conversation of a level to what is stored for it: nothing when it is
	 * the main conversation, and for a private one the messages after the inherited ones.
	 * @param levelContext the context of the level
	 * @param inheritedMessageCount what {@link #countInheritedMessages} returned for the
	 * level
	 * @param jsonMapper the JSON mapper of the run
	 * @return the serialized messages to store with the level
	 */
	private static List<JsonNode> toStoredConversation(ExecutionContext levelContext, int inheritedMessageCount,
			JsonMapper jsonMapper) {

		if (inheritedMessageCount == SHARES_MAIN_CONVERSATION) {
			return List.of();
		}

		List<Message> levelMessages = levelContext.getConversation().getMessages();
		List<Message> ownMessages = levelMessages.subList(inheritedMessageCount, levelMessages.size());

		return ownMessages.stream().<JsonNode>map(jsonMapper::valueToTree).toList();
	}

	/**
	 * Count the inherited messages of a level: the messages at the start of its
	 * conversation that are also at the start of the conversation of the level above. A
	 * subagent that starts from a copy of the messages of its parent has all of them
	 * there, since the conversation of the parent is not touched while the subagent runs.
	 * This is the case with the {@code DELEGATED} and {@code FORKED} propagation modes.
	 * @param levelContext the context of the level
	 * @param mainConversation the conversation of the top-level agent
	 * @return the number of inherited messages, or {@link #SHARES_MAIN_CONVERSATION} when
	 * the level shares the main conversation
	 */
	private static int countInheritedMessages(ExecutionContext levelContext, Conversation mainConversation) {

		if (levelContext.getConversation() == mainConversation) {
			return SHARES_MAIN_CONVERSATION;
		}

		ExecutionContext parentContext = levelContext.getParent();
		if (parentContext == null) {
			return 0;
		}

		List<Message> ownMessages = levelContext.getConversation().getMessages();
		List<Message> parentMessages = parentContext.getConversation().getMessages();

		int inheritedMessageCount = 0;
		while (inheritedMessageCount < ownMessages.size() && inheritedMessageCount < parentMessages.size()
				&& ownMessages.get(inheritedMessageCount).equals(parentMessages.get(inheritedMessageCount))) {
			inheritedMessageCount++;
		}

		return inheritedMessageCount;
	}

	/**
	 * Get the name of a nested context: the last element of its path.
	 */
	private static String getContextName(ExecutionContext nestedContext) {
		String path = nestedContext.getPath();
		String pathWithoutSlash = path.substring(0, path.length() - 1);
		return pathWithoutSlash.substring(pathWithoutSlash.lastIndexOf('/') + 1);
	}

	/**
	 * Convert the stored state of a checkpoint to a resume state, and give every level
	 * the messages that were not stored with it.
	 * @param checkpoint the checkpoint to resume from
	 * @param activeMessages the messages of the session, which are the main conversation
	 * @param jsonMapper the JSON mapper of the run
	 * @return the resume state, with the whole conversation on every level
	 * @throws IllegalStateException if the checkpoint has no state, or if the inherited
	 * messages of a level are no longer there
	 */
	static ResumeState toResumeState(SessionEvent checkpoint, List<Message> activeMessages, JsonMapper jsonMapper) {

		// 1. Read the stored state as a tree, to complete it before it is converted.
		Object checkpointState = checkpoint.getPayload().get(AgentEventTypes.PAYLOAD_STATE);
		Assert.state(checkpointState instanceof Map,
				() -> "The checkpoint '%s' of session '%s' has no state to resume from".formatted(checkpoint.getId(),
						checkpoint.getSessionId()));
		ObjectNode storedState = jsonMapper.valueToTree(checkpointState);

		// 2. Check whether the session still shows the main conversation the state was
		// stored against. A compaction or another writer changes it.
		JsonNode storedMainMessageCount = storedState.remove(MAIN_MESSAGE_COUNT_KEY);
		boolean mainConversationChanged = storedMainMessageCount == null
				|| storedMainMessageCount.asInt() != activeMessages.size();

		// 3. Serialize the main conversation.
		ArrayNode mainConversation = jsonMapper.createArrayNode();
		activeMessages.forEach(message -> mainConversation.add(jsonMapper.<JsonNode>valueToTree(message)));

		// 4. Set the whole conversation on every level. Go from the root down, since a
		// level may start with messages of the level above.
		ArrayNode parentConversation = jsonMapper.createArrayNode();
		boolean parentConversationChanged = false;
		JsonNode nextLevel = storedState;

		while (nextLevel instanceof ObjectNode levelNode) {

			boolean sharesMainConversation = levelNode.remove(MAIN_CONVERSATION_KEY) != null;

			ArrayNode levelConversation;
			if (sharesMainConversation) {
				levelConversation = mainConversation;
			}
			else {
				levelConversation = restorePrivateConversation(levelNode, parentConversation, parentConversationChanged,
						checkpoint, jsonMapper);
			}
			levelNode.set(SERIALIZED_CONVERSATION_KEY, levelConversation);

			// A private conversation is restored whole from the checkpoint, so only the
			// main conversation can have changed.
			parentConversation = levelConversation;
			parentConversationChanged = sharesMainConversation && mainConversationChanged;
			nextLevel = levelNode.get(CHILD_KEY);
		}

		// 5. Convert the completed tree.
		return jsonMapper.treeToValue(storedState, ResumeState.class);
	}

	/**
	 * Restore the private conversation of a level: its inherited messages, taken from the
	 * level above, then the messages stored with the level.
	 * @param levelNode the stored level
	 * @param parentConversation the whole conversation of the level above
	 * @param parentConversationChanged whether the conversation of the level above is no
	 * longer the one the level was stored against
	 * @param checkpoint the checkpoint the level is read from
	 * @param jsonMapper the JSON mapper of the run
	 * @return the whole conversation of the level
	 * @throws IllegalStateException if the inherited messages are no longer there
	 */
	private static ArrayNode restorePrivateConversation(ObjectNode levelNode, ArrayNode parentConversation,
			boolean parentConversationChanged, SessionEvent checkpoint, JsonMapper jsonMapper) {

		JsonNode storedMessageCount = levelNode.remove(PARENT_MESSAGE_COUNT_KEY);
		int inheritedMessageCount = (storedMessageCount != null) ? storedMessageCount.asInt() : 0;
		int parentMessageCount = parentConversation.size();

		// 1. Check that the level above still has the inherited messages.
		Assert.state(inheritedMessageCount == 0 || !parentConversationChanged,
				() -> "Run '%s' cannot go on from its checkpoint: the conversation of session '%s' changed since the checkpoint was written, by a compaction or by another writer, and a subagent of the run started from its messages. Start a new run under another run id"
					.formatted(checkpoint.getPayload().get(AgentEventTypes.PAYLOAD_RUN_ID), checkpoint.getSessionId()));
		Assert.state(inheritedMessageCount <= parentMessageCount,
				() -> "The checkpoint '%s' of session '%s' cannot be restored: a subagent started from %d messages of its parent, which has %d"
					.formatted(checkpoint.getId(), checkpoint.getSessionId(), inheritedMessageCount,
							parentMessageCount));

		// 2. Take the inherited messages from the level above.
		ArrayNode levelConversation = jsonMapper.createArrayNode();
		for (int i = 0; i < inheritedMessageCount; i++) {
			levelConversation.add(parentConversation.get(i));
		}

		// 3. Add the messages stored with the level.
		if (levelNode.get(SERIALIZED_CONVERSATION_KEY) instanceof ArrayNode ownMessages) {
			levelConversation.addAll(ownMessages);
		}

		return levelConversation;
	}

}
