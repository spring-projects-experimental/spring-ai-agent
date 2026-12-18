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

package org.springframework.ai.agent.chatclient;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;

import org.jspecify.annotations.Nullable;
import reactor.core.publisher.Flux;

import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ExecutionPipeline;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.RunException;
import org.springframework.ai.agent.serialization.SerializableStorage;
import org.springframework.ai.chat.client.ChatClientRequest;
import org.springframework.ai.chat.client.ChatClientResponse;
import org.springframework.ai.chat.client.advisor.ToolCallingAdvisor;
import org.springframework.ai.chat.client.advisor.api.CallAdvisor;
import org.springframework.ai.chat.client.advisor.api.CallAdvisorChain;
import org.springframework.ai.chat.client.advisor.api.StreamAdvisor;
import org.springframework.ai.chat.client.advisor.api.StreamAdvisorChain;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.chat.messages.ToolResponseMessage.ToolResponse;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.Generation;
import org.springframework.ai.model.tool.ToolExecutionResult;

/**
 * Advisor that records completed tool rounds and reports checkpoint boundaries.
 *
 * <p>
 * A tool round has two boundaries: the tool call request, which is the assistant message
 * where the model requests tool calls, and the completion of the round, with the results
 * of the tools. Between them, the tool call request is kept in the
 * {@link ExecutionContext#getStorage() storage} of the context, under
 * {@link #PENDING_TOOL_CALL_REQUEST}: its tool calls are requested and not executed yet.
 * The results of the tools are not stored there. A turn resumed from a checkpoint taken
 * there executes the tool calls of that request, without calling the model again.
 *
 * <p>
 * The tool calls of a resumed turn are read from its checkpoint and executed as they are,
 * so a checkpoint store must not be writable by the end users of the agent.
 *
 * <p>
 * Requires {@link ToolCallingAdvisor} conversation history to be enabled. Rounds with
 * direct-return tools are recorded by {@link #completeTurn(ChatResponse)}.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class CheckpointAdvisor implements CallAdvisor, StreamAdvisor {

	/**
	 * Inside the tool loop, before {@link ModelEventsAdvisor}.
	 */
	public static final int DEFAULT_ORDER = ModelEventsAdvisor.DEFAULT_ORDER - 1;

	/**
	 * The tool call request of the round in progress: the assistant message where the
	 * model requests tool calls. Set when the model gives it, removed when the round
	 * completes.
	 */
	static final SerializableStorage.Key<AssistantMessage> PENDING_TOOL_CALL_REQUEST = SerializableStorage.Key
		.of(CheckpointAdvisor.class.getName() + ".pendingToolCallRequest", AssistantMessage.class);

	private final ExecutionContext context;

	private final String step;

	private int previousSize = -1;

	/**
	 * The assistant message requesting tool calls of the last model round, if any, set on
	 * the {@code boundedElastic} threads of the later rounds with model streaming.
	 */
	private final AtomicReference<@Nullable AssistantMessage> toolCallRequest = new AtomicReference<>();

	/**
	 * The tool call request to replay in the first round of a resumed turn, in place of a
	 * model call. Unlike {@link #toolCallRequest}, which is set in every round, it is set
	 * once, from the checkpoint the turn resumes from, and taken once.
	 */
	private final AtomicReference<@Nullable AssistantMessage> toolCallRequestToReplay;

	/**
	 * Create the advisor of a turn.
	 * @param toolCallRequestToReplay the {@link #PENDING_TOOL_CALL_REQUEST pending tool
	 * call request} of the checkpoint the turn resumes from, or {@code null} if there is
	 * none or the turn is not resumed
	 */
	CheckpointAdvisor(ExecutionContext context, String step, @Nullable AssistantMessage toolCallRequestToReplay) {
		this.context = context;
		this.step = step;
		this.toolCallRequestToReplay = new AtomicReference<>(toolCallRequestToReplay);
	}

	@Override
	public ChatClientResponse adviseCall(ChatClientRequest request, CallAdvisorChain chain) {
		checkpoint(request);
		ChatClientResponse replayedResponse = takeReplayedResponse(request);
		if (replayedResponse != null) {
			return replayedResponse;
		}
		ChatClientResponse response = chain.nextCall(request);
		recordToolCallRequest(response);
		return response;
	}

	@Override
	public Flux<ChatClientResponse> adviseStream(ChatClientRequest request, StreamAdvisorChain chain) {
		return Flux.defer(() -> {
			checkpoint(request);
			ChatClientResponse replayedResponse = takeReplayedResponse(request);
			if (replayedResponse != null) {
				return Flux.just(replayedResponse);
			}
			return chain.nextStream(request).doOnNext(this::recordToolCallRequest);
		});
	}

	/**
	 * Return the response of the first round of a turn resumed with a pending tool call
	 * request: the request itself, as the model gave it before the checkpoint. The model
	 * is not called, so the round has no model events and adds no usage.
	 * @return the response, or {@code null} if the round calls the model
	 */
	private @Nullable ChatClientResponse takeReplayedResponse(ChatClientRequest request) {
		AssistantMessage requestToReplay = this.toolCallRequestToReplay.getAndSet(null);
		if (requestToReplay == null) {
			return null;
		}
		this.toolCallRequest.set(requestToReplay);
		ChatResponse chatResponse = new ChatResponse(List.of(new Generation(requestToReplay)));
		return ChatClientResponse.builder().chatResponse(chatResponse).context(request.context()).build();
	}

	/**
	 * Append the last tool round of the turn if its tools returned their result directly
	 * to the client, the responses of the tools being the generations of the response of
	 * the turn.
	 * @param response the response of the turn
	 */
	void completeTurn(ChatResponse response) {
		AssistantMessage request = this.toolCallRequest.getAndSet(null);
		// However the turn ended, none of its tool calls is left to execute
		this.context.getStorage().remove(PENDING_TOOL_CALL_REQUEST);
		List<Generation> generations = response.getResults();
		if (request == null || generations.isEmpty()
				|| !generations.stream().allMatch(CheckpointAdvisor::isReturnDirect)) {
			return;
		}
		List<ToolResponse> responses = new ArrayList<>();
		for (Generation generation : generations) {
			String id = generation.getMetadata().getOrDefault(ToolExecutionResult.METADATA_TOOL_ID, "");
			String name = generation.getMetadata().getOrDefault(ToolExecutionResult.METADATA_TOOL_NAME, "");
			String data = generation.getOutput().getText();
			responses.add(new ToolResponse(id, name, (data != null ? data : "")));
		}
		appendRound(List.of(request, ToolResponseMessage.builder().responses(responses).build()));
	}

	private static boolean isReturnDirect(Generation generation) {
		return ToolExecutionResult.FINISH_REASON.equals(generation.getMetadata().getFinishReason());
	}

	/**
	 * Record the tool call request of a model round, if any, and report it as a
	 * checkpoint boundary: its tool calls are about to be executed.
	 */
	private void recordToolCallRequest(ChatClientResponse response) {
		ChatResponse chatResponse = response.chatResponse();
		Generation result = (chatResponse != null ? chatResponse.getResult() : null);
		AssistantMessage request = (result != null && result.getOutput().hasToolCalls() ? result.getOutput() : null);
		this.toolCallRequest.set(request);
		if (request != null) {
			this.context.getStorage().set(PENDING_TOOL_CALL_REQUEST, request);
			reportTurnProgress(this.context.getPath());
		}
	}

	private void checkpoint(ChatClientRequest request) {
		List<Message> history = request.prompt().getInstructions();
		if (this.previousSize >= 0 && history.size() > this.previousSize
				&& history.get(history.size() - 1) instanceof ToolResponseMessage) {
			appendRound(history.subList(this.previousSize, history.size()));
		}
		this.previousSize = history.size();
	}

	private void appendRound(List<Message> round) {
		// The round holds its tool call request, which is no longer pending
		this.context.getStorage().remove(PENDING_TOOL_CALL_REQUEST);
		this.context.getConversation().appendMessages(this.context, round);
		reportTurnProgress(this.context.getPath());
	}

	private void reportTurnProgress(String path) {
		ExecutionPipeline pipeline = this.context.getPipeline();
		pipeline.invokeHooks(TurnHook.class, hook -> {
			try {
				hook.onTurnProgress(this.step, this.context);
			}
			catch (InteractionRequiredException ex) {
				throw new RunException(this.context.getRunId(), ex);
			}
		});
		pipeline.publish(new TurnProgressedEvent(path, this.step));
	}

	@Override
	public String getName() {
		return "agent-checkpoint";
	}

	@Override
	public int getOrder() {
		return DEFAULT_ORDER;
	}

}
