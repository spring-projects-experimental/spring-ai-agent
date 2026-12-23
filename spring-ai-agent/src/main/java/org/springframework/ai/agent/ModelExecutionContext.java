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

package org.springframework.ai.agent;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;

import org.jspecify.annotations.Nullable;

import org.springframework.ai.agent.model.ModelAccessor;
import org.springframework.ai.agent.model.ModelCallInterceptor;
import org.springframework.ai.agent.model.ModelEvent;
import org.springframework.ai.agent.model.ModelEvent.ModelCallCompletedEvent;
import org.springframework.ai.agent.model.ModelEvent.ModelCallFailedEvent;
import org.springframework.ai.agent.model.ModelEvent.ModelCallStartedEvent;
import org.springframework.ai.agent.model.ModelEvent.ModelFrameEvent;
import org.springframework.ai.agent.model.StructuredResponse;
import org.springframework.ai.agent.serialization.SerializableStorage;
import org.springframework.ai.agent.tools.ToolsContext;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.AssistantMessage.ToolCall;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.SystemMessage;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.chat.messages.ToolResponseMessage.ToolResponse;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.frame.ChatModelFrame;
import org.springframework.ai.chat.model.frame.ChatModelFrames;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.converter.BeanOutputConverter;
import org.springframework.ai.model.tool.ToolCallingChatOptions;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.util.Assert;

/**
 * {@link ExecutionContext} with model and tool execution support.
 *
 * <p>
 * Model and tool operations publish events through the pipeline. Agent instructions are
 * sent as a system message on each model call and are not stored in the conversation.
 *
 * <p>
 * The conversation only holds complete tool rounds: a reply of the model requesting tool
 * calls is kept {@link #getPendingToolCallRequest() pending} in the {@link #getStorage()
 * storage} of the context owning the conversation, shared with its subgraphs, so
 * checkpoints hold it, until it is appended with the results of its tool calls, as a
 * single update.
 *
 * <p>
 * An agent building its prompts itself, like a
 * {@link org.springframework.ai.agent.chatclient.ChatClientAgent} with the advisors of
 * its client, calls the model with {@link #callModel(List, ChatOptions)}, and appends the
 * messages with {@link #appendModelReply(List, AssistantMessage)} and
 * {@link #appendToolRound(ToolResponseMessage)}.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 * @see #call()
 * @see #executeToolCalls(List)
 * @see org.springframework.ai.agent.graph.ModelGraphAgent
 * @see org.springframework.ai.agent.model.ModelEvent
 */
public final class ModelExecutionContext extends ExecutionContext {

	/**
	 * The reply of the model requesting the tool calls of the round in progress.
	 */
	private static final SerializableStorage.Key<AssistantMessage> PENDING_TOOL_CALL_REQUEST = SerializableStorage.Key
		.of(ModelExecutionContext.class.getName() + ".pendingToolCallRequest", AssistantMessage.class);

	/**
	 * The result of a tool call whose result was never sent.
	 */
	private static final String NO_TOOL_RESULT = "No result was recorded for this tool call.";

	private final ModelAccessor modelAccessor;

	private final ToolsContext toolsContext;

	private final @Nullable String instructions;

	private ModelExecutionContext(RunIdentification runId, ExecutionPipeline pipeline, boolean modelStreaming,
			ModelAccessor modelAccessor, ToolsContext toolsContext, @Nullable String instructions) {
		super(runId, pipeline, modelStreaming);
		this.modelAccessor = modelAccessor;
		this.toolsContext = toolsContext;
		this.instructions = instructions;
	}

	private ModelExecutionContext(ExecutionContext parent, ExecutionPipeline pipeline, String name,
			ExecutionContextPropagation propagation, ModelAccessor modelAccessor, ToolsContext toolsContext,
			@Nullable String instructions) {
		super(parent, pipeline, name, propagation);
		this.modelAccessor = modelAccessor;
		this.toolsContext = toolsContext;
		this.instructions = instructions;
	}

	private ModelExecutionContext(ModelExecutionContext parent, String name,
			@Nullable ExecutionContextPropagation propagation) {
		super(parent, name, propagation);
		this.modelAccessor = parent.modelAccessor;
		this.toolsContext = parent.toolsContext;
		this.instructions = parent.instructions;
	}

	/**
	 * Create a top-level context using the given model and tools, publishing its events
	 * to the given pipeline, typically bound to the run, see
	 * {@link ExecutionPipeline#withListeners(java.util.function.Function)}. The tools of
	 * the model default options, if any, are available too, see
	 * {@link ToolsContext#ToolsContext(ModelAccessor, List)}.
	 * @throws IllegalArgumentException if the pipeline has listeners and is not bound to
	 * the run
	 * @throws IllegalStateException if several tools have the same name
	 */
	public static ModelExecutionContext root(RunIdentification runId, ExecutionPipeline pipeline,
			ModelAccessor modelAccessor, List<ToolCallback> toolCallbacks) {
		return root(runId, pipeline, modelAccessor, new ToolsContext(modelAccessor, toolCallbacks));
	}

	/**
	 * Variant of {@link #root(RunIdentification, ExecutionPipeline, ModelAccessor, List)}
	 * with a {@link ToolsContext}, defining all the tools available to the model: the
	 * tools of the model default options are only available if included, see
	 * {@link ToolsContext#ToolsContext(ModelAccessor, List)}.
	 */
	public static ModelExecutionContext root(RunIdentification runId, ExecutionPipeline pipeline,
			ModelAccessor modelAccessor, ToolsContext toolsContext) {
		return root(runId, pipeline, false, modelAccessor, toolsContext, null);
	}

	/**
	 * Variant of
	 * {@link #root(RunIdentification, ExecutionPipeline, ModelAccessor, ToolsContext)}
	 * with the instructions of the agent, if any, and whether the model is asked to
	 * stream its responses.
	 * @see ExecutionContext#root(RunIdentification, ExecutionPipeline, boolean)
	 */
	public static ModelExecutionContext root(RunIdentification runId, ExecutionPipeline pipeline,
			boolean modelStreaming, ModelAccessor modelAccessor, ToolsContext toolsContext,
			@Nullable String instructions) {
		return new ModelExecutionContext(runId, pipeline, modelStreaming, modelAccessor, toolsContext, instructions);
	}

	/**
	 * Create a context nested in {@code parentContext}, of any kind, typically the
	 * context of the outer agent, for a subagent with the given model and tools. The
	 * tools of the model default options, if any, are available too, see
	 * {@link ToolsContext#ToolsContext(ModelAccessor, List)}.
	 * @throws IllegalStateException if several tools have the same name
	 * @see ExecutionContext#nested(ExecutionContext, ExecutionPipeline, String,
	 * ExecutionContextPropagation)
	 */
	public static ModelExecutionContext nested(ExecutionContext parentContext, ExecutionPipeline pipeline, String name,
			ExecutionContextPropagation propagation, ModelAccessor modelAccessor, List<ToolCallback> toolCallbacks) {
		return nested(parentContext, pipeline, name, propagation, modelAccessor,
				new ToolsContext(modelAccessor, toolCallbacks));
	}

	/**
	 * Variant of
	 * {@link #nested(ExecutionContext, ExecutionPipeline, String, ExecutionContextPropagation, ModelAccessor, List)}
	 * with a {@link ToolsContext}, defining all the tools available to the model: the
	 * tools of the model default options are only available if included, see
	 * {@link ToolsContext#ToolsContext(ModelAccessor, List)}.
	 */
	public static ModelExecutionContext nested(ExecutionContext parentContext, ExecutionPipeline pipeline, String name,
			ExecutionContextPropagation propagation, ModelAccessor modelAccessor, ToolsContext toolsContext) {
		return nested(parentContext, pipeline, name, propagation, modelAccessor, toolsContext, null);
	}

	/**
	 * Variant of
	 * {@link #nested(ExecutionContext, ExecutionPipeline, String, ExecutionContextPropagation, ModelAccessor, ToolsContext)}
	 * with the instructions of the agent, if any.
	 */
	public static ModelExecutionContext nested(ExecutionContext parentContext, ExecutionPipeline pipeline, String name,
			ExecutionContextPropagation propagation, ModelAccessor modelAccessor, ToolsContext toolsContext,
			@Nullable String instructions) {
		return new ModelExecutionContext(parentContext, pipeline, name, propagation, modelAccessor, toolsContext,
				instructions);
	}

	/**
	 * Create a context nested in this one for a fragment of the same agent, like a
	 * subgraph, with the same model, tools and instructions as this context, see
	 * {@link ExecutionContext#nested(String)}.
	 */
	@Override
	public ModelExecutionContext nested(String name) {
		return nested(name, null);
	}

	/**
	 * Create a context nested in this one for a subgraph or a parallel branch, with the
	 * same model, tools and instructions as this context, see
	 * {@link ExecutionContext#nested(String, ExecutionContextPropagation)}.
	 */
	@Override
	protected ModelExecutionContext nested(String name, @Nullable ExecutionContextPropagation propagation) {
		return new ModelExecutionContext(this, name, propagation);
	}

	/**
	 * Call the model with the instructions, conversation, default options, and available
	 * tools. Append the reply to the conversation and return it.
	 * @see org.springframework.ai.agent.model.ModelEvent
	 */
	public AssistantMessage call() {
		return doCall(null, null);
	}

	/**
	 * Variant of {@link #call()} that includes the given message in the request.
	 * <p>
	 * Append the message and reply to the conversation together after a successful model
	 * response. The results of tool calls are appended before the call, with the
	 * {@link #getPendingToolCallRequest() pending tool call request}, unless
	 * {@link #executeToolCalls(List)} already did.
	 */
	public AssistantMessage call(Message message) {
		return doCall(message, null);
	}

	/**
	 * Variant of {@link #callStructured(Message, ParameterizedTypeReference)} with a
	 * {@link Class}.
	 */
	public <T> StructuredResponse<T> callStructured(Message message, Class<T> outputType) {
		return callStructured(message, ParameterizedTypeReference.forType(outputType));
	}

	/**
	 * Variant of {@link #call(Message)} requesting a structured response.
	 * <p>
	 * Tools remain available. Format instructions are sent to the model without being
	 * stored in the conversation. The converted value is absent when the reply contains
	 * tool calls.
	 */
	public <T> StructuredResponse<T> callStructured(Message message, ParameterizedTypeReference<T> outputType) {
		BeanOutputConverter<T> converter = new BeanOutputConverter<>(outputType);
		var responseMessage = doCall(message, converter.getFormat());
		String text = responseMessage.getText();
		if (responseMessage.hasToolCalls()) {
			return new StructuredResponse<>(responseMessage);
		}
		else {
			T value = converter.convert(Objects.requireNonNull(text));
			return new StructuredResponse<>(responseMessage, value);
		}
	}

	/**
	 * Call the model with a snapshot of the conversation, followed by {@code message} if
	 * any, outside of the conversation lock, then append {@code message} and the reply to
	 * the conversation as a single update, see
	 * {@link #appendModelReply(List, AssistantMessage)}.
	 * @param message the message to send, the results of tool calls completing the round
	 * of the pending tool call request first, even if equal to the ones of the previous
	 * round
	 * @param format format instructions appended to the instructions sent, if any
	 */
	private AssistantMessage doCall(@Nullable Message message, @Nullable String format) {
		if (message instanceof ToolResponseMessage results && (appendToolRound(results) || isLastMessage(results))) {
			// Sent with its round, already in the conversation
			message = null;
		}
		// A request whose results are not sent is completed without them
		appendPendingToolCallRequest();
		List<Message> messages = new ArrayList<>(getConversation().getMessages());
		if (message != null) {
			messages.add(message);
		}
		ChatResponse response = callModel(toSentMessages(messages, format), createChatOptions());
		Assert.state(response.getResult() != null, "expected a non null result");
		AssistantMessage reply = response.getResult().getOutput();
		appendModelReply((message != null) ? List.of(message) : List.of(), reply);
		return reply;
	}

	/**
	 * Call the model with the given messages and options, sent as is, without the
	 * instructions, options and tools of this context, through the
	 * {@link ModelCallInterceptor model interceptors} of the run, publishing the
	 * {@link ModelEvent model events} of the call and adding its usage to this context.
	 * The conversation is left unchanged, see
	 * {@link #appendModelReply(List, AssistantMessage)}.
	 * <p>
	 * With {@link #isModelStreaming() model streaming}, the model call streams the
	 * response and publishes its frames, while the interceptors see the aggregated
	 * response.
	 * @param messages all the messages sent, including the system message and the
	 * history, if any
	 * @param options the options sent, including the tools, or {@code null} to send none
	 */
	public ChatResponse callModel(List<Message> messages, @Nullable ChatOptions options) {
		Prompt prompt = new Prompt(messages, options);
		String path = getPath();
		getPipeline().publish(new ModelCallStartedEvent(path, prompt));
		ChatResponse response;
		AtomicBoolean modelResponded = new AtomicBoolean();
		try {
			response = getPipeline().intercept(ModelCallInterceptor.class, (p, ctx) -> {
				ChatResponse modelResponse = (ctx.isModelStreaming()
						? ChatModelFrames.consume(this.modelAccessor.stream(p, ctx),
								frame -> ctx.getPipeline().publish(new ModelFrameEvent(ctx.getPath(), frame)))
						: this.modelAccessor.call(p, ctx));
				modelResponded.set(true);
				return modelResponse;
			}).proceed(prompt, this);
			Assert.state(response != null, "The model call returned no ChatResponse");
		}
		catch (RuntimeException ex) {
			getPipeline().publish(new ModelCallFailedEvent(path, prompt, ex));
			throw ex;
		}
		addToUsage(response.getMetadata().getUsage());
		if (!isModelStreaming() || !modelResponded.get()) {
			// Not streamed, or an interceptor provided the response without proceeding,
			// or after a failed model call
			for (ChatModelFrame frame : ChatModelFrames.from(response)) {
				if (frame instanceof ChatModelFrame.Content content) {
					getPipeline().publish(new ModelFrameEvent(path, content));
				}
			}
		}
		getPipeline().publish(new ModelCallCompletedEvent(path, prompt, response));
		return response;
	}

	/**
	 * Append the messages of a successful model call to the conversation, as a single
	 * update: the given sent messages, followed by the reply, unless it requests tool
	 * calls, in which case it becomes the {@link #getPendingToolCallRequest() pending
	 * tool call request} of this context. A request still pending is
	 * {@link #appendPendingToolCallRequest() appended} first.
	 * @param sentMessages the messages sent to the model that are not in the conversation
	 * yet, like the input of a turn
	 * @param reply the reply of the model
	 */
	public void appendModelReply(List<? extends Message> sentMessages, AssistantMessage reply) {
		appendPendingToolCallRequest();
		if (reply.hasToolCalls()) {
			if (!sentMessages.isEmpty()) {
				getConversation().appendMessages(this, sentMessages);
			}
			pendingToolCallRequestStorage().set(PENDING_TOOL_CALL_REQUEST, reply);
		}
		else {
			List<Message> exchange = new ArrayList<>(sentMessages);
			exchange.add(reply);
			getConversation().appendMessages(this, exchange);
		}
	}

	/**
	 * Return the reply of the model requesting the tool calls of the round in progress,
	 * if any, not appended to the conversation until the round completes. A subgraph sees
	 * the request pending on the context owning the conversation it shares.
	 * @see #appendModelReply(List, AssistantMessage)
	 */
	public @Nullable AssistantMessage getPendingToolCallRequest() {
		return pendingToolCallRequestStorage().getOrNull(PENDING_TOOL_CALL_REQUEST);
	}

	/**
	 * Complete the round of the {@link #getPendingToolCallRequest() pending tool call
	 * request}, if any, appending it to the conversation followed by the given results of
	 * its tool calls, as a single update.
	 * @param results the results of the tool calls of the pending request
	 * @return whether a tool call request was pending
	 */
	public boolean appendToolRound(ToolResponseMessage results) {
		AssistantMessage request = pendingToolCallRequestStorage().remove(PENDING_TOOL_CALL_REQUEST);
		if (request == null) {
			return false;
		}
		getConversation().appendMessages(this, List.of(request, results));
		return true;
	}

	/**
	 * Append the {@link #getPendingToolCallRequest() pending tool call request}, if any,
	 * for a round that is not completed, for example when its tool calls are returned to
	 * the caller instead of being executed. Each of its tool calls gets a result telling
	 * that none was recorded, appended with the request as a single update, so that the
	 * conversation holds no tool call without result.
	 * @return whether a tool call request was pending
	 */
	public boolean appendPendingToolCallRequest() {
		AssistantMessage request = pendingToolCallRequestStorage().remove(PENDING_TOOL_CALL_REQUEST);
		if (request == null) {
			return false;
		}
		List<ToolResponse> responses = request.getToolCalls()
			.stream()
			.map(toolCall -> new ToolResponse(toolCall.id(), toolCall.name(), NO_TOOL_RESULT))
			.toList();
		ToolResponseMessage results = ToolResponseMessage.builder().responses(responses).build();
		getConversation().appendMessages(this, List.of(request, results));
		return true;
	}

	/**
	 * Append the {@link #getPendingToolCallRequest() tool call request} still pending at
	 * the end of the turn, if any, its tool calls being returned by the agent instead of
	 * being executed, see {@link #appendPendingToolCallRequest()}.
	 */
	@Override
	protected void completeTurn() {
		appendPendingToolCallRequest();
	}

	/**
	 * The storage of the context owning the conversation: this context, or the one whose
	 * conversation a subgraph shares, so that the graph it returns to completes the round
	 * of a request it left pending.
	 */
	private SerializableStorage pendingToolCallRequestStorage() {
		return getConversation().getContext().getStorage();
	}

	private boolean isLastMessage(Message message) {
		List<Message> messages = getConversation().getMessages();
		return (!messages.isEmpty() && message.equals(messages.get(messages.size() - 1)));
	}

	private ChatOptions createChatOptions() {
		ChatOptions defaultOptions = this.modelAccessor.getDefaultOptions();
		List<ToolCallback> toolCallbacks = this.toolsContext.getToolCallbacks();
		if (defaultOptions instanceof ToolCallingChatOptions options) {
			// Replace the default tools, including with an empty list, so the model is
			// only offered tools resolvable by the tools context.
			return options.mutate().toolCallbacks(toolCallbacks).build();
		}
		if (toolCallbacks.isEmpty()) {
			return defaultOptions;
		}
		return ToolCallingChatOptions.builder()
			.combineWith(defaultOptions.mutate())
			.toolCallbacks(toolCallbacks)
			.build();
	}

	/**
	 * The messages sent to the model: the instructions, followed by the format
	 * instructions, if any, then the given messages.
	 */
	private List<Message> toSentMessages(List<Message> messages, @Nullable String format) {
		List<Message> sent = new ArrayList<>(messages.size() + 1);
		String system = (this.instructions != null && format != null ? this.instructions + "\n\n" + format
				: (this.instructions != null ? this.instructions : format));
		if (system != null) {
			sent.add(new SystemMessage(system));
		}
		sent.addAll(messages);
		return sent;
	}

	/**
	 * Execute the tool calls requested by the model and return their results, as returned
	 * by the tools, which typically serialize them as JSON already. If they are the tool
	 * calls of the {@link #getPendingToolCallRequest() pending tool call request}, the
	 * request and the result are appended to the conversation as a complete round, see
	 * {@link #appendToolRound(ToolResponseMessage)}. Use {@link #call(Message)} to send
	 * the result. Tools can get the attributes of this context by implementing
	 * {@link org.springframework.ai.agent.tools.AttributeAwareToolCallback}.
	 */
	public ToolResponseMessage executeToolCalls(List<ToolCall> toolCalls) {
		List<ToolResponse> responses = toolCalls.stream()
			.map(toolCall -> this.toolsContext.executeToolCall(toolCall, this))
			.map(tr -> new ToolResponse(tr.id(), tr.name(), tr.result()))
			.toList();
		ToolResponseMessage results = ToolResponseMessage.builder().responses(responses).build();
		AssistantMessage request = getPendingToolCallRequest();
		if (request != null && request.getToolCalls().equals(toolCalls)) {
			appendToolRound(results);
		}
		return results;
	}

	/**
	 * The tools available to the model, for introspection purposes.
	 */
	public List<ToolCallback> getToolCallbacks() {
		return this.toolsContext.getToolCallbacks();
	}

}
