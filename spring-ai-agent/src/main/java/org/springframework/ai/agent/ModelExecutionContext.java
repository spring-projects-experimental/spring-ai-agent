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
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;

import org.jspecify.annotations.Nullable;

import org.springframework.ai.agent.model.ModelAccessor;
import org.springframework.ai.agent.model.ModelCallInterceptor;
import org.springframework.ai.agent.model.ModelEvent.ModelCallCompletedEvent;
import org.springframework.ai.agent.model.ModelEvent.ModelCallFailedEvent;
import org.springframework.ai.agent.model.ModelEvent.ModelCallStartedEvent;
import org.springframework.ai.agent.model.ModelEvent.ModelFrameEvent;
import org.springframework.ai.agent.model.StructuredResponse;
import org.springframework.ai.agent.tools.ToolResult;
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
	 * The metadata entry of the results of tool calls returned directly.
	 */
	private static final String RETURN_DIRECT_METADATA = "returnDirect";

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
	 * response.
	 * <p>
	 * The results of tool calls are not sent to the model when
	 * {@link #executeToolCalls(List)} marked them as returned directly: like with a
	 * {@code ChatClient}, the reply is then the result of the first tool call, be it the
	 * message of its failure, appended to the conversation after the results.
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
	 * <p>
	 * The results of tool calls returned directly are converted in place of a reply of
	 * the model, see {@link #call(Message)}, so their tools must return JSON matching the
	 * output type.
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
	 * the conversation as a single update. With model streaming, the model call streams
	 * the response and publishes its frames, while the advisors of the call see the
	 * aggregated response.
	 * @param format format instructions appended to the instructions sent, if any
	 */
	// TODO: refactor, as this method mixes too many concerns: prompt building, model call
	// interception, streaming aggregation, event publication and conversation update
	private AssistantMessage doCall(@Nullable Message message, @Nullable String format) {
		if (message instanceof ToolResponseMessage results && isReturnDirect(results)) {
			return replyWithToolResult(results);
		}
		String path = getPath();
		List<Message> messages = new ArrayList<>(getConversation().getMessages());
		if (message != null) {
			messages.add(message);
		}
		Prompt prompt = toPrompt(messages, createChatOptions(), format);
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
			Assert.state(response != null && response.getResult() != null, "expected a non null result");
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
		AssistantMessage reply = response.getResult().getOutput();
		getConversation().appendMessages(this, (message != null) ? List.of(message, reply) : List.of(reply));
		return reply;
	}

	private static boolean isReturnDirect(ToolResponseMessage results) {
		return Boolean.TRUE.equals(results.getMetadata().get(RETURN_DIRECT_METADATA));
	}

	/**
	 * Reply with the result of the first tool call, as a {@code ChatClient} does with the
	 * first generation of a round returning directly, and append the results and the
	 * reply to the conversation as a single update.
	 */
	private AssistantMessage replyWithToolResult(ToolResponseMessage results) {
		AssistantMessage reply = new AssistantMessage(results.getResponses().get(0).responseData());
		getConversation().appendMessages(this, List.of(results, reply));
		return reply;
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
	 * The prompt sent to the model: the instructions, followed by the format
	 * instructions, if any, then the given messages.
	 */
	private Prompt toPrompt(List<Message> messages, ChatOptions chatOptions, @Nullable String format) {
		List<Message> sent = new ArrayList<>(messages.size() + 1);
		String system = (this.instructions != null && format != null ? this.instructions + "\n\n" + format
				: (this.instructions != null ? this.instructions : format));
		if (system != null) {
			sent.add(new SystemMessage(system));
		}
		sent.addAll(messages);
		return Prompt.builder().messages(sent).chatOptions(chatOptions).build();
	}

	/**
	 * Execute the tool calls requested by the model and return their results, as returned
	 * by the tools, which typically serialize them as JSON already. The result is not
	 * appended to the conversation, use {@link #call(Message)} to send it. Tools can get
	 * the attributes of this context by implementing
	 * {@link org.springframework.ai.agent.tools.AttributeAwareToolCallback}.
	 * <p>
	 * As with a {@code ChatClient}, the results are returned directly when every call
	 * executed a tool
	 * {@link org.springframework.ai.tool.metadata.ToolMetadata#returnDirect() returning
	 * its result directly}: they are then marked with a {@code returnDirect} metadata
	 * entry, kept by checkpoints, and {@link #call(Message)} replies with them instead of
	 * calling the model.
	 */
	public ToolResponseMessage executeToolCalls(List<ToolCall> toolCalls) {
		List<ToolResult> results = toolCalls.stream()
			.map(toolCall -> this.toolsContext.executeToolCall(toolCall, this))
			.toList();
		List<ToolResponse> responses = results.stream()
			.map(tr -> new ToolResponse(tr.id(), tr.name(), tr.result()))
			.toList();
		ToolResponseMessage.Builder builder = ToolResponseMessage.builder().responses(responses);
		if (!results.isEmpty() && results.stream().allMatch(ToolResult::returnDirect)) {
			builder.metadata(Map.of(RETURN_DIRECT_METADATA, true));
		}
		return builder.build();
	}

	/**
	 * The tools available to the model, for introspection purposes.
	 */
	public List<ToolCallback> getToolCallbacks() {
		return this.toolsContext.getToolCallbacks();
	}

}
