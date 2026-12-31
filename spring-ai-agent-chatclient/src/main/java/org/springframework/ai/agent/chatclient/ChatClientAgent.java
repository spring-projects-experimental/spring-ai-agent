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
import java.util.Objects;
import java.util.function.Function;

import org.jspecify.annotations.Nullable;
import tools.jackson.databind.json.JsonMapper;

import org.springframework.ai.agent.AbstractAgent;
import org.springframework.ai.agent.AbstractAgentBuilder;
import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ExecutionContextPropagation;
import org.springframework.ai.agent.ExecutionPipeline;
import org.springframework.ai.agent.ModelExecutionContext;
import org.springframework.ai.agent.ResumeState;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.TurnHook;
import org.springframework.ai.agent.TurnProgressedEvent;
import org.springframework.ai.agent.conversation.Conversation;
import org.springframework.ai.agent.tools.ToolsContext;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.ChatClient.ChatClientRequestSpec;
import org.springframework.ai.chat.client.ResponseEntity;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.converter.BeanOutputConverter;
import org.springframework.ai.converter.StructuredOutputConverter;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.util.Assert;

/**
 * {@link Agent} backed by a {@link ChatClient}, including its tool loop and advisors.
 *
 * <p>
 * A new invocation sends the conversation followed by its input through the client. The
 * agent performs the model calls of the client's tool loop, in place of the last advisor
 * of the client, like a {@link ModelExecutionContext#callModel(List, ChatOptions)
 * ModelExecutionContext}. The input is appended to the conversation once the model
 * requests tool calls, then each complete tool round, and the final reply once the client
 * responded, with the input if the model requested no tool call. The final reply is the
 * one of the response of the client, so as modified by its advisors, like one redacting
 * it, and without the replies an advisor rejected before calling the model again. The
 * client's default system text supplies the agent instructions. Do not configure a memory
 * advisor: the conversation already carries the history.
 *
 * <p>
 * Model and tool calls participate in the execution pipeline. Advisors can obtain the
 * context through {@link ExecutionContext#from(java.util.Map)}, and
 * {@link org.springframework.ai.agent.tools.AttributeAwareToolCallback tools} its
 * attributes.
 *
 * <p>
 * Each tool round notifies {@link TurnHook turn hooks} and publishes
 * {@link TurnProgressedEvent} when the model requests the tool calls, between two of
 * them, and when their results are appended. This requires the client's tool-loop
 * conversation history to remain enabled. Tools that interrupt a run can obtain the
 * resume value through
 * {@link ExecutionContext#consumeResumeValue(ParameterizedTypeReference)}.
 *
 * <p>
 * With checkpointing enabled, a resumed turn continues after its last completed round. If
 * the model already requested the next tool calls, they are executed as requested,
 * without calling the model again, so without model events nor additional usage:
 * <ul>
 * <li>The tool calls of the request completed before the interruption are not executed
 * again, including the ones whose failure was sent to the model, and the first one
 * consuming the resume value gets it. This requires a {@code ToolCallingManager}
 * executing the tool calls one at a time, like the default one.</li>
 * <li>A tool call that failed the run is executed again as is. If it can not succeed,
 * like one of an unknown tool, start a new run instead.</li>
 * <li>Per-call {@link ChatOptions} are not restored, so a tool only provided there can
 * not be executed.</li>
 * <li>The tool calls are read from the checkpoint, so end users must not have write
 * access to the checkpoints.</li>
 * </ul>
 *
 * <p>
 * The client is always called, never streamed, so its tool loop runs on the thread of the
 * agent, and advisors only implementing
 * {@link org.springframework.ai.chat.client.advisor.api.StreamAdvisor} do not apply. With
 * model streaming, the model is streamed: model interceptors and advisors receive
 * aggregated responses; response frames are published as they arrive.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 * @param <I> the agent input type
 * @param <O> the agent output type
 */
public class ChatClientAgent<I, O> extends AbstractAgent<I, O> {

	/**
	 * The name of the {@link TurnProgressedEvent#step() step} completed when the model
	 * requests tool calls, before they are executed.
	 */
	public static final String TOOL_CALL_REQUEST = "tool-call-request";

	/**
	 * The name of the {@link TurnProgressedEvent#step() step} completed by each tool
	 * round of a turn.
	 */
	public static final String TOOL_ROUND = "tool-round";

	private static final ParameterizedTypeReference<String> STRING_TYPE = ParameterizedTypeReference
		.forType(String.class);

	private final ChatClient chatClient;

	/**
	 * Calls the model of the client.
	 */
	private final ClientModelAccessor modelAccessor = new ClientModelAccessor();

	/**
	 * No tools: the tools of the client are the ones of each request, executed by its
	 * tool loop with the {@link ToolEventsAdvisor}.
	 */
	private final ToolsContext toolsContext = new ToolsContext(List.of());

	private final Function<I, Prompt> toPrompt;

	/**
	 * The structured output converter of the reply, {@code null} to return its text, the
	 * output type being {@code String}.
	 */
	private final @Nullable StructuredOutputConverter<O> outputConverter;

	ChatClientAgent(Builder<I, O> builder) {
		super(builder, ParameterizedTypeReference.forType(builder.inputType), builder.outputType);
		this.chatClient = builder.chatClient;
		this.toPrompt = builder.toPrompt;
		this.outputConverter = builder.outputConverter;
	}

	/**
	 * Create an agent with {@code String} input and output.
	 */
	public static Agent<String, String> of(ChatClient chatClient) {
		return builder(chatClient).build();
	}

	/**
	 * Create an agent with {@code String} input and structured output.
	 * @see Builder#outputType(Class)
	 */
	public static <O> Agent<String, O> of(ChatClient chatClient, Class<O> outputType) {
		return builder(chatClient).outputType(outputType).build();
	}

	/**
	 * Create a builder with {@code String} input and output.
	 * @see Builder#inputType(Class, Function)
	 * @see Builder#outputType(Class)
	 * @see Builder#outputConverter(Class, StructuredOutputConverter)
	 * @see Builder#promptInput()
	 */
	public static Builder<String, String> builder(ChatClient chatClient) {
		return new Builder<>(chatClient, String.class, s -> Prompt.builder().content(s).build(), STRING_TYPE);
	}

	@Override
	protected O execute(I input, ExecutionContext context) {
		Prompt incoming = this.toPrompt.apply(input);
		return turn(incoming.getInstructions(), incoming.getOptions(), (ModelExecutionContext) context);
	}

	/**
	 * Resume the turn after its last completed tool round, executing the tool calls of
	 * the pending request, if any, without calling the model again.
	 */
	@Override
	protected O resume(ExecutionContext context) {
		Assert.state(context.restoreResumeState(ResumeState.class) != null,
				"The agent has no resume state to resume from");
		return turn(List.of(), null, (ModelExecutionContext) context);
	}

	/**
	 * Create a {@link ModelExecutionContext} calling the model of the client, without
	 * instructions nor tools: the advisors of the client build the prompts, and its tool
	 * loop executes its tools.
	 */
	@Override
	protected ExecutionContext createRootContext(RunIdentification runId, ExecutionPipeline pipeline,
			boolean modelStreaming) {
		return ModelExecutionContext.root(runId, pipeline, modelStreaming, this.modelAccessor, this.toolsContext, null);
	}

	/**
	 * Variant of
	 * {@link #createRootContext(RunIdentification, ExecutionPipeline, boolean)} for a
	 * context nested in the one of an outer agent.
	 */
	@Override
	protected ExecutionContext createNestedContext(ExecutionContext parentContext, ExecutionPipeline pipeline,
			String name, ExecutionContextPropagation propagation) {
		return ModelExecutionContext.nested(parentContext, pipeline, name, propagation, this.modelAccessor,
				this.toolsContext, null);
	}

	/**
	 * Execute the turn on the conversation of the context, followed by its input.
	 * @param inputMessages the input messages to append to the conversation, empty when
	 * resuming, the conversation already holding them
	 */
	@SuppressWarnings("unchecked")
	private O turn(List<Message> inputMessages, @Nullable ChatOptions options, ModelExecutionContext context) {
		Conversation conversation = context.getConversation();
		List<Message> messages = new ArrayList<>(conversation.getMessages());
		messages.addAll(inputMessages);
		Prompt toSend = new Prompt(messages, options);
		// The ModelCallAdvisor appends the input with the first tool call request, if any
		ModelCallAdvisor modelCallAdvisor = new ModelCallAdvisor(context, inputMessages);
		CheckpointAdvisor checkpointAdvisor = new CheckpointAdvisor(context);
		ChatClientRequestSpec request = this.chatClient.prompt(toSend)
			.advisors(advisors -> advisors.param(ExecutionContext.KEY, context)
				.advisors(this.modelAccessor, modelCallAdvisor, new ToolEventsAdvisor(context), checkpointAdvisor));

		O output;
		ChatResponse response;
		if (this.outputConverter != null) {
			ResponseEntity<ChatResponse, O> entity = request.call().responseEntity(this.outputConverter);
			output = Objects.requireNonNull(entity.entity(), "The ChatClient returned no entity");
			response = Objects.requireNonNull(entity.response(), "The ChatClient returned no ChatResponse");
		}
		else {
			response = Objects.requireNonNull(request.call().chatResponse(), "The ChatClient returned no ChatResponse");
			output = (O) Objects.requireNonNull(Objects.requireNonNull(response.getResult()).getOutput().getText(),
					"The ChatClient returned no content");
		}
		// The last tool round, if its tools returned their result directly
		checkpointAdvisor.completeTurn(response);
		AssistantMessage reply = Objects.requireNonNull(response.getResult(), "The ChatClient returned no result")
			.getOutput();
		// A pending tool call request returned by the client instead of being executed is
		// appended when the turn completes
		if (!reply.hasToolCalls() || context.getPendingToolCallRequest() == null) {
			context.appendModelReply(modelCallAdvisor.getPendingInput(), reply);
		}
		return output;
	}

	/**
	 * Builder for {@link ChatClientAgent}.
	 */
	public static final class Builder<I, O> extends AbstractAgentBuilder<Builder<I, O>> {

		private final ChatClient chatClient;

		private final Class<I> inputType;

		private final Function<I, Prompt> toPrompt;

		private final ParameterizedTypeReference<O> outputType;

		private final @Nullable StructuredOutputConverter<O> outputConverter;

		private Builder(ChatClient chatClient, Class<I> inputType, Function<I, Prompt> toPrompt,
				ParameterizedTypeReference<O> outputType) {
			Assert.notNull(chatClient, "chatClient must not be null");
			this.chatClient = chatClient;
			this.inputType = inputType;
			this.toPrompt = toPrompt;
			this.outputType = outputType;
			this.outputConverter = null;
		}

		private Builder(Builder<?, ?> other, Class<I> inputType, Function<I, Prompt> toPrompt,
				ParameterizedTypeReference<O> outputType, @Nullable StructuredOutputConverter<O> outputConverter) {
			super(other);
			this.chatClient = other.chatClient;
			this.inputType = inputType;
			this.toPrompt = toPrompt;
			this.outputType = outputType;
			this.outputConverter = outputConverter;
		}

		/**
		 * Variant of {@link #outputType(ParameterizedTypeReference)} with a {@code Class}
		 * type.
		 */
		public <O2> Builder<I, O2> outputType(Class<O2> outputType) {
			Assert.notNull(outputType, "outputType must not be null");
			return outputType(ParameterizedTypeReference.forType(outputType));
		}

		/**
		 * Return a new builder with the given output type, preserving the other settings.
		 * <p>
		 * Types other than {@code String} use structured output conversion, with a
		 * {@link BeanOutputConverter}.
		 * @see #outputConverter(ParameterizedTypeReference, StructuredOutputConverter)
		 */
		public <O2> Builder<I, O2> outputType(ParameterizedTypeReference<O2> outputType) {
			Assert.notNull(outputType, "outputType must not be null");
			return new Builder<>(this, this.inputType, this.toPrompt, outputType,
					(STRING_TYPE.equals(outputType) ? null : new BeanOutputConverter<>(outputType)));
		}

		/**
		 * Variant of
		 * {@link #outputConverter(ParameterizedTypeReference, StructuredOutputConverter)}
		 * with a {@code Class} type.
		 */
		public <O2> Builder<I, O2> outputConverter(Class<O2> outputType,
				StructuredOutputConverter<O2> outputConverter) {
			Assert.notNull(outputType, "outputType must not be null");
			return outputConverter(ParameterizedTypeReference.forType(outputType), outputConverter);
		}

		/**
		 * Return a new builder with the given output type, preserving the other settings,
		 * the output being created by {@code outputConverter} from the text of the reply,
		 * including for a {@code String}.
		 * @param outputType the output type of the agent
		 * @param outputConverter the converter providing the format instructions sent to
		 * the model, and converting its reply to the output
		 */
		public <O2> Builder<I, O2> outputConverter(ParameterizedTypeReference<O2> outputType,
				StructuredOutputConverter<O2> outputConverter) {
			Assert.notNull(outputType, "outputType must not be null");
			Assert.notNull(outputConverter, "outputConverter must not be null");
			return new Builder<>(this, this.inputType, this.toPrompt, outputType, outputConverter);
		}

		/**
		 * Return a new builder taking an input of the given type, preserving the other
		 * settings, a {@code String} being sent as is, and any other input serialized as
		 * JSON, the instructions of the client describing what to do with it.
		 * @see #inputType(Class, Function)
		 */
		public <I2> Builder<I2, O> inputType(Class<I2> inputType) {
			return inputType(inputType,
					input -> (input instanceof String text ? text : JsonMapper.shared().writeValueAsString(input)));
		}

		/**
		 * Return a new builder taking an input of the given type, preserving the other
		 * settings, the user message being the text created by {@code inputMapper} from
		 * the input.
		 * @param inputType the input type of the agent
		 * @param inputMapper the function creating the text of the user message from the
		 * input
		 */
		public <I2> Builder<I2, O> inputType(Class<I2> inputType, Function<I2, String> inputMapper) {
			Assert.notNull(inputType, "inputType must not be null");
			Assert.notNull(inputMapper, "inputMapper must not be null");
			return new Builder<>(this, inputType, input -> Prompt.builder().content(inputMapper.apply(input)).build(),
					this.outputType, this.outputConverter);
		}

		/**
		 * Take a {@link Prompt} as input instead of a {@code String}, to pass several
		 * messages or per call {@link ChatOptions}. The rest of the configuration carries
		 * over.
		 */
		public Builder<Prompt, O> promptInput() {
			return new Builder<>(this, Prompt.class, Function.identity(), this.outputType, this.outputConverter);
		}

		/**
		 * Build the agent.
		 */
		public Agent<I, O> build() {
			return new ChatClientAgent<>(this);
		}

	}

}
