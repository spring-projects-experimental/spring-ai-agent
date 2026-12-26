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

import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.CancellationException;
import java.util.function.Function;

import io.spring.streamsource.Source;
import org.jspecify.annotations.Nullable;
import reactor.core.publisher.Flux;
import tools.jackson.databind.json.JsonMapper;

import org.springframework.ai.agent.AbstractAgent;
import org.springframework.ai.agent.AbstractAgentBuilder;
import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ResumeState;
import org.springframework.ai.agent.conversation.Conversation;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.ChatClient.ChatClientRequestSpec;
import org.springframework.ai.chat.client.ResponseEntity;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.converter.BeanOutputConverter;
import org.springframework.ai.streamsource.SourceAdapter;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.util.Assert;

/**
 * {@link Agent} backed by a {@link ChatClient}, including its tool loop and advisors.
 *
 * <p>
 * A new invocation sends the conversation followed by its input through the client,
 * appending the input to the conversation once the first model round completes, then
 * appends the reply. The client's default system text supplies the agent instructions. Do
 * not configure a memory advisor: the conversation already carries the history.
 *
 * <p>
 * Model and tool calls participate in the execution pipeline. Advisors can obtain the
 * context through {@link ExecutionContext#from(java.util.Map)}, and
 * {@link org.springframework.ai.agent.tools.AttributeAwareToolCallback tools} its
 * attributes.
 *
 * <p>
 * A tool call request, the assistant message where the model requests tool calls, and
 * then the completed tool round, notify {@link TurnHook turn hooks} and publish
 * {@link TurnProgressedEvent}. With checkpointing enabled, a resumed turn continues after
 * its last completed round. If the model had already requested the tool calls of the next
 * round, the turn executes them without calling the model again, so a tool that
 * interrupts a run is called again with the arguments it interrupted with, in the first
 * round too. This requires the client's tool-loop conversation history to remain enabled.
 * Per-call {@link ChatOptions} are not restored. Tools that interrupt a run can obtain
 * the resume value through
 * {@link ExecutionContext#consumeResumeValue(ParameterizedTypeReference)}. The tool calls
 * of a resumed turn are read from its checkpoint, so a checkpoint store must not be
 * writable by the end users of the agent.
 *
 * <p>
 * With model streaming, later model rounds and tool calls may execute on Reactor threads.
 * Model interceptors receive aggregated responses; response frames are published as they
 * arrive.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 * @param <I> the agent input type
 * @param <O> the agent output type
 * @see org.springframework.ai.agent.graph.ModelGraphAgent
 * @see org.springframework.ai.agent.graph.builtins.AgentNodes#subAgent(String, Agent)
 */
public class ChatClientAgent<I, O> extends AbstractAgent<I, O> {

	/**
	 * The name of the step of a client turn, used as {@link ResumeState#getName() resume
	 * state name}.
	 */
	public static final String TURN = "turn";

	private final ChatClient chatClient;

	private final Function<I, Prompt> toPrompt;

	/**
	 * The structured output converter of the reply, {@code null} for a {@code String}.
	 */
	private final @Nullable BeanOutputConverter<O> converter;

	/**
	 * Converts the text of the reply to the output type.
	 */
	private final Function<String, O> textConverter;

	ChatClientAgent(Builder<I, O> builder) {
		super(builder, ParameterizedTypeReference.forType(builder.inputType),
				ParameterizedTypeReference.forType(builder.outputType));
		this.chatClient = builder.chatClient;
		this.toPrompt = builder.toPrompt;
		Class<O> outputType = builder.outputType;
		BeanOutputConverter<O> converter = (String.class.equals(outputType) ? null
				: new BeanOutputConverter<>(outputType));
		this.converter = converter;
		this.textConverter = (converter != null
				? text -> Objects.requireNonNull(converter.convert(text), "The ChatClient returned no entity")
				: outputType::cast);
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
	 * @see Builder#promptInput()
	 */
	public static Builder<String, String> builder(ChatClient chatClient) {
		return new Builder<>(chatClient, String.class, s -> Prompt.builder().content(s).build(), String.class);
	}

	@Override
	protected O execute(I input, ExecutionContext context) {
		Prompt incoming = this.toPrompt.apply(input);
		return turn(incoming.getInstructions(), incoming.getOptions(), null, context);
	}

	/**
	 * Resume the turn after its last completed tool round, with the tool calls the model
	 * requested since, if any.
	 */
	@Override
	protected O resume(ExecutionContext context) {
		Assert.state(context.restoreResumeState(ResumeState.class) != null,
				"The agent has no resume state to resume from");
		AssistantMessage pendingToolCallRequest = context.getStorage()
			.getOrNull(CheckpointAdvisor.PENDING_TOOL_CALL_REQUEST);
		return turn(List.of(), null, pendingToolCallRequest, context);
	}

	/**
	 * Execute the turn on the conversation of the context, followed by its input.
	 * @param inputMessages the input messages to append to the conversation, empty when
	 * resuming, the conversation already holding them
	 * @param pendingToolCallRequest when resuming, the tool call request the turn starts
	 * with, in place of a model call, or {@code null}
	 */
	private O turn(List<Message> inputMessages, @Nullable ChatOptions options,
			@Nullable AssistantMessage pendingToolCallRequest, ExecutionContext context) {
		Conversation conversation = context.getConversation();
		List<Message> messages = new ArrayList<>(conversation.getMessages());
		messages.addAll(inputMessages);
		Prompt toSend = new Prompt(messages, options);
		boolean modelStreaming = context.isModelStreaming();
		// The ModelEventsAdvisor appends the input once the first model round completes
		ModelEventsAdvisor modelEventsAdvisor = new ModelEventsAdvisor(context, inputMessages);
		CheckpointAdvisor checkpointAdvisor = new CheckpointAdvisor(context, TURN, pendingToolCallRequest);
		ChatClientRequestSpec request = this.chatClient.prompt(toSend).advisors(advisors -> {
			advisors.param(ExecutionContext.KEY, context)
				.advisors(modelEventsAdvisor, new ToolEventsAdvisor(context), checkpointAdvisor);
			if (modelStreaming && this.converter != null) {
				advisors.advisors(new StructuredOutputStreamAdvisor(this.converter));
			}
		});

		O output;
		ChatResponse response;
		if (modelStreaming) {
			// The frames of each model round are published by the ModelEventsAdvisor
			response = lastResult(request.stream().chatResponse());
			String text = Objects.requireNonNull(Objects.requireNonNull(response.getResult()).getOutput().getText(),
					"The ChatClient returned no content");
			output = this.textConverter.apply(text);
		}
		else if (this.converter != null) {
			ResponseEntity<ChatResponse, O> entity = request.call().responseEntity(this.converter);
			output = Objects.requireNonNull(entity.entity(), "The ChatClient returned no entity");
			response = Objects.requireNonNull(entity.response(), "The ChatClient returned no ChatResponse");
		}
		else {
			response = Objects.requireNonNull(request.call().chatResponse(), "The ChatClient returned no ChatResponse");
			output = this.textConverter
				.apply(Objects.requireNonNull(Objects.requireNonNull(response.getResult()).getOutput().getText(),
						"The ChatClient returned no content"));
		}
		// If an advisor responded without calling the ModelEventsAdvisor
		modelEventsAdvisor.appendPendingInput();
		// The last tool round, if its tools returned their result directly
		checkpointAdvisor.completeTurn(response);
		// The reply of the model, with its metadata
		AssistantMessage reply = Objects.requireNonNull(response.getResult(), "The ChatClient returned no result")
			.getOutput();
		conversation.appendMessages(context, List.of(reply));
		return output;
	}

	/**
	 * Read the responses of a streamed turn on the current thread, blocking until they
	 * complete, and return the last one with a result: the response of the last round,
	 * already aggregated by the {@link ModelEventsAdvisor}, the client possibly following
	 * it with a usage-only response.
	 * @throws CancellationException if the thread is interrupted, the interrupt flag
	 * being set again
	 */
	private static ChatResponse lastResult(Flux<ChatResponse> responses) {
		ChatResponse last = null;
		try (Source<ChatResponse> source = SourceAdapter.toSource(responses)) {
			while (source.receiveNext()) {
				ChatResponse response = source.next();
				if (response.getResult() != null) {
					last = response;
				}
			}
		}
		catch (InterruptedException ex) {
			Thread.currentThread().interrupt();
			CancellationException cancellation = new CancellationException("ChatClient response consumption cancelled");
			cancellation.initCause(ex);
			throw cancellation;
		}
		catch (IOException ex) {
			throw new UncheckedIOException(ex);
		}
		Assert.state(last != null, "The ChatClient returned no result");
		return last;
	}

	/**
	 * Builder for {@link ChatClientAgent}.
	 */
	public static final class Builder<I, O> extends AbstractAgentBuilder<Builder<I, O>> {

		private final ChatClient chatClient;

		private final Class<I> inputType;

		private final Function<I, Prompt> toPrompt;

		private final Class<O> outputType;

		private Builder(ChatClient chatClient, Class<I> inputType, Function<I, Prompt> toPrompt, Class<O> outputType) {
			Assert.notNull(chatClient, "chatClient must not be null");
			this.chatClient = chatClient;
			this.inputType = inputType;
			this.toPrompt = toPrompt;
			this.outputType = outputType;
		}

		private Builder(Builder<?, ?> other, Class<I> inputType, Function<I, Prompt> toPrompt, Class<O> outputType) {
			super(other);
			this.chatClient = other.chatClient;
			this.inputType = inputType;
			this.toPrompt = toPrompt;
			this.outputType = outputType;
		}

		/**
		 * Return a new builder with the given output type, preserving the other settings.
		 * <p>
		 * Types other than {@code String} use structured output conversion.
		 */
		public <O2> Builder<I, O2> outputType(Class<O2> outputType) {
			Assert.notNull(outputType, "outputType must not be null");
			return new Builder<>(this, this.inputType, this.toPrompt, outputType);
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
					this.outputType);
		}

		/**
		 * Take a {@link Prompt} as input instead of a {@code String}, to pass several
		 * messages or per call {@link ChatOptions}. The rest of the configuration carries
		 * over.
		 */
		public Builder<Prompt, O> promptInput() {
			return new Builder<>(this, Prompt.class, Function.identity(), this.outputType);
		}

		/**
		 * Build the agent.
		 */
		public Agent<I, O> build() {
			return new ChatClientAgent<>(this);
		}

	}

}
