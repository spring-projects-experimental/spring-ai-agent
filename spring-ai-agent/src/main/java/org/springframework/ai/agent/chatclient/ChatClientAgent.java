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
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.CancellationException;
import java.util.function.Function;

import io.spring.streamsource.Source;
import org.jspecify.annotations.Nullable;
import reactor.core.publisher.Flux;

import org.springframework.ai.agent.AbstractAgent;
import org.springframework.ai.agent.AbstractAgentBuilder;
import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ExecutionContextPropagation;
import org.springframework.ai.agent.ResumeState;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.conversation.Conversation;
import org.springframework.ai.agent.conversation.ConversationEvent.MessageEvent;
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
 * An {@link Agent} backed by a {@link ChatClient}: one run is one whole client turn, the
 * client's own tool loop and advisors included.
 * <p>
 * A run appends its input to the {@link ExecutionContext#getConversation() conversation}
 * of its context, sends the whole conversation through the client, then appends the
 * reply. Nested in a graph (see {@code AgentNodes.agent(..)}) with a
 * {@link ExecutionContextPropagation#DELEGATED delegated} or
 * {@link ExecutionContextPropagation#FORKED forked} conversation, the agent thus sees the
 * messages produced by the previous nodes. The default system text of the client acts as
 * the agent instructions: it is sent with each request but not stored in the
 * conversation. Do not configure a memory advisor on the client, since the conversation
 * already carries the history.
 * <p>
 * Model calls and tool calls of the client go through the interceptors of the
 * {@link ExecutionContext#getPipeline() pipeline} and publish their events on it. The
 * context is available to the advisors of the client and to the tools, see
 * {@link ExecutionContext#from(Map)}.
 * <p>
 * Each completed round of the client's tool loop is appended to the conversation, then
 * reported as a progress of the {@value #TURN} step, which invokes the {@link TurnHook
 * turn hooks} and publishes a {@link TurnProgressedEvent}, so that a durability feature
 * can resume an interrupted turn after its last completed round, at the top level as well
 * as nested in a graph. The per call {@link ChatOptions} of the input prompt are not
 * restored in that case.
 * <p>
 * An {@link org.springframework.ai.agent.InteractionRequiredException} thrown by a tool
 * or a {@link org.springframework.ai.agent.tools.ToolCallInterceptor tool call
 * interceptor} interrupts the run. On resume, which requires a durability feature, the
 * turn restarts after its last completed round, and the interrupting tool call gets the
 * resume value from
 * {@link ExecutionContext#consumeResumeValue(ParameterizedTypeReference)} if the model
 * asks for it again.
 * <p>
 * In both modes, the agent publishes the frames of the response of each model round as
 * {@link org.springframework.ai.agent.model.ModelEvent.ModelFrameEvent ModelFrameEvent}s
 * (with deltas when streaming), and the messages of the turn as {@link MessageEvent}s:
 * the input, the assistant message and tool responses of each tool round, then the reply.
 * When {@link #run(Object, RunIdentification, boolean) streaming}, the tool rounds and
 * the later model rounds, with their interceptors and events, run on Reactor's
 * {@code boundedElastic} threads, while the
 * {@link org.springframework.ai.agent.model.ModelCallInterceptor model call interceptors}
 * still see one aggregated response per model round.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 * @param <I> the agent input type
 * @param <O> the agent output type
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
	 * An agent taking a {@code String} and answering with one.
	 */
	public static ChatClientAgent<String, String> of(ChatClient chatClient) {
		return builder(chatClient).build();
	}

	/**
	 * An agent taking a {@code String} and answering with an instance of the given type.
	 * @see Builder#outputType(Class)
	 */
	public static <O> ChatClientAgent<String, O> of(ChatClient chatClient, Class<O> outputType) {
		return builder(chatClient).outputType(outputType).build();
	}

	/**
	 * A builder for an agent taking a {@code String} and answering with one, see
	 * {@link Builder#outputType(Class)} for structured answers and
	 * {@link Builder#promptInput()} for a {@link Prompt} input.
	 */
	public static Builder<String, String> builder(ChatClient chatClient) {
		return new Builder<>(chatClient, String.class, s -> Prompt.builder().content(s).build(), String.class);
	}

	@Override
	protected O execute(I input, ExecutionContext context) {
		Conversation conversation = context.getConversation();
		ChatOptions options = null;
		List<Message> inputMessages = List.of();
		// Resume the turn after its last completed tool round: the restored conversation
		// already contains the input, and the input itself may be irrelevant when
		// resuming nested in a graph
		ResumeState resumeState = context.restoreResumeState(ResumeState.class);
		if (resumeState == null) {
			Prompt incoming = this.toPrompt.apply(input);
			inputMessages = incoming.getInstructions();
			conversation.appendMessages(inputMessages);
			options = incoming.getOptions();
		}

		Prompt toSend = new Prompt(conversation.getMessages(), options);
		boolean streaming = context.isStreaming();
		// The ModelEventsAdvisor publishes the input once the first model round completes
		ModelEventsAdvisor modelEventsAdvisor = new ModelEventsAdvisor(context, inputMessages);
		CheckpointAdvisor checkpointAdvisor = new CheckpointAdvisor(context, TURN);
		ChatClientRequestSpec request = this.chatClient.prompt(toSend).advisors(advisors -> {
			advisors.param(ExecutionContext.KEY, context)
				.advisors(modelEventsAdvisor, new ToolEventsAdvisor(context), checkpointAdvisor);
			if (streaming && this.converter != null) {
				advisors.advisors(new StructuredOutputStreamAdvisor(this.converter));
			}
		}).toolContext(Map.of(ExecutionContext.KEY, context));

		O output;
		ChatResponse response;
		if (streaming) {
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
		// The last tool round, if its tools returned their result directly
		checkpointAdvisor.completeTurn(response);
		// The reply of the model, with its metadata
		AssistantMessage reply = Objects.requireNonNull(response.getResult(), "The ChatClient returned no result")
			.getOutput();
		conversation.appendMessages(List.of(reply));
		context.getPipeline().publish(new MessageEvent(context.getPath(), reply));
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
		 * Answer with an instance of the given type instead of a {@code String},
		 * converted by the client structured output support, whose JSON schema is
		 * generated when the agent is built. The rest of the configuration carries over.
		 */
		public <O2> Builder<I, O2> outputType(Class<O2> outputType) {
			Assert.notNull(outputType, "outputType must not be null");
			return new Builder<>(this, this.inputType, this.toPrompt, outputType);
		}

		/**
		 * Take a {@link Prompt} as input instead of a {@code String}, to pass several
		 * messages or per call {@link ChatOptions}. The rest of the configuration carries
		 * over.
		 */
		public Builder<Prompt, O> promptInput() {
			return new Builder<>(this, Prompt.class, Function.identity(), this.outputType);
		}

		public ChatClientAgent<I, O> build() {
			return new ChatClientAgent<>(this);
		}

	}

}
