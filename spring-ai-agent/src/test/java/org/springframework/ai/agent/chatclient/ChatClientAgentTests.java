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
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.function.BiFunction;

import io.micrometer.observation.ObservationRegistry;
import io.micrometer.observation.ObservationView;
import io.micrometer.observation.contextpropagation.ObservationThreadLocalAccessor;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;
import reactor.core.publisher.Flux;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.AgentEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentCompletedEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentStartedEvent;
import org.springframework.ai.agent.AgentLifecycleListener;
import org.springframework.ai.agent.AgentListener;
import org.springframework.ai.agent.AgentRunResult;
import org.springframework.ai.agent.ExecutionPipeline;
import org.springframework.ai.agent.Feature;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.RunEvent.RunCompletedEvent;
import org.springframework.ai.agent.RunEvent.RunFailedEvent;
import org.springframework.ai.agent.RunEvent.RunStartedEvent;
import org.springframework.ai.agent.RunException;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.RunListener;
import org.springframework.ai.agent.TurnHook;
import org.springframework.ai.agent.TurnProgressedEvent;
import org.springframework.ai.agent.WeatherTools;
import org.springframework.ai.agent.conversation.ConversationEvent.MessageEvent;
import org.springframework.ai.agent.conversation.ConversationInterceptor;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.agent.model.ModelCallInterceptor;
import org.springframework.ai.agent.model.ModelEvent.ModelCallStartedEvent;
import org.springframework.ai.agent.model.ModelEvent.ModelFrameEvent;
import org.springframework.ai.agent.model.ModelListener;
import org.springframework.ai.agent.test.ScriptedChatModel;
import org.springframework.ai.agent.tools.ToolCallInterceptor;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallStartedEvent;
import org.springframework.ai.agent.tools.ToolListener;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.ChatClientRequest;
import org.springframework.ai.chat.client.ChatClientResponse;
import org.springframework.ai.chat.client.advisor.StructuredOutputValidationAdvisor;
import org.springframework.ai.chat.client.advisor.api.CallAdvisor;
import org.springframework.ai.chat.client.advisor.api.CallAdvisorChain;
import org.springframework.ai.chat.client.advisor.api.StreamAdvisor;
import org.springframework.ai.chat.client.advisor.api.StreamAdvisorChain;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.messages.part.MediaPart;
import org.springframework.ai.chat.messages.part.MessagePart;
import org.springframework.ai.chat.messages.part.OpaquePayload;
import org.springframework.ai.chat.messages.part.StreamingParts;
import org.springframework.ai.chat.messages.part.TextPart;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.Generation;
import org.springframework.ai.chat.model.frame.ChatModelFrame;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.content.Media;
import org.springframework.ai.converter.BeanOutputConverter;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.function.FunctionToolCallback;
import org.springframework.ai.tool.metadata.ToolMetadata;
import org.springframework.boot.test.system.CapturedOutput;
import org.springframework.boot.test.system.OutputCaptureExtension;
import org.springframework.core.Ordered;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.util.MimeTypeUtils;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.catchThrowable;

/**
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class ChatClientAgentTests {

	@Test
	void toolsOfTheChatClientAreUsedAndIntercepted() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		WeatherTools weatherTools = new WeatherTools();
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(weatherTools).build();
		List<String> events = new CopyOnWriteArrayList<>();

		Agent<String, String> agent = ChatClientAgent.builder(chatClient).enable(recorder(events)).build();

		assertThat(agent.result("Weather in Paris?").output()).isEqualTo("Sunny in Paris");
		assertThat(weatherTools.invocations).hasValue(1);
		// The ChatClient owns the tool loop, the advisors report each round and each tool
		// call
		assertThat(events).containsExactly("run-started", "agent-started", "llm", "tool:getWeather", "llm",
				"agent-completed", "run-completed");
	}

	@ParameterizedTest
	@CsvSource({ "false", "true" })
	void modelCallInterceptorRetriesAFailedModelRound(boolean modelStreaming) throws Exception {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.failure("model outage")
			.reply("Sunny in Paris");
		WeatherTools weatherTools = new WeatherTools();
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(weatherTools).build();
		List<String> failures = new CopyOnWriteArrayList<>();
		ModelCallInterceptor retry = (jp, prompt, context) -> {
			try {
				return jp.proceed(prompt, context);
			}
			catch (RuntimeException ex) {
				failures.add(String.valueOf(ex.getMessage()));
				return jp.proceed(prompt, context);
			}
		};

		Agent<String, String> agent = ChatClientAgent.builder(chatClient).interceptor(retry).build();

		String output = (modelStreaming ? agent.run("Weather in Paris?").output()
				: agent.result("Weather in Paris?").output());
		assertThat(output).isEqualTo("Sunny in Paris");
		assertThat(failures).singleElement().asString().contains("model outage");
		assertThat(chatModel.getPrompts()).hasSize(3);
		assertThat(weatherTools.invocations).hasValue(1);
	}

	@Test
	void toolLoopRunsOnTheAgentThreadWithModelStreaming() throws Exception {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(new WeatherTools()).build();
		List<String> threads = new CopyOnWriteArrayList<>();
		List<ChatModelFrame> frames = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = ChatClientAgent.builder(chatClient)
			.interceptor((ModelCallInterceptor) (jp, prompt, ctx) -> {
				threads.add("model call on " + Thread.currentThread().getName());
				return jp.proceed(prompt, ctx);
			})
			.interceptor((ToolCallInterceptor) (jp, name, arguments, ctx) -> {
				threads.add("tool call on " + Thread.currentThread().getName());
				return jp.proceed(name, arguments, ctx);
			})
			.listener(new ModelListener() {

				@Override
				public void onModelFrame(ModelFrameEvent event) {
					frames.add(event.frame());
				}

			})
			.build();

		assertThat(agent.run("Weather in Paris?").output()).isEqualTo("Sunny in Paris");
		assertThat(threads).hasSize(3);
		assertThat(threads).noneMatch(thread -> thread.contains("boundedElastic"));
		assertThat(threads.stream().map(thread -> thread.substring(thread.indexOf(" on "))))
			.containsOnly(threads.get(0).substring(threads.get(0).indexOf(" on ")));
		// The model is streamed
		assertThat(frames).hasAtLeastOneElementOfType(ChatModelFrame.TextDelta.class);
	}

	@ParameterizedTest
	@ValueSource(booleans = { false, true })
	void modelOfAWrappedClientIsCalled(boolean modelStreaming) throws Exception {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Hello!");
		Agent<String, String> agent = ChatClientAgent.of(new WrappedChatClient(ChatClient.create(chatModel)));

		assertThat(agent.run("Hi", RunIdentification.random(), modelStreaming).output()).isEqualTo("Hello!");
	}

	/**
	 * The chain copied by an advisor calling it several times has no stream advisor.
	 */
	@ParameterizedTest
	@ValueSource(booleans = { false, true })
	void modelIsCalledAfterAnAdvisorCopyingTheChain(boolean modelStreaming) throws Exception {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Bad").reply("Good");
		CallAdvisor retry = new CallAdvisor() {

			@Override
			public ChatClientResponse adviseCall(ChatClientRequest request, CallAdvisorChain chain) {
				chain.copy(this).nextCall(request);
				return chain.copy(this).nextCall(request);
			}

			@Override
			public String getName() {
				return "retry";
			}

			@Override
			public int getOrder() {
				return Ordered.HIGHEST_PRECEDENCE;
			}

		};
		ChatClient chatClient = ChatClient.builder(chatModel).defaultAdvisors(retry).build();
		Agent<String, String> agent = ChatClientAgent.of(chatClient);

		assertThat(agent.run("Hi", RunIdentification.random(), modelStreaming).output()).isEqualTo("Good");
	}

	/**
	 * The client sorts an advisor with the lowest precedence after the ones calling the
	 * model, so never calls it.
	 */
	@ParameterizedTest
	@ValueSource(booleans = { false, true })
	void modelIsCalledWithAnAdvisorOfLowestPrecedence(boolean modelStreaming) throws Exception {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Hello!");
		ChatClient chatClient = ChatClient.builder(chatModel).defaultAdvisors(new LowestPrecedenceAdvisor()).build();
		Agent<String, String> agent = ChatClientAgent.of(chatClient);

		assertThat(agent.run("Hi", RunIdentification.random(), modelStreaming).output()).isEqualTo("Hello!");
	}

	@ParameterizedTest
	@ValueSource(booleans = { false, true })
	@ExtendWith(OutputCaptureExtension.class)
	void advisorOnlyImplementingStreamAdvisorIsReportedOnce(boolean modelStreaming, CapturedOutput output)
			throws Exception {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Hello!").reply("Hello again!");
		ChatClient chatClient = ChatClient.builder(chatModel)
			.defaultAdvisors(new StreamOnlyAdvisor(), new LowestPrecedenceAdvisor())
			.build();
		Agent<String, String> agent = ChatClientAgent.of(chatClient);

		assertThat(agent.run("Hi", RunIdentification.random(), modelStreaming).output()).isEqualTo("Hello!");
		assertThat(agent.run("Hi", RunIdentification.random(), modelStreaming).output()).isEqualTo("Hello again!");
		// Not the advisors that also implement CallAdvisor, nor the one of the client
		assertThat(output).containsOnlyOnce("Advisors [stream-only] only implement StreamAdvisor");
	}

	/**
	 * A streamed model reads the parent of its observation from the Reactor Context,
	 * which must hold the current observation of the agent thread, nested in the one of
	 * the client.
	 */
	@Test
	void streamedModelCallsAreObservedWithinTheObservationOfTheClient() throws Exception {
		ObservationRegistry observationRegistry = ObservationRegistry.create();
		// The registry is a no-op one without handler
		observationRegistry.observationConfig().observationHandler(context -> true);
		List<String> outermostObservations = new CopyOnWriteArrayList<>();
		ScriptedChatModel chatModel = new ScriptedChatModel() {

			@Override
			public Flux<ChatResponse> stream(Prompt prompt) {
				return Flux.deferContextual(contextView -> {
					ObservationView observation = contextView.getOrDefault(ObservationThreadLocalAccessor.KEY, null);
					String name = "none";
					while (observation != null) {
						name = observation.getContextView().getName();
						observation = observation.getContextView().getParentObservation();
					}
					outermostObservations.add(name);
					return super.stream(prompt);
				});
			}

		}.replyWithToolCall("getWeather", "{\"city\":\"Paris\"}").reply("Sunny in Paris");
		ChatClient chatClient = ChatClient.builder(chatModel, observationRegistry, null, null)
			.defaultTools(new WeatherTools())
			.build();
		Agent<String, String> agent = ChatClientAgent.of(chatClient);

		assertThat(agent.run("Weather in Paris?").output()).isEqualTo("Sunny in Paris");
		assertThat(outermostObservations).containsExactly("spring.ai.chat.client", "spring.ai.chat.client");
	}

	@ParameterizedTest
	@CsvSource({ "false", "true" })
	void structuredOutputAddsTheFormatInstructions(boolean modelStreaming) throws Exception {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("{\"city\": \"Paris\", \"sunny\": true}");
		Agent<String, Forecast> agent = ChatClientAgent.builder(ChatClient.create(chatModel))
			.outputType(Forecast.class)
			.build();

		Forecast forecast = (modelStreaming ? agent.run("Forecast for Paris?").output()
				: agent.result("Forecast for Paris?").output());

		assertThat(forecast).isEqualTo(new Forecast("Paris", true));
		// The format instructions are added like the client does
		assertThat(chatModel.lastPrompt().getUserMessage().getText()).startsWith("Forecast for Paris?")
			.contains(new BeanOutputConverter<>(Forecast.class).getFormat());
	}

	@Test
	void advisorsOfTheToolLoopApplyBeforeTheModelInterceptors() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		CallAdvisor tagger = new CallAdvisor() {

			@Override
			public ChatClientResponse adviseCall(ChatClientRequest request, CallAdvisorChain chain) {
				return chain.nextCall(request.mutate()
					.prompt(request.prompt()
						.augmentUserMessage(message -> message.mutate().text(message.getText() + " [tagged]").build()))
					.build());
			}

			@Override
			public String getName() {
				return "tagger";
			}

			@Override
			public int getOrder() {
				// Close to the end of the chain, still before the model call
				return Ordered.LOWEST_PRECEDENCE - 10;
			}

		};
		ChatClient chatClient = ChatClient.builder(chatModel)
			.defaultTools(new WeatherTools())
			.defaultAdvisors(tagger)
			.build();
		List<Prompt> intercepted = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = ChatClientAgent.builder(chatClient)
			.interceptor((ModelCallInterceptor) (jp, prompt, ctx) -> {
				intercepted.add(prompt);
				return jp.proceed(prompt, ctx);
			})
			.build();

		AgentRunResult<String> result = agent.result("Weather in Paris?");

		assertThat(result.output()).isEqualTo("Sunny in Paris");
		// Applied in each model round, before the model interceptors
		assertThat(chatModel.getPrompts()).hasSize(2)
			.allSatisfy(prompt -> assertThat(prompt.getUserMessage().getText()).endsWith(" [tagged]"));
		assertThat(intercepted).hasSize(2)
			.allSatisfy(prompt -> assertThat(prompt.getUserMessage().getText()).endsWith(" [tagged]"));
		// The conversation keeps the input as given
		assertThat(result.messages().get(0).getText()).isEqualTo("Weather in Paris?");
	}

	/**
	 * The reply of a streamed turn is the response aggregated once from the chunks of its
	 * last round, with its media parts and provider payloads, as in call mode.
	 */
	@Test
	void streamedReplyKeepsItsPartsAndPayloads() throws Exception {
		OpaquePayload signature = new OpaquePayload("provider", "signature", "abc");
		Media image = Media.builder().mimeType(MimeTypeUtils.IMAGE_PNG).data(new byte[] { 1, 2 }).build();
		ChatModel chatModel = new ChatModel() {

			@Override
			public ChatResponse call(Prompt prompt) {
				throw new UnsupportedOperationException();
			}

			@Override
			public Flux<ChatResponse> stream(Prompt prompt) {
				return Flux.just(chunk(StreamingParts.complete(new TextPart("Here it is", signature, Map.of()), 0)),
						chunk(StreamingParts.complete(MediaPart.of(image), 1)));
			}

			private ChatResponse chunk(MessagePart part) {
				return new ChatResponse(
						List.of(new Generation(AssistantMessage.builder().parts(List.of(part)).build())));
			}

		};
		Agent<String, String> agent = ChatClientAgent.of(ChatClient.create(chatModel));

		List<Message> messages = agent.run("Draw me a sheep").result().messages();

		assertThat(((AssistantMessage) messages.get(messages.size() - 1)).getParts())
			.containsExactly(new TextPart("Here it is", signature, Map.of()), MediaPart.of(image));
	}

	@Test
	void nestedInGraphSeesOuterMessagesAndReportsToOuterFeatures() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Take sunglasses");
		Agent<String, String> advisor = ChatClientAgent.of(ChatClient.create(chatModel));

		Node<String, String> context = AgentNodes.builder("context")
			.inputType(String.class)
			.outputType(String.class)
			.action((s, ctx) -> {
				ctx.getConversation().appendMessages(ctx, List.of(new UserMessage("I am in Paris, it is sunny")));
				return s;
			})
			.build();
		Graph<String, String> graph = Graph.builder().inputType(String.class).outputType(String.class).build(g -> {
			Node<String, String> advise = AgentNodes.subAgent("advise", advisor);
			g.edge(g.start, context).edge(context, advise).edge(advise, g.end);
		});
		List<String> events = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = GraphAgent.builder(graph).enable(recorder(events)).build();

		assertThat(agent.result("What should I take?").output()).isEqualTo("Take sunglasses");
		assertThat(texts(chatModel.lastPrompt().getInstructions())).containsExactly("I am in Paris, it is sunny",
				"What should I take?");
		assertThat(events).containsExactly("run-started", "agent-started", "agent-started@advise/", "llm",
				"agent-completed@advise/", "agent-completed", "run-completed");
	}

	@Test
	void featuresOfANestedAgentApplyToItsTurnWithoutTheRunEvents() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Take sunglasses");
		List<String> nestedEvents = new CopyOnWriteArrayList<>();
		Agent<String, String> advisor = ChatClientAgent.builder(ChatClient.create(chatModel))
			.enable(recorder(nestedEvents))
			.build();
		Graph<String, String> graph = Graph.builder().inputType(String.class).outputType(String.class).build(g -> {
			Node<String, String> advise = AgentNodes.subAgent("advise", advisor);
			g.edge(g.start, advise).edge(advise, g.end);
		});
		List<String> events = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = GraphAgent.builder(graph).enable(recorder(events)).build();

		assertThat(agent.result("What should I take?").output()).isEqualTo("Take sunglasses");
		assertThat(events).containsExactly("run-started", "agent-started", "agent-started@advise/", "llm",
				"agent-completed@advise/", "agent-completed", "run-completed");
		// A subagent has no run of its own, but an agent lifecycle
		assertThat(nestedEvents).containsExactly("agent-started@advise/", "llm", "agent-completed@advise/");
	}

	@Test
	void structuredOutputStreamed() throws Exception {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("{\"city\": \"Paris\", \"sunny\": true}");
		Agent<String, Forecast> agent = ChatClientAgent.of(ChatClient.create(chatModel), Forecast.class);

		assertThat(agent.run("Forecast for Paris?").output()).isEqualTo(new Forecast("Paris", true));
		String sent = chatModel.lastPrompt().getUserMessage().getText();
		assertThat(sent).startsWith("Forecast for Paris?")
			.contains(new BeanOutputConverter<>(Forecast.class).getFormat());
	}

	@Test
	void inputTypeWithInputMapper() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Sunny in Paris");
		Agent<Trip, String> agent = ChatClientAgent.builder(ChatClient.create(chatModel))
			.inputType(Trip.class, trip -> "Weather in " + trip.city() + "?")
			.build();

		assertThat(agent.result(new Trip("Paris")).output()).isEqualTo("Sunny in Paris");
		assertThat(chatModel.lastPrompt().getUserMessage().getText()).isEqualTo("Weather in Paris?");
		assertThat(agent.getInputType().getType()).isEqualTo(Trip.class);
	}

	@Test
	void inputTypeSerializedAsJsonByDefault() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("{\"city\":\"Paris\",\"sunny\":true}");
		Agent<Trip, Forecast> agent = ChatClientAgent.builder(ChatClient.create(chatModel))
			.inputType(Trip.class)
			.outputType(Forecast.class)
			.build();

		assertThat(agent.result(new Trip("Paris")).output()).isEqualTo(new Forecast("Paris", true));
		assertThat(chatModel.lastPrompt().getUserMessage().getText()).startsWith("{\"city\":\"Paris\"}");
		assertThat(agent.getInputType().getType()).isEqualTo(Trip.class);
		assertThat(agent.getOutputType().getType()).isEqualTo(Forecast.class);
	}

	@Test
	void structuredOutputWithPromptInput() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("{\"city\":\"Paris\",\"sunny\":true}");
		Agent<Prompt, Forecast> agent = ChatClientAgent.builder(ChatClient.create(chatModel))
			.outputType(Forecast.class)
			.promptInput()
			.build();

		assertThat(agent.result(new Prompt("Forecast for Paris?")).output()).isEqualTo(new Forecast("Paris", true));
		assertThat(agent.getInputType().getType()).isEqualTo(Prompt.class);
		assertThat(agent.getOutputType().getType()).isEqualTo(Forecast.class);
	}

	@Test
	void replyIsStoredWithItsMetadata() {
		AssistantMessage reply = AssistantMessage.builder()
			.content("Take sunglasses")
			.properties(Map.of("model", "scripted"))
			.build();
		Agent<String, String> advisor = ChatClientAgent.of(ChatClient.create(new ScriptedChatModel().reply(reply)));
		List<Message> outerMessages = new ArrayList<>();
		Node<String, String> check = AgentNodes.builder("check")
			.inputType(String.class)
			.outputType(String.class)
			.action((s, ctx) -> {
				outerMessages.addAll(ctx.getConversation().getMessages());
				return s;
			})
			.build();
		Graph<String, String> graph = Graph.builder().inputType(String.class).outputType(String.class).build(g -> {
			Node<String, String> advise = AgentNodes.subAgent("advise", advisor);
			g.edge(g.start, advise).edge(advise, check).edge(check, g.end);
		});

		assertThat(GraphAgent.builder(graph).build().result("What should I take?").output())
			.isEqualTo("Take sunglasses");
		assertThat(outerMessages).hasSize(2);
		assertThat(outerMessages.get(1).getMetadata()).containsEntry("model", "scripted");
	}

	@Test
	void inputIsAppendedWhenAnAdvisorRespondsWithoutCallingTheModel() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Not called");
		CallAdvisor cache = responseAdvisor((request, chain) -> {
			ChatResponse cached = new ChatResponse(List.of(new Generation(new AssistantMessage("Cached"))));
			return ChatClientResponse.builder().chatResponse(cached).context(request.context()).build();
		});
		List<Message> published = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = ChatClientAgent
			.builder(ChatClient.builder(chatModel).defaultAdvisors(cache).build())
			.listener(AgentListener.of(MessageEvent.class, event -> published.add(event.message())))
			.build();

		AgentRunResult<String> result = agent.result("Weather in Paris?");

		assertThat(result.output()).isEqualTo("Cached");
		assertThat(chatModel.getPrompts()).isEmpty();
		assertThat(result.messages()).extracting(Message::getText).containsExactly("Weather in Paris?", "Cached");
		assertThat(published).extracting(Message::getText).containsExactly("Weather in Paris?", "Cached");
	}

	@Test
	void inputIsAppendedWhenAnAdvisorRespondsWithToolCallsWithoutCallingTheModel() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Not called");
		AssistantMessage request = AssistantMessage.builder()
			.content("Asking for the weather")
			.toolCalls(List.of(new AssistantMessage.ToolCall("1", "function", "getWeather", "{}")))
			.build();
		CallAdvisor advisor = responseAdvisor((advisedRequest, chain) -> ChatClientResponse.builder()
			.chatResponse(new ChatResponse(List.of(new Generation(request))))
			.context(advisedRequest.context())
			.build());
		Agent<String, String> agent = ChatClientAgent
			.of(ChatClient.builder(chatModel).defaultAdvisors(advisor).build());

		AgentRunResult<String> result = agent.result("Weather in Paris?");

		assertThat(result.output()).isEqualTo("Asking for the weather");
		assertThat(result.messages()).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL);
	}

	@ParameterizedTest
	@CsvSource({ "false", "true" })
	void finalReplyIsAppendedAsModifiedByTheAdvisors(boolean modelStreaming) throws Exception {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny, call 555-0100");
		CallAdvisor redaction = responseAdvisor((request, chain) -> {
			ChatClientResponse response = chain.nextCall(request);
			String text = response.chatResponse().getResult().getOutput().getText().replace("555-0100", "[redacted]");
			return response.mutate()
				.chatResponse(new ChatResponse(List.of(new Generation(new AssistantMessage(text)))))
				.build();
		});
		List<Message> published = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = ChatClientAgent
			.builder(ChatClient.builder(chatModel).defaultTools(new WeatherTools()).defaultAdvisors(redaction).build())
			.listener(AgentListener.of(MessageEvent.class, event -> published.add(event.message())))
			.build();

		AgentRunResult<String> result = (modelStreaming ? agent.run("Weather in Paris?").result()
				: agent.result("Weather in Paris?"));

		assertThat(result.output()).isEqualTo("Sunny, call [redacted]");
		assertThat(result.messages()).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL, MessageType.ASSISTANT);
		assertThat(result.messages()).last().extracting(Message::getText).isEqualTo("Sunny, call [redacted]");
		assertThat(published).containsExactlyElementsOf(result.messages());
	}

	@ParameterizedTest
	@CsvSource({ "false", "true" })
	void replyRejectedByAnAdvisorIsNotAppended(boolean modelStreaming) throws Exception {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Sunny in Paris")
			.reply("{\"city\":\"Paris\",\"sunny\":true}");
		ChatClient chatClient = ChatClient.builder(chatModel)
			.defaultAdvisors(StructuredOutputValidationAdvisor.builder().outputType(Forecast.class).build())
			.build();
		Agent<String, Forecast> agent = ChatClientAgent.of(chatClient, Forecast.class);

		AgentRunResult<Forecast> result = (modelStreaming ? agent.run("Weather in Paris?").result()
				: agent.result("Weather in Paris?"));

		assertThat(result.output()).isEqualTo(new Forecast("Paris", true));
		assertThat(chatModel.getPrompts()).hasSize(2);
		assertThat(texts(result.messages())).containsExactly("Weather in Paris?",
				"{\"city\":\"Paris\",\"sunny\":true}");
	}

	@ParameterizedTest
	@CsvSource({ "false", "true" })
	void inputIsNotAppendedWhenTheFirstModelRoundFails(boolean modelStreaming) {
		ScriptedChatModel chatModel = new ScriptedChatModel().failure("model outage");
		List<Message> appended = new CopyOnWriteArrayList<>();
		List<Message> published = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = ChatClientAgent.builder(ChatClient.create(chatModel))
			.interceptor((ConversationInterceptor) (jp, oldMessages, newMessages, runId) -> {
				appended.addAll(newMessages.subList(oldMessages.size(), newMessages.size()));
				return jp.proceed(oldMessages, newMessages, runId);
			})
			.listener(AgentListener.of(MessageEvent.class, event -> published.add(event.message())))
			.build();

		Throwable thrown = catchThrowable(() -> {
			if (modelStreaming) {
				agent.run("Weather in Paris?").output();
			}
			else {
				agent.result("Weather in Paris?");
			}
		});

		assertThat(thrown).isInstanceOf(RunException.class);
		assertThat(appended).isEmpty();
		assertThat(published).isEmpty();
	}

	@ParameterizedTest
	@CsvSource({ "false", "true" })
	void toolRoundReturningDirectlyIsAppended(boolean modelStreaming) throws Exception {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}");
		ToolCallback weatherTool = FunctionToolCallback
			.builder("getWeather", (Map<String, String> input) -> "Sunny in " + input.get("city"))
			.description("Get the weather of a city")
			.inputType(new ParameterizedTypeReference<Map<String, String>>() {
			})
			.toolMetadata(ToolMetadata.builder().returnDirect(true).build())
			.build();
		ChatClient chatClient = ChatClient.builder(chatModel).defaultToolCallbacks(weatherTool).build();
		List<AgentEvent> events = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = ChatClientAgent.builder(chatClient)
			.listener(AgentListener.of(AgentEvent.class, events::add))
			.build();

		AgentRunResult<String> result = (modelStreaming ? agent.run("Weather in Paris?").result()
				: agent.result("Weather in Paris?"));

		assertThat(result.output()).isEqualTo("\"Sunny in Paris\"");
		assertThat(result.messages()).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL, MessageType.ASSISTANT);
		assertThat(((AssistantMessage) result.messages().get(1)).getToolCalls()).singleElement()
			.satisfies(toolCall -> assertThat(toolCall.name()).isEqualTo("getWeather"));
		assertThat(((ToolResponseMessage) result.messages().get(2)).getResponses()).singleElement()
			.satisfies(response -> {
				assertThat(response.name()).isEqualTo("getWeather");
				assertThat(response.responseData()).isEqualTo("\"Sunny in Paris\"");
			});
		assertThat(events).filteredOn(MessageEvent.class::isInstance)
			.extracting(event -> ((MessageEvent) event).message())
			.containsExactlyElementsOf(result.messages());
		assertThat(events).filteredOn(TurnProgressedEvent.class::isInstance)
			.containsExactly(new TurnProgressedEvent("", ChatClientAgent.TOOL_ROUND));
	}

	@ParameterizedTest
	@CsvSource({ "false, false", "true, false", "false, true", "true, true" })
	void failureOfATurnHookFailsTheRun(boolean asynchronous, boolean interruption) {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(new WeatherTools()).build();
		RuntimeException failure = (interruption
				? new InteractionRequiredException("question", RunIdentification.random(), "")
				: new IllegalStateException("turn hook"));
		List<AgentEvent> events = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = ChatClientAgent.builder(chatClient).hook((TurnHook) (step, context) -> {
			throw failure;
		}).listener(AgentListener.of(AgentEvent.class, event -> events.add(event))).build();

		Throwable thrown = catchThrowable(() -> {
			if (asynchronous) {
				agent.run("Weather in Paris?").output();
			}
			else {
				agent.result("Weather in Paris?");
			}
		});

		assertThat(thrown).isInstanceOf(RunException.class);
		assertThat(thrown.getCause()).isSameAs(failure);
		assertThat(chatModel.getPrompts()).hasSize(1);
		assertThat(events).noneMatch(TurnProgressedEvent.class::isInstance)
			.last()
			.isInstanceOfSatisfying(RunFailedEvent.class, event -> assertThat(event.error()).isSameAs(thrown));
	}

	private static Feature recorder(List<String> events) {
		return new Recorder(events);
	}

	/**
	 * An advisor outside of the tool loop.
	 */
	private static CallAdvisor responseAdvisor(
			BiFunction<ChatClientRequest, CallAdvisorChain, ChatClientResponse> advice) {
		return new CallAdvisor() {

			@Override
			public ChatClientResponse adviseCall(ChatClientRequest request, CallAdvisorChain chain) {
				return advice.apply(request, chain);
			}

			@Override
			public String getName() {
				return "response";
			}

			@Override
			public int getOrder() {
				return Ordered.HIGHEST_PRECEDENCE;
			}

		};
	}

	private static List<String> texts(List<Message> messages) {
		return messages.stream().map(Message::getText).toList();
	}

	record Trip(String city) {
	}

	record Forecast(String city, boolean sunny) {
	}

	/**
	 * Records the run, agent lifecycle, model call and tool call events.
	 */
	private record Recorder(List<String> events) implements Feature {

		@Override
		public void install(ExecutionPipeline.Builder pipeline) {
			pipeline.installListener(new RunListener() {

				@Override
				public void onRunStarted(RunStartedEvent event) {
					Recorder.this.events.add("run-started");
				}

				@Override
				public void onRunCompleted(RunCompletedEvent event) {
					Recorder.this.events.add("run-completed");
				}

			});
			pipeline.installListener(new AgentLifecycleListener() {

				@Override
				public void onAgentStarted(AgentStartedEvent event) {
					Recorder.this.events.add("agent-started" + (event.path().isEmpty() ? "" : "@" + event.path()));
				}

				@Override
				public void onAgentCompleted(AgentCompletedEvent event) {
					Recorder.this.events.add("agent-completed" + (event.path().isEmpty() ? "" : "@" + event.path()));
				}

			});
			pipeline.installListener(new ModelListener() {

				@Override
				public void onModelCallStarted(ModelCallStartedEvent event) {
					Recorder.this.events.add("llm");
				}

			});
			pipeline.installListener(new ToolListener() {

				@Override
				public void onToolCallStarted(ToolCallStartedEvent event) {
					Recorder.this.events.add("tool:" + event.name());
				}

			});
		}

	}

	private static class StreamOnlyAdvisor implements StreamAdvisor {

		@Override
		public Flux<ChatClientResponse> adviseStream(ChatClientRequest request, StreamAdvisorChain chain) {
			return chain.nextStream(request);
		}

		@Override
		public String getName() {
			return "stream-only";
		}

		@Override
		public int getOrder() {
			return 0;
		}

	}

	private static class LowestPrecedenceAdvisor implements CallAdvisor, StreamAdvisor {

		@Override
		public ChatClientResponse adviseCall(ChatClientRequest request, CallAdvisorChain chain) {
			return chain.nextCall(request);
		}

		@Override
		public Flux<ChatClientResponse> adviseStream(ChatClientRequest request, StreamAdvisorChain chain) {
			return chain.nextStream(request);
		}

		@Override
		public String getName() {
			return "lowest-precedence";
		}

		@Override
		public int getOrder() {
			return Ordered.LOWEST_PRECEDENCE;
		}

	}

	private record WrappedChatClient(ChatClient delegate) implements ChatClient {

		@Override
		public ChatClientRequestSpec prompt() {
			return this.delegate.prompt();
		}

		@Override
		public ChatClientRequestSpec prompt(String content) {
			return this.delegate.prompt(content);
		}

		@Override
		public ChatClientRequestSpec prompt(Prompt prompt) {
			return this.delegate.prompt(prompt);
		}

		@Override
		public Builder mutate() {
			return this.delegate.mutate();
		}

	}

}
