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

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import reactor.core.publisher.Flux;
import reactor.util.context.Context;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.AgentEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentCompletedEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentStartedEvent;
import org.springframework.ai.agent.AgentLifecycleListener;
import org.springframework.ai.agent.AgentListener;
import org.springframework.ai.agent.AgentRunResult;
import org.springframework.ai.agent.ExecutionPipeline;
import org.springframework.ai.agent.Feature;
import org.springframework.ai.agent.InMemoryResumeFeature;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.RunEvent.RunCompletedEvent;
import org.springframework.ai.agent.RunEvent.RunFailedEvent;
import org.springframework.ai.agent.RunEvent.RunStartedEvent;
import org.springframework.ai.agent.RunException;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.RunListener;
import org.springframework.ai.agent.ScriptedChatModel;
import org.springframework.ai.agent.WeatherTools;
import org.springframework.ai.agent.conversation.ConversationEvent.MessageEvent;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.agent.model.ModelCallInterceptor;
import org.springframework.ai.agent.model.ModelEvent.ModelCallStartedEvent;
import org.springframework.ai.agent.model.ModelListener;
import org.springframework.ai.agent.tools.ToolCallInterceptor;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallStartedEvent;
import org.springframework.ai.agent.tools.ToolListener;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.ChatClientRequest;
import org.springframework.ai.chat.client.ChatClientResponse;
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
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.content.Media;
import org.springframework.ai.converter.BeanOutputConverter;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.function.FunctionToolCallback;
import org.springframework.ai.tool.metadata.ToolMetadata;
import org.springframework.core.Ordered;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.util.MimeTypeUtils;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;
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
	void modelCallInterceptorRetriesAFailedModelRound(boolean streaming) throws Exception {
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

		String output = (streaming ? agent.run("Weather in Paris?").output()
				: agent.result("Weather in Paris?").output());
		assertThat(output).isEqualTo("Sunny in Paris");
		assertThat(failures).singleElement().asString().contains("model outage");
		assertThat(chatModel.getPrompts()).hasSize(3);
		assertThat(weatherTools.invocations).hasValue(1);
	}

	/**
	 * The ChatClient puts its observation in the Reactor Context of the stream of its
	 * advisor chain, which must reach the model to parent its observation.
	 */
	@Test
	void streamedModelRoundsSeeTheReactorContextOfTheClient() throws Exception {
		List<String> contextValues = new CopyOnWriteArrayList<>();
		ScriptedChatModel chatModel = new ScriptedChatModel() {

			@Override
			public Flux<ChatResponse> stream(Prompt prompt) {
				return Flux.deferContextual(contextView -> {
					contextValues.add(contextView.getOrDefault("key", "none"));
					return super.stream(prompt);
				});
			}

		}.replyWithToolCall("getWeather", "{\"city\":\"Paris\"}").reply("Sunny in Paris");
		StreamAdvisor contextWriter = new StreamAdvisor() {

			@Override
			public Flux<ChatClientResponse> adviseStream(ChatClientRequest request, StreamAdvisorChain chain) {
				return chain.nextStream(request).contextWrite(Context.of("key", "value"));
			}

			@Override
			public String getName() {
				return "context-writer";
			}

			@Override
			public int getOrder() {
				return Ordered.HIGHEST_PRECEDENCE;
			}

		};
		ChatClient chatClient = ChatClient.builder(chatModel)
			.defaultTools(new WeatherTools())
			.defaultAdvisors(contextWriter)
			.build();
		Agent<String, String> agent = ChatClientAgent.of(chatClient);

		assertThat(agent.run("Weather in Paris?").output()).isEqualTo("Sunny in Paris");
		assertThat(contextValues).containsExactly("value", "value");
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
		ChatClientAgent<String, String> advisor = ChatClientAgent.of(ChatClient.create(chatModel));

		Node<String, String> context = AgentNodes.builder("context")
			.inputType(String.class)
			.outputType(String.class)
			.action((s, ctx) -> {
				ctx.getConversation().appendMessages(List.of(new UserMessage("I am in Paris, it is sunny")));
				return s;
			})
			.build();
		Graph<String, String> graph = Graph.builder().inputType(String.class).outputType(String.class).build(g -> {
			Node<String, String> advise = AgentNodes.agent("advise", advisor);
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
			Node<String, String> advise = AgentNodes.agent("advise", advisor);
			g.edge(g.start, advise).edge(advise, g.end);
		});
		List<String> events = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = GraphAgent.builder(graph).enable(recorder(events)).build();

		assertThat(agent.result("What should I take?").output()).isEqualTo("Take sunglasses");
		assertThat(events).containsExactly("run-started", "agent-started", "agent-started@advise/", "llm",
				"agent-completed@advise/", "agent-completed", "run-completed");
		// A nested agent has no run of its own, but an agent lifecycle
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
		ChatClientAgent<String, String> advisor = ChatClientAgent
			.of(ChatClient.create(new ScriptedChatModel().reply(reply)));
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
			Node<String, String> advise = AgentNodes.agent("advise", advisor);
			g.edge(g.start, advise).edge(advise, check).edge(check, g.end);
		});

		assertThat(GraphAgent.builder(graph).build().result("What should I take?").output())
			.isEqualTo("Take sunglasses");
		assertThat(outerMessages).hasSize(2);
		assertThat(outerMessages.get(1).getMetadata()).containsEntry("model", "scripted");
	}

	@Test
	void toolCallApprovalInterruptsAndResumesTheTurn() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(new WeatherTools()).build();
		List<String> approvals = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = ChatClientAgent.builder(chatClient)
			.interceptor(approval(approvals))
			.enable(new InMemoryResumeFeature())
			.build();
		RunIdentification runId = RunIdentification.random();

		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?", runId))
			.satisfies(ex -> assertThat(ex.getPayload()).isEqualTo("Approve getWeather?"));
		assertThat(agent.resumeResult(runId, "approved").output()).isEqualTo("Sunny in Paris");
		assertThat(approvals).containsExactly("approved");
	}

	@Test
	void toolCallApprovalInterruptsAndResumesTheTurnNestedInAGraph() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(new WeatherTools()).build();
		List<String> approvals = new CopyOnWriteArrayList<>();
		Agent<String, String> weather = ChatClientAgent.builder(chatClient).interceptor(approval(approvals)).build();
		Agent<String, String> agent = GraphAgent.builder(Graph.sequence(AgentNodes.agent("weather", weather)).build())
			.enable(new InMemoryResumeFeature())
			.build();
		RunIdentification runId = RunIdentification.random();

		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?", runId));
		assertThat(agent.resumeResult(runId, "approved").output()).isEqualTo("Sunny in Paris");
		assertThat(approvals).containsExactly("approved");
	}

	private static ToolCallInterceptor approval(List<String> approvals) {
		return (jp, name, arguments, context) -> {
			String approval = context.consumeResumeValue(ParameterizedTypeReference.forType(String.class));
			if (approval == null) {
				throw new InteractionRequiredException("Approve " + name + "?", context.getRunId(), context.getPath());
			}
			approvals.add(approval);
			return jp.proceed(name, arguments, context);
		};
	}

	@ParameterizedTest
	@CsvSource({ "false", "true" })
	void toolRoundReturningDirectlyIsAppended(boolean streaming) throws Exception {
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

		AgentRunResult<String> result = (streaming ? agent.run("Weather in Paris?").result()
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
		assertThat(events).filteredOn(TurnProgressedEvent.class::isInstance).hasSize(1);
	}

	@ParameterizedTest
	@CsvSource({ "false, false", "true, false", "false, true", "true, true" })
	void failureOfATurnHookFailsTheRun(boolean streamed, boolean interruption) {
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
			if (streamed) {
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

	private static List<String> texts(List<Message> messages) {
		return messages.stream().map(Message::getText).toList();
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
					Recorder.this.events.add("agent-started" + (event.isNested() ? "@" + event.path() : ""));
				}

				@Override
				public void onAgentCompleted(AgentCompletedEvent event) {
					Recorder.this.events.add("agent-completed" + (event.isNested() ? "@" + event.path() : ""));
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

}
