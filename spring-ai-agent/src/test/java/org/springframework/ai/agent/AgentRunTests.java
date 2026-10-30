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

import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Consumer;

import io.spring.streamsource.Source;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import reactor.core.publisher.Flux;

import org.springframework.ai.agent.AgentLifecycleEvent.AgentCompletedEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentFailedEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentInterruptedEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentStartedEvent;
import org.springframework.ai.agent.RunEvent.RunCompletedEvent;
import org.springframework.ai.agent.RunEvent.RunFailedEvent;
import org.springframework.ai.agent.RunEvent.RunInterruptedEvent;
import org.springframework.ai.agent.RunEvent.RunStartedEvent;
import org.springframework.ai.agent.chatclient.ChatClientAgent;
import org.springframework.ai.agent.chatclient.TurnProgressedEvent;
import org.springframework.ai.agent.conversation.ConversationEvent.MessageEvent;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.graph.NodeEvent.NodeCompletedEvent;
import org.springframework.ai.agent.graph.NodeEvent.NodeFailedEvent;
import org.springframework.ai.agent.graph.NodeEvent.NodeStartedEvent;
import org.springframework.ai.agent.graph.builtins.AgentGraphs;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.agent.model.ModelCallInterceptor;
import org.springframework.ai.agent.model.ModelEvent.ModelCallCompletedEvent;
import org.springframework.ai.agent.model.ModelEvent.ModelCallFailedEvent;
import org.springframework.ai.agent.model.ModelEvent.ModelCallStartedEvent;
import org.springframework.ai.agent.model.ModelEvent.ModelFrameEvent;
import org.springframework.ai.agent.model.ModelListener;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallCompletedEvent;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallFailedEvent;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallStartedEvent;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.chat.messages.part.ReasoningPart;
import org.springframework.ai.chat.messages.part.TextPart;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.Generation;
import org.springframework.ai.chat.model.frame.ChatModelFrame.ReasoningComplete;
import org.springframework.ai.chat.model.frame.ChatModelFrame.ReasoningDelta;
import org.springframework.ai.chat.model.frame.ChatModelFrame.TextComplete;
import org.springframework.ai.chat.model.frame.ChatModelFrame.TextDelta;
import org.springframework.ai.chat.model.frame.ChatModelFrame.ToolCallComplete;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.function.FunctionToolCallback;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;
import static org.assertj.core.api.Assertions.assertThatIllegalStateException;
import static org.junit.jupiter.api.Assertions.assertTimeoutPreemptively;

/**
 * Tests for {@link Agent#run(Object) streamed runs} and their {@link AgentRun} views.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class AgentRunTests {

	@Test
	void withoutStreamingPublishesOnlyCompleteFrames() throws Exception {
		Agent<String, String> agent = toolLoopAgent(new ScriptedChatModel().reply("Sunny in Paris"));

		try (AgentRun<String, String> run = agent.run("Weather in Paris?", newRunId(), false)) {
			assertThat(run.isStreaming()).isFalse();
			assertThat(drain(run.events())).filteredOn(ModelFrameEvent.class::isInstance)
				.map(AgentRunTests::describe)
				.containsExactly("TextComplete Sunny in Paris");
		}
	}

	@Test
	void eventsAreOrdered() throws Exception {
		Agent<String, String> agent = toolLoopAgent(new ScriptedChatModel().reply("Sunny in Paris"));
		RunIdentification runId = newRunId();

		List<AgentEvent> events;
		try (AgentRun<String, String> run = agent.run("Weather in Paris?", runId)) {
			events = drain(run.events());
		}

		assertThat(events).map(AgentRunTests::describe)
			.containsExactly("RunStarted", "AgentStarted", "NodeStarted nodeSendInput", "ModelCallStarted",
					"TextDelta Sunny", "TextDelta  in", "TextDelta  Paris", "TextComplete Sunny in Paris",
					"ModelCallCompleted", "Message USER", "Message ASSISTANT", "NodeCompleted nodeSendInput",
					"AgentCompleted Sunny in Paris", "RunCompleted Sunny in Paris");
		assertThat(events).allSatisfy(event -> assertThat(event.path()).isEqualTo(""));
		assertThat(((RunStartedEvent) events.get(0)).runId()).isEqualTo(runId);
		assertThat(((RunCompletedEvent) events.get(events.size() - 1)).runId()).isEqualTo(runId);
		assertThat(events).filteredOn(MessageEvent.class::isInstance)
			.map(event -> ((MessageEvent) event).message())
			.last()
			.isInstanceOf(AssistantMessage.class)
			.extracting(Message::getText)
			.isEqualTo("Sunny in Paris");
	}

	@Test
	void toolLoopPublishesToolEvents() throws Exception {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		WeatherTools weatherTools = new WeatherTools();
		Agent<String, String> agent = ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), chatModel)
			.tools(weatherTools)
			.build();

		List<AgentEvent> events;
		try (AgentRun<String, String> run = agent.run("Weather in Paris?")) {
			events = drain(run.events());
		}

		assertThat(events).filteredOn(ToolCallStartedEvent.class::isInstance)
			.containsExactly(new ToolCallStartedEvent("", "getWeather", "{\"city\":\"Paris\"}"));
		assertThat(events).filteredOn(ToolCallCompletedEvent.class::isInstance)
			.containsExactly(
					new ToolCallCompletedEvent("", "getWeather", "{\"city\":\"Paris\"}", "\"It's sunny in Paris\""));
		assertThat(events).filteredOn(NodeStartedEvent.class::isInstance)
			.map(event -> ((NodeStartedEvent) event).node())
			.containsExactly("nodeSendInput", "nodeExecuteTool", "nodeSendToolResult");
		assertThat(events).filteredOn(MessageEvent.class::isInstance)
			.map(event -> ((MessageEvent) event).message().getMessageType())
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL, MessageType.ASSISTANT);
		assertThat(weatherTools.invocations).hasValue(1);
	}

	@Test
	void outputMatchesInvoke() throws Exception {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Sunny in Paris").reply("Sunny in Paris");
		Agent<String, String> agent = toolLoopAgent(chatModel);

		String invoked = agent.result("Weather in Paris?").output();
		try (AgentRun<String, String> run = agent.run("Weather in Paris?")) {
			assertThat(run.output()).isEqualTo(invoked).isEqualTo("Sunny in Paris");
		}
	}

	@Test
	void runIsClaimedOnce() {
		Agent<String, String> agent = toolLoopAgent(new ScriptedChatModel().reply("Sunny in Paris"));

		try (AgentRun<String, String> run = agent.run("Weather in Paris?")) {
			run.events();
			assertThatIllegalStateException().isThrownBy(run::messages).withMessageContaining("'events'");
			assertThatIllegalStateException().isThrownBy(run::output);
		}
	}

	@Test
	void interruptionIsPublishedAsAnEvent() throws Exception {
		Agent<String, String> agent = approvalAgent(recording(event -> {
		}));
		RunIdentification runId = newRunId();

		List<AgentEvent> events;
		try (AgentRun<String, String> run = agent.run("draft", runId)) {
			events = drain(run.events());
		}

		assertThat(events).map(AgentRunTests::describe)
			.containsExactly("RunStarted", "AgentStarted", "NodeStarted approve", "NodeFailed approve",
					"AgentInterrupted", "RunInterrupted approve");
		assertThat(events).last().isEqualTo(new RunInterruptedEvent("approve", runId, "Approve draft?"));
	}

	@Test
	void interruptionSurfacesFromAwaitOutput() {
		Agent<String, String> agent = approvalAgent(recording(event -> {
		}));

		assertThatExceptionOfType(InteractionRequiredException.class).isThrownBy(() -> agent.run("draft").output())
			.satisfies(ex -> assertThat(ex.getPayload()).isEqualTo("Approve draft?"));
	}

	@Test
	void interruptionSurfacesFromMessages() {
		Agent<String, String> agent = approvalAgent(recording(event -> {
		}));

		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> drain(agent.run("draft").messages()))
			.satisfies(ex -> assertThat(ex.getPath()).isEqualTo("approve"));
	}

	@ParameterizedTest(name = "{0}")
	@ValueSource(strings = { "output", "result", "messages" })
	void originalInterruptionIsThrown(String view) throws Exception {
		Question question = new Question("Approve draft?");
		AtomicReference<InteractionRequiredException> thrown = new AtomicReference<>();
		Node<String, String> ask = AgentNodes.builder("ask")
			.inputType(String.class)
			.outputType(String.class)
			.action((input, ctx) -> {
				thrown.set(new InteractionRequiredException(question, ctx.getRunId(), ctx.getPath() + "ask"));
				throw thrown.get();
			})
			.build();
		Agent<String, String> agent = GraphAgent.builder(graph(ask)).enable(new InMemoryResumeFeature()).build();

		try (AgentRun<String, String> run = agent.run("draft")) {
			assertThatExceptionOfType(InteractionRequiredException.class).isThrownBy(() -> consume(run, view))
				.isSameAs(thrown.get())
				.satisfies(ex -> assertThat(ex.getPayload()).isSameAs(question));
			// Still resumable
			assertThat(run.resume("yes")).isNotNull();
		}
	}

	@ParameterizedTest(name = "{0}")
	@ValueSource(strings = { "output", "result", "messages" })
	void originalFailureIsThrown(String view) {
		List<RunException> published = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = ModelGraphAgent
			.builder(AgentGraphs.toolCallLoop(), new ScriptedChatModel().failure("model down"))
			.listener(AgentListener.of(RunFailedEvent.class, event -> published.add(event.error())))
			.build();

		RunException thrown = assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> consume(agent.run("Weather in Paris?"), view))
			.actual();

		assertThat(published).singleElement().isSameAs(thrown);
		assertThat(thrown).rootCause().hasMessage("model down");
	}

	@Test
	void outputIsTheOneReturnedByTheAgent() throws Exception {
		Forecast forecast = new Forecast("Paris", true);
		Node<String, Forecast> forecaster = AgentNodes.builder("forecast")
			.inputType(String.class)
			.outputType(Forecast.class)
			.action(input -> forecast)
			.build();
		Agent<String, Forecast> agent = GraphAgent
			.builder(Graph.builder()
				.inputType(String.class)
				.outputType(Forecast.class)
				.build(g -> g.edge(g.start, forecaster).edge(forecaster, g.end)))
			.build();

		assertThat(agent.run("Paris").output()).isSameAs(forecast);
	}

	@Test
	void runResumedFromItsInterruption() throws Exception {
		Agent<String, String> agent = approvalAgent(recording(event -> {
		}));

		try (AgentRun<String, String> run = agent.run("draft")) {
			drain(run.events());
			List<AgentEvent> events;
			try (AgentRun<String, String> resumed = run.resume("yes")) {
				assertThat(resumed.getRunId()).isEqualTo(run.getRunId());
				events = drain(resumed.events());
			}
			assertThat(events).map(AgentRunTests::describe)
				.containsExactly("RunStarted", "AgentStarted", "NodeStarted approve", "NodeCompleted approve",
						"AgentCompleted yes", "RunCompleted yes");
			// The run completed, so there is nothing to resume anymore
			assertThatIllegalStateException().isThrownBy(() -> run.resume("yes"))
				.withMessageContaining("no interruption to resume");
		}
	}

	@Test
	void resumeOfARunNotInterruptedFails() throws Exception {
		Agent<String, String> agent = toolLoopAgent(new ScriptedChatModel().reply("Sunny in Paris"));

		try (AgentRun<String, String> run = agent.run("Weather in Paris?")) {
			assertThatIllegalStateException().isThrownBy(() -> run.resume("yes")).withMessageContaining("(yet)");
			assertThat(run.output()).isEqualTo("Sunny in Paris");
			assertThatIllegalStateException().isThrownBy(() -> run.resume("yes"));
		}
	}

	@Test
	void failureSurfacesUnwrapped() {
		Agent<String, String> agent = toolLoopAgent(new ScriptedChatModel().failure("model down"));

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> drain(agent.run("Weather in Paris?").events()))
			.havingCause()
			.withMessage("model down");
	}

	@Test
	void lifecycleEventsArePublishedBeforeTheFailure() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}");
		ToolCallback failingTool = FunctionToolCallback.builder("getWeather", (Map<String, String> arguments) -> {
			throw new IllegalStateException("weather service down");
		}).description("Get the weather").inputType(Map.class).build();
		Agent<String, String> agent = ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), chatModel)
			.toolCallbacks(failingTool)
			.build();

		List<AgentEvent> events = new ArrayList<>();
		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> drainInto(agent.run("Weather in Paris?").events(), events));

		assertThat(events).map(AgentRunTests::describe)
			.containsExactly("RunStarted", "AgentStarted", "NodeStarted nodeSendInput", "ModelCallStarted",
					"ToolCallComplete getWeather", "ModelCallCompleted", "Message USER", "Message ASSISTANT",
					"NodeCompleted nodeSendInput", "NodeStarted nodeExecuteTool", "ToolCallStarted getWeather",
					"ToolCallFailed getWeather", "NodeFailed nodeExecuteTool", "AgentFailed", "RunFailed");
		assertThat(((RunFailedEvent) events.get(events.size() - 1)).error())
			.hasRootCauseMessage("weather service down");
	}

	@Test
	void closeCancelsTheRun() throws Exception {
		CountDownLatch started = new CountDownLatch(1);
		AtomicBoolean interrupted = new AtomicBoolean();
		Node<String, String> slow = Node.builder("slow")
			.inputType(String.class)
			.outputType(String.class)
			.action(input -> {
				started.countDown();
				try {
					Thread.sleep(60_000);
				}
				catch (InterruptedException ex) {
					interrupted.set(true);
					Thread.currentThread().interrupt();
				}
				return input;
			})
			.build();
		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, slow).edge(slow, g.end));
		Agent<String, String> agent = GraphAgent.builder(graph).build();

		try (AgentRun<String, String> run = agent.run("go")) {
			Source<AgentEvent> events = run.events();
			assertThat(events.receiveNext()).isTrue();
			assertThat(events.next()).isInstanceOf(RunStartedEvent.class);
			assertThat(events.receiveNext()).isTrue();
			assertThat(events.next()).isInstanceOf(AgentStartedEvent.class);
			assertThat(events.receiveNext()).isTrue();
			assertThat(events.next()).isInstanceOf(NodeStartedEvent.class);
			assertThat(started.await(5, TimeUnit.SECONDS)).isTrue();

			assertTimeoutPreemptively(Duration.ofSeconds(5), run::close);
			assertThat(interrupted).isTrue();
		}
	}

	@Test
	void chatClientAgentPublishesOneEventPerFrame() throws Exception {
		Agent<String, String> agent = ChatClientAgent
			.of(ChatClient.create(new ScriptedChatModel().reply("Hello there")));

		List<AgentEvent> events;
		try (AgentRun<String, String> run = agent.run("Hi")) {
			events = drain(run.events());
		}

		assertThat(events).map(AgentRunTests::describe)
			.containsExactly("RunStarted", "AgentStarted", "ModelCallStarted", "TextDelta Hello", "TextDelta  there",
					"TextComplete Hello there", "ModelCallCompleted", "Message USER", "Message ASSISTANT",
					"AgentCompleted Hello there", "RunCompleted Hello there");
	}

	@Test
	void chatClientAgentWithoutStreamingPublishesOnlyCompleteFrames() throws Exception {
		Agent<String, String> agent = ChatClientAgent
			.of(ChatClient.create(new ScriptedChatModel().reply("Hello there")));

		List<AgentEvent> events;
		try (AgentRun<String, String> run = agent.run("Hi", newRunId(), false)) {
			events = drain(run.events());
		}

		assertThat(events).map(AgentRunTests::describe)
			.containsExactly("RunStarted", "AgentStarted", "ModelCallStarted", "TextComplete Hello there",
					"ModelCallCompleted", "Message USER", "Message ASSISTANT", "AgentCompleted Hello there",
					"RunCompleted Hello there");
	}

	@Test
	void streamedChatClientAgentNotifiesFeaturesOncePerModelRound() throws Exception {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(new WeatherTools()).build();
		AtomicInteger modelCalls = new AtomicInteger();
		AtomicInteger checkpoints = new AtomicInteger();
		List<ChatResponse> interceptedResponses = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = ChatClientAgent.builder(chatClient).enable(new CountingFeature() {

			@Override
			public void onModelCallStarted(ModelCallStartedEvent event) {
				modelCalls.incrementAndGet();
			}

			@Override
			public ChatResponse aroundModelCall(Joinpoint jp, Prompt prompt, ExecutionContext context) {
				ChatResponse response = jp.proceed(prompt, context);
				interceptedResponses.add(response);
				return response;
			}

		}).listener(AgentListener.of(TurnProgressedEvent.class, event -> checkpoints.incrementAndGet())).build();

		List<AgentEvent> events;
		try (AgentRun<String, String> run = agent.run("Weather in Paris?")) {
			events = drain(run.events());
		}

		// The input comes after the frames of the first round, as with a graph
		assertThat(events.subList(0, 6)).map(AgentRunTests::describe)
			.containsExactly("RunStarted", "AgentStarted", "ModelCallStarted", "ToolCallComplete getWeather",
					"ModelCallCompleted", "Message USER");
		assertThat(modelCalls).hasValue(2);
		assertThat(checkpoints).hasValue(1);
		// The interceptors see one aggregated response per model round
		assertThat(interceptedResponses).hasSize(2);
		assertThat(interceptedResponses.get(0).hasToolCalls()).isTrue();
		assertThat(interceptedResponses.get(1).getResult().getOutput().getText()).isEqualTo("Sunny in Paris");
	}

	@Test
	void streamedRunPublishesTheFramesOfAShortCircuitedResponse() throws Exception {
		Agent<String, String> agent = ModelGraphAgent
			.builder(AgentGraphs.toolCallLoop(), new ScriptedChatModel().reply("Sunny in Paris"))
			.interceptor(recordedResponse())
			.build();

		List<AgentEvent> events;
		try (AgentRun<String, String> run = agent.run("Weather in Paris?")) {
			events = drain(run.events());
		}

		assertThat(events).map(AgentRunTests::describe)
			.containsExactly("RunStarted", "AgentStarted", "NodeStarted nodeSendInput", "ModelCallStarted",
					"ReasoningComplete Thinking", "TextComplete Recorded", "ModelCallCompleted", "Message USER",
					"Message ASSISTANT", "NodeCompleted nodeSendInput", "AgentCompleted Recorded",
					"RunCompleted Recorded");
	}

	@Test
	void streamedChatClientAgentPublishesTheFramesOfAShortCircuitedResponse() throws Exception {
		Agent<String, String> agent = ChatClientAgent.builder(ChatClient.create(new ScriptedChatModel()))
			.interceptor(recordedResponse())
			.build();

		List<AgentEvent> events;
		try (AgentRun<String, String> run = agent.run("Hi")) {
			events = drain(run.events());
		}

		assertThat(events).map(AgentRunTests::describe)
			.containsExactly("RunStarted", "AgentStarted", "ModelCallStarted", "ReasoningComplete Thinking",
					"TextComplete Recorded", "ModelCallCompleted", "Message USER", "Message ASSISTANT",
					"AgentCompleted Recorded", "RunCompleted Recorded");
	}

	@Test
	void streamedRunPublishesTheFramesOfAFallbackResponse() throws Exception {
		ScriptedChatModel failingMidStream = new ScriptedChatModel() {

			@Override
			public Flux<ChatResponse> stream(Prompt prompt) {
				return Flux
					.just(new ChatResponse(List.of(new Generation(AssistantMessage.builder().content("Sun").build()))))
					.concatWith(Flux.error(new IllegalStateException("model down")));
			}

		};
		ModelCallInterceptor recorded = recordedResponse();
		ModelCallInterceptor fallback = (jp, prompt, context) -> {
			try {
				return jp.proceed(prompt, context);
			}
			catch (RuntimeException ex) {
				return recorded.aroundModelCall(jp, prompt, context);
			}
		};
		Agent<String, String> agent = ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), failingMidStream)
			.interceptor(fallback)
			.build();

		List<AgentEvent> events;
		try (AgentRun<String, String> run = agent.run("Weather in Paris?")) {
			events = drain(run.events());
		}

		// The frame streamed before the failure is not taken back
		assertThat(events).map(AgentRunTests::describe)
			.containsExactly("RunStarted", "AgentStarted", "NodeStarted nodeSendInput", "ModelCallStarted",
					"TextDelta Sun", "ReasoningComplete Thinking", "TextComplete Recorded", "ModelCallCompleted",
					"Message USER", "Message ASSISTANT", "NodeCompleted nodeSendInput", "AgentCompleted Recorded",
					"RunCompleted Recorded");
	}

	@Test
	void closeCancelsAStreamedChatClientAgentRunDuringATool() throws Exception {
		CountDownLatch started = new CountDownLatch(1);
		CountDownLatch interrupted = new CountDownLatch(1);
		ToolCallback slowTool = FunctionToolCallback.builder("getWeather", (Map<String, String> arguments) -> {
			started.countDown();
			try {
				Thread.sleep(60_000);
			}
			catch (InterruptedException ex) {
				interrupted.countDown();
				Thread.currentThread().interrupt();
			}
			return "Sunny";
		}).description("Get the weather").inputType(Map.class).build();
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		Agent<String, String> agent = ChatClientAgent
			.of(ChatClient.builder(chatModel).defaultToolCallbacks(slowTool).build());

		try (AgentRun<String, String> run = agent.run("Weather in Paris?")) {
			Source<AgentEvent> events = run.events();
			while (events.receiveNext()) {
				if (events.next() instanceof ToolCallStartedEvent) {
					break;
				}
			}
			assertThat(started.await(5, TimeUnit.SECONDS)).isTrue();

			assertTimeoutPreemptively(Duration.ofSeconds(5), run::close);
			// The tool runs on a Reactor thread, interrupted when the run cancels the
			// request
			assertThat(interrupted.await(5, TimeUnit.SECONDS)).isTrue();
		}
	}

	@Test
	void listenersSeeEveryEventBeforeTheStreamEnds() throws Exception {
		List<AgentEvent> observed = new CopyOnWriteArrayList<>();
		List<AgentEvent> observedBySlow = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = ModelGraphAgent
			.builder(AgentGraphs.toolCallLoop(), new ScriptedChatModel().reply("Sunny in Paris"))
			.listener(recording(observed::add))
			.listener(recording(event -> {
				sleep(5);
				observedBySlow.add(event);
			}))
			.build();

		List<AgentEvent> received;
		try (AgentRun<String, String> run = agent.run("Weather in Paris?")) {
			received = drain(run.events());
		}

		// Both listeners are done once the consumer saw the end, and saw the same events
		assertThat(received).hasSizeGreaterThan(3);
		assertThat(observed).isEqualTo(received);
		assertThat(observedBySlow).isEqualTo(received);
	}

	@Test
	void failingListenerDoesNotFailTheRun() throws Exception {
		List<AgentEvent> observed = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = ModelGraphAgent
			.builder(AgentGraphs.toolCallLoop(), new ScriptedChatModel().reply("Sunny in Paris"))
			.listener(recording(event -> {
				throw new IllegalStateException("broken listener");
			}))
			.listener(recording(observed::add))
			.build();

		try (AgentRun<String, String> run = agent.run("Weather in Paris?")) {
			assertThat(run.output()).isEqualTo("Sunny in Paris");
		}
		assertThat(observed).last().isInstanceOf(RunCompletedEvent.class);
	}

	@Test
	void listenersSeeInvokedRuns() {
		List<AgentEvent> observed = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = ModelGraphAgent
			.builder(AgentGraphs.toolCallLoop(), new ScriptedChatModel().reply("Sunny in Paris"))
			.listener(recording(observed::add))
			.build();

		assertThat(agent.result("Weather in Paris?").output()).isEqualTo("Sunny in Paris");

		// Done when output returns, with only complete frames since output does not
		// stream
		assertThat(observed).map(AgentRunTests::describe)
			.containsExactly("RunStarted", "AgentStarted", "NodeStarted nodeSendInput", "ModelCallStarted",
					"TextComplete Sunny in Paris", "ModelCallCompleted", "Message USER", "Message ASSISTANT",
					"NodeCompleted nodeSendInput", "AgentCompleted Sunny in Paris", "RunCompleted Sunny in Paris");
	}

	@ParameterizedTest(name = "streamed={0}")
	@ValueSource(booleans = { false, true })
	void listenersSeeResumedRuns(boolean streamed) throws Exception {
		List<AgentEvent> observed = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = approvalAgent(recording(observed::add));
		RunIdentification runId = newRunId();

		AgentRun<String, String> interrupted = null;
		if (streamed) {
			interrupted = agent.run("draft", runId);
			drain(interrupted.events());
		}
		else {
			assertThatExceptionOfType(InteractionRequiredException.class)
				.isThrownBy(() -> agent.result("draft", runId).output());
		}
		assertThat(observed).map(AgentRunTests::describe)
			.containsExactly("RunStarted", "AgentStarted", "NodeStarted approve", "NodeFailed approve",
					"AgentInterrupted", "RunInterrupted approve");
		observed.clear();

		if (streamed) {
			try (AgentRun<String, String> run = interrupted.resume("yes")) {
				assertThat(run.output()).isEqualTo("yes");
			}
			finally {
				interrupted.close();
			}
		}
		else {
			assertThat(agent.resumeResult(runId, "yes").output()).isEqualTo("yes");
		}
		assertThat(observed).map(AgentRunTests::describe)
			.containsExactly("RunStarted", "AgentStarted", "NodeStarted approve", "NodeCompleted approve",
					"AgentCompleted yes", "RunCompleted yes");
	}

	@Test
	void invokedListenersRunOffTheThreadOfTheAgent() {
		Thread caller = Thread.currentThread();
		List<Thread> listenerThreads = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = ModelGraphAgent
			.builder(AgentGraphs.toolCallLoop(), new ScriptedChatModel().reply("Sunny in Paris"))
			.listener(recording(event -> listenerThreads.add(Thread.currentThread())))
			.build();

		agent.result("Weather in Paris?");

		assertThat(listenerThreads).isNotEmpty().doesNotContain(caller);
	}

	@ParameterizedTest(name = "streamed={0}")
	@ValueSource(booleans = { false, true })
	void listenersSeeTheFailureOfTheRun(boolean streamed) {
		List<AgentEvent> observed = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = ModelGraphAgent
			.builder(AgentGraphs.toolCallLoop(), new ScriptedChatModel().failure("model down"))
			.listener(recording(observed::add))
			.build();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> {
			if (streamed) {
				drain(agent.run("Weather in Paris?").events());
			}
			else {
				agent.result("Weather in Paris?");
			}
		}).havingCause().withMessage("model down");
		assertThat(observed).map(AgentRunTests::describe)
			.containsExactly("RunStarted", "AgentStarted", "NodeStarted nodeSendInput", "ModelCallStarted",
					"ModelCallFailed", "NodeFailed nodeSendInput", "AgentFailed", "RunFailed");
	}

	@Test
	void runListenerRunsOffTheThreadOfTheAgentAndItsFailureDoesNotFailTheRun() {
		Thread caller = Thread.currentThread();
		List<Thread> listenerThreads = new CopyOnWriteArrayList<>();
		List<String> events = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = ModelGraphAgent
			.builder(AgentGraphs.toolCallLoop(), new ScriptedChatModel().reply("Sunny in Paris"))
			.listener(new RunListener() {

				@Override
				public void onRunStarted(RunStartedEvent event) {
					listenerThreads.add(Thread.currentThread());
					throw new IllegalStateException("broken listener");
				}

				@Override
				public void onRunCompleted(RunCompletedEvent event) {
					listenerThreads.add(Thread.currentThread());
					events.add("completed " + event.output());
				}

			})
			.build();

		assertThat(agent.result("Weather in Paris?").output()).isEqualTo("Sunny in Paris");

		assertThat(listenerThreads).hasSize(2).doesNotContain(caller);
		assertThat(events).containsExactly("completed Sunny in Paris");
	}

	@ParameterizedTest(name = "{0}")
	@ValueSource(strings = { "completed", "failed", "interrupted" })
	void listenersAreDoneBeforeTheConsumerReceivesTheLastEvent(String outcome) throws Exception {
		List<AgentEvent> observed = new CopyOnWriteArrayList<>();
		AgentListener<AgentEvent> listener = recording(event -> {
			if (isLast(event)) {
				sleep(50);
			}
			observed.add(event);
		});
		Agent<String, String> agent = switch (outcome) {
			case "completed" ->
				ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), new ScriptedChatModel().reply("Sunny in Paris"))
					.listener(listener)
					.build();
			case "failed" ->
				ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), new ScriptedChatModel().failure("model down"))
					.listener(listener)
					.build();
			default -> approvalAgent(listener);
		};

		try (AgentRun<String, String> run = agent.run("Weather in Paris?")) {
			Source<AgentEvent> source = run.events();
			List<AgentEvent> received = new ArrayList<>();
			while (source.receiveNext()) {
				AgentEvent event = source.next();
				received.add(event);
				if (isLast(event)) {
					// Closing the run right away must not cut the listeners short
					assertThat(observed).containsExactlyElementsOf(received);
					return;
				}
			}
			throw new AssertionError("Run ended without its last event");
		}
	}

	@Test
	void closeInterruptsAListenerBlockedInItsCallback() throws Exception {
		CountDownLatch blocked = new CountDownLatch(1);
		AtomicBoolean interrupted = new AtomicBoolean();
		Agent<String, String> agent = ModelGraphAgent
			.builder(AgentGraphs.toolCallLoop(), new ScriptedChatModel().reply("Sunny"))
			.listener(AgentListener.of(RunStartedEvent.class, event -> {
				blocked.countDown();
				try {
					Thread.sleep(60_000);
				}
				catch (InterruptedException ex) {
					interrupted.set(true);
					Thread.currentThread().interrupt();
				}
			}))
			.build();

		try (AgentRun<String, String> run = agent.run("Weather in Paris?")) {
			Source<AgentEvent> events = run.events();
			assertThat(events.receiveNext()).isTrue();
			assertThat(events.next()).isInstanceOf(RunStartedEvent.class);
			assertThat(blocked.await(5, TimeUnit.SECONDS)).isTrue();

			// The agent waits for the listener before the terminal event reaches the
			// consumer
			assertTimeoutPreemptively(Duration.ofSeconds(5), run::close);
		}
		assertThat(interrupted).isTrue();
	}

	private static void consume(AgentRun<String, ?> run, String view) throws Exception {
		if (view.equals("output")) {
			run.output();
		}
		else if (view.equals("result")) {
			run.result();
		}
		else {
			try (run) {
				drain(run.messages());
			}
		}
	}

	private static Graph<String, String> graph(Node<String, String> node) {
		return Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, node).edge(node, g.end));
	}

	private static boolean isLast(AgentEvent event) {
		return (event instanceof RunCompletedEvent || event instanceof RunFailedEvent
				|| event instanceof RunInterruptedEvent);
	}

	/**
	 * A listener of every event.
	 */
	private static AgentListener<AgentEvent> recording(Consumer<AgentEvent> consumer) {
		return AgentListener.of(AgentEvent.class, event -> consumer.accept(event));
	}

	private static void sleep(long millis) {
		try {
			Thread.sleep(millis);
		}
		catch (InterruptedException ex) {
			Thread.currentThread().interrupt();
		}
	}

	private static Agent<String, String> approvalAgent(AgentListener<?> listener) {
		Node<String, String> approve = AgentNodes.interrupt("approve", String.class, String.class,
				s -> "Approve " + s + "?");
		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, approve).edge(approve, g.end));
		return GraphAgent.builder(graph).listener(listener).enable(new InMemoryResumeFeature()).build();
	}

	private static Agent<String, String> toolLoopAgent(ScriptedChatModel chatModel) {
		return ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), chatModel).build();
	}

	/**
	 * An interceptor returning a recorded response without proceeding.
	 */
	private static ModelCallInterceptor recordedResponse() {
		AssistantMessage recorded = AssistantMessage.builder()
			.parts(List.of(ReasoningPart.of("Thinking"), TextPart.of("Recorded")))
			.build();
		return (jp, prompt, context) -> new ChatResponse(List.of(new Generation(recorded)));
	}

	private static RunIdentification newRunId() {
		return new RunIdentification(UUID.randomUUID().toString(), UUID.randomUUID().toString());
	}

	private static <T> List<T> drain(Source<T> source) throws Exception {
		List<T> items = new ArrayList<>();
		drainInto(source, items);
		return items;
	}

	private static <T> void drainInto(Source<T> source, List<T> items) throws Exception {
		try (source) {
			while (source.receiveNext()) {
				items.add(source.next());
			}
		}
	}

	private static String describe(AgentEvent event) {
		if (event instanceof RunStartedEvent) {
			return "RunStarted";
		}
		if (event instanceof RunCompletedEvent e) {
			return "RunCompleted " + e.output();
		}
		if (event instanceof RunFailedEvent) {
			return "RunFailed";
		}
		if (event instanceof RunInterruptedEvent e) {
			return "RunInterrupted " + e.path();
		}
		if (event instanceof AgentStartedEvent e) {
			return "AgentStarted" + (e.isNested() ? " " + e.path() : "");
		}
		if (event instanceof AgentCompletedEvent e) {
			return "AgentCompleted " + (e.isNested() ? e.path() + " " : "") + e.output();
		}
		if (event instanceof AgentFailedEvent e) {
			return "AgentFailed" + (e.isNested() ? " " + e.path() : "");
		}
		if (event instanceof AgentInterruptedEvent e) {
			return "AgentInterrupted" + (e.isNested() ? " " + e.path() : "");
		}
		if (event instanceof NodeStartedEvent e) {
			return "NodeStarted " + e.node();
		}
		if (event instanceof NodeCompletedEvent e) {
			return "NodeCompleted " + e.node();
		}
		if (event instanceof NodeFailedEvent e) {
			return "NodeFailed " + e.node();
		}
		if (event instanceof ModelCallStartedEvent) {
			return "ModelCallStarted";
		}
		if (event instanceof ModelCallCompletedEvent) {
			return "ModelCallCompleted";
		}
		if (event instanceof ModelCallFailedEvent) {
			return "ModelCallFailed";
		}
		if (event instanceof ModelFrameEvent e) {
			if (e.frame() instanceof TextDelta delta) {
				return "TextDelta " + delta.text();
			}
			if (e.frame() instanceof TextComplete complete) {
				return "TextComplete " + complete.text();
			}
			if (e.frame() instanceof ReasoningDelta delta) {
				return "ReasoningDelta " + delta.text();
			}
			if (e.frame() instanceof ReasoningComplete complete) {
				return "ReasoningComplete " + complete.text();
			}
			if (e.frame() instanceof ToolCallComplete complete) {
				return "ToolCallComplete " + complete.toolCall().name();
			}
		}
		if (event instanceof MessageEvent e) {
			return "Message " + e.message().getMessageType();
		}
		if (event instanceof ToolCallStartedEvent e) {
			return "ToolCallStarted " + e.name();
		}
		if (event instanceof ToolCallFailedEvent e) {
			return "ToolCallFailed " + e.name();
		}
		return event.toString();
	}

	/**
	 * A feature that is a listener and an interceptor at once, installing itself as both.
	 */
	private interface CountingFeature extends Feature, ModelListener, ModelCallInterceptor {

		@Override
		default void install(ExecutionPipeline.Builder pipeline) {
			pipeline.installListener(this).installInterceptor(this);
		}

	}

	record Question(String text) {
	}

	record Forecast(String city, boolean sunny) {
	}

}
