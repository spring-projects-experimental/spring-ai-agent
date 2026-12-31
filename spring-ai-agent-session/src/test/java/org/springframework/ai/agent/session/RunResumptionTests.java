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

import java.math.BigDecimal;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.IntUnaryOperator;
import java.util.function.Predicate;
import java.util.function.Supplier;

import io.spring.streamsource.Source;
import org.jspecify.annotations.Nullable;
import org.junit.jupiter.api.AutoClose;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedClass;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.node.NullNode;
import tools.jackson.databind.node.StringNode;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.AgentEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentCompletedEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentResumedEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentStartedEvent;
import org.springframework.ai.agent.AgentListener;
import org.springframework.ai.agent.AgentRun;
import org.springframework.ai.agent.AgentRunResult;
import org.springframework.ai.agent.AttributeKey;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ExecutionContextPropagation;
import org.springframework.ai.agent.Feature;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.ParentResumeState;
import org.springframework.ai.agent.ResumeState;
import org.springframework.ai.agent.RunEvent.RunCompletedEvent;
import org.springframework.ai.agent.RunEvent.RunInterruptedEvent;
import org.springframework.ai.agent.RunEvent.RunStartedEvent;
import org.springframework.ai.agent.RunException;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.SelectionPolicy;
import org.springframework.ai.agent.TurnHook;
import org.springframework.ai.agent.TurnProgressedEvent;
import org.springframework.ai.agent.chatclient.ChatClientAgent;
import org.springframework.ai.agent.chatclient.ToolEventsAdvisor;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.GraphWalker;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.graph.NodeEvent.NodeCompletedEvent;
import org.springframework.ai.agent.graph.NodeEvent.NodeStartedEvent;
import org.springframework.ai.agent.graph.NodeInterceptor;
import org.springframework.ai.agent.graph.NodeListener;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.agent.graph.builtins.ToolCallLoop;
import org.springframework.ai.agent.model.ModelEvent;
import org.springframework.ai.agent.model.ModelEvent.ModelCallStartedEvent;
import org.springframework.ai.agent.serialization.SerializableStorage;
import org.springframework.ai.agent.test.ScriptedChatModel;
import org.springframework.ai.agent.tools.AgentTools;
import org.springframework.ai.agent.tools.ToolCallInterceptor;
import org.springframework.ai.agent.tools.ToolEvent;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallStartedEvent;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.advisor.ToolCallingAdvisor;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.metadata.DefaultUsage;
import org.springframework.ai.chat.metadata.Usage;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;
import org.springframework.ai.model.tool.ToolCallingManager;
import org.springframework.ai.session.CreateSessionRequest;
import org.springframework.ai.session.SessionService;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.definition.ToolDefinition;
import org.springframework.ai.tool.execution.DefaultToolExecutionExceptionProcessor;
import org.springframework.ai.tool.function.FunctionToolCallback;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.util.Assert;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;

/**
 * How runs resume from the checkpoints kept in their session, with every kind of agent
 * and at any nesting level.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 */
@ParameterizedClass
@ValueSource(strings = { "memory", "jdbc" })
class RunResumptionTests {

	private static final AttributeKey<String> LABEL = AttributeKey.of("label", String.class);

	private static final SerializableStorage.Key<Boolean> VISITED = SerializableStorage.Key.of("visited",
			Boolean.class);

	/**
	 * The answer making the {@link #bookingTool(List) booking tool} fail.
	 */
	private static final String BOOKING_FAILURE = "failure";

	@AutoClose
	private final TestSessionStore store;

	private final SessionService sessions;

	RunResumptionTests(String kind) {
		this.store = new TestSessionStore(kind);
		this.sessions = this.store.sessions;
	}

	@Test
	void resumesAfterTheLastCompletedNode() {
		var customKey = SerializableStorage.Key.of("custom", new ParameterizedTypeReference<List<Person>>() {
		});

		var executed = new AtomicBoolean(false);
		var repeater = AgentNodes.builder("repeater")
			.inputType(Integer.class)
			.outputType(Repeated.class)
			.action((i, ctx) -> {
				executed.set(true);
				ctx.getStorage().set(customKey, List.of(new Person("John", "Doe"), new Person("Jane", "Smith")));
				return new Repeated("hello".repeat(i));
			})
			.build();

		var fail = new AtomicBoolean(true);
		var restoredStorage = new AtomicReference<List<Person>>();
		var mayFail = AgentNodes.builder("mayFail")
			.inputType(Repeated.class)
			.outputType(Integer.class)
			.action((i, ctx) -> {
				if (fail.get()) {
					throw new IllegalStateException("simulated failure");
				}
				restoredStorage.set(ctx.getStorage().get(customKey));
				return i.contents.length();
			})
			.build();

		Graph<Integer, Integer> graph = Graph.builder()
			.inputType(Integer.class)
			.outputType(Integer.class)
			.build(g -> g.edge(g.start, repeater).edge(repeater, mayFail).edge(mayFail, g.end));

		GraphAgent<Integer, Integer> agent = GraphAgent.builder(graph).enable(checkpointing()).build();

		RunException e = assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result(3).output())
			.withMessageContaining("simulated failure")
			.actual();
		assertThat(executed).isTrue();

		// Re-run
		fail.set(false);
		executed.set(false);
		assertThat(agent.result(3, e.getRunId()).output()).isEqualTo(15);
		assertThat(executed).isFalse();
		assertThat(restoredStorage.get()).contains(new Person("John", "Doe"));
	}

	@Test
	void resumesAfterAParallelNodeOfModelCalls() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Sunny").reply("Sunny");
		// Completes first, with another output type
		Node<String, String> question = AgentNodes.builder("question")
			.inputType(String.class)
			.outputType(String.class)
			.action((city, ctx) -> "Weather in " + city + "?")
			.build();
		Node<String, List<AssistantMessage>> drafts = AgentNodes.parallel("drafts",
				List.of(AgentNodes.callModel("first"), AgentNodes.callModel("second")), SelectionPolicy.all());
		AtomicBoolean fail = new AtomicBoolean(true);
		Node<List<AssistantMessage>, Integer> count = AgentNodes.builder("count")
			.inputType(new ParameterizedTypeReference<List<AssistantMessage>>() {
			})
			.outputType(Integer.class)
			.action((messages, ctx) -> {
				if (fail.getAndSet(false)) {
					throw new IllegalStateException("simulated failure");
				}
				return messages.size();
			})
			.build();
		Agent<String, Integer> agent = ModelGraphAgent
			.builder(Graph.sequence(question).then(drafts).then(count).build(), chatModel)
			.enable(checkpointing())
			.build();

		RunException e = assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("Paris").output())
			.withMessageContaining("simulated failure")
			.actual();

		assertThat(agent.result("Paris", e.getRunId()).output()).isEqualTo(2);
		assertThat(chatModel.getPrompts()).hasSize(2);
	}

	@ParameterizedTest
	@ValueSource(booleans = { false, true })
	void resumesInsideANestedGraphWithAPolymorphicGenericInput(boolean subAgent) {
		AtomicBoolean fail = new AtomicBoolean(true);
		var messagesType = new ParameterizedTypeReference<List<Message>>() {
		};
		Node<String, List<Message>> ask = AgentNodes.builder("ask")
			.inputType(String.class)
			.outputType(messagesType)
			.action((city, ctx) -> List.of(new UserMessage("Weather in " + city + "?"), new AssistantMessage("Sunny")))
			.build();
		Node<List<Message>, Integer> count = AgentNodes.builder("count")
			.inputType(messagesType)
			.outputType(Integer.class)
			.action((messages, ctx) -> messages.size())
			.build();
		Node<Integer, Integer> flaky = step("flaky", n -> {
			if (fail.getAndSet(false)) {
				throw new IllegalStateException("simulated failure");
			}
			return n;
		});
		Graph<List<Message>, Integer> innerGraph = Graph.sequence(count).then(flaky).build();
		Node<List<Message>, Integer> inner = subAgent
				? AgentNodes.subAgent("inner", GraphAgent.builder(innerGraph).build())
				: AgentNodes.subgraph("inner", innerGraph);
		Agent<String, Integer> agent = GraphAgent.builder(Graph.sequence(ask).then(inner).build())
			.enable(checkpointing())
			.build();

		RunException e = assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("Paris").output())
			.withMessageContaining("simulated failure")
			.actual();

		assertThat(agent.result("Paris", e.getRunId()).output()).isEqualTo(2);
	}

	@Test
	void usageOfAResumedRunIsRestored() {
		AtomicBoolean fail = new AtomicBoolean(true);
		Node<AssistantMessage, String> mayFail = AgentNodes.builder("mayFail")
			.inputType(AssistantMessage.class)
			.outputType(String.class)
			.action(reply -> {
				if (fail.get()) {
					throw new IllegalStateException("simulated failure");
				}
				return reply.getText();
			})
			.build();
		Node<String, AssistantMessage> llm = AgentNodes.callModel("llm");
		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, llm).edge(llm, mayFail).edge(mayFail, g.end));
		ScriptedChatModel chatModel = new ScriptedChatModel().usage(10, 5).reply("Sunny in Paris");
		// A new agent after the crash, as after a restart of the application
		Supplier<Agent<String, String>> agents = () -> ModelGraphAgent.builder(graph, chatModel)
			.enable(checkpointing())
			.build();
		RunException e = assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agents.get().result("Weather in Paris?"))
			.actual();

		fail.set(false);
		AgentRunResult<String> result = agents.get().result("Weather in Paris?", e.getRunId());

		assertThat(result.output()).isEqualTo("Sunny in Paris");
		// The model was called once, before the crash
		assertThat(chatModel.getPrompts()).hasSize(1);
		assertThat(result.usage().getPromptTokens()).isEqualTo(10);
		assertThat(result.usage().getCompletionTokens()).isEqualTo(5);
		assertThat(result.messages()).extracting(Message::getText)
			.containsExactly("Weather in Paris?", "Sunny in Paris");
	}

	@Test
	void decimalsOfANodeOutputAreRestored() {
		Quote expected = new Quote(new BigDecimal("0.123456789012345678"), new BigDecimal("19.90"));
		AtomicBoolean fail = new AtomicBoolean(true);
		Node<String, Quote> quote = AgentNodes.builder("quote")
			.inputType(String.class)
			.outputType(Quote.class)
			.action(item -> expected)
			.build();
		Node<Quote, Quote> pay = AgentNodes.builder("pay")
			.inputType(Quote.class)
			.outputType(Quote.class)
			.action(received -> {
				if (fail.get()) {
					throw new IllegalStateException("simulated failure");
				}
				return received;
			})
			.build();
		Agent<String, Quote> agent = GraphAgent.builder(Graph.sequence(quote).then(pay).build())
			.enable(checkpointing())
			.build();
		RunException e = assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("book")).actual();

		fail.set(false);

		assertThat(agent.result("book", e.getRunId()).output()).isEqualTo(expected);
	}

	@Test
	void doublesOfAMapNodeOutputAreRestoredAsDoubles() {
		ParameterizedTypeReference<Map<String, Object>> mapType = new ParameterizedTypeReference<>() {
		};
		AtomicBoolean fail = new AtomicBoolean(true);
		Node<String, Map<String, Object>> evaluate = AgentNodes.builder("evaluate")
			.inputType(String.class)
			.outputType(mapType)
			.action(text -> Map.of("score", 0.85))
			.build();
		Node<Map<String, Object>, Double> readScore = AgentNodes.builder("readScore")
			.inputType(mapType)
			.outputType(Double.class)
			.action(evaluation -> {
				if (fail.get()) {
					throw new IllegalStateException("simulated failure");
				}
				return (Double) evaluation.get("score");
			})
			.build();
		Agent<String, Double> agent = GraphAgent.builder(Graph.sequence(evaluate).then(readScore).build())
			.enable(checkpointing())
			.build();
		RunException e = assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("text")).actual();

		fail.set(false);

		assertThat(agent.result("text", e.getRunId()).output()).isEqualTo(0.85);
	}

	@Test
	void completedRunHasNoSnapshot() {
		AtomicInteger counter = new AtomicInteger();
		AtomicBoolean fail = new AtomicBoolean(true);
		Node<Integer, Integer> count = step("count", n -> n + counter.incrementAndGet());
		Node<Integer, Integer> mayFail = step("mayFail", n -> {
			if (fail.get()) {
				throw new IllegalStateException("simulated failure");
			}
			return n;
		});
		Agent<Integer, Integer> agent = GraphAgent
			.builder(Graph.builder()
				.inputType(Integer.class)
				.outputType(Integer.class)
				.build(g -> g.edge(g.start, count).edge(count, mayFail).edge(mayFail, g.end)))
			.enable(checkpointing())
			.build();
		RunException e = assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result(0).output())
			.actual();
		assertThat(snapshot(e.getRunId())).isNotNull();

		fail.set(false);
		assertThat(agent.result(0, e.getRunId()).output()).isEqualTo(1);
		assertThat(snapshot(e.getRunId())).isNull();

		// Running the completed run again starts from scratch
		assertThat(agent.result(0, e.getRunId()).output()).isEqualTo(2);
	}

	@Test
	void usageOfAResumedSubAgentIsRestored() {
		AtomicBoolean fail = new AtomicBoolean(true);
		AtomicReference<Usage> researchUsage = new AtomicReference<>();
		Node<AssistantMessage, String> mayFail = AgentNodes.builder("mayFail")
			.inputType(AssistantMessage.class)
			.outputType(String.class)
			.action((reply, context) -> {
				if (fail.get()) {
					throw new IllegalStateException("simulated failure");
				}
				researchUsage.set(context.getUsage());
				return reply.getText();
			})
			.build();
		Node<String, AssistantMessage> llm = AgentNodes.callModel("llm");
		Graph<String, String> researchGraph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, llm).edge(llm, mayFail).edge(mayFail, g.end));
		ScriptedChatModel chatModel = new ScriptedChatModel().usage(10, 5).reply("Sunny in Paris");
		Node<String, String> research = AgentNodes.subAgent("research",
				ModelGraphAgent.builder(researchGraph, chatModel).build());
		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, research).edge(research, g.end));
		Agent<String, String> agent = GraphAgent.builder(graph).enable(checkpointing()).build();
		RunException e = assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?"))
			.actual();

		fail.set(false);
		AgentRunResult<String> result = agent.result("Weather in Paris?", e.getRunId());

		assertThat(result.output()).isEqualTo("Sunny in Paris");
		// The model was called once, before the crash, by the subagent
		assertThat(chatModel.getPrompts()).hasSize(1);
		assertThat(researchUsage.get()).isEqualTo(new DefaultUsage(10, 5));
		assertThat(result.usage()).isEqualTo(new DefaultUsage(10, 5));
	}

	/**
	 * A crash in the innermost graph of three levels split with
	 * {@link AgentNodes#subgraph}, after its expensive node: the snapshot names the node
	 * by its path, and the walker teleports one level at a time back to it.
	 */
	@Test
	void resumesInsideANestedGraph() {
		AtomicInteger expensiveRuns = new AtomicInteger();
		AtomicBoolean crash = new AtomicBoolean(true);

		// inner graph: compute -> flaky, compute being the expensive node, named like the
		// first node of the outer graph on purpose: a node is known by its path
		Node<Integer, Integer> expensive = step("compute", n -> {
			expensiveRuns.incrementAndGet();
			return n * n;
		});
		Node<Integer, Integer> flaky = step("flaky", n -> {
			if (crash.get()) {
				throw new IllegalStateException("simulated crash inside the inner graph");
			}
			return n + 1;
		});
		Graph<Integer, Integer> innerGraph = Graph.builder()
			.inputType(Integer.class)
			.outputType(Integer.class)
			.build(g -> g.edge(g.start, expensive).edge(expensive, flaky).edge(flaky, g.end));

		// middle graph: twice -> [inner]
		Node<Integer, Integer> twice = step("twice", n -> n * 2);
		Node<Integer, Integer> inner = AgentNodes.subgraph("inner", innerGraph);
		Graph<Integer, Integer> middleGraph = Graph.builder()
			.inputType(Integer.class)
			.outputType(Integer.class)
			.build(g -> g.edge(g.start, twice).edge(twice, inner).edge(inner, g.end));

		// outer graph: compute -> [middle] -> finish
		Node<Integer, Integer> prepare = step("compute", n -> n + 1);
		Node<Integer, Integer> middle = AgentNodes.subgraph("middle", middleGraph);
		Node<Integer, Integer> finish = step("finish", n -> n * 10);
		Graph<Integer, Integer> outerGraph = Graph.builder()
			.inputType(Integer.class)
			.outputType(Integer.class)
			.build(g -> g.edge(g.start, prepare).edge(prepare, middle).edge(middle, finish).edge(finish, g.end));

		List<String> entered = new CopyOnWriteArrayList<>();
		Agent<Integer, Integer> agent = GraphAgent.builder(outerGraph)
			.enable(checkpointing())
			.listener(recordEnteredNodes(entered))
			.build();

		RunException e = assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result(3).output())
			.withStackTraceContaining("simulated crash inside the inner graph")
			.actual();
		assertThat(entered).containsExactly("compute", "middle", "middle/twice", "middle/inner", "middle/inner/compute",
				"middle/inner/flaky");
		entered.clear();
		crash.set(false);

		// The walker re-enters middle and inner only to teleport, then resumes after
		// the expensive node
		assertThat(agent.result(3, e.getRunId()).output()).isEqualTo((((3 + 1) * 2) * ((3 + 1) * 2) + 1) * 10);
		assertThat(entered).containsExactly("middle", "middle/inner", "middle/inner/flaky", "finish");
		assertThat(expensiveRuns).hasValue(1);
	}

	@Test
	void resumesAnInterruptWithTheAnswer() {
		AtomicBoolean executed = new AtomicBoolean(false);
		Graph<Object, Integer> graph = Graph.builder().inputType(Object.class).outputType(Integer.class).build(g -> {
			Node<Object, Object> execWitness = AgentNodes.builder("witness")
				.inputType(Object.class)
				.outputType(Object.class)
				.action((i, c) -> {
					executed.set(true);
					return i;
				})
				.build();
			Node<Object, Integer> gate = AgentNodes.interrupt("gate", Object.class, Integer.class,
					i -> "input is of unsupported type %s, please provide an integer override"
						.formatted(i.getClass().getSimpleName()));

			g.edge(g.start, execWitness)
				.conditionalEdge(execWitness, gate, Predicate.not(i -> i instanceof Integer))
				.edge(execWitness, g.end, i -> i instanceof Integer, o -> (Integer) o)
				.edge(gate, g.end);
		});
		Agent<Object, Integer> agent = GraphAgent.builder(graph).enable(checkpointing()).build();

		assertThat(agent.result(5).output()).isEqualTo(5);
		assertThat(executed.getAndSet(false)).isTrue();

		InteractionRequiredException e = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("hello").output())
			.actual();
		assertThat(executed.getAndSet(false)).isTrue();
		assertThat(e.getPayload().toString()).contains("String");
		assertThat(agent.resumeResult(e.getRunId(), 18).output()).isEqualTo(18);
		assertThat(executed.get()).isFalse();
	}

	@Test
	void resumesConsecutiveInterruptsEachWithItsOwnAnswer() {
		Node<String, String> first = AgentNodes.interrupt("first", String.class, String.class,
				s -> "Approve " + s + "?");
		Node<String, String> second = AgentNodes.interrupt("second", String.class, String.class,
				s -> "Confirm " + s + "?");
		Graph<String, String> graph = Graph.sequence(prepare()).then(first).then(second).build();
		// A new agent for each resumption, as after a restart of the application
		Supplier<Agent<String, String>> agents = () -> GraphAgent.builder(graph).enable(checkpointing()).build();

		InteractionRequiredException e = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agents.get().result("draft"))
			.actual();
		assertThat(e.getPath()).isEqualTo("first");
		assertThat(e.getPayload()).isEqualTo("Approve draft?");
		assertThat(completedNode(snapshot(e.getRunId()))).isEqualTo("prepare");

		InteractionRequiredException e2 = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agents.get().resumeResult(e.getRunId(), "approved"))
			.actual();
		assertThat(e2.getRunId()).isEqualTo(e.getRunId());
		assertThat(e2.getPath()).isEqualTo("second");
		assertThat(e2.getPayload()).isEqualTo("Confirm approved?");

		assertThat(agents.get().resumeResult(e.getRunId(), "confirmed").output()).isEqualTo("confirmed");
		assertThat(snapshot(e.getRunId())).isNull();
		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agents.get().resumeResult(e.getRunId(), "confirmed"))
			.havingCause()
			.isInstanceOf(IllegalStateException.class)
			.withMessageContaining("nothing to resume");
	}

	@Test
	void resumeRunAfterRestartWithoutTheInterruptedRun() throws Exception {
		Node<String, String> first = AgentNodes.interrupt("first", String.class, String.class,
				s -> "Approve " + s + "?");
		Node<String, String> second = AgentNodes.interrupt("second", String.class, String.class,
				s -> "Confirm " + s + "?");
		Graph<String, String> graph = Graph.sequence(prepare()).then(first).then(second).build();
		// A new agent for each resumption, as after a restart of the application
		Supplier<Agent<String, String>> agents = () -> GraphAgent.builder(graph).enable(checkpointing()).build();
		RunIdentification runId = RunIdentification.random();

		List<AgentEvent> events = new ArrayList<>();
		try (AgentRun<String> run = agents.get().run("draft", runId)) {
			drain(run, events);
		}
		assertThat(events).last().isInstanceOf(RunInterruptedEvent.class);

		events.clear();
		try (AgentRun<String> run = agents.get().resumeRun(runId, "approved")) {
			drain(run, events);
		}
		assertThat(events).last()
			.isInstanceOfSatisfying(RunInterruptedEvent.class,
					event -> assertThat(event.payload()).isEqualTo("Confirm approved?"));

		try (AgentRun<String> run = agents.get().resumeRun(runId, "confirmed")) {
			assertThat(run.output()).isEqualTo("confirmed");
		}
		assertThat(snapshot(runId)).isNull();
	}

	@Test
	void resumeExecutesTheInterruptingNodeAgainWithItsInput() {
		List<Person> inputs = new CopyOnWriteArrayList<>();
		Node<Person, String> greet = AgentNodes.builder("greet")
			.inputType(Person.class)
			.outputType(String.class)
			.action((person, ctx) -> {
				inputs.add(person);
				String greeting = ctx.consumeResumeValue(ParameterizedTypeReference.forType(String.class));
				if (greeting == null) {
					throw new InteractionRequiredException("Greeting?", ctx.getRunId(), ctx.getPath() + "greet");
				}
				return greeting + " " + person.firstName();
			})
			.build();
		Node<Person, Person> lookup = AgentNodes.builder("lookup")
			.inputType(Person.class)
			.outputType(Person.class)
			.action(person -> person)
			.build();
		Agent<Person, String> agent = GraphAgent.builder(Graph.sequence(lookup).then(greet).build())
			.enable(checkpointing())
			.build();

		InteractionRequiredException e = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result(new Person("John", "Doe")))
			.actual();

		assertThat(agent.resumeResult(e.getRunId(), "Hello").output()).isEqualTo("Hello John");
		assertThat(inputs).containsExactly(new Person("John", "Doe"), new Person("John", "Doe"));
	}

	@Test
	void resumeOfARunInterruptedBeforeAnyCheckpointFails() {
		Node<String, String> approve = AgentNodes.interrupt("approve", String.class, String.class,
				s -> "Approve " + s + "?");
		Agent<String, String> agent = GraphAgent.builder(Graph.sequence(approve).build())
			.enable(checkpointing())
			.build();

		InteractionRequiredException e = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("draft"))
			.actual();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.resumeResult(e.getRunId(), "yes"))
			.havingCause()
			.isInstanceOf(IllegalStateException.class)
			.withMessageContaining("nothing to resume");
	}

	@Test
	void resumeOfARunNeverInterruptedFails() {
		Agent<Integer, Integer> agent = GraphAgent.builder(Graph.sequence(step("inc", n -> n + 1)).build())
			.enable(checkpointing())
			.build();
		RunIdentification runId = RunIdentification.random();

		assertThat(agent.result(1, runId).output()).isEqualTo(2);
		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.resumeResult(runId, 1))
			.havingCause()
			.isInstanceOf(IllegalStateException.class)
			.withMessageContaining("nothing to resume");
	}

	@Test
	void resumesAnInterruptInANestedAgent() {
		AtomicBoolean executed = new AtomicBoolean(false);
		Graph<Object, Integer> innerGraph = Graph.builder()
			.inputType(Object.class)
			.outputType(Integer.class)
			.build(g -> {
				Node<Object, Object> execWitness = AgentNodes.builder("witness")
					.inputType(Object.class)
					.outputType(Object.class)
					.action((i, c) -> {
						executed.set(true);
						return i;
					})
					.build();
				Node<Object, Integer> gate = AgentNodes.interrupt("gate", Object.class, Integer.class,
						i -> "please provide an integer override");
				g.edge(g.start, execWitness).edge(execWitness, gate).edge(gate, g.end);
			});
		Agent<Object, Integer> innerAgent = GraphAgent.builder(innerGraph).build();
		Graph<Object, Integer> outerGraph = Graph.builder()
			.inputType(Object.class)
			.outputType(Integer.class)
			.build(g -> {
				Node<Object, Integer> inner = AgentNodes.subAgent("inner", innerAgent);
				g.edge(g.start, inner).edge(inner, g.end);
			});
		Agent<Object, Integer> agent = GraphAgent.builder(outerGraph).enable(checkpointing()).build();

		InteractionRequiredException e = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("hello").output())
			.actual();
		assertThat(executed.getAndSet(false)).isTrue();
		assertThat(agent.resumeResult(e.getRunId(), 18).output()).isEqualTo(18);
		assertThat(executed.get()).isFalse();
	}

	@Test
	void agentsResumingFromTheirStatePublishAgentResumedEvent() {
		List<String> events = new CopyOnWriteArrayList<>();
		Graph<String, String> innerGraph = Graph.sequence(prepare())
			.then(AgentNodes.interrupt("gate", String.class, String.class, s -> "Approve " + s + "?"))
			.build();
		Agent<String, String> innerAgent = GraphAgent.builder(innerGraph).build();
		Graph<String, String> outerGraph = Graph.sequence(AgentNodes.subAgent("inner", innerAgent)).build();
		Agent<String, String> agent = GraphAgent.builder(outerGraph)
			.enable(checkpointing())
			.listener(AgentListener.of(AgentEvent.class, event -> {
				if (event instanceof AgentStartedEvent || event instanceof AgentResumedEvent
						|| event instanceof NodeStartedEvent) {
					events.add(describe(event) + "@" + event.path());
				}
			}))
			.build();

		InteractionRequiredException e = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("draft"))
			.actual();
		assertThat(events).containsExactly("AgentStarted draft@", "NodeStarted inner draft@",
				"AgentStarted draft@inner/", "NodeStarted prepare draft@inner/", "NodeStarted gate draft@inner/");
		events.clear();
		assertThat(agent.resumeResult(e.getRunId(), "yes").output()).isEqualTo("yes");
		// The node running the subagent is entered again without input, to resume inside
		// it after the node it completed
		assertThat(events).containsExactly("AgentResumed@", "NodeStarted inner draft@", "AgentResumed@inner/",
				"NodeStarted gate draft@inner/");
	}

	@Test
	void resumesAnInterruptRunningFirstInANestedAgent() {
		AtomicInteger executed = new AtomicInteger();
		Graph<Object, Integer> innerGraph = Graph.builder()
			.inputType(Object.class)
			.outputType(Integer.class)
			.build(g -> {
				Node<Object, Integer> gate = AgentNodes.interrupt("gate", Object.class, Integer.class,
						i -> "please provide an integer override");
				g.edge(g.start, gate).edge(gate, g.end);
			});
		Agent<Object, Integer> innerAgent = GraphAgent.builder(innerGraph).build();
		Graph<Object, Integer> outerGraph = Graph.builder()
			.inputType(Object.class)
			.outputType(Integer.class)
			.build(g -> {
				Node<Object, Object> execWitness = AgentNodes.builder("witness")
					.inputType(Object.class)
					.outputType(Object.class)
					.action(i -> {
						executed.incrementAndGet();
						return i;
					})
					.build();
				Node<Object, Integer> inner = AgentNodes.subAgent("inner", innerAgent);
				g.edge(g.start, execWitness).edge(execWitness, inner).edge(inner, g.end);
			});
		Agent<Object, Integer> agent = GraphAgent.builder(outerGraph).enable(checkpointing()).build();

		InteractionRequiredException e = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("hello").output())
			.actual();
		assertThat(agent.resumeResult(e.getRunId(), 18).output()).isEqualTo(18);
		assertThat(executed).hasValue(1);
	}

	@Test
	void resumesAfterANestedAgentReturningARecord() {
		Node<Integer, Repeated> repeater = AgentNodes.builder("repeater")
			.inputType(Integer.class)
			.outputType(Repeated.class)
			.action(i -> new Repeated("hello".repeat(i)))
			.build();
		Graph<Integer, Repeated> innerGraph = Graph.builder()
			.inputType(Integer.class)
			.outputType(Repeated.class)
			.build(g -> g.edge(g.start, repeater).edge(repeater, g.end));
		Agent<Integer, Repeated> innerAgent = GraphAgent.builder(innerGraph).build();
		var fail = new AtomicBoolean(true);
		Node<Repeated, Integer> length = AgentNodes.builder("length")
			.inputType(Repeated.class)
			.outputType(Integer.class)
			.action(repeated -> {
				if (fail.get()) {
					throw new IllegalStateException("simulated failure");
				}
				return repeated.contents().length();
			})
			.build();
		Graph<Integer, Integer> outerGraph = Graph.builder()
			.inputType(Integer.class)
			.outputType(Integer.class)
			.build(g -> {
				var inner = AgentNodes.subAgent("inner", innerAgent);
				g.edge(g.start, inner).edge(inner, length).edge(length, g.end);
			});
		Agent<Integer, Integer> agent = GraphAgent.builder(outerGraph).enable(checkpointing()).build();

		RunException e = assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result(3).output())
			.withMessageContaining("simulated failure")
			.actual();
		// Re-run: the output of the agent node is decoded with the output type of the
		// agent
		fail.set(false);
		assertThat(agent.result(3, e.getRunId()).output()).isEqualTo(15);
	}

	@Test
	void restoresTheConversation() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris")
			.reply("Rainy tomorrow");
		WeatherTools weatherTools = new WeatherTools();
		var fail = new AtomicBoolean(true);
		Node<String, String> mayFail = AgentNodes.builder("mayFail")
			.inputType(String.class)
			.outputType(String.class)
			.action((s, ctx) -> {
				if (fail.get()) {
					throw new IllegalStateException("simulated failure");
				}
				return "And tomorrow?";
			})
			.build();
		var weather = AgentNodes.subgraph("weather", ToolCallLoop.create());
		var followUp = AgentNodes.callModel("followUp");
		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, weather)
				.edge(weather, mayFail)
				.edge(mayFail, followUp)
				.transformingEdge(followUp, g.end, AssistantMessage::getText));

		Agent<String, String> agent = ModelGraphAgent.builder(graph, chatModel)
			.tools(weatherTools)
			.instructions("You are a weather assistant")
			.enable(checkpointing())
			.build();

		RunException e = assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?").output())
			.withMessageContaining("simulated failure")
			.actual();
		List<ToolResponseMessage.ToolResponse> toolResponses = ((ToolResponseMessage) chatModel.lastPrompt()
			.getInstructions()
			.get(3)).getResponses();

		// Re-run: the conversation, including the tool exchange, is restored
		fail.set(false);
		assertThat(agent.result("Weather in Paris?", e.getRunId()).output()).isEqualTo("Rainy tomorrow");
		assertThat(weatherTools.invocations).hasValue(1);
		List<Message> messages = chatModel.lastPrompt().getInstructions();
		assertThat(messages).extracting(Message::getMessageType)
			.containsExactly(MessageType.SYSTEM, MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL,
					MessageType.ASSISTANT, MessageType.USER);
		assertThat(messages).extracting(Message::getText)
			.containsExactly("You are a weather assistant", "Weather in Paris?", "", "", "Sunny in Paris",
					"And tomorrow?");
		assertThat(((AssistantMessage) messages.get(2)).getToolCalls())
			.containsExactly(new AssistantMessage.ToolCall("call-1", "function", "getWeather", "{\"city\":\"Paris\"}"));
		assertThat(((ToolResponseMessage) messages.get(3)).getResponses()).isEqualTo(toolResponses);
	}

	@Test
	void restoresTheForkedConversationOfANestedAgent() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Sunny in Paris").reply("Rainy tomorrow");
		var fail = new AtomicBoolean(true);
		Node<String, String> mayFail = AgentNodes.builder("mayFail")
			.inputType(String.class)
			.outputType(String.class)
			.action((s, ctx) -> {
				if (fail.get()) {
					throw new IllegalStateException("simulated failure");
				}
				return "And tomorrow?";
			})
			.build();
		// String output, as the output of the last node executed before the crash is
		// persisted
		Node<String, String> ask = AgentNodes.builder("ask")
			.inputType(String.class)
			.outputType(String.class)
			.actionWithModel((question, ctx) -> ctx.call(new UserMessage(question)).getText())
			.build();
		var followUp = AgentNodes.callModel("followUp");
		Graph<String, String> innerGraph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, ask)
				.edge(ask, mayFail)
				.edge(mayFail, followUp)
				.transformingEdge(followUp, g.end, AssistantMessage::getText));
		Agent<String, String> innerAgent = ModelGraphAgent.builder(innerGraph, chatModel).build();

		var outerMessages = new AtomicReference<List<Message>>();
		Node<String, String> check = AgentNodes.builder("check")
			.inputType(String.class)
			.outputType(String.class)
			.action((s, ctx) -> {
				outerMessages.set(ctx.getConversation().getMessages());
				return s;
			})
			.build();
		Graph<String, String> outerGraph = Graph.builder().inputType(String.class).outputType(String.class).build(g -> {
			var research = AgentNodes.subAgent("research", innerAgent, ExecutionContextPropagation.FORKED);
			g.edge(g.start, research).edge(research, check).edge(check, g.end);
		});
		Agent<String, String> agent = GraphAgent.builder(outerGraph).enable(checkpointing()).build();

		RunException e = assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?").output())
			.withMessageContaining("simulated failure")
			.actual();
		// Re-run: the forked conversation of the subagent is restored
		fail.set(false);
		assertThat(agent.result("Weather in Paris?", e.getRunId()).output()).isEqualTo("Rainy tomorrow");
		assertThat(chatModel.lastPrompt().getInstructions()).extracting(Message::getText)
			.containsExactly("Weather in Paris?", "Sunny in Paris", "And tomorrow?");
		// ... and its messages stay out of the conversation of the outer agent
		assertThat(outerMessages.get()).isEmpty();
	}

	@Test
	void delegatedNestedAgentAppendsOnlyItsFinalAnswer() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.failure("simulated outage")
			.reply("Sunny in Paris");
		WeatherTools weatherTools = new WeatherTools();
		Agent<String, String> researcher = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.tools(weatherTools)
			.build();

		var outerMessages = new AtomicReference<List<Message>>();
		Node<String, String> brief = AgentNodes.contributeMessage("brief", String.class,
				question -> new UserMessage("The user plans a day in Paris"));
		Node<String, String> check = AgentNodes.builder("check")
			.inputType(String.class)
			.outputType(String.class)
			.action((s, ctx) -> {
				outerMessages.set(ctx.getConversation().getMessages());
				return s;
			})
			.build();
		Graph<String, String> graph = Graph.builder().inputType(String.class).outputType(String.class).build(g -> {
			var research = AgentNodes.subAgent("research", researcher);
			g.edge(g.start, brief).edge(brief, research).edge(research, check).edge(check, g.end);
		});
		Agent<String, String> agent = GraphAgent.builder(graph).enable(checkpointing()).build();

		RunException e = assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?").output())
			.withStackTraceContaining("simulated outage")
			.actual();
		// Re-run: the subagent resumes after its tool round, from its own
		// restored conversation
		assertThat(agent.result("Weather in Paris?", e.getRunId()).output()).isEqualTo("Sunny in Paris");
		assertThat(weatherTools.invocations).hasValue(1);
		assertThat(chatModel.lastPrompt().getInstructions()).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL);
		// The conversation of the outer agent only gets the request and final answer
		// of the subagent, once
		assertThat(outerMessages.get()).extracting(Message::getText)
			.containsExactly("The user plans a day in Paris", "Weather in Paris?", "Sunny in Paris");
	}

	@Test
	void chatClientAgentResumesAfterTheLastToolRound() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.failure("simulated outage")
			.reply("Sunny in Paris");
		WeatherTools weatherTools = new WeatherTools();
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(weatherTools).build();
		Agent<String, String> agent = ChatClientAgent.builder(chatClient).enable(checkpointing()).build();

		RunException e = assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?").output())
			.withStackTraceContaining("simulated outage")
			.actual();
		assertThat(weatherTools.invocations).hasValue(1);

		// Re-run: the turn resumes after the completed tool round, the tool is not
		// executed again
		assertThat(agent.result("Weather in Paris?", e.getRunId()).output()).isEqualTo("Sunny in Paris");
		assertThat(weatherTools.invocations).hasValue(1);
		assertThat(chatModel.lastPrompt().getInstructions()).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL);
	}

	@Test
	void toolCallApprovalResumesTheToolCallLoopWithoutCallingTheModelAgain() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		WeatherTools weatherTools = new WeatherTools();
		List<String> approvals = new CopyOnWriteArrayList<>();
		ToolCallInterceptor approval = (jp, name, arguments, context) -> {
			String answer = context.consumeResumeValue(ParameterizedTypeReference.forType(String.class));
			if (answer == null) {
				throw new InteractionRequiredException("Approve " + name + "?", context.getRunId(), context.getPath());
			}
			approvals.add(answer);
			return jp.proceed(name, arguments, context);
		};
		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.tools(weatherTools)
			.interceptor(approval)
			.enable(checkpointing())
			.build();

		InteractionRequiredException e = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?").output())
			.actual();
		assertThat(e.getPayload()).isEqualTo("Approve getWeather?");
		assertThat(weatherTools.invocations).hasValue(0);

		// Resume: the tool calls requested by the model are restored from the checkpoint
		assertThat(agent.resumeResult(e.getRunId(), "approved").output()).isEqualTo("Sunny in Paris");
		assertThat(approvals).containsExactly("approved");
		assertThat(weatherTools.invocations).hasValue(1);
		assertThat(chatModel.getPrompts()).hasSize(2);
		assertThat(chatModel.lastPrompt().getInstructions()).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL);
		assertThat(snapshot(e.getRunId())).isNull();
	}

	@Test
	void toolCallApprovalResumesAToolCallLoopWalkedAsASubgraph() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		WeatherTools weatherTools = new WeatherTools();
		ToolCallInterceptor approval = (jp, name, arguments, context) -> {
			if (context.consumeResumeValue(ParameterizedTypeReference.forType(String.class)) == null) {
				throw new InteractionRequiredException("Approve " + name + "?", context.getRunId(), context.getPath());
			}
			return jp.proceed(name, arguments, context);
		};
		Graph<String, String> graph = Graph.sequence(AgentNodes.subgraph("weather", ToolCallLoop.create())).build();
		Agent<String, String> agent = ModelGraphAgent.builder(graph, chatModel)
			.tools(weatherTools)
			.interceptor(approval)
			.enable(checkpointing())
			.build();

		InteractionRequiredException e = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?").output())
			.actual();

		// Resume: the request pending with the conversation the subgraph shares is
		// restored
		AgentRunResult<String> result = agent.resumeResult(e.getRunId(), "approved");
		assertThat(result.output()).isEqualTo("Sunny in Paris");
		assertThat(weatherTools.invocations).hasValue(1);
		assertThat(chatModel.getPrompts()).hasSize(2);
		assertThat(result.messages()).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL, MessageType.ASSISTANT);
	}

	@Test
	void chatClientAgentNestedInAGraph() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.failure("simulated outage")
			.reply("Sunny in Paris");
		WeatherTools weatherTools = new WeatherTools();
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(weatherTools).build();
		Agent<String, String> researcher = ChatClientAgent.of(chatClient);

		var outerMessages = new AtomicReference<List<Message>>();
		Node<String, String> check = AgentNodes.builder("check")
			.inputType(String.class)
			.outputType(String.class)
			.action((s, ctx) -> {
				outerMessages.set(ctx.getConversation().getMessages());
				return s;
			})
			.build();
		Graph<String, String> graph = Graph.builder().inputType(String.class).outputType(String.class).build(g -> {
			var research = AgentNodes.subAgent("research", researcher);
			g.edge(g.start, research).edge(research, check).edge(check, g.end);
		});
		Agent<String, String> agent = GraphAgent.builder(graph).enable(checkpointing()).build();

		RunException e = assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?").output())
			.withStackTraceContaining("simulated outage")
			.actual();
		// Re-run: the graph teleports to the subagent, which resumes its turn
		// after the tool round
		assertThat(agent.result("Weather in Paris?", e.getRunId()).output()).isEqualTo("Sunny in Paris");
		assertThat(weatherTools.invocations).hasValue(1);
		assertThat(chatModel.lastPrompt().getInstructions()).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL);
		// The conversation of the outer agent only gets the request and final answer
		// of the subagent
		assertThat(outerMessages.get()).extracting(Message::getText)
			.containsExactly("Weather in Paris?", "Sunny in Paris");
	}

	/**
	 * A crash right after the snapshot of the answer of the model to the tool results,
	 * the last node of the structured tool loop.
	 */
	@Test
	void structuredToolCallLoopResumesWithItsAnswerToTheToolResults() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("{\"city\":\"Paris\",\"sunny\":true}");
		AtomicBoolean fail = new AtomicBoolean(true);
		Agent<String, Forecast> agent = ModelGraphAgent.builder(ToolCallLoop.create(Forecast.class), chatModel)
			.tools(new WeatherTools())
			.enable(checkpointing())
			// Invoked after the turn hook of the feature
			.hook((TurnHook) (step, context) -> {
				if (step.equals("nodeSendToolResult") && fail.getAndSet(false)) {
					throw new IllegalStateException("simulated crash");
				}
			})
			.build();

		RunException e = assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("Forecast?").output())
			.withStackTraceContaining("simulated crash")
			.actual();

		// Re-run: the loop ends with the deserialized answer
		assertThat(agent.result("Forecast?", e.getRunId()).output()).isEqualTo(new Forecast("Paris", true));
		assertThat(chatModel.getPrompts()).hasSize(2);
	}

	/**
	 * A crash inside a model-aware graph agent nested under a custom
	 * {@link ExecutionContextPropagation}, after its model call. The propagation
	 * overrides the {@code label} attribute with a factory wrapping the outer value, and
	 * gives the subagent a conversation of its own, seeded from the outer one. On resume,
	 * the walker teleports back in through the agent node, so the propagation applies
	 * again, each level gets its own conversation and storage back, and the model is not
	 * called again.
	 */
	@Test
	void resumeReappliesACustomPropagationAndRestoresEachLevel() {
		AtomicBoolean crash = new AtomicBoolean(true);
		List<String> probes = new ArrayList<>();
		List<String> entered = new CopyOnWriteArrayList<>();
		ScriptedChatModel nestedModel = new ScriptedChatModel().reply("bonjour");

		// The subagent: note -> ask -> flaky -> report
		Node<String, String> note = AgentNodes.contributeMessage("note", String.class,
				s -> new UserMessage("subagent working on: " + s));
		Node<String, AssistantMessage> ask = AgentNodes.callModel("ask");
		Node<String, String> flaky = AgentNodes.builder("flaky")
			.inputType(String.class)
			.outputType(String.class)
			.action(s -> {
				if (crash.get()) {
					throw new IllegalStateException("simulated crash inside the subagent");
				}
				return s;
			})
			.build();
		Node<String, String> report = probe("report", probes);
		Graph<String, String> nestedGraph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, note)
				.edge(note, ask)
				.transformingEdge(ask, flaky, AssistantMessage::getText)
				.edge(flaky, report)
				.edge(report, g.end));
		Agent<String, String> nestedAgent = ModelGraphAgent.builder(nestedGraph, nestedModel).build();

		// The label wrapped, and a conversation of its own seeded from the outer one
		ExecutionContextPropagation propagation = ExecutionContextPropagation.builder()
			.attribute(LABEL, parent -> "nested(" + parent.requireAttribute(LABEL) + ")")
			.messages(parent -> List.of(new UserMessage("seeded: " + contents(parent))))
			.build();

		// The outer agent: before -> say -> nested -> after
		Node<String, String> before = AgentNodes.builder("before")
			.inputType(String.class)
			.outputType(String.class)
			.action((s, ctx) -> {
				ctx.getStorage().set(VISITED, true);
				return probe("before", s, ctx, probes);
			})
			.build();
		Node<String, String> say = AgentNodes.contributeMessage("say", String.class,
				s -> new UserMessage("outer agent asked: " + s));
		Node<String, String> nested = AgentNodes.subAgent("nested", nestedAgent, propagation);
		Node<String, String> after = AgentNodes.builder("after")
			.inputType(String.class)
			.outputType(String.class)
			.action((s, ctx) -> {
				probes.add("after visited=" + ctx.getStorage().get(VISITED));
				return probe("after", s, ctx, probes);
			})
			.build();
		Graph<String, String> outerGraph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, before)
				.edge(before, say)
				.edge(say, nested)
				.edge(nested, after)
				.edge(after, g.end));
		Agent<String, String> agent = GraphAgent.builder(outerGraph)
			.attribute(LABEL, context -> "unit")
			.enable(checkpointing())
			// Reading the context requires an interceptor, listeners only get the events
			.interceptor((NodeInterceptor) (jp, node, input, context) -> {
				entered
					.add("%s%s label=%s".formatted(context.getPath(), node.getName(), context.requireAttribute(LABEL)));
				return jp.proceed(node, input, context);
			})
			.build();

		RunException e = assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("hello").output())
			.withStackTraceContaining("simulated crash inside the subagent")
			.actual();
		// The nodes of the subagent see the override, the outer context is untouched
		assertThat(entered).containsExactly("before label=unit", "say label=unit", "nested label=unit",
				"nested/note label=nested(unit)", "nested/ask label=nested(unit)", "nested/flaky label=nested(unit)");
		assertThat(probes).containsExactly("before label=unit conversation=[]");
		probes.clear();
		entered.clear();

		crash.set(false);
		assertThat(agent.result("hello", e.getRunId()).output()).isEqualTo("bonjour");
		assertThat(nestedModel.getPrompts()).hasSize(1);
		assertThat(entered).containsExactly("nested label=unit", "nested/flaky label=nested(unit)",
				"nested/report label=nested(unit)", "after label=unit");
		// What the nested nodes appended stays in the nested conversation
		assertThat(probes).containsExactly(
				"report label=nested(unit) conversation=[seeded: outer agent asked: hello | subagent working on: hello | hello | bonjour]",
				"after visited=true", "after label=unit conversation=[outer agent asked: hello]");
	}

	/**
	 * The run hooks of a subagent are never invoked, so a subagent with checkpointing
	 * enabled is rejected before running: durability is configured on the top-level
	 * agent.
	 */
	@Test
	void subAgentWithCheckpointingIsRejected() {
		AtomicInteger expensiveRuns = new AtomicInteger();
		Node<Integer, Integer> expensive = step("expensive", n -> {
			expensiveRuns.incrementAndGet();
			return n * n;
		});
		Agent<Integer, Integer> nestedAgent = GraphAgent.builder(Graph.sequence(expensive).build())
			.enable(checkpointing())
			.build();
		Node<Integer, Integer> nested = AgentNodes.subAgent("nested", nestedAgent);
		Agent<Integer, Integer> agent = GraphAgent
			.builder(Graph.builder()
				.inputType(Integer.class)
				.outputType(Integer.class)
				.build(g -> g.edge(g.start, nested).edge(nested, g.end)))
			.build();

		RunException e = assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result(7)).actual();

		assertThat(e).cause()
			.isInstanceOf(IllegalStateException.class)
			.hasMessageContaining("Run hooks are only invoked");

		assertThat(expensiveRuns).hasValue(0);
		assertThat(snapshot(e.getRunId())).isNull();
	}

	/**
	 * A crash in a subagent at its second node: when resuming, the budget of the subagent
	 * is set again and its iteration count restored, without counting again the node that
	 * crashed, so the subagent needs 3 iterations in total.
	 */
	@Test
	void resumesANestedAgentWithinItsIterationBudget() {
		AtomicInteger firstRuns = new AtomicInteger();
		AtomicBoolean crash = new AtomicBoolean(true);
		Agent<Integer, Integer> exceeding = crashingNestedAgent(2, firstRuns, crash);
		RunException e = assertThatExceptionOfType(RunException.class).isThrownBy(() -> exceeding.result(0).output())
			.withStackTraceContaining("simulated crash inside the subagent")
			.actual();
		crash.set(false);
		assertThatExceptionOfType(RunException.class).isThrownBy(() -> exceeding.result(0, e.getRunId()).output())
			.havingRootCause()
			.withMessage("Graph exceeded max iteration: 2");
		assertThat(firstRuns).hasValue(1);

		crash.set(true);
		Agent<Integer, Integer> fitting = crashingNestedAgent(3, firstRuns, crash);
		RunException e2 = assertThatExceptionOfType(RunException.class).isThrownBy(() -> fitting.result(0).output())
			.withStackTraceContaining("simulated crash inside the subagent")
			.actual();
		crash.set(false);
		assertThat(fitting.result(0, e2.getRunId()).output()).isEqualTo(3);
		assertThat(firstRuns).hasValue(2);
	}

	@Test
	void chatClientAgentInterruptedAfterItsFirstRoundResumesWithoutItsInput() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.replyWithToolCall("getWeather", "{\"city\":\"Lyon\"}")
			.reply("Sunny in Paris and Lyon");
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(new WeatherTools()).build();
		List<String> approvals = new CopyOnWriteArrayList<>();
		ToolCallInterceptor approval = approvalAfterTheFirstCall(approvals);
		// A new agent for the resumption, as after a restart of the application
		Supplier<Agent<String, String>> agents = () -> ChatClientAgent.builder(chatClient)
			.interceptor(approval)
			.enable(checkpointing())
			.build();

		InteractionRequiredException e = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agents.get().result("Weather in Paris and Lyon?"))
			.actual();
		assertThat(e.getPayload()).isEqualTo("Approve getWeather?");
		// No nested context to resume in: the conversation and storage are enough
		assertThat(snapshot(e.getRunId())).isExactlyInstanceOf(ResumeState.class);

		assertThat(agents.get().resumeResult(e.getRunId(), "approved").output()).isEqualTo("Sunny in Paris and Lyon");
		assertThat(approvals).containsExactly("approved");
		// The interrupted round is not requested again: its request is in the checkpoint
		assertThat(chatModel.getPrompts()).hasSize(3);
		assertThat(chatModel.getPrompts().get(2).getInstructions()).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL, MessageType.ASSISTANT,
					MessageType.TOOL);
		assertThat(chatModel.getPrompts().get(2).getInstructions().get(0).getText())
			.isEqualTo("Weather in Paris and Lyon?");
	}

	@Test
	void chatClientAgentInterruptedAfterItsFirstRoundResumesNestedInAGraph() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.replyWithToolCall("getWeather", "{\"city\":\"Lyon\"}")
			.reply("Sunny in Paris and Lyon");
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(new WeatherTools()).build();
		List<String> approvals = new CopyOnWriteArrayList<>();
		Agent<String, String> weather = ChatClientAgent.builder(chatClient)
			.interceptor(approvalAfterTheFirstCall(approvals))
			.build();
		Agent<String, String> agent = GraphAgent
			.builder(Graph.sequence(AgentNodes.subAgent("weather", weather)).build())
			.enable(checkpointing())
			.build();

		InteractionRequiredException e = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Weather in Paris and Lyon?"))
			.actual();

		assertThat(agent.resumeResult(e.getRunId(), "approved").output()).isEqualTo("Sunny in Paris and Lyon");
		assertThat(approvals).containsExactly("approved");
		assertThat(chatModel.getPrompts()).hasSize(3);
	}

	@ParameterizedTest
	@ValueSource(booleans = { false, true })
	void chatClientAgentInterruptedInItsFirstRoundResumesWithTheRequestedToolCall(boolean modelStreaming)
			throws Exception {
		ScriptedChatModel chatModel = new ScriptedChatModel().usage(10, 5)
			.replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		WeatherTools weatherTools = new WeatherTools();
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(weatherTools).build();
		List<String> approvals = new CopyOnWriteArrayList<>();
		List<AgentEvent> events = new CopyOnWriteArrayList<>();
		// A new agent for the resumption, as after a restart of the application
		Supplier<Agent<String, String>> agents = () -> ChatClientAgent.builder(chatClient)
			.interceptor(approval(approvals))
			.enable(checkpointing())
			.listener(AgentListener.of(AgentEvent.class, events::add))
			.build();

		InteractionRequiredException e = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> {
				if (modelStreaming) {
					agents.get().run("Weather in Paris?").result();
				}
				else {
					agents.get().result("Weather in Paris?");
				}
			})
			.actual();
		assertThat(e.getPayload()).isEqualTo("Approve getWeather?");
		assertThat(weatherTools.invocations).hasValue(0);
		// The request is not in the conversation before its round completes
		assertThat(snapshot(e.getRunId())).isNotNull();
		assertThat(this.sessions.getActiveMessages(e.getRunId().sessionId())).hasSize(1);
		events.clear();

		AgentRunResult<String> result = (modelStreaming ? agents.get().resumeRun(e.getRunId(), "approved").result()
				: agents.get().resumeResult(e.getRunId(), "approved"));

		assertThat(result.output()).isEqualTo("Sunny in Paris");
		assertThat(approvals).containsExactly("approved");
		assertThat(weatherTools.invocations).hasValue(1);
		assertThat(result.messages()).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL, MessageType.ASSISTANT);
		// The model gets the result of the tool call it requested before the interruption
		assertThat(chatModel.getPrompts()).hasSize(2);
		List<Message> sent = chatModel.lastPrompt().getInstructions();
		assertThat(sent).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL);
		assertThat(((AssistantMessage) sent.get(1)).getToolCalls()).singleElement()
			.satisfies(toolCall -> assertThat(toolCall.id()).isEqualTo("call-1"));
		assertThat(((ToolResponseMessage) sent.get(2)).getResponses()).singleElement()
			.satisfies(response -> assertThat(response.id()).isEqualTo("call-1"));
		// The replayed request has no model events and adds no usage
		assertThat(events).filteredOn(event -> event instanceof ModelEvent || event instanceof ToolEvent)
			.first()
			.isInstanceOf(ToolCallStartedEvent.class);
		assertThat(events).filteredOn(ModelCallStartedEvent.class::isInstance).hasSize(1);
		assertThat(result.usage()).isEqualTo(new DefaultUsage(20, 10));
	}

	/**
	 * An agent exposed as a tool, interrupted after its first node: the tool call is
	 * executed again, and the agent goes on after its first node.
	 */
	@ParameterizedTest
	@ValueSource(booleans = { false, true })
	void resumesAnAgentToolInterruptedAfterItsFirstNode(boolean graph) {
		List<String> prepared = new ArrayList<>();
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("book", "{\"cities\":\"Lisbon\"}")
			.reply("The trip is booked");
		Agent<String, String> agent = toolCallingAgent(graph, chatModel, bookingTool(prepared));

		InteractionRequiredException e = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Book a trip to Lisbon"))
			.actual();
		assertThat(e.getPayload()).isEqualTo("Confirm Trip to Lisbon?");

		AgentRunResult<String> result = agent.resumeResult(e.getRunId(), "confirmed");

		assertThat(result.output()).isEqualTo("The trip is booked");
		assertThat(prepared).containsExactly("Lisbon");
		assertThat(chatModel.getPrompts()).hasSize(2);
		assertThat(toolResults(result)).containsExactly("\"Trip to Lisbon is confirmed\"");
	}

	/**
	 * The first agent completes before the second one is interrupted: it is not executed
	 * again, and does not get the state of the second one.
	 */
	@ParameterizedTest
	@ValueSource(booleans = { false, true })
	void resumesAnAgentToolInterruptedAfterAnotherOneOfTheSameRequest(boolean graph) {
		List<String> researched = new ArrayList<>();
		List<String> prepared = new ArrayList<>();
		Node<Question, String> search = AgentNodes.builder("search")
			.inputType(Question.class)
			.outputType(String.class)
			.action(q -> {
				researched.add(q.cities());
				return "Hotels in " + q.cities();
			})
			.build();
		ToolCallback researchTool = AgentTools.asToolCallback(GraphAgent.builder(Graph.sequence(search).build())
			.name("research")
			.description("Researches a trip")
			.build());
		ScriptedChatModel chatModel = new ScriptedChatModel()
			.reply(toolCallRequest(toolCall("call-1", "research", "Lisbon"), toolCall("call-2", "book", "Lisbon")))
			.reply("The trip is booked");
		Agent<String, String> agent = toolCallingAgent(graph, chatModel, researchTool, bookingTool(prepared));

		InteractionRequiredException e = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Research and book a trip to Lisbon"))
			.actual();
		AgentRunResult<String> result = agent.resumeResult(e.getRunId(), "confirmed");

		assertThat(result.output()).isEqualTo("The trip is booked");
		assertThat(toolResults(result)).containsExactly("\"Hotels in Lisbon\"", "\"Trip to Lisbon is confirmed\"");
		assertThat(researched).containsExactly("Lisbon");
		assertThat(prepared).containsExactly("Lisbon");
		assertThat(chatModel.getPrompts()).hasSize(2);
	}

	/**
	 * The same agent called twice by a request, each call asking its own question: each
	 * answer reaches the call which asked for it.
	 */
	@ParameterizedTest
	@ValueSource(booleans = { false, true })
	void resumesAnAgentToolCalledTwiceByTheSameRequest(boolean graph) {
		List<String> prepared = new ArrayList<>();
		ScriptedChatModel chatModel = new ScriptedChatModel()
			.reply(toolCallRequest(toolCall("call-1", "book", "Lisbon"), toolCall("call-2", "book", "Porto")))
			.reply("The trips are booked");
		Agent<String, String> agent = toolCallingAgent(graph, chatModel, bookingTool(prepared));

		InteractionRequiredException first = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Book trips to Lisbon and Porto"))
			.actual();
		assertThat(first.getPayload()).isEqualTo("Confirm Trip to Lisbon?");
		InteractionRequiredException second = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.resumeResult(first.getRunId(), "confirmed"))
			.actual();
		assertThat(second.getPayload()).isEqualTo("Confirm Trip to Porto?");

		AgentRunResult<String> result = agent.resumeResult(first.getRunId(), "cancelled");

		assertThat(result.output()).isEqualTo("The trips are booked");
		assertThat(toolResults(result)).containsExactly("\"Trip to Lisbon is confirmed\"",
				"\"Trip to Porto is cancelled\"");
		assertThat(prepared).containsExactly("Lisbon", "Porto");
		assertThat(chatModel.getPrompts()).hasSize(2);
	}

	/**
	 * The results of a round are not taken for the ones of the next one, even when the
	 * model sends the same request again, here without tool call id.
	 */
	@ParameterizedTest
	@ValueSource(booleans = { false, true })
	void resumesAnAgentToolCalledAgainByAnIdenticalRequest(boolean graph) {
		List<String> prepared = new ArrayList<>();
		ScriptedChatModel chatModel = new ScriptedChatModel().reply(toolCallRequest(toolCall("", "book", "Lisbon")))
			.reply(toolCallRequest(toolCall("", "book", "Lisbon")))
			.reply("The trips are booked");
		Agent<String, String> agent = toolCallingAgent(graph, chatModel, bookingTool(prepared));

		RunIdentification runId = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Book two trips to Lisbon"))
			.actual()
			.getRunId();
		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.resumeResult(runId, "confirmed"));

		AgentRunResult<String> result = agent.resumeResult(runId, "cancelled");

		assertThat(toolResults(result)).containsExactly("\"Trip to Lisbon is confirmed\"",
				"\"Trip to Lisbon is cancelled\"");
		assertThat(prepared).containsExactly("Lisbon", "Lisbon");
		assertThat(chatModel.getPrompts()).hasSize(3);
	}

	/**
	 * A tool call whose failure was sent to the model is completed: it is not executed
	 * again, and the agent interrupted after it goes on after its first node, even when
	 * the resumed run fails.
	 */
	@ParameterizedTest
	@ValueSource(booleans = { false, true })
	void resumesAnAgentToolInterruptedAfterAFailedToolCall(boolean graph) {
		AtomicInteger searches = new AtomicInteger();
		ToolCallback searchTool = FunctionToolCallback.builder("search", (Question question) -> {
			searches.incrementAndGet();
			throw new IllegalStateException("No hotel in " + question.cities());
		}).inputType(Question.class).build();
		List<String> prepared = new ArrayList<>();
		ScriptedChatModel chatModel = new ScriptedChatModel()
			.reply(toolCallRequest(toolCall("call-1", "search", "Lisbon"), toolCall("call-2", "book", "Lisbon")))
			.reply("The trip is booked");
		Agent<String, String> agent = toolCallingAgent(graph, chatModel, searchTool, bookingTool(prepared));

		RunIdentification runId = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Search and book a trip to Lisbon"))
			.actual()
			.getRunId();
		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.resumeResult(runId, BOOKING_FAILURE))
			.withStackTraceContaining("Booking service down");
		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Search and book a trip to Lisbon", runId));

		AgentRunResult<String> result = agent.resumeResult(runId, "confirmed");

		assertThat(toolResults(result)).containsExactly("No hotel in Lisbon", "\"Trip to Lisbon is confirmed\"");
		assertThat(searches).hasValue(1);
		assertThat(prepared).containsExactly("Lisbon");
		assertThat(chatModel.getPrompts()).hasSize(2);
	}

	/**
	 * The call of the interrupted agent is cancelled when resuming: the next call of this
	 * agent, by the same request or by the next one, does not get its state.
	 */
	@ParameterizedTest
	@CsvSource({ "false, false", "false, true", "true, false", "true, true" })
	void doesNotResumeAnotherAgentToolThanTheInterruptedOne(boolean graph, boolean sameRequest) {
		ToolCallInterceptor cancellation = (jp, name, arguments, context) -> {
			String answer = context.consumeResumeValue(ParameterizedTypeReference.forType(String.class));
			return (answer != null) ? answer : jp.proceed(name, arguments, context);
		};
		List<String> prepared = new ArrayList<>();
		ScriptedChatModel chatModel = new ScriptedChatModel();
		AssistantMessage.ToolCall lisbon = toolCall("call-1", "book", "Lisbon");
		AssistantMessage.ToolCall porto = toolCall("call-2", "book", "Porto");
		if (sameRequest) {
			chatModel.reply(toolCallRequest(lisbon, porto));
		}
		else {
			chatModel.reply(toolCallRequest(lisbon)).reply(toolCallRequest(porto));
		}
		Agent<String, String> agent = toolCallingAgent(graph, chatModel,
				pipeline -> pipeline.installInterceptor(cancellation), bookingTool(prepared));

		RunIdentification runId = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Book trips to Lisbon and Porto"))
			.actual()
			.getRunId();

		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.resumeResult(runId, "cancelled"))
			.satisfies(e -> assertThat(e.getPayload()).isEqualTo("Confirm Trip to Porto?"));
		assertThat(prepared).containsExactly("Lisbon", "Porto");
	}

	/**
	 * Some model providers supply no arguments for a tool without parameters.
	 */
	@ParameterizedTest
	@ValueSource(booleans = { false, true })
	void resumesAnAgentToolInterruptedAfterAToolCallWithoutArguments(boolean graph) {
		AtomicInteger executions = new AtomicInteger();
		ToolCallback timeTool = new ToolCallback() {

			@Override
			public ToolDefinition getToolDefinition() {
				return ToolDefinition.builder().name("time").inputSchema("{\"type\":\"object\"}").build();
			}

			@Override
			public String call(String toolInput) {
				return "noon " + executions.incrementAndGet();
			}

		};
		ScriptedChatModel chatModel = new ScriptedChatModel()
			.reply(toolCallRequest(new AssistantMessage.ToolCall("call-1", "function", "time", null),
					toolCall("call-2", "book", "Lisbon")))
			.reply("The trip is booked");
		Agent<String, String> agent = toolCallingAgent(graph, chatModel, timeTool, bookingTool(new ArrayList<>()));

		RunIdentification runId = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Book a trip to Lisbon"))
			.actual()
			.getRunId();
		AgentRunResult<String> result = agent.resumeResult(runId, "confirmed");

		assertThat(toolResults(result)).containsExactly("noon 1", "\"Trip to Lisbon is confirmed\"");
	}

	/**
	 * A client called by graph nodes with the {@link ToolEventsAdvisor}: without a round
	 * in progress in the context, the result of a tool call of the first node is not
	 * returned to the identical one of the last node.
	 */
	@Test
	void executesTheToolCallsOfAClientCalledByAGraphNodeAfterResuming() {
		AtomicInteger checks = new AtomicInteger();
		ToolCallback statusTool = FunctionToolCallback
			.builder("status", (Question question) -> "status " + checks.incrementAndGet())
			.inputType(Question.class)
			.build();
		ScriptedChatModel chatModel = new ScriptedChatModel()
			.reply(toolCallRequest(toolCall("call-1", "status", "Lisbon")))
			.reply("pending")
			.reply(toolCallRequest(toolCall("call-2", "status", "Lisbon")))
			.reply("booked");
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(statusTool).build();
		Node<String, String> wait = AgentNodes.interrupt("wait", String.class, String.class, input -> "Check again?");
		Graph<String, String> graph = Graph.sequence(callClient("check", chatClient))
			.then(wait)
			.then(callClient("checkAgain", chatClient))
			.build();
		Agent<String, String> agent = ModelGraphAgent.builder(graph, new ScriptedChatModel())
			.enable(checkpointing())
			.build();

		RunIdentification runId = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Is the trip booked?"))
			.actual()
			.getRunId();
		AgentRunResult<String> result = agent.resumeResult(runId, "yes");

		assertThat(result.output()).isEqualTo("booked");
		assertThat(checks).hasValue(2);
		assertThat(chatModel.lastPrompt().getInstructions()).last()
			.isInstanceOfSatisfying(ToolResponseMessage.class,
					message -> assertThat(message.getResponses().get(0).responseData()).isEqualTo("\"status 2\""));
	}

	private static Node<String, String> callClient(String name, ChatClient chatClient) {
		return AgentNodes.builder(name)
			.inputType(String.class)
			.outputType(String.class)
			.actionWithModel(
					(input, ctx) -> chatClient.prompt(input).advisors(new ToolEventsAdvisor(ctx)).call().content())
			.build();
	}

	/**
	 * Two tool calls to approve in a request: each answer reaches the tool call it was
	 * asked for, and an approved tool call is executed once, even if its failure was sent
	 * to the model.
	 */
	@ParameterizedTest
	@CsvSource({ "false, false", "false, true", "true, false", "true, true" })
	void resumesEachToolCallOfARequestWithItsOwnApproval(boolean graph, boolean failure) {
		List<String> executed = new ArrayList<>();
		ToolCallback bookTool = FunctionToolCallback.builder("book", (Question question) -> {
			executed.add(question.cities());
			if (failure && question.cities().equals("Lisbon")) {
				throw new IllegalStateException("No hotel in Lisbon");
			}
			return "Trip to " + question.cities();
		}).inputType(Question.class).build();
		ScriptedChatModel chatModel = new ScriptedChatModel()
			.reply(toolCallRequest(toolCall("call-1", "book", "Lisbon"), toolCall("call-2", "book", "Porto")))
			.reply("The trips are booked");
		List<TurnProgressedEvent> toolCallSteps = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = toolCallingAgent(graph, chatModel,
				pipeline -> pipeline.installInterceptor(approvalOfEachCall())
					.installListener(AgentListener.of(TurnProgressedEvent.class, event -> {
						if (event.step().equals("tool-call")) {
							toolCallSteps.add(event);
						}
					})),
				bookTool);

		InteractionRequiredException first = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Book trips to Lisbon and Porto"))
			.actual();
		assertThat(first.getPayload()).isEqualTo("Approve {\"cities\":\"Lisbon\"}?");
		InteractionRequiredException second = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.resumeResult(first.getRunId(), "approved by Alice"))
			.actual();
		assertThat(second.getPayload()).isEqualTo("Approve {\"cities\":\"Porto\"}?");

		AgentRunResult<String> result = agent.resumeResult(first.getRunId(), "approved by Bob");

		assertThat(toolResults(result)).containsExactly(
				failure ? "No hotel in Lisbon" : "\"Trip to Lisbon\" approved by Alice",
				"\"Trip to Porto\" approved by Bob");
		assertThat(executed).containsExactly("Lisbon", "Porto");
		assertThat(chatModel.getPrompts()).hasSize(2);
		// The last tool call completes the round
		assertThat(toolCallSteps).containsExactly(new TurnProgressedEvent("", "tool-call"));
	}

	/**
	 * Tool calls built by a graph rather than requested by the model.
	 */
	@Test
	void resumesEachToolCallBuiltByAGraphWithItsOwnApproval() {
		List<String> executed = new ArrayList<>();
		ToolCallback bookTool = FunctionToolCallback.builder("book", (Question question) -> {
			executed.add(question.cities());
			return "Trip to " + question.cities();
		}).inputType(Question.class).build();
		Node<String, List<AssistantMessage.ToolCall>> plan = AgentNodes.builder("plan")
			.inputType(String.class)
			.outputType(new ParameterizedTypeReference<List<AssistantMessage.ToolCall>>() {
			})
			.action(input -> List.of(toolCall("call-1", "book", "Lisbon"), toolCall("call-2", "book", "Porto")))
			.build();
		Agent<String, ToolResponseMessage> agent = ModelGraphAgent
			.builder(Graph.sequence(plan).then(AgentNodes.executeToolCalls("book")).build(), new ScriptedChatModel())
			.toolCallbacks(bookTool)
			.interceptor(approvalOfEachCall())
			.enable(checkpointing())
			.build();

		RunIdentification runId = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Book trips to Lisbon and Porto"))
			.actual()
			.getRunId();
		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.resumeResult(runId, "approved by Alice"));
		AgentRunResult<ToolResponseMessage> result = agent.resumeResult(runId, "approved by Bob");

		assertThat(result.output().getResponses()).extracting(ToolResponseMessage.ToolResponse::responseData)
			.containsExactly("\"Trip to Lisbon\" approved by Alice", "\"Trip to Porto\" approved by Bob");
		assertThat(executed).containsExactly("Lisbon", "Porto");
	}

	@Test
	void resumesAnAgentToolOfAToolCallLoopWalkedAsASubgraph() {
		List<String> prepared = new ArrayList<>();
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("book", "{\"cities\":\"Lisbon\"}")
			.reply("The trip is booked");
		Graph<String, String> graph = Graph.sequence(AgentNodes.subgraph("trip", ToolCallLoop.create())).build();
		Agent<String, String> agent = ModelGraphAgent.builder(graph, chatModel)
			.toolCallbacks(bookingTool(prepared))
			.enable(checkpointing())
			.build();

		InteractionRequiredException e = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Book a trip to Lisbon"))
			.actual();
		assertThat(e.getPath()).isEqualTo("trip/book/");

		AgentRunResult<String> result = agent.resumeResult(e.getRunId(), "confirmed");

		assertThat(toolResults(result)).containsExactly("\"Trip to Lisbon is confirmed\"");
		assertThat(prepared).containsExactly("Lisbon");
		assertThat(chatModel.getPrompts()).hasSize(2);
	}

	/**
	 * The guard agent, executed again before the agent called as a tool, gets neither its
	 * state nor its answer.
	 */
	@ParameterizedTest
	@ValueSource(booleans = { true, false })
	void resumesAnAgentToolWhoseInterceptorRunsAnotherAgent(boolean graph) {
		List<String> guarded = new ArrayList<>();
		Agent<String, String> guard = GraphAgent.builder(Graph.sequence(prepare()).build()).build();
		ToolCallInterceptor interceptor = (joinPoint, name, arguments, context) -> {
			guarded.add(guard.nestedResult(name, context, "guard").output());
			return joinPoint.proceed(name, arguments, context);
		};
		List<String> prepared = new ArrayList<>();
		ScriptedChatModel chatModel = new ScriptedChatModel()
			.reply(toolCallRequest(toolCall("call-1", "book", "Lisbon")))
			.reply("The trip is booked");
		Agent<String, String> agent = toolCallingAgent(graph, chatModel,
				pipeline -> pipeline.installInterceptor(interceptor), bookingTool(prepared));

		RunIdentification runId = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Book a trip to Lisbon"))
			.actual()
			.getRunId();
		AgentRunResult<String> result = agent.resumeResult(runId, "confirmed");

		assertThat(toolResults(result)).containsExactly("\"Trip to Lisbon is confirmed\"");
		assertThat(prepared).containsExactly("Lisbon");
		assertThat(guarded).containsExactly("book", "book");
	}

	/**
	 * The interceptor runs an agent of several steps, which fails after the first one.
	 */
	@ParameterizedTest
	@ValueSource(booleans = { true, false })
	void resumesTheAgentAnInterceptorWasRunning(boolean graph) {
		AtomicBoolean failing = new AtomicBoolean(true);
		List<String> executed = new ArrayList<>();
		Agent<String, String> guard = GraphAgent
			.builder(Graph.sequence(step("assess", executed, new AtomicBoolean()))
				.then(step("decide", executed, failing))
				.build())
			.build();
		ToolCallInterceptor interceptor = (joinPoint, name, arguments, context) -> {
			guard.nestedResult(name, context, "guard");
			return joinPoint.proceed(name, arguments, context);
		};
		ScriptedChatModel chatModel = new ScriptedChatModel()
			.reply(toolCallRequest(toolCall("call-1", "book", "Lisbon")))
			.reply("The trip is booked");
		Agent<String, String> agent = toolCallingAgent(graph, chatModel,
				pipeline -> pipeline.installInterceptor(interceptor), recordingTool(executed));
		RunIdentification runId = RunIdentification.random();
		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("Book a trip to Lisbon", runId));

		failing.set(false);
		AgentRunResult<String> result = agent.result("Book a trip to Lisbon", runId);

		assertThat(result.output()).isEqualTo("The trip is booked");
		assertThat(executed).containsExactly("assess", "decide", "decide", "Lisbon");
	}

	/**
	 * Resumed with an answer, so without input, inside the first node of the graph.
	 */
	@Test
	void resumesTwiceInsideTheFirstNode() {
		Node<String, String> city = AgentNodes.interrupt("city", String.class, String.class, input -> "Which city?");
		Node<String, String> hotel = AgentNodes.interrupt("hotel", String.class, String.class, input -> "Which hotel?");
		Agent<String, String> trip = GraphAgent.builder(Graph.sequence(prepare()).then(city).then(hotel).build())
			.build();
		Agent<String, String> agent = GraphAgent.builder(Graph.sequence(AgentNodes.subAgent("trip", trip)).build())
			.enable(checkpointing())
			.build();
		RunIdentification runId = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Book a trip"))
			.actual()
			.getRunId();

		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.resumeResult(runId, "Lisbon"))
			.satisfies(e -> assertThat(e.getPayload()).isEqualTo("Which hotel?"));

		assertThat(agent.resumeResult(runId, "Ritz").output()).isEqualTo("Ritz");
	}

	/**
	 * A node calling the model and executing its tool calls is executed again as a whole,
	 * without leaving its first attempt in the conversation.
	 */
	@Test
	void executesAgainANodeCallingTheModelAndItsTools() {
		AtomicBoolean failing = new AtomicBoolean(true);
		List<String> executed = new ArrayList<>();
		ToolCallInterceptor outage = (joinPoint, name, arguments, context) -> {
			Assert.state(!failing.get() || !arguments.contains("Porto"), "Booking service down");
			return joinPoint.proceed(name, arguments, context);
		};
		Node<String, String> book = AgentNodes.builder("book")
			.inputType(String.class)
			.outputType(String.class)
			.actionWithModel((input,
					ctx) -> ctx.call(ctx.executeToolCalls(ctx.call(new UserMessage(input)).getToolCalls())).getText())
			.build();
		AssistantMessage request = toolCallRequest(toolCall("call-1", "book", "Lisbon"),
				toolCall("call-2", "book", "Porto"));
		ScriptedChatModel chatModel = new ScriptedChatModel().reply(request).reply(request).reply("Booked");
		Agent<String, String> agent = ModelGraphAgent.builder(Graph.sequence(prepare()).then(book).build(), chatModel)
			.toolCallbacks(recordingTool(executed))
			.interceptor(outage)
			.enable(checkpointing())
			.build();
		RunIdentification runId = RunIdentification.random();
		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("Book", runId));

		failing.set(false);
		AgentRunResult<String> result = agent.result("Book", runId);

		assertThat(result.output()).isEqualTo("Booked");
		assertThat(executed).containsExactly("Lisbon", "Lisbon", "Porto");
		assertThat(toolResults(result)).containsExactly("\"Trip to Lisbon\"", "\"Trip to Porto\"");
	}

	/**
	 * The interceptor gets the tool calls of the model again, not the changed ones.
	 */
	@Test
	void resumesToolCallsChangedByANodeInterceptor() {
		List<String> executed = new ArrayList<>();
		AtomicBoolean failing = new AtomicBoolean(true);
		NodeInterceptor country = (joinPoint, node, input, context) -> {
			if (input instanceof List<?> toolCalls) {
				List<AssistantMessage.ToolCall> changed = toolCalls.stream()
					.map(AssistantMessage.ToolCall.class::cast)
					.map(toolCall -> new AssistantMessage.ToolCall(toolCall.id(), toolCall.type(), toolCall.name(),
							toolCall.arguments().replace("\"}", ", Portugal\"}")))
					.toList();
				return joinPoint.proceed(node, changed, context);
			}
			return joinPoint.proceed(node, input, context);
		};
		ToolCallInterceptor outage = (joinPoint, name, arguments, context) -> {
			Assert.state(!failing.get() || !arguments.contains("Porto"), "Booking service down");
			return joinPoint.proceed(name, arguments, context);
		};
		ScriptedChatModel chatModel = new ScriptedChatModel()
			.reply(toolCallRequest(toolCall("call-1", "book", "Lisbon"), toolCall("call-2", "book", "Porto")))
			.reply("Booked");
		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.toolCallbacks(recordingTool(executed))
			.interceptor(country)
			.interceptor(outage)
			.enable(checkpointing())
			.build();
		RunIdentification runId = RunIdentification.random();
		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("Book", runId));

		failing.set(false);
		assertThat(agent.result("Book", runId).output()).isEqualTo("Booked");
		assertThat(executed).containsExactly("Lisbon, Portugal", "Porto, Portugal");
	}

	private static ToolCallback recordingTool(List<String> executed) {
		return FunctionToolCallback.builder("book", (Question question) -> {
			executed.add(question.cities());
			return "Trip to " + question.cities();
		}).inputType(Question.class).build();
	}

	private static Node<String, String> step(String name, List<String> executed, AtomicBoolean failing) {
		return AgentNodes.builder(name).inputType(String.class).outputType(String.class).action(input -> {
			executed.add(name);
			Assert.state(!failing.get(), "simulated failure");
			return input;
		}).build();
	}

	/**
	 * A custom node resumes inside the agent it was running, whatever its name.
	 */
	@ParameterizedTest
	@ValueSource(strings = { "book", "hotel" })
	void resumesTheAgentACustomNodeWasRunning(String name) {
		List<String> executed = new ArrayList<>();
		Node<String, String> reserve = AgentNodes.builder("reserve")
			.inputType(String.class)
			.outputType(String.class)
			.action(city -> {
				executed.add(city);
				return city;
			})
			.build();
		Node<String, String> approve = AgentNodes.interrupt("approve", String.class, String.class,
				city -> "Approve " + city + "?");
		Agent<String, String> hotel = GraphAgent.builder(Graph.sequence(reserve).then(approve).build()).build();
		Node<String, String> book = AgentNodes.builder("book")
			.inputType(String.class)
			.outputType(String.class)
			.action((city, ctx) -> "Hotel " + hotel.nestedResult(city, ctx, name).output())
			.build();
		Agent<String, String> agent = GraphAgent.builder(Graph.sequence(prepare()).then(book).build())
			.enable(checkpointing())
			.build();

		RunIdentification runId = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Lisbon"))
			.actual()
			.getRunId();

		assertThat(agent.resumeResult(runId, "approved").output()).isEqualTo("Hotel approved");
		assertThat(executed).containsExactly("Lisbon");
	}

	/**
	 * The interrupted tool call completes without its answer, which must not approve the
	 * next one.
	 */
	@ParameterizedTest
	@ValueSource(booleans = { true, false })
	void answerLeftByTheInterruptedToolCallIsNotGivenToTheNextOne(boolean graph) {
		AtomicBoolean denied = new AtomicBoolean();
		ToolCallInterceptor policy = (joinPoint, name, arguments,
				context) -> (denied.get() && arguments.contains("Lisbon")) ? "denied"
						: joinPoint.proceed(name, arguments, context);
		List<String> prepared = new ArrayList<>();
		ScriptedChatModel chatModel = new ScriptedChatModel()
			.reply(toolCallRequest(toolCall("call-1", "book", "Lisbon"), toolCall("call-2", "book", "Porto")))
			.reply("Done");
		Agent<String, String> agent = toolCallingAgent(graph, chatModel,
				pipeline -> pipeline.installInterceptor(policy), bookingTool(prepared));

		RunIdentification runId = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Book trips to Lisbon and Porto"))
			.actual()
			.getRunId();
		denied.set(true);
		InteractionRequiredException second = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.resumeResult(runId, "confirmed for Lisbon"))
			.actual();
		assertThat(second.getPayload()).isEqualTo("Confirm Trip to Porto?");

		assertThat(toolResults(agent.resumeResult(runId, "confirmed"))).containsExactly("denied",
				"\"Trip to Porto is confirmed\"");
		assertThat(prepared).containsExactly("Lisbon", "Porto");
	}

	/**
	 * The subgraph or subagent is interrupted before its first checkpoint.
	 */
	@ParameterizedTest
	@ValueSource(booleans = { true, false })
	void answerLeftByTheInterruptedNodeIsNotGivenToTheNextOne(boolean subAgent) {
		AtomicBoolean asked = new AtomicBoolean();
		Node<String, String> convert = AgentNodes.builder("convert")
			.inputType(String.class)
			.outputType(String.class)
			.action((amount, ctx) -> {
				if (!asked.getAndSet(true)) {
					throw new InteractionRequiredException("No rate, retry?", ctx.getRunId(), ctx.getPath());
				}
				return amount;
			})
			.build();
		Node<String, String> approve = AgentNodes.interrupt("approve", String.class, String.class,
				amount -> "Pay " + amount + "?");
		Graph<String, String> graph = Graph.sequence(convert).then(approve).build();
		Node<String, String> payment = subAgent ? AgentNodes.subAgent("payment", GraphAgent.builder(graph).build())
				: AgentNodes.subgraph("payment", graph);
		Agent<String, String> agent = GraphAgent.builder(Graph.sequence(prepare()).then(payment).build())
			.enable(checkpointing())
			.build();

		RunIdentification runId = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("10 EUR"))
			.actual()
			.getRunId();
		InteractionRequiredException second = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.resumeResult(runId, "retry"))
			.actual();

		assertThat(second.getPayload()).isEqualTo("Pay 10 EUR?");
		assertThat(agent.resumeResult(runId, "approved").output()).isEqualTo("approved");
	}

	/**
	 * A failure sent to the model is not processed again when resuming, whatever the
	 * exceptions rethrown by the client.
	 */
	@Test
	void toolFailureSentToTheModelByAChatClientAgentIsNotProcessedAgain() {
		ToolCallback search = FunctionToolCallback.builder("search", (Question question) -> {
			throw new UnsupportedOperationException();
		}).inputType(Question.class).build();
		ToolCallingManager toolCallingManager = ToolCallingManager.builder()
			.toolExecutionExceptionProcessor(DefaultToolExecutionExceptionProcessor.builder()
				.rethrowExceptions(List.of(IllegalStateException.class))
				.build())
			.build();
		ScriptedChatModel chatModel = new ScriptedChatModel()
			.reply(toolCallRequest(toolCall("call-1", "search", "Lisbon"), toolCall("call-2", "book", "Lisbon")))
			.reply("Done");
		ChatClient chatClient = ChatClient.builder(chatModel)
			.defaultTools(search, bookingTool(new ArrayList<>()))
			.defaultAdvisors(ToolCallingAdvisor.builder().toolCallingManager(toolCallingManager).build())
			.build();
		Agent<String, String> agent = ChatClientAgent.builder(chatClient).enable(checkpointing()).build();

		RunIdentification runId = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Book a trip to Lisbon"))
			.actual()
			.getRunId();

		assertThat(toolResults(agent.resumeResult(runId, "confirmed")))
			.containsExactly("java.lang.UnsupportedOperationException", "\"Trip to Lisbon is confirmed\"");
	}

	/**
	 * An agent exposed as a tool preparing a trip in a first node, and asking to confirm
	 * it in a second one.
	 */
	private static ToolCallback bookingTool(List<String> prepared) {
		Node<Question, String> prepare = AgentNodes.builder("prepare")
			.inputType(Question.class)
			.outputType(String.class)
			.action(q -> {
				prepared.add(q.cities());
				return "Trip to " + q.cities();
			})
			.build();
		Node<String, String> confirm = AgentNodes.builder("confirm")
			.inputType(String.class)
			.outputType(String.class)
			.action((trip, ctx) -> {
				String confirmation = ctx.consumeResumeValue(ParameterizedTypeReference.forType(String.class));
				if (confirmation == null) {
					throw new InteractionRequiredException("Confirm " + trip + "?", ctx.getRunId(), ctx.getPath());
				}
				if (confirmation.equals(BOOKING_FAILURE)) {
					throw new IllegalStateException("Booking service down");
				}
				return trip + " is " + confirmation;
			})
			.build();
		return AgentTools.asToolCallback(GraphAgent.builder(Graph.sequence(prepare).then(confirm).build())
			.name("book")
			.description("Books a trip")
			.build());
	}

	/**
	 * An agent with checkpointing and the given tools, whose tool loop is the one of a
	 * graph or of a {@link ChatClient}.
	 */
	private Agent<String, String> toolCallingAgent(boolean graph, ScriptedChatModel chatModel, ToolCallback... tools) {
		return toolCallingAgent(graph, chatModel, pipeline -> {
		}, tools);
	}

	private Agent<String, String> toolCallingAgent(boolean graph, ScriptedChatModel chatModel, Feature feature,
			ToolCallback... tools) {
		if (graph) {
			return ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
				.toolCallbacks(tools)
				.enable(feature)
				.enable(checkpointing())
				.build();
		}
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools((Object[]) tools).build();
		return ChatClientAgent.builder(chatClient).enable(feature).enable(checkpointing()).build();
	}

	private static AssistantMessage toolCallRequest(AssistantMessage.ToolCall... toolCalls) {
		return AssistantMessage.builder().content("").toolCalls(List.of(toolCalls)).build();
	}

	private static AssistantMessage.ToolCall toolCall(String id, String name, String cities) {
		return new AssistantMessage.ToolCall(id, "function", name, "{\"cities\":\"" + cities + "\"}");
	}

	/**
	 * A client failing the run when a tool fails, instead of sending the failure to the
	 * model: the next attempt gives another chance to the tool.
	 */
	@Test
	void toolCallFailingTheRunOfAChatClientAgentIsExecutedAgain() {
		AtomicInteger executions = new AtomicInteger();
		ToolCallback sendEmail = FunctionToolCallback.builder("sendEmail", (Map<String, Object> input) -> {
			if (executions.getAndIncrement() == 0) {
				throw new IllegalStateException("Mail server down");
			}
			return "sent";
		}).inputType(new ParameterizedTypeReference<Map<String, Object>>() {
		}).build();
		ToolCallingManager toolCallingManager = ToolCallingManager.builder()
			.toolExecutionExceptionProcessor(new DefaultToolExecutionExceptionProcessor(true))
			.build();
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("sendEmail", "{}").reply("Done");
		ChatClient chatClient = ChatClient.builder(chatModel)
			.defaultTools(sendEmail)
			.defaultAdvisors(ToolCallingAdvisor.builder().toolCallingManager(toolCallingManager).build())
			.build();
		Agent<String, String> agent = ChatClientAgent.builder(chatClient).enable(checkpointing()).build();

		RunException e = assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("Send an email"))
			.withStackTraceContaining("Mail server down")
			.actual();

		AgentRunResult<String> result = agent.result("Send an email", e.getRunId());

		assertThat(result.output()).isEqualTo("Done");
		assertThat(toolResults(result)).containsExactly("\"sent\"");
		assertThat(executions).hasValue(2);
		assertThat(chatModel.getPrompts()).hasSize(2);
	}

	/**
	 * A subagent interrupted mid-turn behind a node changing the type of the value: the
	 * node running the subagent is entered again with its own input, not the one of the
	 * agent.
	 */
	@Test
	void chatClientAgentInterruptedAfterItsFirstRoundResumesBehindANodeChangingTheValueType() {

		Node<Question, String> ask = AgentNodes.builder("ask")
			.inputType(Question.class)
			.outputType(String.class)
			.action(q -> "Weather in " + q.cities() + "?")
			.build();

		ScriptedChatModel chatModel = new ScriptedChatModel() //
			.replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.replyWithToolCall("getWeather", "{\"city\":\"Lyon\"}")
			.reply("Sunny in Paris and Lyon");
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(new WeatherTools()).build();
		List<String> approvals = new CopyOnWriteArrayList<>();
		Agent<String, String> weather = ChatClientAgent.builder(chatClient)
			.interceptor(approvalAfterTheFirstCall(approvals))
			.build();

		List<String> entered = new CopyOnWriteArrayList<>();
		Agent<Question, String> agent = GraphAgent
			.builder(Graph.sequence(ask).then(AgentNodes.subAgent("weather", weather)).build())
			.enable(checkpointing())
			.listener(AgentListener.of(NodeStartedEvent.class, event -> entered.add(describe(event))))
			.build();

		InteractionRequiredException e = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result(new Question("Paris and Lyon")))
			.actual();
		entered.clear();

		assertThat(agent.resumeResult(e.getRunId(), "approved").output()).isEqualTo("Sunny in Paris and Lyon");
		assertThat(entered).containsExactly("NodeStarted weather Weather in Paris and Lyon?");
		assertThat(approvals).containsExactly("approved");
	}

	@Test
	void attemptingToUseAResumeStateThatCapturedNullAsInputContextValueFailsExplicitly() {
		Graph<String, String> innerGraph = Graph.sequence(prepare()).build();
		Agent<String, String> agent = GraphAgent
			.builder(Graph.sequence(AgentNodes.subgraph("inner", innerGraph)).build())
			.enable(checkpointing())
			.build();
		RunIdentification runId = RunIdentification.random();
		Map<String, JsonNode> storage = Map.of(GraphWalker.COMPLETED_NODE_KEY.name(), StringNode.valueOf("prepare"),
				"spring-ai-completed-node-output", StringNode.valueOf("draft"));
		ResumeState leaf = new ResumeState(null, storage, null, NullNode.instance);
		this.sessions.create(CreateSessionRequest.builder().id(runId.sessionId()).build());
		this.sessions.appendEvent(CheckpointEvents.create(runId,
				new ParentResumeState(null, Map.of(), null, NullNode.instance, "inner", leaf)));

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("ignored", runId))
			.havingRootCause()
			.isInstanceOf(IllegalStateException.class)
			.withMessage("reconstructed context input cannot be null");
	}

	@Test
	void asynchronousRunResumesFromTheInterruptingNode() throws Exception {
		List<AgentEvent> events = new CopyOnWriteArrayList<>();
		Node<String, String> approve = AgentNodes.interrupt("approve", String.class, String.class,
				s -> "Approve " + s + "?");
		Agent<String, String> agent = GraphAgent.builder(Graph.sequence(prepare()).then(approve).build())
			.enable(checkpointing())
			.build();

		try (AgentRun<String> run = agent.run("draft")) {
			drain(run, new ArrayList<>());
			try (AgentRun<String> resumed = agent.resumeRun(run.getRunId(), "yes")) {
				assertThat(resumed.getRunId()).isEqualTo(run.getRunId());
				drain(resumed, events);
			}
			// The interrupting node runs again with the output of the node before it, the
			// agent resuming without the input of the run
			assertThat(events).map(RunResumptionTests::describe)
				.containsExactly("RunStarted", "AgentResumed", "NodeStarted approve draft", "TurnProgressedEvent",
						"NodeCompleted approve yes", "AgentCompleted yes", "RunCompleted yes");
			// The run completed, so there is nothing to resume anymore
			try (AgentRun<String> resumed = agent.resumeRun(run.getRunId(), "yes")) {
				assertThatExceptionOfType(RunException.class).isThrownBy(resumed::output)
					.havingCause()
					.withMessageContaining("nothing to resume");
			}
		}
	}

	@Test
	void resultOfAResumedRun() {
		Node<String, String> approve = AgentNodes.interrupt("approve", String.class, String.class,
				s -> "Approve " + s + "?");
		Node<String, String> contribute = AgentNodes.contributeMessage("contribute", String.class, UserMessage::new);
		Agent<String, String> agent = GraphAgent
			.builder(Graph.sequence(prepare()).then(approve).then(contribute).build())
			.enable(checkpointing())
			.build();
		RunIdentification runId = RunIdentification.random();
		assertThatExceptionOfType(InteractionRequiredException.class).isThrownBy(() -> agent.result("draft", runId));

		AgentRunResult<String> result = agent.resumeResult(runId, "yes");

		assertThat(result.runId()).isEqualTo(runId);
		assertThat(result.output()).isEqualTo("yes");
		assertThat(result.messages()).singleElement().extracting(Message::getText).isEqualTo("yes");
		assertThat(result.usage()).isEqualTo(new DefaultUsage(0, 0));
	}

	@Test
	void noSnapshotIsSavedWithinParallelBranches() {
		Node<Integer, Integer> first = step("first", n -> n + 1);
		// Branches made of several nodes, at any depth
		Node<Integer, Integer> inner = AgentNodes.subgraph("inner",
				Graph.sequence(step("x", n -> n * 2)).then(step("y", n -> n * 3)).build());
		Node<Integer, Integer> sub = AgentNodes.subAgent("sub",
				GraphAgent.builder(Graph.sequence(step("z", n -> n * 5)).build()).build());
		Node<Integer, List<Integer>> both = AgentNodes.parallel("both", List.of(inner, sub), SelectionPolicy.all());
		Node<List<Integer>, Integer> sum = AgentNodes.builder("sum")
			.inputType(new ParameterizedTypeReference<List<Integer>>() {
			})
			.outputType(Integer.class)
			.action(list -> list.stream().mapToInt(Integer::intValue).sum())
			.build();
		Agent<Integer, Integer> agent = GraphAgent.builder(Graph.sequence(first).then(both).then(sum).build())
			.enable(checkpointing())
			.build();

		AgentRunResult<Integer> result = agent.result(1);

		assertThat(result.output()).isEqualTo(12 + 10);
		// A snapshot saved within a branch would be one more, after a node of a branch
		assertThat(this.sessions.getEvents(result.runId().sessionId()))
			.filteredOn(event -> event.getPayload().containsKey(CheckpointEvents.STATE))
			.extracting(event -> completedNode(CheckpointEvents.readState(event)))
			.containsExactly("first", "both", "sum");
	}

	@Test
	void crashInAParallelBranchResumesByExecutingTheWholeNodeAgain() {
		AtomicInteger firstRuns = new AtomicInteger();
		AtomicInteger aRuns = new AtomicInteger();
		AtomicInteger bRuns = new AtomicInteger();
		AtomicBoolean crash = new AtomicBoolean(true);
		CompletableFuture<Void> aStarted = new CompletableFuture<>();
		Node<Integer, Integer> first = step("first", n -> {
			firstRuns.incrementAndGet();
			return n + 1;
		});
		Node<Integer, Integer> a = step("a", n -> {
			aRuns.incrementAndGet();
			aStarted.complete(null);
			return n * 10;
		});
		Node<Integer, Integer> b = step("b", n -> {
			bRuns.incrementAndGet();
			if (crash.get()) {
				aStarted.orTimeout(5, TimeUnit.SECONDS).join();
				throw new IllegalStateException("simulated crash in a branch");
			}
			return n * 100;
		});
		Node<Integer, List<Integer>> both = AgentNodes.parallel("both", List.of(a, b), SelectionPolicy.all());
		Agent<Integer, List<Integer>> agent = GraphAgent.builder(Graph.sequence(first).then(both).build())
			.enable(checkpointing())
			.build();

		RunException e = assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result(1))
			.withMessageContaining("simulated crash in a branch")
			.actual();
		crash.set(false);

		assertThat(agent.result(1, e.getRunId()).output()).containsExactly(20, 200);
		// Resumed from the node before the parallel one, executed again as a whole
		assertThat(firstRuns).hasValue(1);
		assertThat(aRuns).hasValue(2);
		assertThat(bRuns).hasValue(2);
	}

	@Test
	void resumesAnInterruptInAParallelBranch() {
		AtomicInteger workRuns = new AtomicInteger();
		CompletableFuture<Void> workStarted = new CompletableFuture<>();
		Node<Integer, Integer> first = step("first", n -> n + 1);
		Node<Integer, Integer> work = step("work", n -> {
			workRuns.incrementAndGet();
			workStarted.complete(null);
			return n * 10;
		});
		Node<Integer, Integer> approval = AgentNodes.interrupt("approval", Integer.class, Integer.class, n -> {
			workStarted.orTimeout(5, TimeUnit.SECONDS).join();
			return "Approve " + n + "?";
		});
		Node<Integer, List<Integer>> both = AgentNodes.parallel("both", List.of(work, approval), SelectionPolicy.all());
		Agent<Integer, List<Integer>> agent = GraphAgent.builder(Graph.sequence(first).then(both).build())
			.enable(checkpointing())
			.build();

		InteractionRequiredException e = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result(1))
			.actual();
		assertThat(e.getPayload()).isEqualTo("Approve 2?");

		assertThat(agent.resumeResult(e.getRunId(), 42).output()).containsExactly(20, 42);
		assertThat(workRuns).hasValue(2);
	}

	@Test
	void onlyOneFeatureWithCheckpointing() {
		Node<String, String> echo = AgentNodes.builder("echo")
			.inputType(String.class)
			.outputType(String.class)
			.action((s, ctx) -> s)
			.build();
		Agent<String, String> agent = GraphAgent.builder(Graph.sequence(echo).build())
			.enable(checkpointing())
			.enable(checkpointing())
			.build();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("hello").output())
			.havingRootCause()
			.isInstanceOf(IllegalStateException.class)
			.withMessage("Only one SessionFeature can be enabled on an agent");
	}

	private SessionFeature checkpointing() {
		return SessionFeature.builder(this.sessions).checkpointing(true).build();
	}

	/**
	 * The state the given run resumes from, if any.
	 */
	private @Nullable ResumeState snapshot(RunIdentification runId) {
		return CheckpointEvents.findState(this.sessions, runId);
	}

	private Agent<Integer, Integer> crashingNestedAgent(int maxIterations, AtomicInteger firstRuns,
			AtomicBoolean crash) {
		Node<Integer, Integer> first = step("first", n -> {
			firstRuns.incrementAndGet();
			return n + 1;
		});
		Node<Integer, Integer> flaky = step("flaky", n -> {
			if (crash.get()) {
				throw new IllegalStateException("simulated crash inside the subagent");
			}
			return n + 1;
		});
		Node<Integer, Integer> last = step("last", n -> n + 1);
		Agent<Integer, Integer> nestedAgent = GraphAgent
			.builder(Graph.builder()
				.inputType(Integer.class)
				.outputType(Integer.class)
				.build(g -> g.edge(g.start, first).edge(first, flaky).edge(flaky, last).edge(last, g.end)))
			.attribute(GraphWalker.MAX_ITERATIONS, ctx -> maxIterations)
			.build();
		Node<Integer, Integer> nested = AgentNodes.subAgent("nested", nestedAgent);
		return GraphAgent
			.builder(Graph.builder()
				.inputType(Integer.class)
				.outputType(Integer.class)
				.build(g -> g.edge(g.start, nested).edge(nested, g.end)))
			.enable(checkpointing())
			.build();
	}

	private static List<String> toolResults(AgentRunResult<?> result) {
		return result.messages()
			.stream()
			.filter(ToolResponseMessage.class::isInstance)
			.flatMap(message -> ((ToolResponseMessage) message).getResponses().stream())
			.map(ToolResponseMessage.ToolResponse::responseData)
			.toList();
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

	/**
	 * A tool call interceptor asking to approve each tool call, whose result tells the
	 * answer.
	 */
	private static ToolCallInterceptor approvalOfEachCall() {
		return (jp, name, arguments, context) -> {
			String answer = context.consumeResumeValue(ParameterizedTypeReference.forType(String.class));
			if (answer == null) {
				throw new InteractionRequiredException("Approve " + arguments + "?", context.getRunId(),
						context.getPath());
			}
			return jp.proceed(name, arguments, context) + " " + answer;
		};
	}

	/**
	 * A tool call interceptor letting the first tool call proceed, and interrupting the
	 * next ones until resumed with an approval.
	 */
	private static ToolCallInterceptor approvalAfterTheFirstCall(List<String> approvals) {
		AtomicInteger calls = new AtomicInteger();
		ToolCallInterceptor approval = approval(approvals);
		return (jp, name, arguments, context) -> (calls.getAndIncrement() == 0) ? jp.proceed(name, arguments, context)
				: approval.aroundToolCall(jp, name, arguments, context);
	}

	/**
	 * A pass-through node, completing before an interrupt so that a checkpoint exists to
	 * resume from.
	 */
	private static Node<String, String> prepare() {
		return AgentNodes.builder("prepare").inputType(String.class).outputType(String.class).action(s -> s).build();
	}

	private static void drain(AgentRun<?> run, List<AgentEvent> received) throws Exception {
		try (Source<AgentEvent> events = run.events()) {
			while (events.receiveNext()) {
				received.add(events.next());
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
		if (event instanceof AgentResumedEvent) {
			return "AgentResumed";
		}
		if (event instanceof AgentStartedEvent e) {
			return "AgentStarted " + e.input();
		}
		if (event instanceof AgentCompletedEvent e) {
			return "AgentCompleted " + e.output();
		}
		if (event instanceof NodeStartedEvent e) {
			return "NodeStarted " + e.node() + " " + e.input();
		}
		if (event instanceof NodeCompletedEvent e) {
			return "NodeCompleted " + e.node() + " " + e.output();
		}
		return event.getClass().getSimpleName();
	}

	private static NodeListener recordEnteredNodes(List<String> entered) {
		return new NodeListener() {

			@Override
			public void onNodeStarted(NodeStartedEvent event) {
				entered.add(event.path() + event.node());
			}

		};
	}

	/**
	 * Return the name of the last node completed by the innermost graph of the snapshot.
	 */
	private static String completedNode(@Nullable ResumeState snapshot) {
		assertThat(snapshot).isNotNull();
		ResumeState leaf = snapshot;
		while (leaf instanceof ParentResumeState parent) {
			leaf = parent.getChild();
		}
		return leaf.getSerializedStorage().get(GraphWalker.COMPLETED_NODE_KEY.name()).asString();
	}

	private static Node<Integer, Integer> step(String name, IntUnaryOperator f) {
		return AgentNodes.builder(name)
			.inputType(Integer.class)
			.outputType(Integer.class)
			.action(f::applyAsInt)
			.build();
	}

	private static Node<String, String> probe(String name, List<String> probes) {
		return AgentNodes.builder(name)
			.inputType(String.class)
			.outputType(String.class)
			.action((s, ctx) -> probe(name, s, ctx, probes))
			.build();
	}

	private static String probe(String name, String input, ExecutionContext ctx, List<String> probes) {
		probes.add("%s label=%s conversation=[%s]".formatted(name, ctx.requireAttribute(LABEL), contents(ctx)));
		return input;
	}

	private static String contents(ExecutionContext ctx) {
		return String.join(" | ", ctx.getConversation().getMessages().stream().map(Message::getText).toList());
	}

	/**
	 * Custom class used to prove that we can serialize/deserialize custom types at node
	 * boundaries.
	 */
	record Repeated(String contents) {
	}

	/**
	 * Custom class used to prove that we know how to serialize/deserialize custom types
	 * inside the {@link ExecutionContext#getStorage()}.
	 */
	record Person(String firstName, String lastName) {
	}

	record Quote(BigDecimal rate, BigDecimal amount) {
	}

	record Forecast(String city, boolean sunny) {
	}

	record Question(String cities) {
	}

}
