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

package org.springframework.ai.agent.checkpoint;

import java.io.File;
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
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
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
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.ResumeState;
import org.springframework.ai.agent.RunEvent.RunCompletedEvent;
import org.springframework.ai.agent.RunEvent.RunInterruptedEvent;
import org.springframework.ai.agent.RunEvent.RunStartedEvent;
import org.springframework.ai.agent.RunException;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.SelectionPolicy;
import org.springframework.ai.agent.chatclient.ChatClientAgent;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.GraphWalker;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.graph.NodeEvent.NodeCompletedEvent;
import org.springframework.ai.agent.graph.NodeEvent.NodeStartedEvent;
import org.springframework.ai.agent.graph.NodeInterceptor;
import org.springframework.ai.agent.graph.NodeListener;
import org.springframework.ai.agent.graph.NodeResumeState;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.agent.graph.builtins.ToolCallLoop;
import org.springframework.ai.agent.serialization.SerializableStorage;
import org.springframework.ai.agent.test.ScriptedChatModel;
import org.springframework.ai.agent.tools.AgentTools;
import org.springframework.ai.agent.tools.ToolCallInterceptor;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.metadata.DefaultUsage;
import org.springframework.ai.chat.metadata.Usage;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;
import org.springframework.core.ParameterizedTypeReference;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;

/**
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 */
class CheckpointFeatureTests {

	private static final AttributeKey<String> LABEL = AttributeKey.of("label", String.class);

	private static final SerializableStorage.Key<Boolean> VISITED = SerializableStorage.Key.of("visited",
			Boolean.class);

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

		GraphAgent<Integer, Integer> agent = GraphAgent.builder(graph).enable(new CheckpointFeature()).build();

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

	@ParameterizedTest
	@ValueSource(strings = { "memory", "file" })
	void usageOfAResumedRunIsRestored(String kind, @TempDir File dir) {
		CheckpointStore checkpointStore = (kind.equals("file") ? new FileCheckpointStore(dir)
				: new InMemoryCheckpointStore());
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
			.enable(new CheckpointFeature(checkpointStore))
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

	@ParameterizedTest
	@ValueSource(strings = { "memory", "file" })
	void decimalsOfANodeOutputAreRestored(String kind, @TempDir File dir) {
		CheckpointStore checkpointStore = (kind.equals("file") ? new FileCheckpointStore(dir)
				: new InMemoryCheckpointStore());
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
			.enable(new CheckpointFeature(checkpointStore))
			.build();
		RunException e = assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("book")).actual();

		fail.set(false);

		assertThat(agent.result("book", e.getRunId()).output()).isEqualTo(expected);
	}

	@ParameterizedTest
	@ValueSource(strings = { "memory", "file" })
	void doublesOfAMapNodeOutputAreRestoredAsDoubles(String kind, @TempDir File dir) {
		CheckpointStore checkpointStore = (kind.equals("file") ? new FileCheckpointStore(dir)
				: new InMemoryCheckpointStore());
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
			.enable(new CheckpointFeature(checkpointStore))
			.build();
		RunException e = assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("text")).actual();

		fail.set(false);

		assertThat(agent.result("text", e.getRunId()).output()).isEqualTo(0.85);
	}

	@ParameterizedTest
	@ValueSource(strings = { "memory", "file" })
	void snapshotsOfACompletedRunAreDeleted(String kind, @TempDir File dir) {
		CheckpointStore checkpointStore = (kind.equals("file") ? new FileCheckpointStore(dir)
				: new InMemoryCheckpointStore());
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
			.enable(new CheckpointFeature(checkpointStore))
			.build();
		RunException e = assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result(0).output())
			.actual();
		assertThat(checkpointStore.getLatestSnapshot(e.getRunId())).isNotNull();

		fail.set(false);
		assertThat(agent.result(0, e.getRunId()).output()).isEqualTo(1);
		assertThat(checkpointStore.getLatestSnapshot(e.getRunId())).isNull();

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
		CheckpointStore checkpointStore = new InMemoryCheckpointStore();
		Agent<String, String> agent = GraphAgent.builder(graph).enable(new CheckpointFeature(checkpointStore)).build();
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
			.enable(new CheckpointFeature())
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
		Agent<Object, Integer> agent = GraphAgent.builder(graph).enable(new CheckpointFeature()).build();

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

	@ParameterizedTest
	@ValueSource(strings = { "memory", "file" })
	void resumesConsecutiveInterruptsEachWithItsOwnAnswer(String kind, @TempDir File dir) {
		CheckpointStore checkpointStore = (kind.equals("file") ? new FileCheckpointStore(dir)
				: new InMemoryCheckpointStore());
		Node<String, String> first = AgentNodes.interrupt("first", String.class, String.class,
				s -> "Approve " + s + "?");
		Node<String, String> second = AgentNodes.interrupt("second", String.class, String.class,
				s -> "Confirm " + s + "?");
		Graph<String, String> graph = Graph.sequence(prepare()).then(first).then(second).build();
		// A new agent for each resumption, as after a restart of the application
		Supplier<Agent<String, String>> agents = () -> GraphAgent.builder(graph)
			.enable(new CheckpointFeature(checkpointStore))
			.build();

		InteractionRequiredException e = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agents.get().result("draft"))
			.actual();
		assertThat(e.getPath()).isEqualTo("first");
		assertThat(e.getPayload()).isEqualTo("Approve draft?");
		assertThat(checkpointStore.getLatestSnapshot(e.getRunId())).isInstanceOf(NodeResumeState.class)
			.extracting(ResumeState::getName)
			.isEqualTo("prepare");

		InteractionRequiredException e2 = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agents.get().resumeResult(e.getRunId(), "approved"))
			.actual();
		assertThat(e2.getRunId()).isEqualTo(e.getRunId());
		assertThat(e2.getPath()).isEqualTo("second");
		assertThat(e2.getPayload()).isEqualTo("Confirm approved?");

		assertThat(agents.get().resumeResult(e.getRunId(), "confirmed").output()).isEqualTo("confirmed");
		assertThat(checkpointStore.getLatestSnapshot(e.getRunId())).isNull();
		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agents.get().resumeResult(e.getRunId(), "confirmed"))
			.havingCause()
			.isInstanceOf(IllegalStateException.class)
			.withMessageContaining("nothing to resume");
	}

	@Test
	void resumeRunAfterRestartWithoutTheInterruptedRun() throws Exception {
		CheckpointStore checkpointStore = new InMemoryCheckpointStore();
		Node<String, String> first = AgentNodes.interrupt("first", String.class, String.class,
				s -> "Approve " + s + "?");
		Node<String, String> second = AgentNodes.interrupt("second", String.class, String.class,
				s -> "Confirm " + s + "?");
		Graph<String, String> graph = Graph.sequence(prepare()).then(first).then(second).build();
		// A new agent for each resumption, as after a restart of the application
		Supplier<Agent<String, String>> agents = () -> GraphAgent.builder(graph)
			.enable(new CheckpointFeature(checkpointStore))
			.build();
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
		assertThat(checkpointStore.getLatestSnapshot(runId)).isNull();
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
			.enable(new CheckpointFeature())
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
			.enable(new CheckpointFeature())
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
			.enable(new CheckpointFeature())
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
		Agent<Object, Integer> agent = GraphAgent.builder(outerGraph).enable(new CheckpointFeature()).build();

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
			.enable(new CheckpointFeature())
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
		Agent<Object, Integer> agent = GraphAgent.builder(outerGraph).enable(new CheckpointFeature()).build();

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
		Agent<Integer, Integer> agent = GraphAgent.builder(outerGraph).enable(new CheckpointFeature()).build();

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
			.enable(new CheckpointFeature())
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
		Agent<String, String> agent = GraphAgent.builder(outerGraph).enable(new CheckpointFeature()).build();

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
		Agent<String, String> agent = GraphAgent.builder(graph).enable(new CheckpointFeature()).build();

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
		Agent<String, String> agent = ChatClientAgent.builder(chatClient).enable(new CheckpointFeature()).build();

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

	@ParameterizedTest
	@ValueSource(strings = { "memory", "file" })
	void toolCallApprovalResumesTheToolCallLoopWithoutCallingTheModelAgain(String kind, @TempDir File dir) {
		CheckpointStore checkpointStore = (kind.equals("file") ? new FileCheckpointStore(dir)
				: new InMemoryCheckpointStore());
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
			.enable(new CheckpointFeature(checkpointStore))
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
		assertThat(checkpointStore.getLatestSnapshot(e.getRunId())).isNull();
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
		Agent<String, String> agent = GraphAgent.builder(graph).enable(new CheckpointFeature()).build();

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
			.enable(new CheckpointFeature())
			.interceptor((NodeInterceptor) (jp, node, input, context) -> {
				Object output = jp.proceed(node, input, context);
				if (node.getName().equals("nodeSendToolResult") && fail.getAndSet(false)) {
					throw new IllegalStateException("simulated crash");
				}
				return output;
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
			.enable(new CheckpointFeature())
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
	 * The run hooks of a subagent are never invoked, so a subagent with a
	 * {@link CheckpointFeature} is rejected before running: durability is configured on
	 * the top-level agent.
	 */
	@Test
	void subAgentWithACheckpointFeatureIsRejected() {
		AtomicInteger expensiveRuns = new AtomicInteger();
		Node<Integer, Integer> expensive = step("expensive", n -> {
			expensiveRuns.incrementAndGet();
			return n * n;
		});
		InMemoryCheckpointStore checkpointStore = new InMemoryCheckpointStore();
		Agent<Integer, Integer> nestedAgent = GraphAgent.builder(Graph.sequence(expensive).build())
			.enable(new CheckpointFeature(checkpointStore))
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
		assertThat(checkpointStore.getLatestSnapshot(e.getRunId())).isNull();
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

	@ParameterizedTest
	@ValueSource(strings = { "memory", "file" })
	void chatClientAgentInterruptedAfterItsFirstRoundResumesWithoutItsInput(String kind, @TempDir File dir) {
		CheckpointStore checkpointStore = (kind.equals("file") ? new FileCheckpointStore(dir)
				: new InMemoryCheckpointStore());
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.replyWithToolCall("getWeather", "{\"city\":\"Lyon\"}")
			.reply("Sunny in Paris and Lyon");
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(new WeatherTools()).build();
		List<String> approvals = new CopyOnWriteArrayList<>();
		ToolCallInterceptor approval = approvalAfterTheFirstCall(approvals);
		// A new agent for the resumption, as after a restart of the application
		Supplier<Agent<String, String>> agents = () -> ChatClientAgent.builder(chatClient)
			.interceptor(approval)
			.enable(new CheckpointFeature(checkpointStore))
			.build();

		InteractionRequiredException e = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agents.get().result("Weather in Paris and Lyon?"))
			.actual();
		assertThat(e.getPayload()).isEqualTo("Approve getWeather?");
		assertThat(checkpointStore.getLatestSnapshot(e.getRunId())).extracting(ResumeState::getName)
			.isEqualTo(ChatClientAgent.TURN);

		assertThat(agents.get().resumeResult(e.getRunId(), "approved").output()).isEqualTo("Sunny in Paris and Lyon");
		assertThat(approvals).containsExactly("approved");
		// The tool call of the interrupted round is not requested again: the checkpoint
		// holds the request
		assertThat(chatModel.getPrompts()).hasSize(3);
		assertThat(chatModel.getPrompts().get(2).getInstructions()).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL, MessageType.ASSISTANT,
					MessageType.TOOL);
		assertThat(chatModel.getPrompts().get(2).getInstructions().get(0).getText())
			.isEqualTo("Weather in Paris and Lyon?");
	}

	@ParameterizedTest
	@ValueSource(booleans = { false, true })
	void chatClientAgentInterruptedInItsFirstRoundResumesWithRequestedToolCall(boolean modelStreaming)
			throws Exception {
		CheckpointStore checkpointStore = new InMemoryCheckpointStore();
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		WeatherTools weatherTools = new WeatherTools();
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(weatherTools).build();
		List<String> approvals = new CopyOnWriteArrayList<>();
		// A new agent for the resumption, as after a restart of the application
		Supplier<Agent<String, String>> agents = () -> ChatClientAgent.builder(chatClient)
			.interceptor(approval(approvals))
			.enable(new CheckpointFeature(checkpointStore))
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
		// The request of the model is not in the conversation before its round completes
		assertThat(checkpointStore.getLatestSnapshot(e.getRunId()).getSerializedConversation()).hasSize(1);
		assertThat(weatherTools.invocations).hasValue(0);

		AgentRunResult<String> result = (modelStreaming ? agents.get().resumeRun(e.getRunId(), "approved").result()
				: agents.get().resumeResult(e.getRunId(), "approved"));

		assertThat(result.output()).isEqualTo("Sunny in Paris");
		assertThat(approvals).containsExactly("approved");
		assertThat(weatherTools.invocations).hasValue(1);
		// The model is not asked again for the tool call it requested before the
		// interruption
		assertThat(chatModel.getPrompts()).hasSize(2);
		assertThat(result.messages()).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL, MessageType.ASSISTANT);
	}

	/**
	 * An agent exposed as a tool, interrupted after its first node: the tool call the
	 * model requested is executed again, and the agent goes on after its first node.
	 */
	@Test
	void chatClientAgentResumesAgentToolInterruptedAfterItsFirstNode() {
		AtomicInteger prepared = new AtomicInteger();
		AtomicInteger confirmed = new AtomicInteger();
		Node<Question, String> prepare = AgentNodes.builder("prepare")
			.inputType(Question.class)
			.outputType(String.class)
			.action(q -> {
				prepared.incrementAndGet();
				return "Trip to " + q.cities();
			})
			.build();
		Node<String, String> confirm = AgentNodes.builder("confirm")
			.inputType(String.class)
			.outputType(String.class)
			.action((trip, ctx) -> {
				String confirmation = ctx.consumeResumeValue(ParameterizedTypeReference.forType(String.class));
				if (confirmation == null) {
					throw new InteractionRequiredException("Confirm " + trip + "?", ctx.getRunId(),
							ctx.getPath() + "confirm");
				}
				confirmed.incrementAndGet();
				return trip + " is " + confirmation;
			})
			.build();
		Agent<Question, String> booking = GraphAgent.builder(Graph.sequence(prepare).then(confirm).build())
			.name("book")
			.description("Books a trip")
			.build();
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("book", "{\"cities\":\"Lisbon\"}")
			.reply("The trip is booked");
		ChatClient chatClient = ChatClient.builder(chatModel)
			.defaultToolCallbacks(AgentTools.asToolCallback(booking))
			.build();
		Agent<String, String> agent = ChatClientAgent.builder(chatClient).enable(new CheckpointFeature()).build();

		InteractionRequiredException e = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Book a trip to Lisbon"))
			.actual();
		assertThat(e.getPayload()).isEqualTo("Confirm Trip to Lisbon?");

		assertThat(agent.resumeResult(e.getRunId(), "confirmed").output()).isEqualTo("The trip is booked");
		assertThat(prepared).hasValue(1);
		// The agent tool went on with the answer, without the model being asked for
		// its tool call again
		assertThat(confirmed).hasValue(1);
		assertThat(chatModel.getPrompts()).hasSize(2);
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
			.enable(new CheckpointFeature())
			.build();

		InteractionRequiredException e = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Weather in Paris and Lyon?"))
			.actual();

		assertThat(agent.resumeResult(e.getRunId(), "approved").output()).isEqualTo("Sunny in Paris and Lyon");
		assertThat(approvals).containsExactly("approved");
		assertThat(chatModel.getPrompts()).hasSize(3);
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
			.enable(new CheckpointFeature())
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
		CheckpointStore checkpointStore = new InMemoryCheckpointStore();
		Graph<String, String> innerGraph = Graph.sequence(prepare()).build();
		Agent<String, String> agent = GraphAgent
			.builder(Graph.sequence(AgentNodes.subgraph("inner", innerGraph)).build())
			.enable(new CheckpointFeature(checkpointStore))
			.build();
		RunIdentification runId = RunIdentification.random();
		ResumeState leaf = NodeResumeState.forLeaf("prepare", StringNode.valueOf("draft"), List.of(), Map.of(), null,
				NullNode.instance);
		checkpointStore.save(runId,
				ResumeState.forNonLeaf("inner", List.of(), Map.of(), leaf, null, NullNode.instance));

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.resumeResult(runId, "ignored"))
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
			.enable(new CheckpointFeature())
			.build();

		try (AgentRun<String> run = agent.run("draft")) {
			drain(run, new ArrayList<>());
			try (AgentRun<String> resumed = agent.resumeRun(run.getRunId(), "yes")) {
				assertThat(resumed.getRunId()).isEqualTo(run.getRunId());
				drain(resumed, events);
			}
			// The interrupting node runs again with the output of the node before it, the
			// agent resuming without the input of the run
			assertThat(events).map(CheckpointFeatureTests::describe)
				.containsExactly("RunStarted", "AgentResumed", "NodeStarted approve draft", "NodeCompleted approve yes",
						"AgentCompleted yes", "RunCompleted yes");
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
			.enable(new CheckpointFeature())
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
		List<String> saved = new CopyOnWriteArrayList<>();
		// A snapshot saved within a branch would be one more named after the parallel
		// node
		CheckpointStore checkpointStore = new InMemoryCheckpointStore() {

			@Override
			public void save(RunIdentification runId, ResumeState snapshot) {
				saved.add(snapshot.getName());
				super.save(runId, snapshot);
			}

		};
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
			.enable(new CheckpointFeature(checkpointStore))
			.build();

		assertThat(agent.result(1).output()).isEqualTo(12 + 10);
		assertThat(saved).containsExactly("first", "both", "sum");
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
			.enable(new CheckpointFeature())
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
			.enable(new CheckpointFeature())
			.build();

		InteractionRequiredException e = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result(1))
			.actual();
		assertThat(e.getPayload()).isEqualTo("Approve 2?");

		assertThat(agent.resumeResult(e.getRunId(), 42).output()).containsExactly(20, 42);
		assertThat(workRuns).hasValue(2);
	}

	@Test
	void onlyOneCheckpointFeature() {
		Node<String, String> echo = AgentNodes.builder("echo")
			.inputType(String.class)
			.outputType(String.class)
			.action((s, ctx) -> s)
			.build();
		Agent<String, String> agent = GraphAgent.builder(Graph.sequence(echo).build())
			.enable(new CheckpointFeature())
			.enable(new CheckpointFeature())
			.build();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("hello").output())
			.havingRootCause()
			.isInstanceOf(IllegalStateException.class)
			.withMessage("Only one CheckpointFeature can be enabled on an agent");
	}

	private static Agent<Integer, Integer> crashingNestedAgent(int maxIterations, AtomicInteger firstRuns,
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
			.enable(new CheckpointFeature())
			.build();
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
