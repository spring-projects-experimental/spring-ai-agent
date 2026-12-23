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

package org.springframework.ai.agent.graph;

import java.util.List;
import java.util.Locale;
import java.util.concurrent.CopyOnWriteArrayList;

import org.jspecify.annotations.Nullable;
import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.AgentListener;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ExecutionContextPropagation;
import org.springframework.ai.agent.RunException;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.TestContexts;
import org.springframework.ai.agent.TurnHook;
import org.springframework.ai.agent.graph.NodeEvent.NodeFailedEvent;
import org.springframework.ai.agent.graph.NodeEvent.NodeStartedEvent;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;

/**
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 */
class GraphWalkerTests {

	@Test
	void walksToTheEnd() {
		var node = AgentNodes.builder("computation")
			.inputType(String.class)
			.outputType(Integer.class)
			.action((s, c) -> s.length())
			.build();

		Graph<String, Integer> graph = Graph.builder()
			.inputType(String.class)
			.outputType(Integer.class)
			.build(g -> g.edge(g.start, node).edge(node, g.end));

		GraphWalker<String, Integer> walker = new GraphWalker<>(graph);
		assertThat(walker.walk("hello", rootContext())).isEqualTo(5);
	}

	@Test
	void conditionalAndTransformingEdges() {
		var node = AgentNodes.builder("uppercase")
			.inputType(Person.class)
			.outputType(String.class)
			.action((p, c) -> p.lastName.toUpperCase(Locale.ROOT))
			.build();

		Graph<Person, String> graph = Graph.builder()
			.inputType(Person.class)
			.outputType(String.class)
			.build(g -> g.conditionalEdge(g.start, node, p -> p.firstName.length() % 2 == 0)
				.transformingEdge(g.start, g.end, Person::lastName)
				.edge(node, g.end));

		GraphWalker<Person, String> walker = new GraphWalker<>(graph);
		assertThat(walker.walk(new Person("John", "Doe"), rootContext())).isEqualTo("DOE");
		assertThat(walker.walk(new Person("Marie", "Smith"), rootContext())).isEqualTo("Smith");
	}

	@Test
	void walksSubgraphs() {
		Node<String, String> doubler = AgentNodes.builder("doubler")
			.inputType(String.class)
			.outputType(String.class)
			.action((i, c) -> i + i)
			.build();
		Node<String, String> upper = AgentNodes.builder("upper")
			.inputType(String.class)
			.outputType(String.class)
			.action((i, c) -> i.toUpperCase(Locale.ROOT))
			.build();
		Node<String, String> replacer = AgentNodes.builder("replacer")
			.inputType(String.class)
			.outputType(String.class)
			.action((i, c) -> i.replaceAll("[AEIOU]", "*"))
			.build();

		Graph<String, String> inner = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, upper).edge(upper, doubler).edge(doubler, g.end));

		Node<String, String> gAsNode = AgentNodes.subgraph("inner", inner);

		Graph<String, String> outer = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, gAsNode).edge(gAsNode, replacer).edge(replacer, g.end));

		GraphWalker<String, String> walker = new GraphWalker<>(outer);
		assertThat(walker.walk("hello", rootContext())).isEqualTo("H*LL*H*LL*");
	}

	@Test
	void eachCompletedNodeEndsAStepOfTheTurn() {
		Node<String, String> upper = AgentNodes.builder("upper")
			.inputType(String.class)
			.outputType(String.class)
			.action((i, c) -> i.toUpperCase(Locale.ROOT))
			.build();
		Node<String, String> doubler = AgentNodes.builder("doubler")
			.inputType(String.class)
			.outputType(String.class)
			.action((i, c) -> i + i)
			.build();
		Node<String, String> inner = AgentNodes.subgraph("inner", Graph.sequence(upper).build());
		List<String> steps = new CopyOnWriteArrayList<>();
		ExecutionContext[] root = new ExecutionContext[1];
		Agent<String, String> agent = GraphAgent.builder(Graph.sequence(inner).then(doubler).build())
			.hook((TurnHook) (step, context) -> {
				root[0] = context.getRoot();
				assertThat(context.getStorage().getOrNull(GraphWalker.COMPLETED_NODE_KEY)).isEqualTo(step);
				steps.add(context.getPath() + step);
			})
			.build();

		assertThat(agent.result("hi").output()).isEqualTo("HIHI");
		assertThat(steps).containsExactly("inner/upper", "inner", "doubler");
		// Removed once the walk completes
		assertThat(root[0].getStorage().getOrNull(GraphWalker.COMPLETED_NODE_KEY)).isNull();
	}

	@Test
	void nodeWhoseStepFailsToBeReportedFailsWithItsInput() {
		Node<String, String> upper = AgentNodes.builder("upper")
			.inputType(String.class)
			.outputType(String.class)
			.action((i, c) -> i.toUpperCase(Locale.ROOT))
			.build();
		List<NodeEvent> events = new CopyOnWriteArrayList<>();
		IllegalStateException failure = new IllegalStateException("Disk full");
		Agent<String, String> agent = GraphAgent.builder(Graph.sequence(upper).build())
			.hook((TurnHook) (step, context) -> {
				throw failure;
			})
			.listener(AgentListener.of(NodeEvent.class, events::add))
			.build();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.run("hi").result()).withCause(failure);
		assertThat(events).containsExactly(new NodeStartedEvent("", "upper", "hi"),
				new NodeFailedEvent("", "upper", "hi", failure));
	}

	/**
	 * Three fragments, each fitting in the default budget, not the run: the subgraph
	 * nodes and the nodes of the first two fragments leave room for only part of the
	 * third one.
	 */
	@Test
	void oneIterationBudgetPerRun() {
		List<String> entered = new CopyOnWriteArrayList<>();
		int fragmentSize = GraphWalker.DEFAULT_MAX_ITERATIONS / 3;
		Agent<Integer, Integer> agent = threeFragments(entered, fragmentSize, null);

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result(0).output())
			.havingRootCause()
			.withMessage("Graph exceeded max iteration: " + GraphWalker.DEFAULT_MAX_ITERATIONS);
		int executedInThird = GraphWalker.DEFAULT_MAX_ITERATIONS - 2 * (fragmentSize + 1) - 1;
		assertThat(entered).last().isEqualTo("third/n" + (executedInThird + 1));
	}

	@Test
	void iterationBudgetFromAttribute() {
		assertThat(threeFragments(new CopyOnWriteArrayList<>(), 3, 50).result(0).output()).isEqualTo(9);
		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> threeFragments(new CopyOnWriteArrayList<>(), 3, 3).result(0).output())
			.havingRootCause()
			.withMessage("Graph exceeded max iteration: 3");
	}

	/**
	 * The budget of the subagent only counts its own node executions, so it fails at its
	 * fourth node.
	 */
	@Test
	void nestedAgentLowersTheIterationBudget() {
		List<String> entered = new CopyOnWriteArrayList<>();
		Agent<Integer, Integer> nestedAgent = GraphAgent.builder(chain(4))
			.attribute(GraphWalker.MAX_ITERATIONS, ctx -> 3)
			.build();
		Agent<Integer, Integer> agent = GraphAgent.builder(singleNode(AgentNodes.subAgent("nested", nestedAgent)))
			.listener(recordEnteredNodes(entered))
			.build();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result(0).output())
			.havingRootCause()
			.withMessage("Graph exceeded max iteration: 3");
		assertThat(entered).containsExactly("nested", "nested/n1", "nested/n2", "nested/n3", "nested/n4");
	}

	@Test
	void propagationLowersTheIterationBudgetOfANestedAgent() {
		ExecutionContextPropagation propagation = ExecutionContextPropagation.DELEGATED.mutate()
			.attributeValue(GraphWalker.MAX_ITERATIONS, 3)
			.build();
		Agent<Integer, Integer> agent = GraphAgent
			.builder(singleNode(AgentNodes.subAgent("nested", GraphAgent.builder(chain(4)).build(), propagation)))
			.attribute(GraphWalker.MAX_ITERATIONS, ctx -> 50)
			.build();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result(0).output())
			.havingRootCause()
			.withMessage("Graph exceeded max iteration: 3");
	}

	/**
	 * Five node executions of the run before the subagent, which executes its own three
	 * nodes within its lower budget.
	 */
	@Test
	void lowerBudgetOfANestedAgentIgnoresThePreviousNodesOfTheRun() {
		Agent<Integer, Integer> nestedAgent = GraphAgent.builder(chain(3))
			.attribute(GraphWalker.MAX_ITERATIONS, ctx -> 3)
			.build();
		Node<Integer, Integer> chain = AgentNodes.subgraph("chain", chain(4));
		Node<Integer, Integer> nested = AgentNodes.subAgent("nested", nestedAgent);
		Agent<Integer, Integer> agent = GraphAgent
			.builder(Graph.builder()
				.inputType(Integer.class)
				.outputType(Integer.class)
				.build(g -> g.edge(g.start, chain).edge(chain, nested).edge(nested, g.end)))
			.build();

		assertThat(agent.result(0).output()).isEqualTo(7);
	}

	/**
	 * The budget of an intermediate agent bounds the node executions of the agents nested
	 * in it, even with a higher budget of their own.
	 */
	@Test
	void intermediateAgentBoundsTheIterationsOfItsNestedAgents() {
		List<String> entered = new CopyOnWriteArrayList<>();
		Agent<Integer, Integer> innerAgent = GraphAgent.builder(chain(4))
			.attribute(GraphWalker.MAX_ITERATIONS, ctx -> 50)
			.build();
		Agent<Integer, Integer> middleAgent = GraphAgent.builder(singleNode(AgentNodes.subAgent("inner", innerAgent)))
			.attribute(GraphWalker.MAX_ITERATIONS, ctx -> 3)
			.build();
		Agent<Integer, Integer> agent = GraphAgent.builder(singleNode(AgentNodes.subAgent("middle", middleAgent)))
			.listener(recordEnteredNodes(entered))
			.build();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result(0).output())
			.havingRootCause()
			.withMessage("Graph exceeded max iteration: 3");
		assertThat(entered).containsExactly("middle", "middle/inner", "middle/inner/n1", "middle/inner/n2",
				"middle/inner/n3");
	}

	@Test
	void nestedAgentCannotRaiseTheIterationBudget() {
		int length = GraphWalker.DEFAULT_MAX_ITERATIONS + 2;
		Agent<Integer, Integer> nestedAgent = GraphAgent.builder(chain(length))
			.attribute(GraphWalker.MAX_ITERATIONS, ctx -> 2 * GraphWalker.DEFAULT_MAX_ITERATIONS)
			.build();
		Agent<Integer, Integer> agent = GraphAgent.builder(singleNode(AgentNodes.subAgent("nested", nestedAgent)))
			.build();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result(0).output())
			.havingRootCause()
			.withMessage("Graph exceeded max iteration: " + GraphWalker.DEFAULT_MAX_ITERATIONS);
		assertThat(GraphAgent.builder(singleNode(AgentNodes.subAgent("nested", nestedAgent)))
			.attribute(GraphWalker.MAX_ITERATIONS, ctx -> length + 1)
			.build()
			.result(0)
			.output()).isEqualTo(length);
	}

	private static Graph<Integer, Integer> chain(int length) {
		return Graph.builder().inputType(Integer.class).outputType(Integer.class).build(g -> {
			Node<?, Integer> previous = g.start;
			for (int i = 1; i <= length; i++) {
				Node<Integer, Integer> node = increment("n" + i);
				g.edge((Node) previous, node);
				previous = node;
			}
			g.edge((Node) previous, g.end);
		});
	}

	private static Graph<Integer, Integer> singleNode(Node<Integer, Integer> node) {
		return Graph.builder()
			.inputType(Integer.class)
			.outputType(Integer.class)
			.build(g -> g.edge(g.start, node).edge(node, g.end));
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
	 * Three subgraphs walking the same fragment of {@code fragmentSize} nodes.
	 */
	private static Agent<Integer, Integer> threeFragments(List<String> entered, int fragmentSize,
			@Nullable Integer maxIterations) {
		Graph<Integer, Integer> fragment = chain(fragmentSize);
		Node<Integer, Integer> first = AgentNodes.subgraph("first", fragment);
		Node<Integer, Integer> second = AgentNodes.subgraph("second", fragment);
		Node<Integer, Integer> third = AgentNodes.subgraph("third", fragment);
		Graph<Integer, Integer> graph = Graph.builder()
			.inputType(Integer.class)
			.outputType(Integer.class)
			.build(g -> g.edge(g.start, first).edge(first, second).edge(second, third).edge(third, g.end));
		GraphAgentBuilder<Integer, Integer> builder = GraphAgent.builder(graph).listener(new NodeListener() {

			@Override
			public void onNodeStarted(NodeStartedEvent event) {
				entered.add(event.path() + event.node());
			}

		});
		if (maxIterations != null) {
			builder.attribute(GraphWalker.MAX_ITERATIONS, ctx -> maxIterations);
		}
		return builder.build();
	}

	private static ExecutionContext rootContext() {
		return TestContexts.root(new RunIdentification("123", "456"));
	}

	private static Node<Integer, Integer> increment(String name) {
		return AgentNodes.builder(name).inputType(Integer.class).outputType(Integer.class).action(n -> n + 1).build();
	}

	record Person(String firstName, String lastName) {
	}

}
