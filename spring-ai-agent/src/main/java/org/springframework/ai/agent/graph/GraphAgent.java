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

import org.springframework.ai.agent.AbstractAgent;
import org.springframework.ai.agent.AbstractAgentBuilder;
import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;
import org.springframework.util.Assert;

/**
 * An {@link Agent} running a {@link Graph} whose nodes do not call a model, typically an
 * orchestrator of plain nodes and
 * {@link org.springframework.ai.agent.graph.builtins.AgentNodes#subAgent(String, Agent)
 * subagents}, each calling its own model, if any.
 * <p>
 * The graph runs on a plain {@link ExecutionContext}, so building the agent from a graph
 * with nodes that need a {@link org.springframework.ai.agent.ModelExecutionContext}
 * fails: use the {@link ModelGraphAgent} subclass for graphs whose nodes call a model.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 * @param <I> the agent input type
 * @param <O> the agent output type
 */
public class GraphAgent<I, O> extends AbstractAgent<I, O> {

	private final Graph<I, O> graph;

	private final GraphWalker<I, O> walker;

	GraphAgent(Graph<I, O> graph, AbstractAgentBuilder<?> builder) {
		super(builder, graph.getInputType(), graph.getOutputType());
		this.graph = graph;
		this.walker = new GraphWalker<>(graph);
	}

	/**
	 * Create a builder for an agent running the given graph, without model.
	 */
	public static <I, O> GraphAgentBuilder<I, O> builder(Graph<I, O> graph) {
		return new GraphAgentBuilder<>(graph);
	}

	/**
	 * Check that every node of {@code graph} can be executed with a context of the given
	 * type.
	 * @throws IllegalStateException otherwise, with a message ending with {@code hint}
	 */
	static void checkContextType(Graph<?, ?> graph, Class<?> contextType, String hint) {
		List<String> nodes = graph.getNodes()
			.stream()
			.filter(node -> !node.getContextType().isAssignableFrom(contextType))
			.map(Node::getName)
			.sorted()
			.toList();
		Assert.state(nodes.isEmpty(), () -> "Nodes %s require a context that %s does not provide%s".formatted(nodes,
				contextType.getSimpleName(), hint));
	}

	@Override
	protected O execute(I input, ExecutionContext context) {
		return this.walker.walk(input, context);
	}

	@Override
	protected O resume(ExecutionContext context) {
		return this.walker.resume(context);
	}

	/**
	 * The graph of this agent.
	 */
	public Graph<I, O> getGraph() {
		return this.graph;
	}

}
