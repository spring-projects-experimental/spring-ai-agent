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

import org.jspecify.annotations.Nullable;
import tools.jackson.databind.json.JsonMapper;

import org.springframework.ai.agent.AttributeKey;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ResumeState;
import org.springframework.ai.agent.graph.NodeEvent.NodeCompletedEvent;
import org.springframework.ai.agent.graph.NodeEvent.NodeFailedEvent;
import org.springframework.ai.agent.graph.NodeEvent.NodeStartedEvent;
import org.springframework.ai.agent.serialization.SerializableStorage;
import org.springframework.ai.graph.Edge;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;
import org.springframework.util.Assert;

/**
 * Executor for a {@link Graph} on an {@link ExecutionContext}.
 *
 * <p>
 * Node execution passes through {@link NodeInterceptor interceptors} and publishes
 * {@link NodeEvent events}. A pending {@link NodeResumeState} resumes after a completed
 * node; a parent resume state continues within a nested graph or agent.
 *
 * <p>
 * Instances are stateless and thread-safe. Each walk requires its own context.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 * @param <I> the input type of the graph
 * @param <O> the output type of the graph
 */
@SuppressWarnings({ "unchecked", "rawtypes" })
public class GraphWalker<I, O> {

	/**
	 * The storage key of the number of nodes executed by an agent, in the storage of its
	 * root or nested context, see {@link #countIteration(ExecutionContext)}.
	 */
	public static final SerializableStorage.Key<Integer> ITERATION_KEY = SerializableStorage.Key
		.of("spring-ai-iteration", Integer.class);

	/**
	 * The attribute holding the iteration budget of a run: the maximum number of node
	 * executions, nested graphs and agents included, {@value #DEFAULT_MAX_ITERATIONS}
	 * when not set. For example, {@code attribute(GraphWalker.MAX_ITERATIONS, ctx -> 50)}
	 * on an agent builder.
	 * <p>
	 * A sub agent can set a budget for its own node executions, nested graphs and agents
	 * included, with its builder or, taking precedence, with its
	 * {@link org.springframework.ai.agent.ExecutionContextPropagation}, but cannot raise
	 * the budgets of the agents it runs in: each node execution counts against the budget
	 * of every agent it runs in. When a run resumes, the attribute is set again while the
	 * numbers of node executions are restored.
	 */
	public static final AttributeKey<Integer> MAX_ITERATIONS = AttributeKey.of("spring-ai-max-iterations",
			Integer.class);

	/**
	 * The iteration budget of a run when {@link #MAX_ITERATIONS} is not set.
	 */
	public static final int DEFAULT_MAX_ITERATIONS = 10;

	private static final Object IRRELEVANT_VALUE = "<IRRELEVANT>";

	private final Graph<I, O> graph;

	/**
	 * Create a walker for the given graph.
	 */
	public GraphWalker(Graph<I, O> graph) {
		this.graph = graph;
	}

	/**
	 * Walk the graph from its start node, or from the resume state of the context if any,
	 * transitioning from {@link Node node} to node according to
	 * {@link Edge#getCondition() edge conditions} until the {@link Graph#getEndNode() end
	 * node} is reached.
	 * @param input the input of the graph, ignored when resuming
	 * @param context the context of the walk, not reusable
	 * @return the output of the graph
	 * @throws IllegalStateException if the {@link #MAX_ITERATIONS iteration budget} of
	 * the run is exceeded
	 * @see #resume(ExecutionContext)
	 */
	public O walk(I input, ExecutionContext context) {
		return doWalk(input, context);
	}

	/**
	 * Walk the graph from the resume state of the context, without input.
	 * @param context the context of the walk, not reusable
	 * @return the output of the graph
	 * @throws IllegalStateException if the {@link #MAX_ITERATIONS iteration budget} of
	 * the run is exceeded, or if the context has no resume state
	 */
	public O resume(ExecutionContext context) {
		return doWalk(null, context);
	}

	private O doWalk(@Nullable I input, ExecutionContext context) {
		Node<Object, Object> currentNode = (Node<Object, Object>) (Node) this.graph.getStartNode();
		Object currentValue;

		// Pick up state to resume from if it is available and "teleport" to it, restoring
		// the storage and the conversation owned by this level: nested contexts forking
		// or isolating theirs restore it when they pick up the resume state
		var state = context.restoreResumeState(ResumeState.class);
		if (state != null) {
			var nodeName = state.getName();
			currentNode = (Node<Object, Object>) this.graph.requireNode(nodeName);
			if (state.hasChild()) {
				// Jump to that node, which walks a nested graph or runs a sub agent,
				// without input value (we don't need nor can provide one). As soon as
				// the nested graph or agent starts, it picks up the child resume state,
				// now pending on the context, and teleports again, one nesting level
				// deeper, until the innermost graph or agent resumes.
				currentValue = IRRELEVANT_VALUE;
			}
			else {
				JsonMapper jsonMapper = context.getJsonMapper();
				currentValue = jsonMapper.treeToValue(((NodeResumeState) state).getSerializedNodeOutput(),
						jsonMapper.constructType(currentNode.getOutputType().getType()));
				Assert.notNull(currentValue, "reconstructed node output cannot be null");
			}
		}
		else {
			// Only resume(ExecutionContext) walks without input
			Assert.state(input != null, "The graph has no resume state to resume from");
			currentValue = input;
		}

		while (true) {
			if (currentValue != IRRELEVANT_VALUE) {
				// currentValue == IRRELEVANT_VALUE iff we restored state to a nested
				// graph or agent node: we don't need the input of the whole nested graph
				// or agent, since the teleport above ultimately jumps to the correct
				// subnode (where the recorded output is used as the currentValue)
				Edge<Object, ?> edge = currentNode.resolveOutgoingEdge(currentValue);

				currentNode = (Node<Object, Object>) edge.getDestination();
				currentValue = edge.getTransformer().apply(currentValue);
			}

			if (currentNode == this.graph.getEndNode()) {
				break;
			}

			// A nested graph or agent node re-entered to resume inside it was already
			// counted before the checkpoint restored with the storage of the contexts
			boolean counted = (currentValue == IRRELEVANT_VALUE);
			String path = context.getPath();
			context.getPipeline().publish(new NodeStartedEvent(path, currentNode.getName(), currentValue));
			try {
				currentValue = context.getPipeline().intercept(NodeInterceptor.class, (node, val, ctx) -> {
					if (!counted) {
						countIteration(ctx);
					}
					return node.execute(val, ctx);
				}).proceed(currentNode, currentValue, context);
			}
			catch (RuntimeException ex) {
				context.getPipeline().publish(new NodeFailedEvent(path, currentNode.getName(), currentValue, ex));
				throw ex;
			}
			context.getPipeline().publish(new NodeCompletedEvent(path, currentNode.getName(), currentValue));

		}

		return (O) currentValue;
	}

	/**
	 * Count a node execution against the iteration budget of each agent it runs in,
	 * before the node executes. The count of an agent is shared by all the graphs it
	 * walks, sub agents included, and kept in the storage of its root or nested context,
	 * so that it is restored when the run is resumed.
	 * @param context the context of the node to execute
	 * @throws IllegalStateException if an agent the node runs in already executed as many
	 * nodes as its {@link #MAX_ITERATIONS}, in which case the node is not executed
	 */
	public static void countIteration(ExecutionContext context) {
		for (ExecutionContext current = context; current != null; current = current.getParent()) {
			// Only the root context and nested contexts, one per agent, hold a count: a
			// child context, like the one of a subgraph, is part of the agent of its
			// parent
			if (current.getParent() == null || current.isNested()) {
				int maxIterations = maxIterations(current);
				current.getStorage().update(ITERATION_KEY, 0, count -> {
					if (count >= maxIterations) {
						throw new IllegalStateException("Graph exceeded max iteration: " + maxIterations);
					}
					return count + 1;
				});
			}
		}
	}

	private static int maxIterations(ExecutionContext context) {
		Integer attribute = context.getAttribute(MAX_ITERATIONS);
		return (attribute != null) ? attribute : DEFAULT_MAX_ITERATIONS;
	}

}
