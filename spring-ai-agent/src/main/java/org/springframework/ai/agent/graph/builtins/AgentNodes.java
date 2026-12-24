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

package org.springframework.ai.agent.graph.builtins;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import java.util.function.BiFunction;
import java.util.function.Function;

import org.jspecify.annotations.Nullable;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ExecutionContextPropagation;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.ModelExecutionContext;
import org.springframework.ai.agent.ParallelExecution;
import org.springframework.ai.agent.ParallelExecution.Branch;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.SelectionPolicy;
import org.springframework.ai.agent.graph.GraphWalker;
import org.springframework.ai.agent.model.StructuredResponse;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.AssistantMessage.ToolCall;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.core.ResolvableType;
import org.springframework.util.Assert;

/**
 * Factory methods for common agent graph nodes.
 *
 * <p>
 * Model operations require a {@link ModelExecutionContext} supplied by a
 * {@link org.springframework.ai.agent.graph.ModelGraphAgent}. Other nodes work with a
 * plain {@link ExecutionContext}.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 * @see #subAgent(String, Agent, ExecutionContextPropagation)
 * @see #subgraph(String, Graph)
 * @see #parallel(String, List, SelectionPolicy)
 * @see ToolCallLoop
 */
public final class AgentNodes {

	private AgentNodes() {
	}

	/**
	 * Start building a node with the given name, like {@link Node#builder(String)}, with
	 * additional {@code action} shortcuts for the contexts provided by agents: see
	 * {@link PartialBuilderWithOutputType#action(BiFunction)} and
	 * {@link PartialBuilderWithOutputType#actionWithModel(BiFunction)}.
	 */
	public static PartialBuilder builder(String name) {
		return new PartialBuilder(name);
	}

	/**
	 * Create a node that calls the model with its input as a user message.
	 * @see ModelExecutionContext#call(Message)
	 */
	public static Node<String, AssistantMessage> callModel(String name) {
		return builder(name).inputType(String.class)
			.outputType(AssistantMessage.class)
			.actionWithModel((input, ctx) -> ctx.call(new UserMessage(input)))
			.build();
	}

	/**
	 * Variant of {@link #callModelStructured(String, ParameterizedTypeReference)} with a
	 * {@code Class} type.
	 */
	public static <T> Node<String, StructuredResponse<T>> callModelStructured(String name, Class<T> outputType) {
		return callModelStructured(name, ParameterizedTypeReference.forType(outputType));
	}

	/**
	 * Variant of {@link #callModel(String)} asking the model for a structured answer of
	 * the given type, returned as a {@link StructuredResponse}.
	 * @see ModelExecutionContext#callStructured(Message, ParameterizedTypeReference)
	 */
	public static <T> Node<String, StructuredResponse<T>> callModelStructured(String name,
			ParameterizedTypeReference<T> outputType) {
		ParameterizedTypeReference<StructuredResponse<T>> type = ParameterizedTypeReference
			.forType(ResolvableType.forClassWithGenerics(StructuredResponse.class, ResolvableType.forType(outputType))
				.getType());
		return builder(name).inputType(String.class)
			.outputType(type)
			.actionWithModel((input, ctx) -> ctx.callStructured(new UserMessage(input), outputType))
			.build();
	}

	/**
	 * Create a node that executes tool calls and returns their results as a
	 * {@link ToolResponseMessage}.
	 * @see ModelExecutionContext#executeToolCalls(List)
	 */
	public static Node<List<ToolCall>, ToolResponseMessage> executeToolCalls(String name) {
		return builder(name).inputType(new ParameterizedTypeReference<List<ToolCall>>() {
		})
			.outputType(ToolResponseMessage.class)
			.actionWithModel((toolCalls, ctx) -> ctx.executeToolCalls(toolCalls))
			.build();
	}

	/**
	 * Create a node that sends tool results to the model and returns its reply, unless
	 * they are returned directly, the reply being then the result of the first tool call.
	 * @see ModelExecutionContext#call(Message)
	 */
	public static Node<ToolResponseMessage, AssistantMessage> sendToolResults(String name) {
		return builder(name).inputType(ToolResponseMessage.class)
			.outputType(AssistantMessage.class)
			.actionWithModel((toolResponseMessage, ctx) -> ctx.call(toolResponseMessage))
			.build();
	}

	/**
	 * Variant of {@link #subAgent(String, Agent, ExecutionContextPropagation)} with the
	 * default {@link ExecutionContextPropagation#DELEGATED} propagation.
	 */
	public static <I, O> Node<I, O> subAgent(String name, Agent<I, O> agent) {
		return subAgent(name, agent, ExecutionContextPropagation.DELEGATED);
	}

	/**
	 * Create a node that runs the given agent as a subagent, on a context nested in the
	 * one of the node and derived from it with the specified propagation.
	 * <p>
	 * The subagent supplies its own model, tools and instructions. The node uses the
	 * agent's input and output types and requires only an {@link ExecutionContext}.
	 * @see Agent#nestedResult(Object, ExecutionContext, String,
	 * ExecutionContextPropagation)
	 * @see #subgraph(String, Graph)
	 */
	public static <I, O> Node<I, O> subAgent(String name, Agent<I, O> agent, ExecutionContextPropagation propagation) {
		return builder(name).inputType(agent.getInputType())
			.outputType(agent.getOutputType())
			.action((input, ctx) -> agent.nestedResult(input, ctx, name, propagation).output())
			.build();
	}

	/**
	 * Create a node that walks a subgraph, a fragment of the same agent, on a
	 * {@link ExecutionContext#nested(String) nested context}.
	 * <p>
	 * The subgraph shares the agent's model, tools, instructions, conversation, and
	 * features. Its nodes determine the required {@link Graph#getContextType() context
	 * type}.
	 * @param name the name of the node, also appended to the path of the nested context
	 * @param graph the graph to walk
	 * @see #subAgent(String, Agent, ExecutionContextPropagation)
	 * @see ToolCallLoop
	 */
	public static <I, O> Node<I, O> subgraph(String name, Graph<I, O> graph) {
		GraphWalker<I, O> walker = new GraphWalker<>(graph);
		return builder(name).inputType(graph.getInputType()).outputType(graph.getOutputType()).action((input, ctx) -> {
			ExecutionContext nested = ctx.nested(name);
			nested.setInputValue(input);
			return walker.walk(input, nested);
		}).requireContext(graph.getContextType()).build();
	}

	/**
	 * Variant of
	 * {@link #parallel(String, List, SelectionPolicy, ExecutionContextPropagation)} with
	 * {@link ExecutionContextPropagation#FORKED forked} conversations.
	 */
	public static <I, O> Node<I, List<O>> parallel(String name, List<? extends Node<I, O>> nodes,
			SelectionPolicy<O> policy) {
		return parallel(name, nodes, policy, ExecutionContextPropagation.FORKED);
	}

	/**
	 * Create a node executing the given nodes concurrently with its input, until the
	 * given policy selects some of them, and returning the outputs of the selected ones
	 * in declaration order, the other ones being cancelled, like all the reviews of a
	 * code change, the fastest of several models, or the answers received within a
	 * timeout.
	 * <p>
	 * Each node runs as a branch on a context named {@code name[node]}, with a
	 * conversation derived by the propagation, never merged back. A branch walks a graph
	 * made of its node only, so the node goes through the
	 * {@link org.springframework.ai.agent.graph.NodeInterceptor}s, publishes its events
	 * and counts against the {@link GraphWalker#MAX_ITERATIONS iteration budget}. Branch
	 * nodes, like subgraphs or subagents, must be thread-safe. See
	 * {@link ParallelExecution} for threads, failures and cancellation.
	 * <p>
	 * Parallel nodes are atomic for durability: they are executed again as a whole on
	 * resume, so at most one branch should {@link #interrupt interrupt} the run.
	 * @param name the name of the node, prefixing the names of the branch contexts
	 * @param nodes the nodes, with unique names and the same output type
	 * @param policy selects the nodes, and decides when to stop waiting for the other
	 * ones
	 * @param propagation derives the conversation of each branch, not delegating, see
	 * {@link ParallelExecution#execute}
	 * @throws IllegalArgumentException if there are no nodes, if their names are not
	 * unique, or if their output types differ
	 */
	public static <I, O> Node<I, List<O>> parallel(String name, List<? extends Node<I, O>> nodes,
			SelectionPolicy<O> policy, ExecutionContextPropagation propagation) {
		Assert.notEmpty(nodes, () -> "Parallel node '" + name + "' requires at least one node");
		ParameterizedTypeReference<O> outputType = nodes.get(0).getOutputType();
		for (Node<I, O> node : nodes) {
			Assert.isTrue(node.getOutputType().getType().equals(outputType.getType()),
					() -> "Parallel node '" + name + "' has nodes with different output types, " + outputType + " and "
							+ node.getOutputType() + ": use a combiner and an output type to join them");
		}
		ParameterizedTypeReference<List<O>> listType = ParameterizedTypeReference
			.forType(ResolvableType.forClassWithGenerics(List.class, ResolvableType.forType(outputType)).getType());
		return parallel(name, nodes, policy, propagation, outputs -> outputs.stream().filter(Objects::nonNull).toList(),
				listType);
	}

	/**
	 * Variant of
	 * {@link #parallel(String, List, SelectionPolicy, ExecutionContextPropagation, Function, ParameterizedTypeReference)}
	 * with {@link ExecutionContextPropagation#FORKED forked} conversations and a
	 * {@code Class} output type.
	 */
	public static <I, O, R> Node<I, R> parallel(String name, List<? extends Node<I, ? extends O>> nodes,
			SelectionPolicy<O> policy, Function<List<@Nullable O>, ? extends R> combiner, Class<R> outputType) {
		return parallel(name, nodes, policy, ExecutionContextPropagation.FORKED, combiner,
				ParameterizedTypeReference.forType(outputType));
	}

	/**
	 * Variant of
	 * {@link #parallel(String, List, SelectionPolicy, ExecutionContextPropagation, Function, ParameterizedTypeReference)}
	 * with {@link ExecutionContextPropagation#FORKED forked} conversations.
	 */
	public static <I, O, R> Node<I, R> parallel(String name, List<? extends Node<I, ? extends O>> nodes,
			SelectionPolicy<O> policy, Function<List<@Nullable O>, ? extends R> combiner,
			ParameterizedTypeReference<R> outputType) {
		return parallel(name, nodes, policy, ExecutionContextPropagation.FORKED, combiner, outputType);
	}

	/**
	 * Create a node executing the given nodes concurrently with its input, until the
	 * given policy selects some of them, then combining the outputs of the selected ones,
	 * like a majority vote, or a plan made of the outputs of nodes of different types.
	 * The combiner receives one output per node, in declaration order, {@code null} for
	 * the nodes not selected, so that the output of a given node is at its index. See
	 * {@link #parallel(String, List, SelectionPolicy, ExecutionContextPropagation)}.
	 * @param name the name of the node, prefixing the names of the branch contexts
	 * @param nodes the nodes, with unique names
	 * @param policy selects the nodes, and decides when to stop waiting for the other
	 * ones
	 * @param propagation derives the conversation of each branch, not delegating, see
	 * {@link ParallelExecution#execute}
	 * @param combiner combines the outputs of the nodes, in declaration order,
	 * {@code null} for the nodes not selected
	 * @param outputType the combined output type, to restore it on resume
	 * @throws IllegalArgumentException if there are no nodes, or if their names are not
	 * unique
	 */
	public static <I, O, R> Node<I, R> parallel(String name, List<? extends Node<I, ? extends O>> nodes,
			SelectionPolicy<O> policy, ExecutionContextPropagation propagation,
			Function<List<@Nullable O>, ? extends R> combiner, ParameterizedTypeReference<R> outputType) {
		Assert.notEmpty(nodes, () -> "Parallel node '" + name + "' requires at least one node");
		Set<String> names = new HashSet<>();
		List<Function<I, Branch<O>>> branches = new ArrayList<>(nodes.size());
		for (Node<I, ? extends O> node : nodes) {
			Assert.isTrue(names.add(node.getName()), () -> "Parallel node '" + name + "' has several nodes named '"
					+ node.getName() + "': the names of the nodes of a parallel node must be unique");
			// Rather than executing the node directly, walk a graph made of it only, so
			// that, like any node of a graph, it goes through the node interceptors,
			// publishes its node events and counts against the iteration budget
			GraphWalker<I, ? extends O> walker = new GraphWalker<>(Graph.sequence(node).build());
			branches.add(input -> new Branch<>(node.getName(), context -> walker.walk(input, context)));
		}
		Node.Builder<I, R> builder = builder(name).inputType(nodes.get(0).getInputType())
			.outputType(outputType)
			.action((input, ctx) -> combiner.apply(ParallelExecution.execute(ctx, name,
					branches.stream().map(branch -> branch.apply(input)).toList(), policy, propagation)));
		// Like a subgraph, requires the contexts its nodes need
		nodes.forEach(node -> builder.requireContext(node.getContextType()));
		return builder.build();
	}

	/**
	 * Create a pass-through node that contributes a message derived from its input.
	 */
	public static <T> Node<T, T> contributeMessage(String name, Class<T> type, Function<T, Message> messageFactory) {
		return builder(name).inputType(type).outputType(type).action((input, ctx) -> {
			ctx.getConversation().appendMessages(ctx, List.of(messageFactory.apply(input)));
			return input;
		}).build();
	}

	/**
	 * Variant of
	 * {@link #interrupt(String, ParameterizedTypeReference, ParameterizedTypeReference, Function)}
	 * with {@code Class} types.
	 */
	public static <I, O> Node<I, O> interrupt(String name, Class<I> inputType, Class<O> resumeType, Function<I, ?> fn) {
		return interrupt(name, ParameterizedTypeReference.forType(inputType),
				ParameterizedTypeReference.forType(resumeType), fn);
	}

	/**
	 * Create a node that interrupts the run with a payload derived from its input.
	 * <p>
	 * On resume, execute this node again and return the supplied value. Resuming requires
	 * a checkpoint saved before this node, so it cannot be the first node of the run.
	 * @see InteractionRequiredException
	 * @see Agent#resumeResult(RunIdentification, Object)
	 */
	public static <I, O> Node<I, O> interrupt(String name, ParameterizedTypeReference<I> inputType,
			ParameterizedTypeReference<O> resumeType, Function<I, ?> fn) {
		return builder(name).inputType(inputType).outputType(resumeType).action((input, ctx) -> {
			// Are we resuming from a previous interruption?
			O resumeResult = ctx.consumeResumeValue(resumeType);
			if (resumeResult != null) {
				return resumeResult;
			}
			else {
				// First time going through this node: break execution
				throw new InteractionRequiredException(fn.apply(input), ctx.getRunId(), ctx.getPath() + name);
			}
		}).build();
	}

	/**
	 * First stage of the context-aware node builder.
	 */
	public static class PartialBuilder extends Node.PartialBuilder {

		protected PartialBuilder(String name) {
			super(name);
		}

		@Override
		public <I> PartialBuilderWithInputType<I> inputType(Class<I> clazz) {
			return this.inputType(ParameterizedTypeReference.forType(clazz));
		}

		@Override
		public <I> PartialBuilderWithInputType<I> inputType(ParameterizedTypeReference<I> type) {
			return new PartialBuilderWithInputType<>(getName(), type);
		}

	}

	/**
	 * Second stage of the context-aware node builder.
	 */
	public static class PartialBuilderWithInputType<I> extends Node.PartialBuilderWithInputType<I> {

		protected PartialBuilderWithInputType(String name, ParameterizedTypeReference<I> inputType) {
			super(name, inputType);
		}

		@Override
		public <O> PartialBuilderWithOutputType<I, O> outputType(Class<O> clazz) {
			return this.outputType(ParameterizedTypeReference.forType(clazz));
		}

		@Override
		public <O> PartialBuilderWithOutputType<I, O> outputType(ParameterizedTypeReference<O> type) {
			return new PartialBuilderWithOutputType<>(getName(), getInputType(), type);
		}

	}

	/**
	 * Last stage of the context-aware node builder, with {@code action} shortcuts for
	 * {@link ExecutionContext} and {@link ModelExecutionContext}. The inherited
	 * {@link #action(Function)} and {@link #action(Class, BiFunction)} remain available.
	 */
	public static class PartialBuilderWithOutputType<I, O> extends Node.PartialBuilderWithOutputType<I, O> {

		protected PartialBuilderWithOutputType(String name, ParameterizedTypeReference<I> inputType,
				ParameterizedTypeReference<O> outputType) {
			super(name, inputType, outputType);
		}

		/**
		 * An action that needs an {@link ExecutionContext}, provided by any agent.
		 */
		public Node.Builder<I, O> action(BiFunction<I, ExecutionContext, O> action) {
			return action(ExecutionContext.class, action);
		}

		/**
		 * An action that needs a {@link ModelExecutionContext}: the node can only be used
		 * in graphs run by a {@link org.springframework.ai.agent.graph.ModelGraphAgent}.
		 */
		public Node.Builder<I, O> actionWithModel(BiFunction<I, ModelExecutionContext, O> action) {
			return action(ModelExecutionContext.class, action);
		}

	}

}
