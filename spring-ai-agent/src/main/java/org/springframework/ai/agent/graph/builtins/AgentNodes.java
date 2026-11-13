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

import java.util.List;
import java.util.function.BiFunction;
import java.util.function.Function;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ExecutionContextPropagation;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.ModelExecutionContext;
import org.springframework.ai.agent.RunIdentification;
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
 * @see AgentGraphs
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
	 * Create a node that sends tool results to the model and returns its reply.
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
	 * @see AgentGraphs#toolCallLoop()
	 */
	public static <I, O> Node<I, O> subgraph(String name, Graph<I, O> graph) {
		GraphWalker<I, O> walker = new GraphWalker<>(graph);
		return builder(name).inputType(graph.getInputType())
			.outputType(graph.getOutputType())
			.action((input, ctx) -> walker.walk(input, ctx.nested(name)))
			.requireContext(graph.getContextType())
			.build();
	}

	/**
	 * Create a pass-through node that contributes a message derived from its input.
	 */
	public static <T> Node<T, T> contributeMessage(String name, Class<T> type, Function<T, Message> messageFactory) {
		return builder(name).inputType(type).outputType(type).action((input, ctx) -> {
			ctx.getConversation().appendMessages(List.of(messageFactory.apply(input)));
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
	 * On resume, execute this node again and return the supplied value of type
	 * {@code resumeType}. The value is held by the root context, so the graph can be
	 * rebuilt before resuming, including after a restart. Resuming requires a checkpoint
	 * saved before this node, so it cannot be the first node of the run.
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
	 * Create a pass-through node that prints its input to standard output.
	 */
	public static <I> Node<I, I> sout(String name, Class<I> type) {
		return builder(name).inputType(type).outputType(type).action(i -> {
			System.out.printf("Node %s: %s%n", name, i);
			return i;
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
