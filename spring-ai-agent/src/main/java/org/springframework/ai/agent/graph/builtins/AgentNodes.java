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
 * Built-in {@link Node nodes}.
 * <p>
 * Nodes that call a model need a {@link ModelExecutionContext}, so they can only be used
 * in graphs run by a {@link org.springframework.ai.agent.graph.ModelGraphAgent}. The
 * other ones fit any graph.
 * <p>
 * {@link #agent(String, Agent, ExecutionContextPropagation)} is the way to nest another
 * agent, a sub agent, whatever its implementation, in a graph, and
 * {@link #subgraph(String, Graph)} the way to split the graph of a single agent into
 * reusable fragments, keeping its model, tools and conversation.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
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
	 * A node that appends its {@code String} input to the conversation as a user message,
	 * calls the model, and returns its reply, also appended to the conversation.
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
	 * A node that executes a list of {@link ToolCall} requests and returns the results as
	 * a {@link ToolResponseMessage}.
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
	 * A node that appends tool results to the conversation, calls the model, and returns
	 * its reply, also appended to the conversation.
	 */
	public static Node<ToolResponseMessage, AssistantMessage> sendToolResults(String name) {
		return builder(name).inputType(ToolResponseMessage.class)
			.outputType(AssistantMessage.class)
			.actionWithModel((toolResponseMessage, ctx) -> ctx.call(toolResponseMessage))
			.build();
	}

	/**
	 * Variant of {@link #agent(String, Agent, ExecutionContextPropagation)} with the
	 * default {@link ExecutionContextPropagation#DELEGATED} propagation.
	 */
	public static <I, O> Node<I, O> agent(String name, Agent<I, O> agent) {
		return agent(name, agent, ExecutionContextPropagation.DELEGATED);
	}

	/**
	 * A node that
	 * {@link Agent#nestedResult(Object, ExecutionContext, String, ExecutionContextPropagation)
	 * runs} an {@link Agent} as a sub agent, nested in the graph context, the agent
	 * creating its own context derived from the graph one according to
	 * {@code propagation}: its own conversation, and the
	 * {@link ExecutionContext#getAttribute attributes} it overrides. The outer features
	 * always observe the inner run. To split the graph of the same agent instead, see
	 * {@link #subgraph(String, Graph)}.
	 * <p>
	 * The node only needs an {@link ExecutionContext}: the agent calls its own model, if
	 * any, never the one of the outer agent. The input and output types of the node are
	 * the {@link Agent#getInputType() ones} of the agent.
	 */
	public static <I, O> Node<I, O> agent(String name, Agent<I, O> agent, ExecutionContextPropagation propagation) {
		return builder(name).inputType(agent.getInputType())
			.outputType(agent.getOutputType())
			.action((input, ctx) -> agent.nestedResult(input, ctx, name, propagation).output())
			.build();
	}

	/**
	 * A node that walks {@code graph} as a subgraph, a part of the same agent, on a
	 * {@link ExecutionContext#child(String) child} of the graph context, with its own
	 * {@link ExecutionContext#getPath() path} segment.
	 * <p>
	 * This splits the graph of a single agent into reusable fragments, like
	 * {@link AgentGraphs#toolCallLoop()}, and differs from
	 * {@link #agent(String, Agent, ExecutionContextPropagation)}, which nests another
	 * agent:
	 * <ul>
	 * <li>a subgraph is the same agent: it keeps its model, tools and instructions,
	 * shares its very conversation and its attributes, and is observed by its features
	 * only, its boundaries being the {@link org.springframework.ai.agent.graph.NodeEvent
	 * node events} of this node;</li>
	 * <li>a sub agent is another agent, with its own model, if any, tools, instructions
	 * and features, and a conversation of its own, derived from the graph one according
	 * to an {@link ExecutionContextPropagation}.</li>
	 * </ul>
	 * The node needs the {@link Graph#getContextType() context} the nodes of
	 * {@code graph} need, at least an {@link ExecutionContext}.
	 * @param name the name of the node, also appended to the path of the child context
	 * @param graph the graph to walk
	 */
	public static <I, O> Node<I, O> subgraph(String name, Graph<I, O> graph) {
		GraphWalker<I, O> walker = new GraphWalker<>(graph);
		return builder(name).inputType(graph.getInputType())
			.outputType(graph.getOutputType())
			.action((input, ctx) -> walker.walk(input, ctx.child(name)))
			.requireContext(graph.getContextType())
			.build();
	}

	/**
	 * A pass-through node that appends the message created from its input to the
	 * conversation of the graph context.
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
	 * A node that interrupts the run with an {@link InteractionRequiredException} whose
	 * payload is created from its input by {@code fn}, typically a question for a human.
	 * When the run is {@link Agent#resumeResult(RunIdentification, Object) resumed}, the
	 * node returns the value to resume with, of type {@code resumeType}, instead.
	 * <p>
	 * Since the run resumes after the last node that completed, this node is the first
	 * interrupt node that runs, at any nesting depth, and it consumes the value held by
	 * the root context of the resumed run: it does not depend on the graph instance, so a
	 * run can be resumed with a graph built again, typically after a restart.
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
	 * A pass-through node that prints its input on the standard output.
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
