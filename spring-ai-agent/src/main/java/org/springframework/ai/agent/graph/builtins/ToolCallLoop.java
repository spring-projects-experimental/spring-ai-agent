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
import java.util.function.Function;
import java.util.function.Predicate;

import org.jspecify.annotations.Nullable;
import tools.jackson.databind.json.JsonMapper;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.ModelExecutionContext;
import org.springframework.ai.agent.graph.GraphWalker;
import org.springframework.ai.agent.model.StructuredResponse;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.graph.Graph;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.util.Assert;

/**
 * Built-in {@link Graph graph} that sends its input to the model, executes the requested
 * tool calls and sends back the results until the model answers without tool calls. It
 * uses the model and tools of the agent it runs in, which must be configured with a
 * model. It is used as the graph of an agent or nested in it with
 * {@link AgentNodes#subgraph(String, Graph)}.
 *
 * <p>
 * {@link #create()} and {@link #create(Class)} create the loop for a {@code String}
 * input, and {@link #builder()} for any input and output types.
 *
 * <p>
 * The edge from the start node creates the text of the user message from the input, sent
 * by the {@value #SEND_INPUT} node. The {@value #EXECUTE_TOOL} node executes the tool
 * calls and the {@value #SEND_TOOL_RESULT} node sends their results back. The graph
 * answers with the final answer of the model, converted to the output type, each model
 * call asking for a structured answer of that type unless it is {@code String}.
 *
 * <p>
 * Without an input mapper, a {@code String} input is sent as is, and any other input
 * serialized as JSON with {@link JsonMapper#shared() the shared Jackson mapper}. The
 * input being data, the instructions of the agent must describe the task, which suits the
 * graph of a single-task agent, used in a larger workflow with
 * {@link AgentNodes#subAgent(String, Agent) subAgent(..)}:
 *
 * <pre class="code">
 * Agent&lt;Trip, Forecast&gt; forecaster = ModelGraphAgent
 *     .builder(ToolCallLoop.builder().inputType(Trip.class).outputType(Forecast.class).build(), chatModel)
 *     .instructions("Forecast the weather for each day of the trip given as JSON")
 *     .build();
 * </pre>
 * <p>
 * Nested with {@link AgentNodes#subgraph(String, Graph) subgraph(..)}, the graph shares
 * the instructions of the enclosing agent, which describe its whole task: prefer then an
 * input mapper describing the task of the step:
 *
 * <pre class="code">
 * Graph&lt;Trip, Forecast&gt; forecast = ToolCallLoop.builder()
 *     .inputType(Trip.class, trip -&gt; "Forecast the weather in " + trip.city())
 *     .outputType(Forecast.class)
 *     .build();
 * </pre>
 * <p>
 * The loop fails when it exceeds the {@link GraphWalker#MAX_ITERATIONS iteration budget}
 * of the run, unless {@link Builder#wrapUp(String) wrap-up} is enabled.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 * @see ModelExecutionContext#callStructured(Message, ParameterizedTypeReference)
 */
public final class ToolCallLoop {

	/**
	 * The name of the node sending the input to the model.
	 */
	public static final String SEND_INPUT = "nodeSendInput";

	/**
	 * The name of the node executing the tool calls requested by the model.
	 */
	public static final String EXECUTE_TOOL = "nodeExecuteTool";

	/**
	 * The name of the node sending the results of the tool calls to the model.
	 */
	public static final String SEND_TOOL_RESULT = "nodeSendToolResult";

	private static final ParameterizedTypeReference<String> STRING_TYPE = ParameterizedTypeReference
		.forType(String.class);

	private ToolCallLoop() {
	}

	/**
	 * Create a tool call loop with {@code String} input and output.
	 */
	public static Graph<String, String> create() {
		return builder().build();
	}

	/**
	 * Create a tool call loop with {@code String} input, answering with an instance of
	 * the given type, each model call asking for a structured answer of that type, unless
	 * it is {@code String}.
	 * @see Builder#outputType(ParameterizedTypeReference)
	 */
	public static <O> Graph<String, O> create(Class<O> outputType) {
		return builder().outputType(outputType).build();
	}

	/**
	 * Create a builder with {@code String} input and output.
	 */
	public static Builder<String, String> builder() {
		return new Builder<>(STRING_TYPE, Function.identity(), STRING_TYPE, null);
	}

	private static String defaultInputMapper(Object input) {
		return (input instanceof String text ? text : JsonMapper.shared().writeValueAsString(input));
	}

	/**
	 * The tool results, followed by the wrap-up instruction when the iteration budget
	 * left cannot fit another tool round, made of two node executions.
	 */
	private static Message toolResults(ToolResponseMessage results, ModelExecutionContext context,
			@Nullable String wrapUpInstruction) {
		if (wrapUpInstruction == null || GraphWalker.remainingIterations(context) >= 2) {
			return results;
		}
		context.getConversation().appendMessages(context, List.of(results));
		return new UserMessage(wrapUpInstruction);
	}

	private static String textOf(AssistantMessage assistantMessage) {
		String text = assistantMessage.getText();
		return (text != null ? text : "");
	}

	/**
	 * Builder for the tool call loop graph. Changing the input or output type returns a
	 * new builder, preserving the other settings.
	 *
	 * @param <I> the input type of the graph
	 * @param <O> the output type of the graph
	 */
	public static final class Builder<I, O> {

		private final ParameterizedTypeReference<I> inputType;

		private final Function<I, String> inputMapper;

		private final ParameterizedTypeReference<O> outputType;

		private final @Nullable String wrapUpInstruction;

		private Builder(ParameterizedTypeReference<I> inputType, Function<I, String> inputMapper,
				ParameterizedTypeReference<O> outputType, @Nullable String wrapUpInstruction) {
			this.inputType = inputType;
			this.inputMapper = inputMapper;
			this.outputType = outputType;
			this.wrapUpInstruction = wrapUpInstruction;
		}

		/**
		 * Variant of {@link #inputType(ParameterizedTypeReference)} with a {@code Class}
		 * type.
		 */
		public <I2> Builder<I2, O> inputType(Class<I2> inputType) {
			Assert.notNull(inputType, "inputType must not be null");
			return inputType(ParameterizedTypeReference.forType(inputType));
		}

		/**
		 * Take an input of the given type, a {@code String} being sent as is, and any
		 * other input serialized as JSON, the instructions of the agent describing what
		 * to do with it.
		 */
		public <I2> Builder<I2, O> inputType(ParameterizedTypeReference<I2> inputType) {
			return inputType(inputType, ToolCallLoop::defaultInputMapper);
		}

		/**
		 * Variant of {@link #inputType(ParameterizedTypeReference, Function)} with a
		 * {@code Class} type.
		 */
		public <I2> Builder<I2, O> inputType(Class<I2> inputType, Function<I2, String> inputMapper) {
			Assert.notNull(inputType, "inputType must not be null");
			return inputType(ParameterizedTypeReference.forType(inputType), inputMapper);
		}

		/**
		 * Take an input of the given type, the user message being the text created by
		 * {@code inputMapper} from the input.
		 * @param inputType the input type of the graph
		 * @param inputMapper the function creating the text of the user message from the
		 * input
		 */
		public <I2> Builder<I2, O> inputType(ParameterizedTypeReference<I2> inputType,
				Function<I2, String> inputMapper) {
			Assert.notNull(inputType, "inputType must not be null");
			Assert.notNull(inputMapper, "inputMapper must not be null");
			return new Builder<>(inputType, inputMapper, this.outputType, this.wrapUpInstruction);
		}

		/**
		 * Variant of {@link #outputType(ParameterizedTypeReference)} with a {@code Class}
		 * type.
		 */
		public <O2> Builder<I, O2> outputType(Class<O2> outputType) {
			Assert.notNull(outputType, "outputType must not be null");
			return outputType(ParameterizedTypeReference.forType(outputType));
		}

		/**
		 * Answer with an instance of the given type, each model call asking for a
		 * structured answer of that type, unless it is {@code String}.
		 */
		public <O2> Builder<I, O2> outputType(ParameterizedTypeReference<O2> outputType) {
			Assert.notNull(outputType, "outputType must not be null");
			return new Builder<>(this.inputType, this.inputMapper, outputType, this.wrapUpInstruction);
		}

		/**
		 * Ask the model to answer now, with the given instruction sent after the tool
		 * results, when the {@link GraphWalker#MAX_ITERATIONS iteration budget} left
		 * cannot fit another tool round, so that the loop can end with an answer rather
		 * than fail. A model asking for tools anyway still fails the run.
		 * @param instruction the instruction asking the model to answer now
		 */
		public Builder<I, O> wrapUp(String instruction) {
			Assert.hasText(instruction, "instruction must not be empty");
			return new Builder<>(this.inputType, this.inputMapper, this.outputType, instruction);
		}

		/**
		 * Build the graph.
		 */
		@SuppressWarnings("unchecked")
		public Graph<I, O> build() {
			if (STRING_TYPE.equals(this.outputType)) {
				return (Graph<I, O>) buildTextLoop();
			}
			ParameterizedTypeReference<O> type = this.outputType;
			String wrapUp = this.wrapUpInstruction;
			var nodeSendInput = AgentNodes.callModelStructured(SEND_INPUT, type);
			var nodeExecuteTool = AgentNodes.executeToolCalls(EXECUTE_TOOL);
			var nodeSendToolResult = AgentNodes.builder(SEND_TOOL_RESULT)
				.inputType(ToolResponseMessage.class)
				.outputType(nodeSendInput.getOutputType())
				.actionWithModel((toolResponseMessage, ctx) -> ctx
					.callStructured(toolResults(toolResponseMessage, ctx, wrapUp), type))
				.build();

			return Graph.builder()
				.inputType(this.inputType)
				.outputType(type)
				.build(g -> g.transformingEdge(g.start, nodeSendInput, this.inputMapper)
					.edge(nodeSendInput, nodeExecuteTool, StructuredResponse::hasToolCalls,
							StructuredResponse::getToolCalls)
					.edge(nodeSendInput, g.end, Predicate.not(StructuredResponse::hasToolCalls),
							StructuredResponse::value)
					.edge(nodeExecuteTool, nodeSendToolResult)
					.edge(nodeSendToolResult, nodeExecuteTool, StructuredResponse::hasToolCalls,
							StructuredResponse::getToolCalls)
					.edge(nodeSendToolResult, g.end, Predicate.not(StructuredResponse::hasToolCalls),
							StructuredResponse::value));
		}

		private Graph<I, String> buildTextLoop() {
			var nodeSendInput = AgentNodes.callModel(SEND_INPUT);
			var nodeExecuteTool = AgentNodes.executeToolCalls(EXECUTE_TOOL);
			String wrapUp = this.wrapUpInstruction;
			var nodeSendToolResult = AgentNodes.builder(SEND_TOOL_RESULT)
				.inputType(ToolResponseMessage.class)
				.outputType(AssistantMessage.class)
				.actionWithModel((toolResponseMessage, ctx) -> ctx.call(toolResults(toolResponseMessage, ctx, wrapUp)))
				.build();

			return Graph.builder()
				.inputType(this.inputType)
				.outputType(STRING_TYPE)
				.build(g -> g.transformingEdge(g.start, nodeSendInput, this.inputMapper)
					.edge(nodeSendInput, nodeExecuteTool, AssistantMessage::hasToolCalls,
							AssistantMessage::getToolCalls)
					.edge(nodeSendInput, g.end, Predicate.not(AssistantMessage::hasToolCalls), ToolCallLoop::textOf)
					.edge(nodeExecuteTool, nodeSendToolResult)
					.edge(nodeSendToolResult, nodeExecuteTool, AssistantMessage::hasToolCalls,
							AssistantMessage::getToolCalls)
					.edge(nodeSendToolResult, g.end, Predicate.not(AssistantMessage::hasToolCalls),
							ToolCallLoop::textOf));
		}

	}

}
