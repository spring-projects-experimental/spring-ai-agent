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

package org.springframework.ai.agent.tools;

import org.jspecify.annotations.Nullable;
import tools.jackson.core.JacksonException;
import tools.jackson.databind.JavaType;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;
import tools.jackson.databind.node.ObjectNode;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.AgentRunResult;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ExecutionContextPropagation;
import org.springframework.ai.chat.model.ToolContext;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.definition.ToolDefinition;
import org.springframework.ai.tool.execution.ToolExecutionException;
import org.springframework.ai.util.json.schema.JsonSchemaGenerator;
import org.springframework.util.Assert;

/**
 * Adapters for exposing agents as model-callable tools.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 * @see org.springframework.ai.agent.graph.builtins.AgentNodes#subAgent(String, Agent,
 * ExecutionContextPropagation)
 */
public final class AgentTools {

	/**
	 * The name of the property of the tool arguments holding the agent input, when its
	 * type does not map to a JSON object.
	 */
	public static final String INPUT_PROPERTY = "input";

	private AgentTools() {
	}

	/**
	 * Adapt the agent to a tool using its name and description.
	 * <p>
	 * The input schema is derived from the {@link Agent#getInputType() agent input type}.
	 * Arguments are deserialized to that type, and the output is serialized as JSON.
	 * Since models only accept tools taking a JSON object, an input type that does not
	 * map to one, like {@code String}, is the {@value #INPUT_PROPERTY} property of the
	 * arguments. Invalid arguments throw a {@link ToolExecutionException}, reported to
	 * the model as the result of the tool.
	 * <p>
	 * If the tool context contains an {@link ExecutionContext}, invoke the agent with
	 * {@link ExecutionContextPropagation#ISOLATED isolated} propagation under the tool
	 * name. Otherwise, start a separate top-level run.
	 * @throws IllegalArgumentException if the agent has no name or description
	 * @see ExecutionContext#from(java.util.Map)
	 * @see Agent#nestedResult(Object, ExecutionContext, String,
	 * ExecutionContextPropagation)
	 */
	public static <I, O> ToolCallback asToolCallback(Agent<I, O> agent) {
		return new AgentToolCallback<>(agent);
	}

	private static final class AgentToolCallback<I, O> implements ToolCallback {

		private static final JsonMapper jsonMapper = new JsonMapper();

		private final Agent<I, O> agent;

		private final JavaType inputType;

		/**
		 * Whether the input is the {@link #INPUT_PROPERTY} property of the arguments.
		 */
		private final boolean wrappedInput;

		private final ToolDefinition toolDefinition;

		AgentToolCallback(Agent<I, O> agent) {
			Assert.notNull(agent, "agent must not be null");
			Assert.hasText(agent.getName(), "agent must have a name to be exposed as a tool");
			Assert.hasText(agent.getDescription(), "agent must have a description to be exposed as a tool");
			this.agent = agent;
			this.inputType = jsonMapper.constructType(agent.getInputType().getType());
			ObjectNode schema = (ObjectNode) jsonMapper
				.readTree(JsonSchemaGenerator.generateForType(agent.getInputType().getType()));
			JsonNode schemaType = schema.get("type");
			this.wrappedInput = (schemaType == null || !"object".equals(schemaType.asString()));
			this.toolDefinition = ToolDefinition.builder()
				.name(agent.getName())
				.description(agent.getDescription())
				.inputSchema(this.wrappedInput ? wrap(schema).toString() : schema.toString())
				.build();
		}

		/**
		 * Wrap the schema of the input in the schema of an object holding it as its
		 * {@link #INPUT_PROPERTY} property.
		 */
		private static ObjectNode wrap(ObjectNode inputSchema) {
			ObjectNode schema = jsonMapper.createObjectNode();
			JsonNode schemaVersion = inputSchema.remove("$schema");
			if (schemaVersion != null) {
				schema.set("$schema", schemaVersion);
			}
			schema.put("type", "object");
			schema.putObject("properties").set(INPUT_PROPERTY, inputSchema);
			schema.putArray("required").add(INPUT_PROPERTY);
			schema.put("additionalProperties", false);
			return schema;
		}

		@Override
		public ToolDefinition getToolDefinition() {
			return this.toolDefinition;
		}

		@Override
		public String call(String toolInput) {
			return call(toolInput, null);
		}

		@Override
		public String call(String toolInput, @Nullable ToolContext toolContext) {
			I input = readInput(toolInput);
			ExecutionContext context = (toolContext != null ? ExecutionContext.from(toolContext.getContext()) : null);
			AgentRunResult<O> result = (context != null ? this.agent.nestedResult(input, context,
					this.toolDefinition.name(), ExecutionContextPropagation.ISOLATED) : this.agent.result(input));
			return jsonMapper.writeValueAsString(result.output());
		}

		/**
		 * Read the input of the agent from the tool arguments.
		 * @throws ToolExecutionException if the arguments are invalid, to report the
		 * error to the model instead of failing its call
		 */
		private I readInput(String toolInput) {
			try {
				if (!this.wrappedInput) {
					return jsonMapper.readValue(toolInput, this.inputType);
				}
				JsonNode input = jsonMapper.readTree(toolInput).get(INPUT_PROPERTY);
				Assert.isTrue(input != null, () -> "The tool arguments must have an '" + INPUT_PROPERTY + "' property");
				return jsonMapper.treeToValue(input, this.inputType);
			}
			catch (JacksonException | IllegalArgumentException ex) {
				throw new ToolExecutionException(this.toolDefinition, ex);
			}
		}

	}

}
