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
import tools.jackson.databind.json.JsonMapper;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.AgentRunResult;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ExecutionContextPropagation;
import org.springframework.ai.chat.model.ToolContext;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.definition.ToolDefinition;
import org.springframework.ai.util.json.schema.JsonSchemaGenerator;
import org.springframework.util.Assert;

/**
 * Adapters exposing {@link Agent agents} as tools, so that the model of a parent agent
 * decides when to delegate to them (agent-as-tool composition), unlike
 * {@link org.springframework.ai.agent.graph.builtins.AgentNodes#agent(String, Agent, ExecutionContextPropagation)
 * AgentNodes.agent(..)}, where the graph decides.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
public final class AgentTools {

	private AgentTools() {
	}

	/**
	 * Expose {@code agent} as a {@link ToolCallback}, to register on another agent like
	 * any other tool.
	 * <ul>
	 * <li>The tool takes its name and description from the {@link Agent#getName() name}
	 * and {@link Agent#getDescription() description} of the agent, and its input schema
	 * is generated from {@code inputType}, records being recommended.</li>
	 * <li>A call deserializes the JSON arguments to {@code I}, runs the agent and returns
	 * its output serialized as JSON.</li>
	 * <li>When the tool context holds an {@link ExecutionContext} (see
	 * {@link ExecutionContext#from(java.util.Map)}), as with the tools of a
	 * {@link org.springframework.ai.agent.ModelExecutionContext} or of a
	 * {@link org.springframework.ai.agent.chatclient.ChatClientAgent}, the agent
	 * {@link Agent#nestedResult(Object, ExecutionContext, String, ExecutionContextPropagation)
	 * runs nested} in it, named after the tool, with an
	 * {@link ExecutionContextPropagation#ISOLATED isolated} conversation: it only knows
	 * what the model passes as arguments, the features of the calling agent observe it,
	 * and it inherits its attributes. Otherwise, the agent runs as a top-level agent, in
	 * a separate run of its own, with its {@link org.springframework.ai.agent.RunHook run
	 * hooks} and events.</li>
	 * </ul>
	 * @throws IllegalArgumentException if the agent has no name or description
	 */
	public static <I, O> ToolCallback asToolCallback(Agent<I, O> agent, Class<I> inputType) {
		return new AgentToolCallback<>(agent, inputType);
	}

	private static final class AgentToolCallback<I, O> implements ToolCallback {

		private static final JsonMapper jsonMapper = new JsonMapper();

		private final Agent<I, O> agent;

		private final Class<I> inputType;

		private final ToolDefinition toolDefinition;

		AgentToolCallback(Agent<I, O> agent, Class<I> inputType) {
			Assert.notNull(agent, "agent must not be null");
			Assert.hasText(agent.getName(), "agent must have a name to be exposed as a tool");
			Assert.hasText(agent.getDescription(), "agent must have a description to be exposed as a tool");
			Assert.notNull(inputType, "inputType must not be null");
			this.agent = agent;
			this.inputType = inputType;
			this.toolDefinition = ToolDefinition.builder()
				.name(agent.getName())
				.description(agent.getDescription())
				.inputSchema(JsonSchemaGenerator.generateForType(inputType))
				.build();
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
			I input = jsonMapper.readValue(toolInput, this.inputType);
			ExecutionContext context = (toolContext != null ? ExecutionContext.from(toolContext.getContext()) : null);
			AgentRunResult<O> result = (context != null ? this.agent.nestedResult(input, context,
					this.toolDefinition.name(), ExecutionContextPropagation.ISOLATED) : this.agent.result(input));
			return jsonMapper.writeValueAsString(result.output());
		}

	}

}
