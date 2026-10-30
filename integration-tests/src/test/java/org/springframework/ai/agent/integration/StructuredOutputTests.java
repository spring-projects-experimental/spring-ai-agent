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

package org.springframework.ai.agent.integration;

import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.ScriptedChatModel;
import org.springframework.ai.agent.WeatherTools;
import org.springframework.ai.agent.chatclient.ChatClientAgent;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.graph.builtins.AgentGraphs;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.agent.model.StructuredResponse;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;
import org.springframework.ai.model.tool.ToolCallingChatOptions;
import org.springframework.core.ParameterizedTypeReference;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * Structured output: an agent or a node answering with a record rather than a
 * {@code String}. The format instructions of the type are sent to the model with the
 * instructions, without being stored in the conversation, and the answer is converted.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class StructuredOutputTests {

	/**
	 * A node asking for a structured answer.
	 */
	@Test
	void structuredNode() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("{\"city\":\"Paris\",\"sunny\":true}");
		List<Message> conversation = new ArrayList<>();
		Node<String, StructuredResponse<Forecast>> forecast = AgentNodes.callModelStructured("forecast",
				Forecast.class);
		Node<StructuredResponse<Forecast>, Forecast> record = AgentNodes.builder("record")
			.inputType(new ParameterizedTypeReference<StructuredResponse<Forecast>>() {
			})
			.outputType(Forecast.class)
			.action((response, ctx) -> {
				conversation.addAll(ctx.getConversation().getMessages());
				return response.value();
			})
			.build();
		Graph<String, Forecast> graph = Graph.sequence(forecast).then(record).build();
		Agent<String, Forecast> agent = ModelGraphAgent.builder(graph, chatModel)
			.tools(new WeatherTools())
			.instructions("You are a weather assistant")
			.build();

		assertThat(agent.result("Forecast for Paris?").output()).isEqualTo(new Forecast("Paris", true));
		Prompt prompt = chatModel.lastPrompt();
		assertThat(((ToolCallingChatOptions) prompt.getOptions()).getToolCallbacks()).hasSize(1);
		assertThat(prompt.getSystemMessage().getText()).startsWith("You are a weather assistant")
			.contains("JSON Schema");
		// The format instructions are not stored in the conversation, the answer is
		assertThat(conversation).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT);
	}

	/**
	 * A model-aware agent running the tool call loop, whose final answer is converted.
	 */
	@Test
	void structuredModelAgent() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("{\"city\":\"Paris\",\"sunny\":true}");
		WeatherTools weatherTools = new WeatherTools();
		Agent<String, Forecast> agent = ModelGraphAgent.builder(AgentGraphs.toolCallLoop(Forecast.class), chatModel)
			.tools(weatherTools)
			.instructions("You are a weather assistant")
			.build();

		assertThat(agent.result("Forecast for Paris?").output()).isEqualTo(new Forecast("Paris", true));
		assertThat(weatherTools.invocations).hasValue(1);
		assertThat(agent.getOutputType().getType()).isEqualTo(Forecast.class);
		// Each model call gets the instructions of the agent followed by the format
		// instructions
		assertThat(chatModel.getPrompts()).hasSize(2)
			.allSatisfy(
					prompt -> assertThat(prompt.getSystemMessage().getText()).startsWith("You are a weather assistant")
						.contains("JSON Schema"));
	}

	/**
	 * A {@link ChatClientAgent} taking a {@code String} and answering with a record,
	 * converted by the client structured output support.
	 */
	@Test
	void structuredChatClientAgent() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("{\"city\":\"Paris\",\"sunny\":true}");
		Agent<String, Forecast> agent = ChatClientAgent.of(ChatClient.create(chatModel), Forecast.class);

		assertThat(agent.result("Forecast for Paris?").output()).isEqualTo(new Forecast("Paris", true));
		assertThat(chatModel.lastPrompt().getUserMessage().getText()).startsWith("Forecast for Paris?");
	}

	record Forecast(String city, boolean sunny) {
	}

}
