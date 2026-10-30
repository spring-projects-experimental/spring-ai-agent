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

import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.ModelExecutionContext;
import org.springframework.ai.agent.ScriptedChatModel;
import org.springframework.ai.agent.WeatherTools;
import org.springframework.ai.agent.chatclient.ChatClientAgent;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * One minimal agent per kind, from the simplest to the most flexible. The chat model is a
 * {@link ScriptedChatModel}, so the tests run offline: replace it with a real
 * {@code ChatModel} to talk to an actual model.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class HelloAgentsTests {

	/**
	 * A single ChatClient call, with the ChatClient owning its tool loop and advisors.
	 */
	@Test
	void chatClientAgent() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Hello!");
		Agent<String, String> agent = ChatClientAgent.of(ChatClient.create(chatModel));

		assertThat(agent.result("Hi").output()).isEqualTo("Hello!");
	}

	/**
	 * A graph whose nodes are plain Java functions, without any model nor context.
	 */
	@Test
	void graphAgent() {
		Node<String, String> trim = AgentNodes.builder("trim")
			.inputType(String.class)
			.outputType(String.class)
			.action(String::trim)
			.build();
		Node<String, Integer> length = AgentNodes.builder("length")
			.inputType(String.class)
			.outputType(Integer.class)
			.action(String::length)
			.build();
		Graph<String, Integer> graph = Graph.sequence(trim).then(length).build();

		Agent<String, Integer> agent = GraphAgent.builder(graph).build();

		assertThat(agent.result("  hello  ").output()).isEqualTo(5);
	}

	/**
	 * A graph whose node drives the model and the tools by hand, through the high level
	 * operations of {@link ModelExecutionContext}. The model and tools are provided to
	 * the agent builder, and the graph owns the tool loop.
	 */
	@Test
	void graphAgentWithModel() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		WeatherTools weatherTools = new WeatherTools();

		Node<String, String> ask = AgentNodes.builder("ask")
			.inputType(String.class)
			.outputType(String.class)
			.actionWithModel((question, ctx) -> {
				var reply = ctx.call(new UserMessage(question));
				if (reply.hasToolCalls()) {
					var toolResults = ctx.executeToolCalls(reply.getToolCalls());
					reply = ctx.call(toolResults);
				}
				return reply.getText();
			})
			.build();
		Graph<String, String> graph = Graph.sequence(ask).build();

		Agent<String, String> agent = ModelGraphAgent.builder(graph, chatModel).tools(weatherTools).build();

		assertThat(agent.result("Weather in Paris?").output()).isEqualTo("Sunny in Paris");
		assertThat(weatherTools.invocations).hasValue(1);
	}

}
