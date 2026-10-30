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

package org.springframework.ai.agent.integration

import org.assertj.core.api.Assertions.assertThat
import org.junit.jupiter.api.Test
import org.springframework.ai.agent.Agent
import org.springframework.ai.agent.ScriptedChatModel
import org.springframework.ai.agent.WeatherTools
import org.springframework.ai.agent.chatclient.ChatClientAgent
import org.springframework.ai.agent.graph.GraphAgent
import org.springframework.ai.agent.graph.ModelGraphAgent
import org.springframework.ai.agent.graph.builtins.AgentNodes
import org.springframework.ai.agent.graph.builtins.inputType
import org.springframework.ai.chat.client.ChatClient
import org.springframework.ai.chat.messages.UserMessage
import org.springframework.ai.graph.Graph
import org.springframework.ai.graph.Node
import org.springframework.ai.graph.inputType

/**
 * Kotlin variant of [HelloAgentsTests]: one minimal agent per kind, from the simplest to
 * the most flexible. The chat model is a [ScriptedChatModel], so the tests run offline:
 * replace it with a real `ChatModel` to talk to an actual model.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class HelloAgentsKotlinTests {

	/**
	 * A single ChatClient call, with the ChatClient owning its tool loop and advisors.
	 */
	@Test
	fun chatClientAgent() {
		val chatModel = ScriptedChatModel().reply("Hello!")
		val agent: Agent<String, String> = ChatClientAgent.of(ChatClient.create(chatModel))

		assertThat(agent.result("Hi").output()).isEqualTo("Hello!")
	}

	/**
	 * A graph whose nodes are plain Kotlin functions, without any model nor context.
	 */
	@Test
	fun graphAgent() {
		val trim: Node<String, String> = AgentNodes.builder("trim")
			.inputType<String>()
			.outputType<String>()
			.action { it.trim() }
			.build()
		val length: Node<String, Int> = AgentNodes.builder("length")
			.inputType<String>()
			.outputType<Int>()
			.action { it.length }
			.build()
		val graph: Graph<String, Int> = Graph.builder()
			.inputType<String>()
			.outputType<Int>()
			.build { g -> g.edge(g.start, trim).edge(trim, length).edge(length, g.end) }

		val agent: Agent<String, Int> = GraphAgent.builder(graph).build()

		assertThat(agent.result("  hello  ").output()).isEqualTo(5)
	}

	/**
	 * A graph whose node drives the model and the tools by hand, through the high level
	 * operations of [org.springframework.ai.agent.ModelExecutionContext]. The model
	 * and tools are provided to the agent builder, and the graph owns the tool loop.
	 */
	@Test
	fun graphAgentWithModel() {
		val chatModel = ScriptedChatModel().replyWithToolCall("getWeather", """{"city":"Paris"}""")
			.reply("Sunny in Paris")
		val weatherTools = WeatherTools()

		val ask: Node<String, String> = AgentNodes.builder("ask")
			.inputType<String>()
			.outputType<String>()
			.actionWithModel { question, ctx ->
				var reply = ctx.call(UserMessage(question))
				if (reply.hasToolCalls()) {
					val toolResults = ctx.executeToolCalls(reply.toolCalls)
					reply = ctx.call(toolResults)
				}
				requireNotNull(reply.text)
			}
			.build()
		val graph: Graph<String, String> = Graph.sequence(ask).build()

		val agent: Agent<String, String> = ModelGraphAgent.builder(graph, chatModel).tools(weatherTools).build()

		assertThat(agent.result("Weather in Paris?").output()).isEqualTo("Sunny in Paris")
		assertThat(weatherTools.invocations).hasValue(1)
	}

}
