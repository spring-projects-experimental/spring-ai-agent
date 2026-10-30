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

package org.springframework.ai.agent;

import java.util.ArrayList;
import java.util.List;

import io.spring.streamsource.Source;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import org.springframework.ai.agent.RunEvent.RunCompletedEvent;
import org.springframework.ai.agent.chatclient.ChatClientAgent;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.graph.builtins.AgentGraphs;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.metadata.DefaultUsage;
import org.springframework.ai.chat.metadata.Usage;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;

/**
 * Tests for {@link AgentRunResult}.
 *
 * @author Sebastien Deleuze
 */
class AgentRunResultTests {

	@ParameterizedTest(name = "streamed: {0}")
	@ValueSource(booleans = { false, true })
	void resultOfAGraphAgent(boolean streamed) throws Exception {
		ScriptedChatModel chatModel = new ScriptedChatModel().usage(10, 5)
			.replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		Agent<String, String> agent = ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), chatModel)
			.tools(new WeatherTools())
			.build();
		RunIdentification runId = RunIdentification.random();

		AgentRunResult<String> result = result(agent, "Weather in Paris?", runId, streamed);

		assertThat(result.runId()).isEqualTo(runId);
		assertThat(result.output()).isEqualTo("Sunny in Paris");
		assertThat(result.messages()).map(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL, MessageType.ASSISTANT);
		assertUsage(result.usage(), 20, 10);
	}

	@ParameterizedTest(name = "streamed: {0}")
	@ValueSource(booleans = { false, true })
	void resultOfAChatClientAgentCountsEachModelRound(boolean streamed) throws Exception {
		ScriptedChatModel chatModel = new ScriptedChatModel().usage(10, 5)
			.replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(new WeatherTools()).build();
		Agent<String, String> agent = ChatClientAgent.of(chatClient);

		AgentRunResult<String> result = result(agent, "Weather in Paris?", RunIdentification.random(), streamed);

		assertThat(result.output()).isEqualTo("Sunny in Paris");
		assertThat(result.messages()).map(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL, MessageType.ASSISTANT);
		assertUsage(result.usage(), 20, 10);
	}

	@Test
	void streamedRunCompletesWithItsResult() throws Exception {
		ScriptedChatModel chatModel = new ScriptedChatModel().usage(10, 5).reply("Sunny in Paris");
		Agent<String, String> agent = ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), chatModel).build();
		List<AgentEvent> events = new ArrayList<>();

		try (AgentRun<String, String> run = agent.run("Weather in Paris?")) {
			Source<AgentEvent> source = run.events();
			while (source.receiveNext()) {
				events.add(source.next());
			}
		}

		assertThat(events).last().isInstanceOfSatisfying(RunCompletedEvent.class, completed -> {
			assertThat(completed.output()).isEqualTo("Sunny in Paris");
			assertThat(completed.result().output()).isEqualTo("Sunny in Paris");
			assertThat(completed.result().messages()).map(Message::getMessageType)
				.containsExactly(MessageType.USER, MessageType.ASSISTANT);
			assertUsage(completed.result().usage(), 10, 5);
		});
	}

	@Test
	void usageIncludesNestedAgents() {
		ScriptedChatModel chatModel = new ScriptedChatModel().usage(7, 3).reply("Sunny in Paris");
		Agent<String, String> researcher = ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), chatModel).build();
		Node<String, String> research = AgentNodes.agent("research", researcher);
		Agent<String, String> agent = GraphAgent.builder(graph(research)).build();

		AgentRunResult<String> result = agent.result("Weather in Paris?");

		assertThat(result.output()).isEqualTo("Sunny in Paris");
		// Only the request and the final answer of the delegated agent reach the main
		// conversation
		assertThat(result.messages()).map(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT);
		assertUsage(result.usage(), 7, 3);
	}

	@Test
	void resultOfAResumedRun() {
		Node<String, String> approve = AgentNodes.interrupt("approve", String.class, String.class,
				s -> "Approve " + s + "?");
		Node<String, String> contribute = AgentNodes.contributeMessage("contribute", String.class, UserMessage::new);
		Agent<String, String> agent = GraphAgent
			.builder(Graph.builder()
				.inputType(String.class)
				.outputType(String.class)
				.build(g -> g.edge(g.start, approve).edge(approve, contribute).edge(contribute, g.end)))
			.enable(new InMemoryResumeFeature())
			.build();
		RunIdentification runId = RunIdentification.random();
		assertThatExceptionOfType(InteractionRequiredException.class).isThrownBy(() -> agent.result("draft", runId));

		AgentRunResult<String> result = agent.resumeResult(runId, "yes");

		assertThat(result.runId()).isEqualTo(runId);
		assertThat(result.output()).isEqualTo("yes");
		assertThat(result.messages()).singleElement().extracting(Message::getText).isEqualTo("yes");
		assertThat(result.usage()).isEqualTo(new DefaultUsage(0, 0));
	}

	private static AgentRunResult<String> result(Agent<String, String> agent, String input, RunIdentification runId,
			boolean streamed) throws Exception {
		if (!streamed) {
			return agent.result(input, runId);
		}
		try (AgentRun<String, String> run = agent.run(input, runId)) {
			return run.result();
		}
	}

	private static void assertUsage(Usage usage, int promptTokens, int completionTokens) {
		assertThat(usage.getPromptTokens()).isEqualTo(promptTokens);
		assertThat(usage.getCompletionTokens()).isEqualTo(completionTokens);
		assertThat(usage.getTotalTokens()).isEqualTo(promptTokens + completionTokens);
	}

	private static Graph<String, String> graph(Node<String, String> node) {
		return Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, node).edge(node, g.end));
	}

}
