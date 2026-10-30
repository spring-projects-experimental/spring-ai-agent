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

package org.springframework.ai.agent.session;

import java.util.List;

import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.AgentRunResult;
import org.springframework.ai.agent.ExecutionContextPropagation;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.ScriptedChatModel;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.graph.builtins.AgentGraphs;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;
import org.springframework.ai.session.DefaultSessionService;
import org.springframework.ai.session.InMemorySessionRepository;
import org.springframework.ai.session.SessionService;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * Only the main conversation of a run is kept in the session: a nested agent with a
 * {@link ExecutionContextPropagation#FORKED forked} conversation sees what the parent
 * said, one with an {@link ExecutionContextPropagation#ISOLATED isolated} conversation
 * starts fresh, and neither the parent nor the session see their messages.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class SessionFeatureTests {

	private final SessionService sessions = DefaultSessionService.builder()
		.sessionRepository(InMemorySessionRepository.builder().build())
		.build();

	@Test
	void nestedAgents() {
		ScriptedChatModel packerModel = new ScriptedChatModel().reply("Hiking boots and a raincoat");
		ScriptedChatModel strangerModel = new ScriptedChatModel().reply("I have no idea");
		Agent<String, String> packer = ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), packerModel).build();
		Agent<String, String> stranger = ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), strangerModel).build();

		Node<String, String> brief = AgentNodes.contributeMessage("brief", String.class,
				text -> new UserMessage("Trip brief: " + text));
		Node<String, String> pack = AgentNodes.agent("packer", packer, ExecutionContextPropagation.FORKED);
		Node<String, String> ask = AgentNodes.agent("stranger", stranger, ExecutionContextPropagation.ISOLATED);
		Node<String, String> conversation = AgentNodes.builder("conversation")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> String.join(" | ", texts(ctx.getConversation().getMessages())))
			.build();
		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, brief)
				.transformingEdge(brief, pack, text -> "In one sentence, what should I pack?")
				.transformingEdge(pack, ask, text -> "In one sentence, where am I going?")
				.edge(ask, conversation)
				.edge(conversation, g.end));
		Agent<String, String> parent = GraphAgent.builder(graph)
			.enable(new SessionFeature(this.sessions, "alice"))
			.build();

		// The parent only sees its own messages at the end
		assertThat(parent
			.result("Paris, one week in October, hiking on the weekend.", RunIdentification.forSession("plan-1"))
			.output()).isEqualTo("Trip brief: Paris, one week in October, hiking on the weekend.");
		// The packer saw the brief, the stranger did not
		assertThat(texts(packerModel.lastPrompt().getInstructions())).containsExactly(
				"Trip brief: Paris, one week in October, hiking on the weekend.",
				"In one sentence, what should I pack?");
		assertThat(texts(strangerModel.lastPrompt().getInstructions()))
			.containsExactly("In one sentence, where am I going?");
		// Only the main conversation is kept in the session
		assertThat(texts(this.sessions.getActiveMessages("plan-1")))
			.containsExactly("Trip brief: Paris, one week in October, hiking on the weekend.");
	}

	@Test
	void resultOfARunContinuingASessionHasItsHistory() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Paris is lovely").reply("Pack an umbrella");
		Agent<String, String> agent = ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), chatModel)
			.enable(new SessionFeature(this.sessions, "alice"))
			.build();
		agent.result("I am going to Paris", RunIdentification.forSession("trip-1"));

		AgentRunResult<String> result = agent.result("What should I pack?", RunIdentification.forSession("trip-1"));

		assertThat(texts(result.messages())).containsExactly("I am going to Paris", "Paris is lovely",
				"What should I pack?", "Pack an umbrella");
	}

	private static List<String> texts(List<Message> messages) {
		return messages.stream().map(Message::getText).toList();
	}

}
