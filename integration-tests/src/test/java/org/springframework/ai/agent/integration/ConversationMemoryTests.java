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

import java.util.List;

import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.ScriptedChatModel;
import org.springframework.ai.agent.chatclient.ChatClientAgent;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.graph.builtins.AgentGraphs;
import org.springframework.ai.agent.session.SessionFeature;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.session.DefaultSessionService;
import org.springframework.ai.session.InMemorySessionRepository;
import org.springframework.ai.session.SessionService;
import org.springframework.ai.session.compaction.SlidingWindowCompactionStrategy;
import org.springframework.ai.session.compaction.TurnCountTrigger;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * Conversation memory: the conversation of an agent kept in spring-ai-session rather than
 * in memory, with the {@link SessionFeature}, so a later run with the same session id
 * continues it.
 * <ul>
 * <li><b>Continuity without an advisor.</b> A graph based agent whose conversation is
 * kept in a {@link SessionService}: a second run with the same session id continues the
 * first, with nothing on the model side doing the remembering. The session belongs to the
 * user the feature is configured with, is created by the first run, and is compacted
 * after each update.</li>
 * <li><b>A {@link ChatClientAgent} continuing a session</b> with no memory advisor: its
 * turn sends the conversation restored from the session, and appends the exchange to
 * it.</li>
 * </ul>
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class ConversationMemoryTests {

	private final SessionService sessions = DefaultSessionService.builder()
		.sessionRepository(InMemorySessionRepository.builder().build())
		.build();

	@Test
	void continuityWithoutAdvisor() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Paris is lovely in October")
			.reply("You mentioned Paris, in October")
			.reply("You did not mention any city");
		// Compaction keeps the last turn once a session holds more than one
		Agent<String, String> agent = ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), chatModel)
			.enable(new SessionFeature(this.sessions, "alice", new TurnCountTrigger(1),
					SlidingWindowCompactionStrategy.builder().maxEvents(2).build()))
			.build();

		agent.result("I am planning a trip to Paris in October.", RunIdentification.forSession("trip-1"));
		assertThat(this.sessions.findById("trip-1").userId()).isEqualTo("alice");

		// Same session, a new run: the conversation continues
		assertThat(agent.result("Which city and month did I mention?", RunIdentification.forSession("trip-1")).output())
			.isEqualTo("You mentioned Paris, in October");
		assertThat(texts(chatModel.lastPrompt().getInstructions())).containsExactly(
				"I am planning a trip to Paris in October.", "Paris is lovely in October",
				"Which city and month did I mention?");
		// Compacted after the second turn
		assertThat(texts(this.sessions.getActiveMessages("trip-1")))
			.containsExactly("Which city and month did I mention?", "You mentioned Paris, in October");

		// A new session starts empty
		agent.result("Which city did I mention?", RunIdentification.forSession("trip-2"));
		assertThat(texts(chatModel.lastPrompt().getInstructions())).containsExactly("Which city did I mention?");
	}

	@Test
	void chatClientAgentContinuingASession() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Nice to meet you, Alice")
			.reply("Your name is Alice");
		Agent<String, String> agent = ChatClientAgent.builder(ChatClient.create(chatModel))
			.enable(new SessionFeature(this.sessions, "alice"))
			.build();

		agent.result("My name is Alice. Remember it.", RunIdentification.forSession("chat-1"));
		assertThat(agent.result("What is my name?", RunIdentification.forSession("chat-1")).output())
			.isEqualTo("Your name is Alice");

		assertThat(texts(chatModel.lastPrompt().getInstructions())).containsExactly("My name is Alice. Remember it.",
				"Nice to meet you, Alice", "What is my name?");
		assertThat(texts(this.sessions.getActiveMessages("chat-1"))).containsExactly("My name is Alice. Remember it.",
				"Nice to meet you, Alice", "What is my name?", "Your name is Alice");
		assertThat(this.sessions.findById("chat-1").userId()).isEqualTo("alice");
	}

	private static List<String> texts(List<Message> messages) {
		return messages.stream().map(Message::getText).toList();
	}

}
