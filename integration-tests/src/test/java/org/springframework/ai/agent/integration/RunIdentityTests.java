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
import java.util.UUID;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.RunException;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.checkpointer.CheckpointerFeature;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.agent.session.SessionFeature;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;
import org.springframework.ai.session.DefaultSessionService;
import org.springframework.ai.session.InMemorySessionRepository;
import org.springframework.ai.session.SessionService;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;

/**
 * The two ids of a {@link RunIdentification} and what each feature does with them, on a
 * graph whose conversation is kept in a session by the {@link SessionFeature}, and whose
 * progress is snapshotted by the {@link CheckpointerFeature}: the session id keys the
 * conversation, the run id keys the progress.
 * <p>
 * The graph is {@code note -> reply -> publish}: {@code note} appends the input to the
 * conversation, {@code reply} appends an answer telling how much of the conversation it
 * saw, and {@code publish} may crash.
 * <p>
 * A crash between an append to the session and the next snapshot is not covered: the
 * re-attempt would append the messages of the node again.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class RunIdentityTests {

	private final SessionService sessions = DefaultSessionService.builder()
		.sessionRepository(InMemorySessionRepository.builder().build())
		.build();

	private final AtomicInteger replies = new AtomicInteger();

	private final AtomicBoolean crash = new AtomicBoolean();

	private final Agent<String, String> agent = agent();

	private final String session = "s-" + UUID.randomUUID();

	/**
	 * A new run on the same session: the conversation continues, keyed by the session id,
	 * while the progress starts fresh, keyed by the run id.
	 */
	@Test
	void newRunOnTheSameSession() {
		this.agent.result("hello", new RunIdentification(this.session, "r1"));

		assertThat(this.agent.result("again", new RunIdentification(this.session, "r2")).output())
			.isEqualTo("reply #2 after 3 message(s)");
		assertThat(texts(this.sessions.getActiveMessages(this.session))).containsExactly("hello",
				"reply #1 after 1 message(s)", "again", "reply #2 after 3 message(s)");
	}

	/**
	 * A re-attempt after a crash, after the reply was appended to the session: with the
	 * same run identification, the run resumes after the last completed node, so the
	 * reply is neither produced nor appended to the session again.
	 */
	@Test
	void reattemptAfterACrash() {
		RunIdentification attempt = new RunIdentification(this.session, "r1");
		this.crash.set(true);
		assertThatExceptionOfType(RunException.class).isThrownBy(() -> this.agent.result("hello", attempt).output())
			.withStackTraceContaining("simulated crash while publishing");

		assertThat(this.agent.result("hello", attempt).output()).isEqualTo("reply #1 after 1 message(s)");
		assertThat(this.replies).hasValue(1);
		assertThat(texts(this.sessions.getActiveMessages(this.session))).containsExactly("hello",
				"reply #1 after 1 message(s)");
	}

	private Agent<String, String> agent() {
		Node<String, String> note = AgentNodes.contributeMessage("note", String.class, UserMessage::new);
		Node<String, String> reply = AgentNodes.builder("reply")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> {
				int seen = ctx.getConversation().getMessages().size();
				String answer = "reply #" + this.replies.incrementAndGet() + " after " + seen + " message(s)";
				ctx.getConversation().appendMessages(List.of(new AssistantMessage(answer)));
				return answer;
			})
			.build();
		Node<String, String> publish = AgentNodes.builder("publish")
			.inputType(String.class)
			.outputType(String.class)
			.action(text -> {
				if (this.crash.getAndSet(false)) {
					throw new IllegalStateException("simulated crash while publishing");
				}
				return text;
			})
			.build();
		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, note).edge(note, reply).edge(reply, publish).edge(publish, g.end));
		return GraphAgent.builder(graph)
			.enable(new SessionFeature(this.sessions, "alice"))
			.enable(new CheckpointerFeature())
			.build();
	}

	private static List<String> texts(List<Message> messages) {
		return messages.stream().map(Message::getText).toList();
	}

}
