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

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Proxy;
import java.util.List;
import java.util.UUID;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import org.assertj.core.api.InstanceOfAssertFactories;
import org.junit.jupiter.api.Test;
import org.springaicommunity.session.turn.Question;
import org.springaicommunity.session.turn.StopReason;
import org.springaicommunity.session.turn.TurnInProgressException;
import org.springaicommunity.session.turn.TurnNoLongerRunsException;
import org.springaicommunity.session.turn.TurnParkedException;
import org.springaicommunity.session.turn.TurnService;
import org.springaicommunity.session.turn.TurnStatus;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.RunException;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.chatclient.ChatClientAgent;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.agent.session.AgentEventTypes;
import org.springframework.ai.agent.session.SessionCheckpointFeature;
import org.springframework.ai.agent.test.ScriptedChatModel;
import org.springframework.ai.agent.tools.ToolCallInterceptor;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;
import org.springframework.ai.session.DefaultSessionService;
import org.springframework.ai.session.InMemorySessionRepository;
import org.springframework.ai.session.SessionEvent;
import org.springframework.ai.session.SessionService;
import org.springframework.ai.tool.annotation.Tool;
import org.springframework.ai.tool.annotation.ToolParam;
import org.springframework.core.ParameterizedTypeReference;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;
import static org.assertj.core.api.Assertions.catchThrowable;

/**
 * A run kept in its session by the {@link SessionCheckpointFeature}, and what that adds
 * to the {@code SessionFeature} and the {@code CheckpointFeature} it takes the place of,
 * see {@link RunIdentityTests} for these two together. The session holds the
 * conversation, the progress of the run and its status. So a session service is all that
 * the instances of an application share, and a {@link TurnService} created on it tells
 * any of them what a run does.
 * <p>
 * The support assistant is the graph {@code answer -> review -> publish}: the model
 * answers, {@code review} takes its time, and {@code publish} may crash. The refund
 * assistant is a {@link ChatClientAgent} whose tool needs the approval of a person.
 *
 * @author Christian Tzolov
 */
class SessionRunTests {

	private final AtomicInteger writes = new AtomicInteger();

	/**
	 * The number of the write of the session that fails, or 0 for none.
	 */
	private final AtomicInteger failingWrite = new AtomicInteger();

	private final SessionService sessions = failingOnDemand(
			DefaultSessionService.builder().sessionRepository(InMemorySessionRepository.builder().build()).build());

	/**
	 * Created on the session service, as any other instance of the application would.
	 */
	private final TurnService turns = new TurnService(this.sessions);

	private final ScriptedChatModel chatModel = new ScriptedChatModel();

	private final List<String> publishedAnswers = new CopyOnWriteArrayList<>();

	private final AtomicBoolean crash = new AtomicBoolean();

	private Runnable duringReview = () -> {
	};

	private final OrderTools orderTools = new OrderTools();

	private final String session = "s-" + UUID.randomUUID();

	/**
	 * A re-attempt after a crash, on an agent built again like after a restart: the run
	 * goes on after its last completed step with the session alone. There is no second
	 * store to keep or to share.
	 */
	@Test
	void crashedRunGoesOnWithSessionAlone() {
		this.chatModel.reply("It ships tomorrow");
		RunIdentification run = new RunIdentification(this.session, "r1");
		this.crash.set(true);

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> supportAssistant().result("Where is my order?", run))
			.withStackTraceContaining("simulated crash while publishing");
		// The session tells how the run ended
		TurnStatus failedStatus = this.turns.status(this.session);
		assertThat(failedStatus.runId()).isEqualTo("r1");
		assertThat(failedStatus.stopReason()).isEqualTo(StopReason.ERROR);
		// ... and already holds the messages of the steps that completed
		assertThat(texts(this.sessions.getActiveMessages(this.session))).containsExactly("Where is my order?",
				"It ships tomorrow");

		// The agent built again has a feature of its own: only the session is shared
		assertThat(supportAssistant().result("Where is my order?", run).output()).isEqualTo("It ships tomorrow");
		// The model was not asked again
		assertThat(this.chatModel.getPrompts()).hasSize(1);
		assertThat(this.publishedAnswers).containsExactly("It ships tomorrow");
		assertThat(texts(this.sessions.getActiveMessages(this.session))).containsExactly("Where is my order?",
				"It ships tomorrow");
		assertThat(this.turns.status(this.session).stopReason()).isEqualTo(StopReason.END_TURN);
	}

	/**
	 * A write of the session fails as a run completes. A step is one write, of its
	 * messages and its checkpoint, so the session holds whole steps only, and the
	 * re-attempt has no step to repeat.
	 */
	@Test
	void failedWriteLeavesWholeStepsInSession() {
		this.chatModel.reply("It ships tomorrow");
		RunIdentification run = new RunIdentification(this.session, "r1");
		// A run of three steps makes five writes: its start, each step, its completion
		this.failingWrite.set(5);

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> supportAssistant().result("Where is my order?", run))
			.withStackTraceContaining("simulated failure of the session store");
		assertThat(texts(this.sessions.getActiveMessages(this.session))).containsExactly("Where is my order?",
				"It ships tomorrow");
		assertThat(this.turns.status(this.session).stopReason()).isEqualTo(StopReason.ERROR);

		assertThat(supportAssistant().result("Where is my order?", run).output()).isEqualTo("It ships tomorrow");
		// No step ran again
		assertThat(this.chatModel.getPrompts()).hasSize(1);
		assertThat(this.publishedAnswers).containsExactly("It ships tomorrow");
		assertThat(texts(this.sessions.getActiveMessages(this.session))).containsExactly("Where is my order?",
				"It ships tomorrow");
	}

	/**
	 * A tool asks a person: the run ends, and its session waits with the question. The
	 * answer can come later and from another instance, and goes to the run that asked.
	 */
	@Test
	void questionWaitsInSession() {
		this.chatModel.replyWithToolCall("refundOrder", "{\"orderId\":\"1234\"}").reply("Order 1234 is refunded");
		RunIdentification run = new RunIdentification(this.session, "r1");

		InteractionRequiredException interruption = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> refundAssistant().result("Refund order 1234", run))
			.actual();

		// Anyone can see that the session waits, and show the question
		assertThat(this.turns.status(this.session).isParked()).isTrue();
		SessionEvent pendingQuestion = this.turns.pendingQuestion(this.session);
		assertThat(pendingQuestion).isNotNull();
		assertThat(Question.from(pendingQuestion).payload()).asInstanceOf(InstanceOfAssertFactories.MAP)
			.containsEntry(AgentEventTypes.QUESTION_PAYLOAD, interruption.getPayload());
		// Meanwhile another run is refused, and nothing is refunded
		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> refundAssistant().result("Refund order 5678", new RunIdentification(this.session, "r2")))
			.withCauseInstanceOf(TurnParkedException.class);
		assertThat(this.orderTools.refundedOrders).isEmpty();

		assertThat(refundAssistant().resumeResult(run, "approved").output()).isEqualTo("Order 1234 is refunded");
		assertThat(this.orderTools.refundedOrders).containsExactly("1234");
		// The model was not asked again for the tool call it had requested
		assertThat(this.chatModel.getPrompts()).hasSize(2);
		assertThat(this.turns.pendingQuestion(this.session)).isNull();
		// The conversation is whole: the question, the tool call, its result, the answer
		assertThat(this.sessions.getActiveMessages(this.session)).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL, MessageType.ASSISTANT);
	}

	/**
	 * A session has one run at a time: while a run executes, a run under another id is
	 * refused, and leaves nothing in the session.
	 */
	@Test
	void sessionHasOneRunAtTime() {
		this.chatModel.reply("It ships tomorrow");
		AtomicReference<Throwable> refusal = new AtomicReference<>();
		this.duringReview = () -> refusal.set(catchThrowable(
				() -> supportAssistant().result("And my invoice?", new RunIdentification(this.session, "r2"))));

		assertThat(supportAssistant().result("Where is my order?", new RunIdentification(this.session, "r1")).output())
			.isEqualTo("It ships tomorrow");

		assertThat(refusal.get()).isInstanceOf(RunException.class).hasCauseInstanceOf(TurnInProgressException.class);
		assertThat(this.chatModel.getPrompts()).hasSize(1);
		assertThat(texts(this.sessions.getActiveMessages(this.session))).containsExactly("Where is my order?",
				"It ships tomorrow");
	}

	/**
	 * Another instance sees a run that executes, and stops it. The run ends before its
	 * next step, and can go on later.
	 */
	@Test
	void runIsSeenAndStoppedFromOutside() {
		this.chatModel.reply("It ships tomorrow");
		RunIdentification run = new RunIdentification(this.session, "r1");
		this.duringReview = () -> {
			assertThat(this.turns.status(this.session).isRunning()).isTrue();
			this.turns.stop(this.session, "The customer left");
		};

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> supportAssistant().result("Where is my order?", run))
			.withCauseInstanceOf(TurnNoLongerRunsException.class);
		assertThat(this.publishedAnswers).isEmpty();
		assertThat(this.turns.status(this.session).stopReason()).isEqualTo(StopReason.STOPPED);

		this.duringReview = () -> {
		};
		assertThat(supportAssistant().result("Where is my order?", run).output()).isEqualTo("It ships tomorrow");
		assertThat(this.chatModel.getPrompts()).hasSize(1);
		assertThat(this.publishedAnswers).containsExactly("It ships tomorrow");
	}

	/**
	 * Build the graph and the agent, as an application does on each start.
	 */
	private Agent<String, String> supportAssistant() {
		Node<String, AssistantMessage> answer = AgentNodes.callModel("answer");
		Node<String, String> review = AgentNodes.builder("review")
			.inputType(String.class)
			.outputType(String.class)
			.action(text -> {
				this.duringReview.run();
				return text;
			})
			.build();
		Node<String, String> publish = AgentNodes.builder("publish")
			.inputType(String.class)
			.outputType(String.class)
			.action(text -> {
				if (this.crash.getAndSet(false)) {
					throw new IllegalStateException("simulated crash while publishing");
				}
				this.publishedAnswers.add(text);
				return text;
			})
			.build();
		Graph<String, String> graph = Graph.sequence()
			.inputType(String.class)
			.then(answer)
			.transform(AssistantMessage::getText)
			.then(review)
			.then(publish)
			.build();
		return ModelGraphAgent.builder(graph, this.chatModel)
			.enable(new SessionCheckpointFeature(this.sessions))
			.build();
	}

	/**
	 * Build a {@link ChatClientAgent} that asks a person before each tool call, and lets
	 * the call run once its run is resumed with an answer.
	 */
	private Agent<String, String> refundAssistant() {
		ToolCallInterceptor approval = (joinpoint, toolName, arguments, context) -> {
			if (context.consumeResumeValue(ParameterizedTypeReference.forType(String.class)) == null) {
				throw new InteractionRequiredException("Approve " + toolName + "?", context.getRunId(),
						context.getPath());
			}
			return joinpoint.proceed(toolName, arguments, context);
		};
		ChatClient chatClient = ChatClient.builder(this.chatModel).defaultTools(this.orderTools).build();
		return ChatClientAgent.builder(chatClient)
			.interceptor(approval)
			.enable(new SessionCheckpointFeature(this.sessions))
			.build();
	}

	/**
	 * Wrap the session service in a view whose writes are counted, and fail when
	 * {@link #failingWrite} says so.
	 */
	private SessionService failingOnDemand(SessionService delegate) {
		return (SessionService) Proxy.newProxyInstance(SessionService.class.getClassLoader(),
				new Class<?>[] { SessionService.class }, (proxy, method, args) -> {
					if (method.getName().equals("appendEvents")
							&& this.writes.incrementAndGet() == this.failingWrite.get()) {
						throw new IllegalStateException("simulated failure of the session store");
					}
					try {
						return method.invoke(delegate, args);
					}
					catch (InvocationTargetException ex) {
						throw ex.getCause();
					}
				});
	}

	private static List<String> texts(List<Message> messages) {
		return messages.stream().map(Message::getText).toList();
	}

	static class OrderTools {

		final List<String> refundedOrders = new CopyOnWriteArrayList<>();

		@Tool(description = "Refund an order")
		String refundOrder(@ToolParam(description = "id of the order") String orderId) {
			this.refundedOrders.add(orderId);
			return "Order " + orderId + " is refunded";
		}

	}

}
