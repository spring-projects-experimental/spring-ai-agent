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

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import org.jspecify.annotations.Nullable;
import org.junit.jupiter.api.AutoClose;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedClass;
import org.junit.jupiter.params.provider.ValueSource;
import org.springaicommunity.session.turn.Question;
import org.springaicommunity.session.turn.StopReason;
import org.springaicommunity.session.turn.TurnEventTypes;
import org.springaicommunity.session.turn.TurnInProgressException;
import org.springaicommunity.session.turn.TurnNoLongerRunsException;
import org.springaicommunity.session.turn.TurnParkedException;
import org.springaicommunity.session.turn.TurnService;
import org.springaicommunity.session.turn.TurnStatus;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.AgentLifecycleHook;
import org.springframework.ai.agent.AgentRun;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ExecutionContextPropagation;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.ParentResumeState;
import org.springframework.ai.agent.ResumeState;
import org.springframework.ai.agent.RunException;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.chatclient.ChatClientAgent;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.agent.graph.builtins.ToolCallLoop;
import org.springframework.ai.agent.test.ScriptedChatModel;
import org.springframework.ai.agent.tools.ToolCallInterceptor;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;
import org.springframework.ai.session.CreateSessionRequest;
import org.springframework.ai.session.EventType;
import org.springframework.ai.session.SessionEvent;
import org.springframework.ai.session.SessionService;
import org.springframework.ai.session.compaction.TurnCountTrigger;
import org.springframework.ai.session.compaction.WindowCompactionStrategy;
import org.springframework.core.ParameterizedTypeReference;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;
import static org.assertj.core.api.Assertions.catchThrowable;

/**
 * What a run with checkpointing enabled writes in its session, and which runs a session
 * accepts, see {@link RunIdentification}.
 *
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 */
@ParameterizedClass
@ValueSource(strings = { "memory", "jdbc" })
class SessionCheckpointingTests {

	private static final RunIdentification RUN = new RunIdentification("trip-1", "run-1");

	private static final RunIdentification OTHER_RUN = new RunIdentification("trip-1", "run-2");

	@AutoClose
	private final TestSessionStore store;

	private final SessionService sessions;

	private final TurnService turns;

	private final ScriptedChatModel chatModel = new ScriptedChatModel();

	private final WeatherTools weatherTools = new WeatherTools();

	private final List<String> executed = new CopyOnWriteArrayList<>();

	SessionCheckpointingTests(String kind) {
		this.store = new TestSessionStore(kind);
		this.sessions = this.store.sessions;
		this.turns = new TurnService(this.sessions);
	}

	@Test
	void eachStepIsASingleWrite() {
		List<List<String>> writes = new ArrayList<>();
		SessionService recording = SessionFeatureTests.intercept(this.sessions, (method, args, proceed) -> {
			if (method.getName().equals("appendEvents")) {
				writes.add(((List<?>) args[1]).stream().map(event -> describe((SessionEvent) event)).toList());
			}
			return proceed.call();
		});
		this.chatModel.replyWithToolCall("getWeather", "{\"city\":\"Paris\"}").reply("Sunny in Paris");

		weatherAgent(recording).result("Weather in Paris?", RUN);

		assertThat(writes).containsExactly(List.of("RUNNING"), List.of("USER", "checkpoint"),
				List.of("ASSISTANT", "TOOL", "checkpoint"), List.of("ASSISTANT", "checkpoint"),
				List.of("completion", "END_TURN"));

		// The turn of a client agent has no step after its last tool round
		writes.clear();
		this.chatModel.replyWithToolCall("getWeather", "{\"city\":\"Rome\"}").reply("Sunny in Rome");
		ChatClient chatClient = ChatClient.builder(this.chatModel).defaultTools(this.weatherTools).build();
		ChatClientAgent.builder(chatClient)
			.enable(checkpointing(recording))
			.build()
			.result("Weather in Rome?", OTHER_RUN);

		assertThat(writes).containsExactly(List.of("RUNNING"), List.of("USER", "checkpoint"),
				List.of("ASSISTANT", "TOOL", "checkpoint"), List.of("ASSISTANT", "completion", "END_TURN"));
	}

	@Test
	void checkpointsOnlyHoldPrivateConversations() {
		this.chatModel.reply("Paris is lovely");
		ScriptedChatModel packerModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.failure("model down");
		Agent<String, String> agent = agentWithPacker(packerModel);

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("I am going to Paris", RUN));

		ResumeState state = CheckpointEvents.findState(this.sessions, RUN);
		assertThat(state).isInstanceOf(ParentResumeState.class);
		assertThat(state.getSerializedConversation()).isNull();
		ParentResumeState packer = (ParentResumeState) ((ParentResumeState) state).getChild();
		assertThat(packer.getSerializedConversation()).hasSize(5);
		// The subgraph of the subagent shares its conversation
		assertThat(packer.getChild().getSerializedConversation()).isNull();
		// Neither the session nor its conversation have the messages of the subagent
		assertThat(conversation()).containsExactly("I am going to Paris", "Paris is lovely");
	}

	@Test
	void failedRunResumesAfterItsLastCompletedStep() {
		AtomicReference<@Nullable Runnable> during = new AtomicReference<>(() -> {
			throw new IllegalStateException("simulated failure");
		});
		this.chatModel.reply("Paris is lovely");

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> tripAgent(during).result("I am going to Paris", RUN));

		assertThat(this.turns.status("trip-1").stopReason()).isEqualTo(StopReason.ERROR);
		// The messages of the completed steps stay in the conversation
		assertThat(conversation()).containsExactly("I am going to Paris", "Paris is lovely");

		during.set(null);
		// With an agent built again, like after a restart
		assertThat(tripAgent(during).result("I am going to Paris", RUN).output()).isEqualTo("Paris is lovely");
		assertThat(this.executed).containsExactly("review", "review", "publish");
		assertThat(this.chatModel.getPrompts()).hasSize(1);
		assertThat(conversation()).containsExactly("I am going to Paris", "Paris is lovely");
		assertThat(this.turns.status("trip-1").stopReason()).isEqualTo(StopReason.END_TURN);
	}

	@Test
	void answerIsRefusedWhenTheRunFailedBeforeAskingItsQuestion() {
		AtomicBoolean failing = new AtomicBoolean(true);
		Agent<String, String> agent = paymentAgent(failing);
		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("invoice", RUN));

		failing.set(false);
		assertNotWaitingForAnAnswer(agent);
		assertThat(this.executed).containsExactly("prepare", "draft");

		assertThatExceptionOfType(InteractionRequiredException.class).isThrownBy(() -> agent.result("invoice", RUN))
			.satisfies(ex -> assertThat(ex.getPayload()).isEqualTo("Pay the invoice?"));
		assertThat(agent.resumeResult(RUN, "yes").output()).isEqualTo("yes");
		assertThat(this.executed).containsExactly("prepare", "draft", "draft", "pay");
	}

	@Test
	void answerIsRefusedWhenTheRunFailedAfterTheAnsweredStep() {
		AtomicBoolean failing = new AtomicBoolean(true);
		Node<String, String> confirm = AgentNodes.interrupt("confirm", String.class, String.class,
				destination -> "Go to " + destination + "?");
		Agent<String, String> agent = GraphAgent
			.builder(Graph.sequence(step("prepare", null)).then(confirm).then(paymentGraph(failing)).build())
			.enable(checkpointing(this.sessions))
			.build();
		assertThatExceptionOfType(InteractionRequiredException.class).isThrownBy(() -> agent.result("Paris", RUN));
		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.resumeResult(RUN, "yes"));

		failing.set(false);
		// Otherwise the answer would be the one to the next question
		assertNotWaitingForAnAnswer(agent);

		assertThatExceptionOfType(InteractionRequiredException.class).isThrownBy(() -> agent.result("Paris", RUN))
			.satisfies(ex -> assertThat(ex.getPayload()).isEqualTo("Pay the yes?"));
	}

	@Test
	void runIdUsedAgainOnceCompletedStartsFromScratch() {
		this.chatModel.reply("Paris is lovely").reply("Rome is lovely");
		Agent<String, String> agent = tripAgent(new AtomicReference<>());

		agent.result("I am going to Paris", RUN);
		assertThat(agent.result("I am going to Rome", RUN).output()).isEqualTo("Rome is lovely");

		assertThat(this.executed).containsExactly("review", "publish", "review", "publish");
		assertThat(conversation()).containsExactly("I am going to Paris", "Paris is lovely", "I am going to Rome",
				"Rome is lovely");
	}

	@Test
	void interruptedRunWaitsForItsAnswerInTheSession() {
		this.chatModel.replyWithToolCall("getWeather", "{\"city\":\"Paris\"}").reply("Sunny in Paris");

		// In the first tool round
		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> approvalAgent(null).result("Weather in Paris?", RUN));

		assertThat(this.turns.status("trip-1").isParked()).isTrue();
		SessionEvent pending = this.turns.pendingQuestion("trip-1");
		assertThat(pending).isNotNull();
		Question question = Question.from(pending);
		assertThat(question.kind()).isEqualTo(SessionFeature.QUESTION_KIND);
		assertThat(question.payload()).isEqualTo(Map.of("tool", "getWeather", "reasons", List.of("cost", "privacy")));
		assertThat(this.weatherTools.invocations).hasValue(0);

		assertThat(approvalAgent(null).resumeResult(RUN, "approved").output()).isEqualTo("Sunny in Paris");
		assertThat(this.weatherTools.invocations).hasValue(1);
		// The model is not asked for the tool call again
		assertThat(this.chatModel.getPrompts()).hasSize(2);
		assertThat(this.turns.pendingQuestion("trip-1")).isNull();
		assertThat(this.turns.status("trip-1").stopReason()).isEqualTo(StopReason.END_TURN);
		assertThat(this.sessions.getActiveMessages("trip-1")).extracting(message -> message.getMessageType().name())
			.containsExactly("USER", "ASSISTANT", "TOOL", "ASSISTANT");
	}

	@Test
	void answerSentTwiceIsRefusedWhileTheRunExecutes() {
		this.chatModel.replyWithToolCall("getWeather", "{\"city\":\"Paris\"}").reply("Sunny in Paris");
		AtomicReference<@Nullable Throwable> refusal = new AtomicReference<>();
		Agent<String, String> agent = approvalAgent(
				() -> refusal.set(catchThrowable(() -> approvalAgent(null).resumeResult(RUN, "approved"))));
		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?", RUN));

		assertThat(agent.resumeResult(RUN, "approved").output()).isEqualTo("Sunny in Paris");

		assertThat(refusal.get()).isInstanceOf(RunException.class).hasCauseInstanceOf(TurnInProgressException.class);
		assertThat(this.weatherTools.invocations).hasValue(1);
		// Nor once it completed
		assertNothingToResume(agent, RUN);
	}

	@Test
	void questionIsAskedAgainOnceTheAnsweredStepFailed() {
		this.chatModel.replyWithToolCall("getWeather", "{\"city\":\"Paris\"}").reply("Sunny in Paris");
		Agent<String, String> failing = approvalAgent(() -> {
			throw new IllegalStateException("simulated failure");
		});
		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> failing.result("Weather in Paris?", RUN));
		assertThatExceptionOfType(RunException.class).isThrownBy(() -> failing.resumeResult(RUN, "approved"));
		assertThat(this.turns.status("trip-1").stopReason()).isEqualTo(StopReason.ERROR);

		Agent<String, String> agent = approvalAgent(null);
		assertNotWaitingForAnAnswer(agent);
		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?", RUN));
		assertThat(agent.resumeResult(RUN, "approved").output()).isEqualTo("Sunny in Paris");
		assertThat(this.weatherTools.invocations).hasValue(1);
	}

	@Test
	void anotherRunIsRefusedWhileOneExecutes() {
		this.chatModel.reply("Paris is lovely");
		AtomicReference<@Nullable Throwable> refusal = new AtomicReference<>();
		AtomicReference<@Nullable Runnable> during = new AtomicReference<>();
		Agent<String, String> agent = tripAgent(during);
		during.set(() -> refusal.set(catchThrowable(() -> agent.result("What should I pack?", OTHER_RUN))));

		assertThat(agent.result("I am going to Paris", RUN).output()).isEqualTo("Paris is lovely");

		assertThat(refusal.get()).isInstanceOf(RunException.class).hasCauseInstanceOf(TurnInProgressException.class);
		assertThat(conversation()).containsExactly("I am going to Paris", "Paris is lovely");
	}

	@Test
	void anotherRunIsRefusedWhileOneWaitsForItsAnswer() {
		this.chatModel.replyWithToolCall("getWeather", "{\"city\":\"Paris\"}").reply("Sunny in Paris");
		Agent<String, String> agent = approvalAgent(null);
		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?", RUN));

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("Weather in Rome?", OTHER_RUN))
			.withCauseInstanceOf(TurnParkedException.class);
		assertNothingToResume(agent, OTHER_RUN);
		// Nor the same run without the answer
		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("Weather in Paris?", RUN))
			.withCauseInstanceOf(TurnParkedException.class);

		assertThat(agent.resumeResult(RUN, "approved").output()).isEqualTo("Sunny in Paris");
	}

	@Test
	void runDoesNotAnswerTheQuestionOfAnotherOne() {
		this.chatModel.reply("Paris is lovely");
		Agent<String, String> agent = tripAgent(new AtomicReference<>(() -> {
			throw new IllegalStateException("simulated failure");
		}));
		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("I am going to Paris", RUN));
		// Asked without a checkpoint, like by another user of the turn service
		TurnStatus turn = this.turns.start("trip-1", OTHER_RUN.runId());
		this.turns.park("trip-1", turn, new Question("approval", "Sure?"));

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.resumeResult(RUN, "yes"))
			.havingCause()
			.withMessageContaining("waits for the answer to another run");
		assertThat(this.turns.status("trip-1").isParked()).isTrue();
	}

	@Test
	void abandonedQuestionFreesTheSession() {
		this.chatModel.replyWithToolCall("getWeather", "{\"city\":\"Paris\"}").reply("Hello");
		Agent<String, String> agent = approvalAgent(null);
		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?", RUN));

		// There is no turn to stop, so the session still waits
		this.turns.stop("trip-1", "The user left");
		assertThat(this.turns.status("trip-1").isParked()).isTrue();

		TurnStatus turn = this.turns.resume("trip-1", RUN.runId(), "The user left");
		this.turns.end("trip-1", turn, StopReason.CANCELLED);
		assertThat(agent.result("Hi", OTHER_RUN).output()).isEqualTo("Hello");
		assertThat(this.weatherTools.invocations).hasValue(0);
	}

	@Test
	void runCannotBeResumedOnceAnotherOneCompletedOnItsSession() {
		AtomicReference<@Nullable Runnable> during = new AtomicReference<>(() -> {
			throw new IllegalStateException("simulated failure");
		});
		this.chatModel.reply("Paris is lovely").reply("Pack an umbrella");
		Agent<String, String> agent = tripAgent(during);
		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("I am going to Paris", RUN));

		during.set(null);
		agent.result("What should I pack?", OTHER_RUN);

		assertNothingToResume(agent, RUN);
	}

	@Test
	void stoppedRunFailsWhenItsStepCompletesThenResumes() {
		this.chatModel.reply("Paris is lovely");
		AtomicReference<@Nullable Runnable> during = new AtomicReference<>(
				() -> this.turns.stop("trip-1", "The user left"));
		Agent<String, String> agent = tripAgent(during);

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("I am going to Paris", RUN))
			.withCauseInstanceOf(TurnNoLongerRunsException.class);
		assertThat(this.executed).containsExactly("review");
		assertThat(this.turns.status("trip-1").stopReason()).isEqualTo(StopReason.STOPPED);

		during.set(null);
		assertThat(agent.result("I am going to Paris", RUN).output()).isEqualTo("Paris is lovely");
		assertThat(this.executed).containsExactly("review", "review", "publish");
		assertThat(this.chatModel.getPrompts()).hasSize(1);
	}

	@Test
	void stoppedRunFailsInsteadOfAskingItsQuestion() {
		this.chatModel.replyWithToolCall("getWeather", "{\"city\":\"Paris\"}").reply("Hello");
		ToolCallInterceptor approval = (jp, name, arguments, context) -> {
			this.turns.stop("trip-1", "The user left");
			tripAgent(new AtomicReference<>()).result("Hi", OTHER_RUN);
			throw new InteractionRequiredException("Sure?", context.getRunId(), context.getPath());
		};
		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), this.chatModel)
			.tools(this.weatherTools)
			.interceptor(approval)
			.enable(checkpointing(this.sessions))
			.build();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("Weather in Paris?", RUN))
			.withCauseInstanceOf(TurnNoLongerRunsException.class);
		// How the other run ended is unchanged
		assertThat(this.turns.status("trip-1").stopReason()).isEqualTo(StopReason.END_TURN);
	}

	@Test
	void cancelledRunResumes() throws Exception {
		this.chatModel.reply("Paris is lovely");
		CountDownLatch reviewing = new CountDownLatch(1);
		AtomicReference<@Nullable Runnable> during = new AtomicReference<>(() -> {
			reviewing.countDown();
			try {
				Thread.sleep(TimeUnit.MINUTES.toMillis(1));
			}
			catch (InterruptedException ex) {
				Thread.currentThread().interrupt();
				throw new IllegalStateException(ex);
			}
		});
		Agent<String, String> agent = tripAgent(during);

		try (AgentRun<String> run = agent.run("I am going to Paris", RUN)) {
			assertThat(reviewing.await(10, TimeUnit.SECONDS)).isTrue();
			run.cancel();
			assertThat(catchThrowable(run::output)).isNotNull();
		}
		TurnStatus status = this.turns.status("trip-1");
		for (int i = 0; i < 100 && status.isRunning(); i++) {
			Thread.sleep(50);
			status = this.turns.status("trip-1");
		}
		assertThat(status.stopReason()).isEqualTo(StopReason.CANCELLED);

		during.set(null);
		assertThat(agent.result("I am going to Paris", RUN).output()).isEqualTo("Paris is lovely");
		assertThat(this.executed).containsExactly("review", "review", "publish");
	}

	@Test
	void sameRunTakesOverAnAttemptRecordedAsRunning() {
		this.chatModel.reply("Paris is lovely");
		AtomicReference<@Nullable Runnable> during = new AtomicReference<>();
		Agent<String, String> agent = tripAgent(during);
		AtomicReference<@Nullable String> output = new AtomicReference<>();
		// Like after a crash, except that the first attempt is still alive
		during.set(() -> {
			during.set(null);
			output.set(agent.result("I am going to Paris", RUN).output());
		});

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("I am going to Paris", RUN))
			.withCauseInstanceOf(TurnNoLongerRunsException.class);

		assertThat(output).hasValue("Paris is lovely");
		assertThat(this.executed).containsExactly("review", "review", "publish");
		// The first attempt did not change how the second one ended
		assertThat(this.turns.status("trip-1").stopReason()).isEqualTo(StopReason.END_TURN);
		assertThat(conversation()).containsExactly("I am going to Paris", "Paris is lovely");
	}

	@Test
	void resumesInsideASubagentOnceTheSessionIsCompacted() {
		sessionWith("Hello", "Where can I go?");
		this.chatModel.reply("Paris is lovely");
		ScriptedChatModel packerModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.failure("model down")
			.reply("Sunglasses");
		Agent<String, String> agent = agentWithPacker(packerModel);
		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("I am going to Paris", RUN));

		this.sessions.compact("trip-1", request -> true, WindowCompactionStrategy.builder().lastTurns(1).build());
		assertThat(conversation()).containsExactly("I am going to Paris", "Paris is lovely");

		assertThat(agent.result("I am going to Paris", RUN).output()).isEqualTo("Sunglasses");
		assertThat(this.weatherTools.invocations).hasValue(1);
		// The private conversation, forked before the compaction, is restored as it was
		assertThat(texts(packerModel.lastPrompt().getInstructions())).startsWith("Hello", "Where can I go?",
				"I am going to Paris", "Paris is lovely", "What should I pack?");
		// The one of the session is not replaced by an outdated copy, then stored again
		assertThat(conversation()).containsExactly("I am going to Paris", "Paris is lovely");
	}

	@Test
	void interruptionBeforeTheFirstCheckpointCannotBeResumed() {
		Node<String, String> ask = AgentNodes.builder("ask")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, context) -> {
				throw new InteractionRequiredException("Sure?", context.getRunId(), context.getPath());
			})
			.build();
		Agent<String, String> agent = GraphAgent.builder(Graph.sequence(ask).build())
			.enable(checkpointing(this.sessions))
			.build();

		assertThatExceptionOfType(InteractionRequiredException.class).isThrownBy(() -> agent.result("hello", RUN));

		// The session does not wait for an answer nobody can give
		assertThat(this.turns.status("trip-1").stopReason()).isEqualTo(StopReason.ERROR);
		assertThat(this.turns.pendingQuestion("trip-1")).isNull();
		assertNothingToResume(agent, RUN);
	}

	@Test
	void resumeOfAnUnknownRunDoesNotCreateItsSession() {
		assertNothingToResume(tripAgent(new AtomicReference<>()), RUN);

		assertThat(this.sessions.findById("trip-1")).isNull();
	}

	@Test
	void completionThatCannotBeWrittenEndsTheTurn() {
		AtomicInteger failures = new AtomicInteger();
		SessionService failing = SessionFeatureTests.intercept(this.sessions, (method, args, proceed) -> {
			if (method.getName().equals("appendEvents")
					&& ((List<?>) args[1]).stream()
						.anyMatch(event -> describe((SessionEvent) event).equals("completion"))
					&& failures.getAndIncrement() == 0) {
				throw new IllegalStateException("store down");
			}
			return proceed.call();
		});
		this.chatModel.replyWithToolCall("getWeather", "{\"city\":\"Paris\"}").reply("Sunny in Paris");
		Agent<String, String> agent = weatherAgent(failing);

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("Weather in Paris?", RUN))
			.havingCause()
			.withMessage("store down");
		assertThat(this.turns.status("trip-1").stopReason()).isEqualTo(StopReason.ERROR);

		// The run resumes from its last step, without calling the model again
		assertThat(agent.result("Weather in Paris?", RUN).output()).isEqualTo("Sunny in Paris");
		assertThat(this.chatModel.getPrompts()).hasSize(2);
		assertThat(this.weatherTools.invocations).hasValue(1);
	}

	@Test
	void questionThatCannotBeStoredEndsTheTurn() {
		Object unserializable = new Object() {

			@SuppressWarnings("unused")
			public String getValue() {
				throw new IllegalStateException("no value");
			}

		};
		ToolCallInterceptor approval = (jp, name, arguments, context) -> {
			throw new InteractionRequiredException(unserializable, context.getRunId(), context.getPath());
		};
		this.chatModel.replyWithToolCall("getWeather", "{\"city\":\"Paris\"}");
		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), this.chatModel)
			.tools(this.weatherTools)
			.interceptor(approval)
			.enable(checkpointing(this.sessions))
			.build();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("Weather in Paris?", RUN))
			.withStackTraceContaining("no value");
		assertThat(this.turns.status("trip-1").stopReason()).isEqualTo(StopReason.ERROR);
	}

	@Test
	void completionOnAnInterruptedThreadEndsTheTurn() {
		this.chatModel.reply("Paris is lovely");
		// The repository would fail on an interrupted thread
		SessionService interruptible = SessionFeatureTests.intercept(this.sessions, (method, args, proceed) -> {
			assertThat(Thread.currentThread().isInterrupted()).isFalse();
			return proceed.call();
		});
		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), this.chatModel)
			.hook(new AgentLifecycleHook() {

				@Override
				public void onAgentCompletion(Object output, ExecutionContext context) {
					Thread.currentThread().interrupt();
				}

			})
			.enable(checkpointing(interruptible))
			.build();

		try {
			agent.result("I am going to Paris", RUN);
			assertThat(Thread.currentThread().isInterrupted()).isTrue();
		}
		finally {
			Thread.interrupted();
		}
		assertThat(this.turns.status("trip-1").stopReason()).isEqualTo(StopReason.END_TURN);
	}

	@Test
	void interruptionOfTheThreadWhileStartingEndsTheTurn() {
		SessionService interruptible = SessionFeatureTests.intercept(this.sessions, (method, args, proceed) -> {
			if (method.getName().equals("getActiveMessages")) {
				Thread.currentThread().interrupt();
			}
			// Like a repository failing on an interrupted thread
			if (Thread.currentThread().isInterrupted()) {
				throw new IllegalStateException("interrupted");
			}
			return proceed.call();
		});

		try {
			assertThatExceptionOfType(RunException.class)
				.isThrownBy(() -> weatherAgent(interruptible).result("Weather in Paris?", RUN));
			assertThat(Thread.currentThread().isInterrupted()).isTrue();
		}
		finally {
			Thread.interrupted();
		}
		assertThat(this.turns.status("trip-1").stopReason()).isEqualTo(StopReason.ERROR);
	}

	@Test
	void checkpointThatCannotBeReadEndsTheTurn() {
		sessionWith();
		this.sessions.appendEvent(SessionEvent.builder()
			.sessionId("trip-1")
			.type(CheckpointEvents.TYPE)
			.payload(CheckpointEvents.RUN_ID, "run-1")
			.payload(CheckpointEvents.STATE, "{")
			.build());

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> tripAgent(new AtomicReference<>()).result("I am going to Paris", RUN));

		assertThat(this.turns.status("trip-1").stopReason()).isEqualTo(StopReason.ERROR);
	}

	@Test
	void sessionIsCompactedOnceTheRunCompleted() {
		this.chatModel.reply("Paris is lovely").reply("Pack an umbrella");
		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), this.chatModel)
			.enable(SessionFeature.builder(this.sessions)
				.checkpointing(true)
				.compaction(new TurnCountTrigger(1), WindowCompactionStrategy.builder().lastTurns(1).build())
				.build())
			.build();

		agent.result("I am going to Paris", RUN);
		agent.result("What should I pack?", OTHER_RUN);

		assertThat(conversation()).containsExactly("What should I pack?", "Pack an umbrella");
		assertThat(this.sessions.getEvents("trip-1")).extracting(SessionCheckpointingTests::describe)
			.endsWith("completion", "END_TURN", "COMPACTION");
	}

	private static SessionFeature checkpointing(SessionService sessions) {
		return SessionFeature.builder(sessions).checkpointing(true).build();
	}

	private void assertNothingToResume(Agent<?, ?> agent, RunIdentification runId) {
		List<SessionEvent> events = this.sessions.getEvents(runId.sessionId());
		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.resumeResult(runId, "yes"))
			.havingCause()
			.withMessageContaining("has nothing to resume");
		assertThat(this.sessions.getEvents(runId.sessionId())).isEqualTo(events);
	}

	private void assertNotWaitingForAnAnswer(Agent<?, ?> agent) {
		List<SessionEvent> events = this.sessions.getEvents("trip-1");
		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.resumeResult(RUN, "yes"))
			.havingCause()
			.isInstanceOf(IllegalStateException.class)
			.withMessageContaining("is not parked on a question");
		assertThat(this.sessions.getEvents("trip-1")).isEqualTo(events);
	}

	/**
	 * An agent executing the {@code prepare} node, then the {@link #paymentGraph}.
	 */
	private Agent<String, String> paymentAgent(AtomicBoolean failing) {
		return GraphAgent.builder(Graph.sequence(step("prepare", null)).then(paymentGraph(failing)).build())
			.enable(checkpointing(this.sessions))
			.build();
	}

	/**
	 * A subgraph executing the {@code draft} node, which can fail, then asking whether to
	 * execute the {@code pay} one.
	 */
	private Node<String, String> paymentGraph(AtomicBoolean failing) {
		Node<String, String> approve = AgentNodes.interrupt("approve", String.class, String.class,
				invoice -> "Pay the " + invoice + "?");
		return AgentNodes.subgraph("payment",
				Graph.sequence(step("draft", failing)).then(approve).then(step("pay", null)).build());
	}

	private Node<String, String> step(String name, @Nullable AtomicBoolean failing) {
		return AgentNodes.builder(name).inputType(String.class).outputType(String.class).action(text -> {
			this.executed.add(name);
			if (failing != null && failing.get()) {
				throw new IllegalStateException("simulated failure");
			}
			return text;
		}).build();
	}

	/**
	 * An agent calling the model, then executing the {@code review} node, where the given
	 * action is executed if there is one, and the {@code publish} node.
	 */
	private Agent<String, String> tripAgent(AtomicReference<@Nullable Runnable> duringReview) {
		Node<String, String> review = AgentNodes.builder("review")
			.inputType(String.class)
			.outputType(String.class)
			.action(text -> {
				this.executed.add("review");
				Runnable action = duringReview.get();
				if (action != null) {
					action.run();
				}
				return text;
			})
			.build();
		Node<String, String> publish = AgentNodes.builder("publish")
			.inputType(String.class)
			.outputType(String.class)
			.action(text -> {
				this.executed.add("publish");
				return text;
			})
			.build();
		return ModelGraphAgent.builder(
				Graph.sequence(AgentNodes.subgraph("answer", ToolCallLoop.create())).then(review).then(publish).build(),
				this.chatModel)
			.enable(checkpointing(this.sessions))
			.build();
	}

	private Agent<String, String> weatherAgent(SessionService sessions) {
		return ModelGraphAgent.builder(ToolCallLoop.create(), this.chatModel)
			.tools(this.weatherTools)
			.enable(checkpointing(sessions))
			.build();
	}

	/**
	 * An agent asking for an approval before each tool call, then executing the given
	 * action, if any.
	 */
	private Agent<String, String> approvalAgent(@Nullable Runnable onceApproved) {
		ToolCallInterceptor approval = (jp, name, arguments, context) -> {
			if (context.consumeResumeValue(ParameterizedTypeReference.forType(String.class)) == null) {
				throw new InteractionRequiredException(new Approval(name, List.of("cost", "privacy")),
						context.getRunId(), context.getPath());
			}
			if (onceApproved != null) {
				onceApproved.run();
			}
			return jp.proceed(name, arguments, context);
		};
		return ModelGraphAgent.builder(ToolCallLoop.create(), this.chatModel)
			.tools(this.weatherTools)
			.interceptor(approval)
			.enable(checkpointing(this.sessions))
			.build();
	}

	/**
	 * An agent calling the model, then a subagent with a forked conversation.
	 */
	private Agent<String, String> agentWithPacker(ScriptedChatModel packerModel) {
		Agent<String, String> packer = ModelGraphAgent
			.builder(Graph.sequence(AgentNodes.subgraph("loop", ToolCallLoop.create())).build(), packerModel)
			.tools(this.weatherTools)
			.build();
		Graph<String, String> graph = Graph.sequence(AgentNodes.subgraph("answer", ToolCallLoop.create()))
			.transform(answer -> "What should I pack?")
			.then(AgentNodes.subAgent("packer", packer, ExecutionContextPropagation.FORKED))
			.build();
		return ModelGraphAgent.builder(graph, this.chatModel).enable(checkpointing(this.sessions)).build();
	}

	private void sessionWith(String... messages) {
		this.sessions.create(CreateSessionRequest.builder().id("trip-1").build());
		for (String message : messages) {
			this.sessions.appendMessage("trip-1", new UserMessage(message));
		}
	}

	private List<String> conversation() {
		return texts(this.sessions.getActiveMessages("trip-1"));
	}

	private static List<String> texts(List<Message> messages) {
		return messages.stream().map(Message::getText).toList();
	}

	/**
	 * The type of a message, what a checkpoint is, or the status of a turn.
	 */
	private static String describe(SessionEvent event) {
		if (event.getType().equals(EventType.MESSAGE)) {
			return event.getMessageType().name();
		}
		if (event.getType().equals(CheckpointEvents.TYPE)) {
			return event.getPayload().containsKey(CheckpointEvents.STATE) ? "checkpoint" : "completion";
		}
		if (event.getType().equals(TurnEventTypes.STATUS)) {
			TurnStatus status = TurnStatus.from(event);
			return (status.stopReason() != null) ? status.stopReason().name() : status.status().name();
		}
		return event.getType().name();
	}

	record Approval(String tool, List<String> reasons) {
	}

}
