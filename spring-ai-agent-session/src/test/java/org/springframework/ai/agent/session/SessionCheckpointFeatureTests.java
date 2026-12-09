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

import java.lang.reflect.InvocationHandler;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Proxy;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Function;

import org.assertj.core.api.InstanceOfAssertFactories;
import org.junit.jupiter.api.Test;
import org.springaicommunity.session.turn.Question;
import org.springaicommunity.session.turn.StopReason;
import org.springaicommunity.session.turn.TurnEventTypes;
import org.springaicommunity.session.turn.TurnInProgressException;
import org.springaicommunity.session.turn.TurnNoLongerRunsException;
import org.springaicommunity.session.turn.TurnParkedException;
import org.springaicommunity.session.turn.TurnService;
import org.springaicommunity.session.turn.TurnStatus;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.AgentRun;
import org.springframework.ai.agent.AgentRunResult;
import org.springframework.ai.agent.ExecutionContextPropagation;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.RunException;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.SelectionPolicy;
import org.springframework.ai.agent.chatclient.ChatClientAgent;
import org.springframework.ai.agent.checkpoint.CheckpointFeature;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.agent.graph.builtins.ToolCallLoop;
import org.springframework.ai.agent.test.ScriptedChatModel;
import org.springframework.ai.agent.tools.ToolCallInterceptor;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;
import org.springframework.ai.session.CreateSessionRequest;
import org.springframework.ai.session.DefaultSessionService;
import org.springframework.ai.session.EventType;
import org.springframework.ai.session.InMemorySessionRepository;
import org.springframework.ai.session.SessionEvent;
import org.springframework.ai.session.SessionRepository;
import org.springframework.ai.session.SessionService;
import org.springframework.ai.session.compaction.CompactionStrategy;
import org.springframework.ai.session.compaction.WindowCompactionStrategy;
import org.springframework.core.ParameterizedTypeReference;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;

/**
 * A run kept in its session by the {@link SessionCheckpointFeature}: what each step
 * writes, and how a run goes on after a failure, a restart, an answer, and a take-over.
 *
 * @author Christian Tzolov
 */
class SessionCheckpointFeatureTests {

	private static final RunIdentification RUN_IDENTIFICATION = new RunIdentification("trip-1", "run-1");

	private final AtomicInteger appendCount = new AtomicInteger();

	/**
	 * The number of the append that fails, counted from the first one, or 0 for none.
	 */
	private final AtomicInteger failingAppendNumber = new AtomicInteger();

	/**
	 * The number of the append before which the session is compacted to its last turn,
	 * counted from the first one, or 0 for none.
	 */
	private final AtomicInteger compactingBeforeAppendNumber = new AtomicInteger();

	/**
	 * Whether the store refuses to append on an interrupted thread, as a store with
	 * blocking I/O does.
	 */
	private final AtomicBoolean refusingInterruptedThreads = new AtomicBoolean();

	/**
	 * Whether the next lookup that does not find its session is followed at once by
	 * another run that creates it. The lookup still answers that there is no session.
	 * Happens once, then the switch is off again.
	 */
	private final AtomicBoolean creatingSessionAfterNextLookup = new AtomicBoolean();

	/**
	 * What happens on the session right after the next append that completes a run, as
	 * when another run starts there at once. Happens once.
	 */
	private final AtomicReference<Runnable> afterNextCompletionAppend = new AtomicReference<>();

	private final SessionService sessionService = injectFaults(
			DefaultSessionService.builder().sessionRepository(createSessionRepository()).build());

	private final TurnService turnService = new TurnService(this.sessionService);

	private final WeatherTools weatherTools = new WeatherTools();

	@Test
	void eachStepIsOneAppendOfItsMessagesAndItsCheckpoint() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");

		assertThat(createWeatherAgent(chatModel).result("Weather in Paris?", RUN_IDENTIFICATION).output())
			.isEqualTo("Sunny in Paris");

		assertThat(readSessionLog()).containsExactly("TURN.STATUS RUNNING", "AGENT.RUN",
				// nodeSendInput: the request and the reply of the model
				"USER", "ASSISTANT", "AGENT.CHECKPOINT nodeSendInput",
				// nodeExecuteTool: the results are the output of the node
				"AGENT.CHECKPOINT nodeExecuteTool",
				// nodeSendToolResult: the results and the answer
				"TOOL", "ASSISTANT", "AGENT.CHECKPOINT nodeSendToolResult", "TURN.STATUS IDLE END_TURN");
		assertThat(this.sessionService.getActiveMessages("trip-1")).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL, MessageType.ASSISTANT);
		// The start, three steps and the end: five appends for ten events
		assertThat(this.appendCount).hasValue(5);
	}

	@Test
	void checkpointOfSubagentLeavesOutMessagesOfItsParent() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Paris is lovely")
			.reply("Sunny in Paris")
			.reply("Rainy tomorrow");

		AtomicBoolean shouldFail = new AtomicBoolean(true);
		Agent<String, String> agent = createResearchingAgent(chatModel, shouldFail, false);
		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("I am going to Paris", RUN_IDENTIFICATION));

		// The subagent started from the two messages of its parent, which are in the
		// session. Its checkpoint holds only the two it added
		assertThat(getSubagentLevel(findNewestEventOfType(AgentEventTypes.CHECKPOINT)))
			.containsEntry("parentMessageCount", 2)
			.extractingByKey("serializedConversation", InstanceOfAssertFactories.LIST)
			.hasSize(2);

		shouldFail.set(false);
		assertThat(agent.result("I am going to Paris", RUN_IDENTIFICATION).output()).isEqualTo("Rainy tomorrow");

		// It goes on with the whole conversation
		assertThat(chatModel.lastPrompt().getInstructions()).extracting(Message::getText)
			.containsExactly("I am going to Paris", "Paris is lovely", "Weather in Paris?", "Sunny in Paris",
					"And tomorrow?");

		// So do the checkpoints of the attempt that went on, which read the messages back
		SessionEvent checkpointAfterFollowUp = this.sessionService.getEvents("trip-1")
			.stream()
			.filter(event -> event.getType().equals(AgentEventTypes.CHECKPOINT))
			.filter(event -> "followUp".equals(getSubagentLevel(event).get("name")))
			.findFirst()
			.orElseThrow();

		assertThat(getSubagentLevel(checkpointAfterFollowUp)).containsEntry("parentMessageCount", 2)
			.extractingByKey("serializedConversation", InstanceOfAssertFactories.LIST)
			.hasSize(4);
	}

	@Test
	@SuppressWarnings("unchecked")
	void subgraphOfSubagentGoesOnWithWholeConversation() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Paris is lovely")
			.reply("Sunny in Paris")
			.reply("Rainy tomorrow");

		AtomicBoolean shouldFail = new AtomicBoolean(true);
		Agent<String, String> agent = createResearchingAgent(chatModel, shouldFail, true);
		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("I am going to Paris", RUN_IDENTIFICATION));

		// The subgraph shares the conversation of the subagent, so it stores nothing
		Map<String, Object> subagentLevel = getSubagentLevel(findNewestEventOfType(AgentEventTypes.CHECKPOINT));
		assertThat(subagentLevel).containsEntry("parentMessageCount", 2)
			.extractingByKey("serializedConversation", InstanceOfAssertFactories.LIST)
			.hasSize(2);
		assertThat((Map<String, Object>) subagentLevel.get("child")).containsEntry("parentMessageCount", 4)
			.extractingByKey("serializedConversation", InstanceOfAssertFactories.LIST)
			.isEmpty();

		shouldFail.set(false);
		assertThat(agent.result("I am going to Paris", RUN_IDENTIFICATION).output()).isEqualTo("Rainy tomorrow");

		assertThat(chatModel.lastPrompt().getInstructions()).extracting(Message::getText)
			.containsExactly("I am going to Paris", "Paris is lovely", "Weather in Paris?", "Sunny in Paris",
					"And tomorrow?");
	}

	@Test
	void completedRunIsFollowedByCompactionOfItsSession() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Rome is lovely")
			.reply("Paris is lovely")
			.reply("Sunny in Paris");
		Agent<String, String> agent = createCompactingWeatherAgent(chatModel);

		// One turn: nothing leaves the conversation
		agent.result("I am going to Rome", new RunIdentification("trip-1", "run-0"));
		assertThat(readSessionLog()).doesNotContain("COMPACTION");

		agent.result("I am going to Paris", RUN_IDENTIFICATION);

		// The compaction follows the end of the session turn, and covers the first run
		List<String> sessionLog = readSessionLog();
		assertThat(sessionLog.subList(sessionLog.size() - 2, sessionLog.size()))
			.containsExactly("TURN.STATUS IDLE END_TURN", "COMPACTION");
		assertThat(this.sessionService.getActiveMessages("trip-1")).extracting(Message::getText)
			.containsExactly("I am going to Paris", "Paris is lovely");

		// The next run starts from the compacted conversation
		agent.result("Weather in Paris?", new RunIdentification("trip-1", "run-2"));
		assertThat(chatModel.getPrompts().get(2).getInstructions()).extracting(Message::getText)
			.containsExactly("I am going to Paris", "Paris is lovely", "Weather in Paris?");
	}

	@Test
	void failedRunIsCompactedOnlyOnceItCompletes() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Rome is lovely")
			.replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.failure("model down")
			.reply("Sunny in Paris");
		Agent<String, String> agent = createCompactingWeatherAgent(chatModel);
		agent.result("I am going to Rome", new RunIdentification("trip-1", "run-0"));

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?", RUN_IDENTIFICATION));

		// The failed run may go on, so its session is not compacted
		assertThat(readSessionLog()).doesNotContain("COMPACTION");

		assertThat(agent.result("Weather in Paris?", RUN_IDENTIFICATION).output()).isEqualTo("Sunny in Paris");

		// The run went on from its checkpoint, and its completion compacted the session
		assertThat(this.weatherTools.invocations).hasValue(1);
		assertThat(readSessionLog()).endsWith("TURN.STATUS IDLE END_TURN", "COMPACTION");
		assertThat(this.sessionService.getActiveMessages("trip-1")).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL, MessageType.ASSISTANT);
	}

	@Test
	void parkedRunIsCompactedOnlyOnceItCompletes() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Rome is lovely")
			.replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		createCompactingWeatherAgent(chatModel).result("I am going to Rome", new RunIdentification("trip-1", "run-0"));

		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.tools(this.weatherTools)
			.interceptor(createApprovalInterceptor())
			.enable(createCompactingFeature())
			.build();

		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?", RUN_IDENTIFICATION));

		// The run waits for an answer, so its session is not compacted
		assertThat(this.turnService.status("trip-1").isParked()).isTrue();
		assertThat(readSessionLog()).doesNotContain("COMPACTION");

		assertThat(agent.resumeResult(RUN_IDENTIFICATION, "approved").output()).isEqualTo("Sunny in Paris");
		assertThat(readSessionLog()).endsWith("TURN.STATUS IDLE END_TURN", "COMPACTION");
	}

	@Test
	void failingCompactionDoesNotFailCompletedRun() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Paris is lovely");
		AtomicBoolean strategyCalled = new AtomicBoolean();
		CompactionStrategy failingStrategy = request -> {
			strategyCalled.set(true);
			throw new IllegalStateException("summarizer down");
		};

		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.enable(new SessionCheckpointFeature(this.sessionService, request -> true, failingStrategy))
			.build();

		assertThat(agent.result("I am going to Paris", RUN_IDENTIFICATION).output()).isEqualTo("Paris is lovely");

		assertThat(strategyCalled).isTrue();
		assertThat(this.turnService.status("trip-1").stopReason()).isEqualTo(StopReason.END_TURN);
		assertThat(readSessionLog()).doesNotContain("COMPACTION");
	}

	@Test
	void compactionIsDroppedWhenAnotherRunStartedSinceCompletion() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Rome is lovely")
			.reply("Berlin is lovely")
			.reply("Paris is lovely")
			.reply("Sunny in Paris")
			.reply("Rainy tomorrow")
			.reply("Vienna is lovely");
		createWeatherAgent(chatModel).result("I am going to Rome", new RunIdentification("trip-1", "run-0"));

		// Another run starts on the session right after the completion, before the
		// compaction reads the session, and fails inside a subagent that started from
		// the messages of the session
		AtomicBoolean anotherRunShouldFail = new AtomicBoolean(true);
		Agent<String, String> anotherAgent = createResearchingAgent(chatModel, anotherRunShouldFail, false);
		this.afterNextCompletionAppend.set(() -> assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> anotherAgent.result("I am going to Paris", RUN_IDENTIFICATION)));

		assertThat(createCompactingWeatherAgent(chatModel)
			.result("I am going to Berlin", new RunIdentification("trip-1", "run-2"))
			.output()).isEqualTo("Berlin is lovely");

		// The compaction would have covered messages the subagent started from
		assertThat(getSubagentLevel(findNewestEventOfType(AgentEventTypes.CHECKPOINT)))
			.containsEntry("parentMessageCount", 6);
		assertThat(readSessionLog()).doesNotContain("COMPACTION");

		// So the other run still goes on from its checkpoint
		anotherRunShouldFail.set(false);
		assertThat(anotherAgent.result("I am going to Paris", RUN_IDENTIFICATION).output()).isEqualTo("Rainy tomorrow");

		// The compaction that was dropped is made when the next run completes
		createCompactingWeatherAgent(chatModel).result("I am going to Vienna",
				new RunIdentification("trip-1", "run-3"));
		assertThat(readSessionLog()).endsWith("TURN.STATUS IDLE END_TURN", "COMPACTION");
		assertThat(this.sessionService.getActiveMessages("trip-1")).extracting(Message::getText)
			.containsExactly("I am going to Vienna", "Vienna is lovely");
	}

	@Test
	void compactionIsDroppedWhenAnotherRunStartsMeanwhile() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Rome is lovely")
			.reply("Berlin is lovely")
			.reply("Paris is lovely")
			.reply("Sunny in Paris")
			.reply("Rainy tomorrow");
		createWeatherAgent(chatModel).result("I am going to Rome", new RunIdentification("trip-1", "run-0"));

		// Another run starts on the session while the compaction is decided, and fails
		// inside a subagent that started from the messages of the session
		AtomicBoolean anotherRunShouldFail = new AtomicBoolean(true);
		Agent<String, String> anotherAgent = createResearchingAgent(chatModel, anotherRunShouldFail, false);
		CompactionStrategy windowStrategy = WindowCompactionStrategy.builder().lastTurns(1).build();
		CompactionStrategy overtakenStrategy = request -> {
			assertThatExceptionOfType(RunException.class)
				.isThrownBy(() -> anotherAgent.result("I am going to Paris", RUN_IDENTIFICATION));
			return windowStrategy.compact(request);
		};

		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.enable(new SessionCheckpointFeature(this.sessionService, request -> true, overtakenStrategy))
			.build();

		assertThat(agent.result("I am going to Berlin", new RunIdentification("trip-1", "run-2")).output())
			.isEqualTo("Berlin is lovely");

		// The compaction would have covered messages the subagent started from
		assertThat(getSubagentLevel(findNewestEventOfType(AgentEventTypes.CHECKPOINT)))
			.containsEntry("parentMessageCount", 6);
		assertThat(readSessionLog()).doesNotContain("COMPACTION");

		// So the other run still goes on from its checkpoint
		anotherRunShouldFail.set(false);
		assertThat(anotherAgent.result("I am going to Paris", RUN_IDENTIFICATION).output()).isEqualTo("Rainy tomorrow");
	}

	@Test
	void subagentCannotGoOnAfterCompactionOfItsParent() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Rome is lovely")
			.reply("Paris is lovely")
			.reply("Sunny in Paris");

		createWeatherAgent(chatModel).result("I am going to Rome", new RunIdentification("trip-1", "run-0"));
		Agent<String, String> agent = createResearchingAgent(chatModel, new AtomicBoolean(true), false);
		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("I am going to Paris", RUN_IDENTIFICATION));
		assertThat(getSubagentLevel(findNewestEventOfType(AgentEventTypes.CHECKPOINT)))
			.containsEntry("parentMessageCount", 4);

		// The messages the subagent started from are no longer the head of the session
		assertThat(this.sessionService
			.compact("trip-1", request -> true, WindowCompactionStrategy.builder().lastTurns(1).build())
			.coveredEvents()).isNotEmpty();

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("I am going to Paris", RUN_IDENTIFICATION))
			.havingCause()
			.withMessageContaining("changed since the checkpoint was written")
			.withMessageContaining("another run id");
		assertThat(this.turnService.status("trip-1").stopReason()).isEqualTo(StopReason.ERROR);
	}

	@Test
	void subagentCannotGoOnAfterCompactionWhileItsRunWasRunning() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Rome is lovely")
			.reply("Paris is lovely")
			.reply("Sunny in Paris");

		createWeatherAgent(chatModel).result("I am going to Rome", new RunIdentification("trip-1", "run-0"));

		// The session is compacted before the third append of the run, the first step
		// of its subagent, while the run holds four messages in memory
		this.compactingBeforeAppendNumber.set(this.appendCount.get() + 3);

		Agent<String, String> agent = createResearchingAgent(chatModel, new AtomicBoolean(true), false);
		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("I am going to Paris", RUN_IDENTIFICATION));

		// The checkpoint is newer than the compaction, and counts messages the session
		// no longer shows
		assertThat(readNewestCheckpointState()).containsEntry("mainMessageCount", 4);
		assertThat(getSubagentLevel(findNewestEventOfType(AgentEventTypes.CHECKPOINT)))
			.containsEntry("parentMessageCount", 4);
		assertThat(this.sessionService.getActiveMessages("trip-1")).hasSize(2);

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("I am going to Paris", RUN_IDENTIFICATION))
			.havingCause()
			.withMessageContaining("changed since the checkpoint was written")
			.withMessageContaining("another run id");
		assertThat(this.turnService.status("trip-1").stopReason()).isEqualTo(StopReason.ERROR);
	}

	@Test
	@SuppressWarnings("unchecked")
	void subagentThatInheritsNothingGoesOnAfterCompactionOfItsParent() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Rome is lovely")
			.reply("Paris is lovely")
			.reply("Sunny in Paris")
			.reply("Rainy tomorrow");

		createWeatherAgent(chatModel).result("I am going to Rome", new RunIdentification("trip-1", "run-0"));

		AtomicBoolean shouldFail = new AtomicBoolean(true);
		Agent<String, String> agent = createResearchingAgent(chatModel, shouldFail, true,
				ExecutionContextPropagation.ISOLATED);
		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("I am going to Paris", RUN_IDENTIFICATION));

		// The subagent started empty. Its subgraph inherits from it, not from the session
		Map<String, Object> subagentLevel = getSubagentLevel(findNewestEventOfType(AgentEventTypes.CHECKPOINT));
		assertThat(subagentLevel).doesNotContainKey("parentMessageCount");
		assertThat((Map<String, Object>) subagentLevel.get("child")).containsEntry("parentMessageCount", 2);

		assertThat(this.sessionService
			.compact("trip-1", request -> true, WindowCompactionStrategy.builder().lastTurns(1).build())
			.coveredEvents()).isNotEmpty();

		shouldFail.set(false);
		assertThat(agent.result("I am going to Paris", RUN_IDENTIFICATION).output()).isEqualTo("Rainy tomorrow");

		assertThat(chatModel.lastPrompt().getInstructions()).extracting(Message::getText)
			.containsExactly("Weather in Paris?", "Sunny in Paris", "And tomorrow?");
	}

	@Test
	void damagedCheckpointIsNotTakenForMissingOne() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Paris is lovely").reply("Sunny in Paris");

		Agent<String, String> agent = createResearchingAgent(chatModel, new AtomicBoolean(true), false);
		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("I am going to Paris", RUN_IDENTIFICATION));

		// The session reads a damaged payload as an empty one
		this.sessionService
			.appendEvent(SessionEvent.builder().sessionId("trip-1").type(AgentEventTypes.CHECKPOINT).build());
		int messageCount = this.sessionService.getActiveMessages("trip-1").size();

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("I am going to Paris", RUN_IDENTIFICATION))
			.havingCause()
			.withMessageContaining("cannot be read")
			.withMessageContaining("another run id");

		// The run did not start again on top of its steps
		assertThat(this.sessionService.getActiveMessages("trip-1")).hasSize(messageCount);
		assertThat(this.turnService.status("trip-1").stopReason()).isEqualTo(StopReason.ERROR);
	}

	@Test
	void completionOnInterruptedThreadDoesNotLeaveSessionRunning() {
		Node<String, String> lastNode = AgentNodes.builder("last")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> text)
			.build();

		// The run is cancelled after its last step
		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, lastNode).transformingEdge(lastNode, g.end, text -> {
				Thread.currentThread().interrupt();
				return text;
			}));

		Agent<String, String> agent = GraphAgent.builder(graph)
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();

		this.refusingInterruptedThreads.set(true);

		try {
			assertThatExceptionOfType(RuntimeException.class)
				.isThrownBy(() -> agent.result("step", RUN_IDENTIFICATION));
		}
		finally {
			Thread.interrupted();
		}

		assertThat(this.turnService.status("trip-1").stopReason()).isEqualTo(StopReason.ERROR);
	}

	@Test
	void checkpointOfMainConversationHoldsNoMessages() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Paris is lovely");

		createWeatherAgent(chatModel).result("I am going to Paris", RUN_IDENTIFICATION);

		Map<String, Object> checkpointState = readNewestCheckpointState();
		assertThat((List<?>) checkpointState.get("serializedConversation")).isEmpty();
	}

	@Test
	void runOnSameSessionContinuesConversation() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Paris is lovely").reply("Pack an umbrella");
		Agent<String, String> agent = createWeatherAgent(chatModel);
		agent.result("I am going to Paris", RUN_IDENTIFICATION);

		AgentRunResult<String> runResult = agent.result("What should I pack?",
				new RunIdentification("trip-1", "run-2"));

		assertThat(runResult.messages()).extracting(Message::getText)
			.containsExactly("I am going to Paris", "Paris is lovely", "What should I pack?", "Pack an umbrella");
	}

	@Test
	void failedRunGoesOnFromItsNewestCheckpoint() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.failure("model down")
			.reply("Sunny in Paris");

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> createWeatherAgent(chatModel).result("Weather in Paris?", RUN_IDENTIFICATION));

		TurnStatus failedStatus = this.turnService.status("trip-1");
		assertThat(failedStatus.stopReason()).isEqualTo(StopReason.ERROR);
		assertThat(failedStatus.runId()).isEqualTo("run-1");
		assertThat(readNewestRunError()).contains("model down");
		// The tool results are in the checkpoint only, the call is open in the log
		assertThat(this.sessionService.getActiveMessages("trip-1")).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT);

		// Another agent instance with another feature instance, as after a restart
		assertThat(createWeatherAgent(chatModel).result("Weather in Paris?", RUN_IDENTIFICATION).output())
			.isEqualTo("Sunny in Paris");

		// The tool ran once: its results came from the checkpoint
		assertThat(this.weatherTools.invocations).hasValue(1);
		assertThat(chatModel.lastPrompt().getInstructions()).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL);
		assertThat(this.turnService.status("trip-1").stopReason()).isEqualTo(StopReason.END_TURN);
		assertThat(this.sessionService.getActiveMessages("trip-1")).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL, MessageType.ASSISTANT);
	}

	@Test
	void anotherRunAnswersToolCallFailedRunLeftOpen() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.failure("model down")
			.reply("Cloudy in Rome");

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> createWeatherAgent(chatModel).result("Weather in Paris?", RUN_IDENTIFICATION));

		RunIdentification anotherRunIdentification = new RunIdentification("trip-1", "run-2");
		assertThat(createWeatherAgent(chatModel).result("Weather in Rome?", anotherRunIdentification).output())
			.isEqualTo("Cloudy in Rome");

		// The new run did not go on with the failed one: its tool call got no result
		List<Message> promptMessages = chatModel.lastPrompt().getInstructions();
		assertThat(promptMessages).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL, MessageType.USER);
		assertThat(((ToolResponseMessage) promptMessages.get(2)).getResponses())
			.extracting(ToolResponseMessage.ToolResponse::responseData)
			.containsExactly(SessionCheckpointFeature.UNANSWERED_TOOL_RESULT);
		assertThat(this.weatherTools.invocations).hasValue(1);
		// The answer is written with the start of the run, in one append
		assertThat(readSessionLog()).containsSequence("TURN.STATUS IDLE ERROR", "TURN.STATUS RUNNING", "AGENT.RUN",
				"TOOL", "USER", "ASSISTANT", "AGENT.CHECKPOINT nodeSendInput", "TURN.STATUS IDLE END_TURN");
	}

	@Test
	void resumeCallGoesOnWithFailedRunToo() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.failure("model down")
			.reply("Sunny in Paris");

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> createWeatherAgent(chatModel).result("Weather in Paris?", RUN_IDENTIFICATION));

		// The core refuses a resume call without a value
		assertThat(createWeatherAgent(chatModel).resumeResult(RUN_IDENTIFICATION, "go on").output())
			.isEqualTo("Sunny in Paris");
	}

	@Test
	void callWithAnotherInputDoesNotGoOnWithFailedRun() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.failure("model down")
			.reply("Sunny in Paris");

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> createWeatherAgent(chatModel).result("Weather in Paris?", RUN_IDENTIFICATION));

		// The run would go on from its checkpoint, and drop the new input
		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> createWeatherAgent(chatModel).result("Weather in Rome?", RUN_IDENTIFICATION))
			.havingCause()
			.withMessageContaining("was started with another input");

		// The refused call did no step: it only recorded its attempt
		assertThat(this.weatherTools.invocations).hasValue(1);
		assertThat(this.turnService.status("trip-1").stopReason()).isEqualTo(StopReason.ERROR);
		assertThat(readNewestRunError()).contains("was started with another input");
		assertThat(readSessionLog().stream().filter(description -> description.startsWith("AGENT.CHECKPOINT")))
			.containsExactly("AGENT.CHECKPOINT nodeSendInput", "AGENT.CHECKPOINT nodeExecuteTool");

		// The run still goes on with the input it was started with
		assertThat(createWeatherAgent(chatModel).result("Weather in Paris?", RUN_IDENTIFICATION).output())
			.isEqualTo("Sunny in Paris");
		assertThat(this.weatherTools.invocations).hasValue(1);
	}

	@Test
	void callWithSameTypedInputGoesOnWithFailedRun() {
		AtomicBoolean shouldFail = new AtomicBoolean(true);
		AtomicInteger planRunCount = new AtomicInteger();

		Node<TripRequest, String> planNode = AgentNodes.builder("plan")
			.inputType(TripRequest.class)
			.outputType(String.class)
			.action((tripRequest, ctx) -> {
				planRunCount.incrementAndGet();
				return "Trip to " + tripRequest.city();
			})
			.build();

		Node<String, String> bookNode = AgentNodes.builder("book")
			.inputType(String.class)
			.outputType(String.class)
			.action((plan, ctx) -> {
				if (shouldFail.get()) {
					throw new IllegalStateException("simulated failure");
				}
				return plan + " is booked";
			})
			.build();

		Graph<TripRequest, String> graph = Graph.builder()
			.inputType(TripRequest.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, planNode).edge(planNode, bookNode).edge(bookNode, g.end));

		Agent<TripRequest, String> agent = GraphAgent.builder(graph)
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();

		TripRequest tripRequest = new TripRequest("Lisbon", 120_000L, List.of("Ana", "Ben"));
		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result(tripRequest, RUN_IDENTIFICATION));
		shouldFail.set(false);

		// An input that differs in one value is another input
		TripRequest changedTripRequest = new TripRequest("Lisbon", 150_000L, List.of("Ana", "Ben"));
		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result(changedTripRequest, RUN_IDENTIFICATION))
			.havingCause()
			.withMessageContaining("was started with another input");

		// An equal input passes, although the checkpoint holds its numbers as other
		// types than the call does
		TripRequest equalTripRequest = new TripRequest("Lisbon", 120_000L, List.of("Ana", "Ben"));
		assertThat(agent.result(equalTripRequest, RUN_IDENTIFICATION).output()).isEqualTo("Trip to Lisbon is booked");
		assertThat(planRunCount).hasValue(1);
	}

	@Test
	void checkpointWrittenAfterResumeCallKeepsInputOfRun() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.failure("model down")
			.reply("Sunny in Paris");
		Agent<String, String> agent = createApprovingAgent(chatModel);

		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?", RUN_IDENTIFICATION));

		// A resume call has no input. Its attempt writes the checkpoint of the tool
		// node, and then fails
		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.resumeResult(RUN_IDENTIFICATION, "approved"));

		assertThat(readNewestCheckpointState()).containsEntry("name", "nodeExecuteTool")
			.containsEntry("serializedInputValue", "Weather in Paris?");

		// So a later call is still checked against the input of the run
		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("Weather in Rome?", RUN_IDENTIFICATION))
			.havingCause()
			.withMessageContaining("was started with another input");

		assertThat(agent.result("Weather in Paris?", RUN_IDENTIFICATION).output()).isEqualTo("Sunny in Paris");
		assertThat(this.weatherTools.invocations).hasValue(1);
	}

	@Test
	void runGoesOnInsideSubgraphThatSharesMainConversation() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.failure("model down")
			.reply("Sunny in Paris");

		Node<String, String> weatherNode = AgentNodes.subgraph("weather", ToolCallLoop.create());

		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, weatherNode).edge(weatherNode, g.end));

		Agent<String, String> agent = ModelGraphAgent.builder(graph, chatModel)
			.tools(this.weatherTools)
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?", RUN_IDENTIFICATION));

		// Neither level stores the main conversation: it is the active view of the
		// session
		Map<String, Object> rootLevel = readNewestCheckpointState();
		Map<?, ?> subgraphLevel = (Map<?, ?>) rootLevel.get("child");
		assertThat(rootLevel.get("name")).isEqualTo("weather");
		assertThat(subgraphLevel.get("name")).isEqualTo("nodeExecuteTool");
		assertThat((List<?>) rootLevel.get("serializedConversation")).isEmpty();
		assertThat((List<?>) subgraphLevel.get("serializedConversation")).isEmpty();

		assertThat(agent.result("Weather in Paris?", RUN_IDENTIFICATION).output()).isEqualTo("Sunny in Paris");

		assertThat(this.weatherTools.invocations).hasValue(1);
		assertThat(chatModel.lastPrompt().getInstructions()).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL);
		assertThat(this.sessionService.getActiveMessages("trip-1")).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL, MessageType.ASSISTANT);
	}

	@Test
	void runGoesOnInsideSubagentWithItsPrivateConversation() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Sunny in Paris").reply("Rainy tomorrow");
		AtomicBoolean shouldFail = new AtomicBoolean(true);

		Node<String, String> askNode = AgentNodes.builder("ask")
			.inputType(String.class)
			.outputType(String.class)
			.actionWithModel((question, ctx) -> ctx.call(new UserMessage(question)).getText())
			.build();

		Node<String, String> mayFailNode = AgentNodes.builder("mayFail")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> {
				if (shouldFail.get()) {
					throw new IllegalStateException("simulated failure");
				}
				return "And tomorrow?";
			})
			.build();

		var followUpNode = AgentNodes.callModel("followUp");

		Graph<String, String> innerGraph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, askNode)
				.edge(askNode, mayFailNode)
				.edge(mayFailNode, followUpNode)
				.transformingEdge(followUpNode, g.end, AssistantMessage::getText));

		Agent<String, String> researcherAgent = ModelGraphAgent.builder(innerGraph, chatModel).build();
		Node<String, String> researchNode = AgentNodes.subAgent("research", researcherAgent,
				ExecutionContextPropagation.FORKED);

		Graph<String, String> outerGraph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, researchNode).edge(researchNode, g.end));

		Agent<String, String> agent = GraphAgent.builder(outerGraph)
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?", RUN_IDENTIFICATION));

		// The private conversation of the subagent is not in the session, so the
		// checkpoint holds it
		Map<String, Object> rootLevel = readNewestCheckpointState();
		Map<?, ?> subagentLevel = (Map<?, ?>) rootLevel.get("child");
		assertThat((List<?>) rootLevel.get("serializedConversation")).isEmpty();
		assertThat((List<?>) subagentLevel.get("serializedConversation")).hasSize(2);

		shouldFail.set(false);
		assertThat(agent.result("Weather in Paris?", RUN_IDENTIFICATION).output()).isEqualTo("Rainy tomorrow");

		assertThat(chatModel.lastPrompt().getInstructions()).extracting(Message::getText)
			.containsExactly("Weather in Paris?", "Sunny in Paris", "And tomorrow?");
		assertThat(this.sessionService.getActiveMessages("trip-1")).isEmpty();
	}

	@Test
	void runIdUsedAgainAfterItCompletedStartsFromScratch() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Paris is lovely").reply("Pack an umbrella");
		Agent<String, String> agent = createWeatherAgent(chatModel);
		agent.result("I am going to Paris", RUN_IDENTIFICATION);

		// The checkpoints of the completed attempt series are in the log, and are not
		// used
		assertThat(agent.result("What should I pack?", RUN_IDENTIFICATION).output()).isEqualTo("Pack an umbrella");

		assertThat(chatModel.lastPrompt().getInstructions()).extracting(Message::getText)
			.containsExactly("I am going to Paris", "Paris is lovely", "What should I pack?");
	}

	@Test
	@SuppressWarnings("unchecked")
	void interruptionParksSessionAndAnswerGoesOn() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		Agent<String, String> agent = createApprovingAgent(chatModel);

		InteractionRequiredException interruption = assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?", RUN_IDENTIFICATION))
			.actual();

		assertThat(this.turnService.status("trip-1").isParked()).isTrue();

		SessionEvent pendingQuestionEvent = this.turnService.pendingQuestion("trip-1");
		assertThat(pendingQuestionEvent).isNotNull();

		Question question = Question.from(pendingQuestionEvent);
		assertThat(question.kind()).isEqualTo(AgentEventTypes.QUESTION_KIND);
		assertThat((Map<String, Object>) question.payload())
			.containsEntry(AgentEventTypes.QUESTION_PAYLOAD, "Approve getWeather?")
			.containsEntry(AgentEventTypes.QUESTION_PATH, interruption.getPath());
		assertThat(this.weatherTools.invocations).hasValue(0);

		// The session waits: another run is refused, and so is the same run without an
		// answer
		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("What should I pack?", new RunIdentification("trip-1", "run-2")))
			.withCauseInstanceOf(TurnParkedException.class);
		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?", RUN_IDENTIFICATION))
			.withCauseInstanceOf(TurnParkedException.class);
		assertThat(this.turnService.status("trip-1").isParked()).isTrue();

		// Another agent instance, as after a restart
		assertThat(createApprovingAgent(chatModel).resumeResult(RUN_IDENTIFICATION, "approved").output())
			.isEqualTo("Sunny in Paris");

		assertThat(this.weatherTools.invocations).hasValue(1);
		assertThat(chatModel.getPrompts()).hasSize(2);
		assertThat(this.turnService.pendingQuestion("trip-1")).isNull();
		assertThat(this.turnService.status("trip-1").stopReason()).isEqualTo(StopReason.END_TURN);
		assertThat(readSessionLog()).containsSubsequence("AGENT.CHECKPOINT nodeSendInput", "TURN.QUESTION",
				"TURN.STATUS IDLE REQUIRES_ACTION", "TURN.ANSWER", "TURN.STATUS RUNNING", "AGENT.RUN",
				"AGENT.CHECKPOINT nodeExecuteTool");
	}

	@Test
	void resumeCallWithoutAnswerDoesNotLoseRun() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		Agent<String, String> agent = createApprovingAgent(chatModel);
		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?", RUN_IDENTIFICATION));

		// The core refuses the call after the run hooks have started the run
		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.resumeResult(RUN_IDENTIFICATION, null))
			.havingCause()
			.withMessageContaining("has nothing to resume");
		// So the question no longer waits, and the attempt ends as a failed one
		assertThat(this.turnService.pendingQuestion("trip-1")).isNull();
		assertThat(this.turnService.status("trip-1").stopReason()).isEqualTo(StopReason.ERROR);

		// A failed run goes on from its newest checkpoint, where it asks again
		assertThat(agent.resumeResult(RUN_IDENTIFICATION, "approved").output()).isEqualTo("Sunny in Paris");
		assertThat(this.weatherTools.invocations).hasValue(1);
	}

	@Test
	void onlyRunThatAskedCanGoOnWithAnswer() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}");
		Agent<String, String> agent = createApprovingAgent(chatModel);
		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?", RUN_IDENTIFICATION));

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.resumeResult(new RunIdentification("trip-1", "run-2"), "approved"))
			.havingCause()
			.withMessageContaining("waits for an answer to run 'run-1'");

		assertThat(this.turnService.status("trip-1").isParked()).isTrue();
		assertThat(this.turnService.pendingQuestion("trip-1")).isNotNull();
	}

	@Test
	void interruptionBeforeFirstCheckpointEndsTurnWithError() {
		Node<String, String> askNode = AgentNodes.interrupt("ask", String.class, String.class, text -> "Go on?");

		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, askNode).edge(askNode, g.end));

		Agent<String, String> agent = GraphAgent.builder(graph)
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();

		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Paris", RUN_IDENTIFICATION));

		// The run cannot go on after an answer, so it does not hold the session
		assertThat(this.turnService.status("trip-1").stopReason()).isEqualTo(StopReason.ERROR);
		assertThat(this.turnService.pendingQuestion("trip-1")).isNull();
		assertThat(readNewestRunError()).contains("before its first checkpoint");
	}

	@Test
	void interruptionBeforeFirstCheckpointOnInterruptedThreadDoesNotLeaveSessionRunning() {
		// The run is cancelled as its first node asks a person
		Node<String, String> askNode = AgentNodes.builder("ask")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> {
				Thread.currentThread().interrupt();
				throw new InteractionRequiredException("Go on?", ctx.getRunId(), ctx.getPath());
			})
			.build();

		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, askNode).edge(askNode, g.end));

		Agent<String, String> agent = GraphAgent.builder(graph)
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();

		this.refusingInterruptedThreads.set(true);

		try {
			assertThatExceptionOfType(RuntimeException.class)
				.isThrownBy(() -> agent.result("Paris", RUN_IDENTIFICATION));
		}
		finally {
			Thread.interrupted();
		}

		assertThat(this.turnService.status("trip-1").stopReason()).isEqualTo(StopReason.ERROR);
		assertThat(readNewestRunError()).contains("before its first checkpoint");
	}

	@Test
	void resumeCallOnFailedRunWithoutCheckpointWritesNothing() {
		ScriptedChatModel chatModel = new ScriptedChatModel().failure("model down");
		Agent<String, String> agent = createWeatherAgent(chatModel);
		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?", RUN_IDENTIFICATION));

		List<String> logBefore = readSessionLog();

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.resumeResult(RUN_IDENTIFICATION, "approved"))
			.havingCause()
			.withMessageContaining("the run has no checkpoint");

		assertThat(readSessionLog()).isEqualTo(logBefore);
	}

	@Test
	void completionThatCannotBeWrittenDoesNotLeaveSessionRunning() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Paris is lovely");
		Agent<String, String> agent = createWeatherAgent(chatModel);
		// The start, one step, then the end
		this.failingAppendNumber.set(3);

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("I am going to Paris", RUN_IDENTIFICATION))
			.havingCause()
			.withMessageContaining("store down");

		assertThat(this.turnService.status("trip-1").stopReason()).isEqualTo(StopReason.ERROR);

		// The step is in the log, so the next attempt ends the run without calling the
		// model
		assertThat(agent.result("I am going to Paris", RUN_IDENTIFICATION).output()).isEqualTo("Paris is lovely");
		assertThat(chatModel.getPrompts()).hasSize(1);
		assertThat(this.turnService.status("trip-1").stopReason()).isEqualTo(StopReason.END_TURN);
	}

	@Test
	void interruptionWhoseQuestionCannotBeStoredDoesNotLeaveSessionRunning() {
		Object unreadablePayload = new Object() {
			@SuppressWarnings("unused")
			public String getText() {
				throw new IllegalStateException("unreadable");
			}
		};

		Node<String, String> firstNode = AgentNodes.builder("first")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> text)
			.build();

		Node<String, String> askNode = AgentNodes.interrupt("ask", String.class, String.class,
				text -> unreadablePayload);

		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, firstNode).edge(firstNode, askNode).edge(askNode, g.end));

		Agent<String, String> agent = GraphAgent.builder(graph)
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("Paris", RUN_IDENTIFICATION));

		assertThat(this.turnService.status("trip-1").stopReason()).isEqualTo(StopReason.ERROR);
		assertThat(this.turnService.pendingQuestion("trip-1")).isNull();
	}

	@Test
	void runStartsOnSessionThatAnotherRunCreatesMeanwhile() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Sunny in Paris");
		this.creatingSessionAfterNextLookup.set(true);

		assertThat(createWeatherAgent(chatModel).result("Weather in Paris?", RUN_IDENTIFICATION).output())
			.isEqualTo("Sunny in Paris");

		assertThat(this.creatingSessionAfterNextLookup).isFalse();
		assertThat(this.turnService.status("trip-1").stopReason()).isEqualTo(StopReason.END_TURN);
	}

	@Test
	void resumeCallOnUnknownSessionDoesNotCreateIt() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Paris is lovely");

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> createWeatherAgent(chatModel).resumeResult(RUN_IDENTIFICATION, "approved"))
			.havingCause()
			.withMessageContaining("does not exist");

		assertThat(this.sessionService.findById("trip-1")).isNull();
	}

	@Test
	void secondSessionCheckpointFeatureIsRefused() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Paris is lovely");

		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.enable(new SessionCheckpointFeature(this.sessionService))
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("I am going to Paris", RUN_IDENTIFICATION))
			.havingCause()
			.withMessageContaining("Only one SessionCheckpointFeature");

		// The first of the two did not start a session turn
		assertThat(this.sessionService.findById("trip-1")).isNull();
		assertThat(chatModel.getPrompts()).isEmpty();
	}

	@Test
	void resumeCallWithNothingToResumeWritesNothing() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Paris is lovely");
		Agent<String, String> agent = createWeatherAgent(chatModel);
		agent.result("I am going to Paris", RUN_IDENTIFICATION);
		List<String> logBefore = readSessionLog();

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.resumeResult(RUN_IDENTIFICATION, "approved"))
			.havingCause()
			.withMessageContaining("has nothing to resume");

		assertThat(readSessionLog()).isEqualTo(logBefore);
	}

	@Test
	void attemptThatWasTakenOverWritesNothingMore() {
		AtomicBoolean firstAttempt = new AtomicBoolean(true);
		AtomicReference<Agent<String, String>> agent = new AtomicReference<>();
		AtomicReference<String> takeOverOutput = new AtomicReference<>();

		Node<String, String> firstNode = AgentNodes.builder("first")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> {
				if (firstAttempt.compareAndSet(true, false)) {
					// Another attempt of the run starts while this one is in its step
					takeOverOutput.set(agent.get().result(text, RUN_IDENTIFICATION).output());
				}
				return text + " 1";
			})
			.build();

		Node<String, String> secondNode = AgentNodes.builder("second")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> text + " 2")
			.build();

		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, firstNode).edge(firstNode, secondNode).edge(secondNode, g.end));

		agent.set(GraphAgent.builder(graph).enable(new SessionCheckpointFeature(this.sessionService)).build());

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.get().result("step", RUN_IDENTIFICATION))
			.withCauseInstanceOf(TurnNoLongerRunsException.class);

		assertThat(takeOverOutput).hasValue("step 1 2");
		// The first attempt neither wrote its step nor ended the session turn of the
		// second
		assertThat(readSessionLog()).containsExactly("TURN.STATUS RUNNING", "AGENT.RUN", "TURN.STATUS IDLE SUPERSEDED",
				"TURN.STATUS RUNNING", "AGENT.RUN", "AGENT.CHECKPOINT first", "AGENT.CHECKPOINT second",
				"TURN.STATUS IDLE END_TURN");
	}

	@Test
	void runStoppedFromOutsideFailsAtItsNextWrite() {
		Node<String, String> firstNode = AgentNodes.builder("first")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> {
				this.turnService.stop("trip-1", "stop button");
				return text + " 1";
			})
			.build();

		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, firstNode).edge(firstNode, g.end));

		Agent<String, String> agent = GraphAgent.builder(graph)
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("step", RUN_IDENTIFICATION))
			.withCauseInstanceOf(TurnNoLongerRunsException.class);

		// The stop stands: the run did not turn it into an error
		assertThat(this.turnService.status("trip-1").stopReason()).isEqualTo(StopReason.STOPPED);
		assertThat(readSessionLog()).doesNotContain("AGENT.CHECKPOINT first");
	}

	@Test
	void stoppedRunGoesOnFromItsNewestCheckpoint() {
		AtomicInteger firstNodeRunCount = new AtomicInteger();
		AtomicBoolean firstAttempt = new AtomicBoolean(true);

		Node<String, String> firstNode = AgentNodes.builder("first")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> {
				firstNodeRunCount.incrementAndGet();
				return text + " 1";
			})
			.build();

		Node<String, String> secondNode = AgentNodes.builder("second")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> {
				if (firstAttempt.compareAndSet(true, false)) {
					this.turnService.stop("trip-1", "stop button");
				}
				return text + " 2";
			})
			.build();

		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, firstNode).edge(firstNode, secondNode).edge(secondNode, g.end));

		Agent<String, String> agent = GraphAgent.builder(graph)
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("step", RUN_IDENTIFICATION))
			.withCauseInstanceOf(TurnNoLongerRunsException.class);
		assertThat(this.turnService.status("trip-1").stopReason()).isEqualTo(StopReason.STOPPED);

		// Like a failed or a cancelled run, a stopped run goes on under its run id
		assertThat(agent.result("step", RUN_IDENTIFICATION).output()).isEqualTo("step 1 2");

		assertThat(firstNodeRunCount).hasValue(1);
		assertThat(readSessionLog()).containsExactly("TURN.STATUS RUNNING", "AGENT.RUN", "AGENT.CHECKPOINT first",
				"TURN.STOP", "TURN.STATUS IDLE STOPPED", "TURN.STATUS RUNNING", "AGENT.RUN", "AGENT.CHECKPOINT second",
				"TURN.STATUS IDLE END_TURN");
	}

	@Test
	void cancelledRunIsRecordedAndGoesOnFromItsNewestCheckpoint() throws Exception {
		AtomicInteger firstNodeExecutionCount = new AtomicInteger();
		AtomicBoolean shouldBlock = new AtomicBoolean(true);
		CountDownLatch blockedLatch = new CountDownLatch(1);

		Node<String, String> firstNode = AgentNodes.builder("first")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> text + " " + firstNodeExecutionCount.incrementAndGet())
			.build();

		Node<String, String> slowNode = AgentNodes.builder("slow")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> {
				if (shouldBlock.get()) {
					blockedLatch.countDown();
					try {
						Thread.sleep(60_000);
					}
					catch (InterruptedException ex) {
						Thread.currentThread().interrupt();
						throw new IllegalStateException("interrupted", ex);
					}
				}
				return text + " done";
			})
			.build();

		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, firstNode).edge(firstNode, slowNode).edge(slowNode, g.end));

		Agent<String, String> agent = GraphAgent.builder(graph)
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();

		AgentRun<String> agentRun = agent.run("step", RUN_IDENTIFICATION, false);
		assertThat(blockedLatch.await(5, TimeUnit.SECONDS)).isTrue();

		agentRun.cancel();
		assertThatExceptionOfType(RunException.class).isThrownBy(agentRun::output);

		TurnStatus cancelledStatus = this.turnService.status("trip-1");
		assertThat(cancelledStatus.stopReason()).isEqualTo(StopReason.CANCELLED);
		assertThat(cancelledStatus.runId()).isEqualTo("run-1");
		assertThat(readSessionLog()).containsExactly("TURN.STATUS RUNNING", "AGENT.RUN", "AGENT.CHECKPOINT first",
				"AGENT.RUN", "TURN.STATUS IDLE CANCELLED");

		shouldBlock.set(false);
		assertThat(agent.result("step", RUN_IDENTIFICATION).output()).isEqualTo("step 1 done");
		assertThat(firstNodeExecutionCount).hasValue(1);
	}

	@Test
	void sessionHeldByAnotherRunRefusesRun() {
		this.sessionService.create(CreateSessionRequest.builder().id("trip-1").build());
		this.turnService.start("trip-1", "run-0");
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Paris is lovely");

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> createWeatherAgent(chatModel).result("I am going to Paris", RUN_IDENTIFICATION))
			.withCauseInstanceOf(TurnInProgressException.class);

		assertThat(readSessionLog()).containsExactly("TURN.STATUS RUNNING");
		assertThat(chatModel.getPrompts()).isEmpty();
	}

	@Test
	void toolRoundOfChatClientAgentIsTwoSteps() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");

		assertThat(createChatClientAgent(chatModel).result("Weather in Paris?", RUN_IDENTIFICATION).output())
			.isEqualTo("Sunny in Paris");

		// The first step is the request of the model for the tool call, kept in its
		// checkpoint. The second is the round, written whole, so the log never holds a
		// tool call without its result
		assertThat(readSessionLog()).containsExactly("TURN.STATUS RUNNING", "AGENT.RUN", "USER",
				"AGENT.CHECKPOINT turn", "ASSISTANT", "TOOL", "AGENT.CHECKPOINT turn", "ASSISTANT",
				"TURN.STATUS IDLE END_TURN");
		// The start, the request, the round, the end
		assertThat(this.appendCount).hasValue(4);
	}

	@Test
	void streamedChatClientAgentWritesSameSteps() throws Exception {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");

		// With model streaming the round is reported on another thread than the agent's
		try (AgentRun<String> agentRun = createChatClientAgent(chatModel).run("Weather in Paris?",
				RUN_IDENTIFICATION)) {
			assertThat(agentRun.output()).isEqualTo("Sunny in Paris");
		}

		assertThat(readSessionLog()).containsExactly("TURN.STATUS RUNNING", "AGENT.RUN", "USER",
				"AGENT.CHECKPOINT turn", "ASSISTANT", "TOOL", "AGENT.CHECKPOINT turn", "ASSISTANT",
				"TURN.STATUS IDLE END_TURN");
	}

	@Test
	void failedChatClientAgentGoesOnAfterItsLastToolRound() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.failure("model down")
			.reply("Sunny in Paris");

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> createChatClientAgent(chatModel).result("Weather in Paris?", RUN_IDENTIFICATION));
		assertThat(this.turnService.status("trip-1").stopReason()).isEqualTo(StopReason.ERROR);
		assertThat(this.sessionService.getActiveMessages("trip-1")).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL);

		// Another agent instance with another feature instance, as after a restart
		assertThat(createChatClientAgent(chatModel).result("Weather in Paris?", RUN_IDENTIFICATION).output())
			.isEqualTo("Sunny in Paris");

		assertThat(this.weatherTools.invocations).hasValue(1);
		assertThat(chatModel.lastPrompt().getInstructions()).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL);
		assertThat(this.sessionService.getActiveMessages("trip-1")).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL, MessageType.ASSISTANT);
	}

	@Test
	void chatClientAgentThatAsksAfterItsFirstRoundGoesOnWithAnswer() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.replyWithToolCall("getWeather", "{\"city\":\"Lyon\"}")
			.reply("Sunny in Paris and Lyon");

		AtomicInteger callCount = new AtomicInteger();

		ToolCallInterceptor approvalInterceptor = (joinpoint, toolName, arguments, context) -> {
			if (callCount.getAndIncrement() > 0
					&& context.consumeResumeValue(ParameterizedTypeReference.forType(String.class)) == null) {
				throw new InteractionRequiredException("Approve " + toolName + "?", context.getRunId(),
						context.getPath());
			}
			return joinpoint.proceed(toolName, arguments, context);
		};

		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(this.weatherTools).build();

		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> ChatClientAgent.builder(chatClient)
				.interceptor(approvalInterceptor)
				.enable(new SessionCheckpointFeature(this.sessionService))
				.build()
				.result("Weather in Paris and Lyon?", RUN_IDENTIFICATION));
		assertThat(this.turnService.status("trip-1").isParked()).isTrue();

		assertThat(ChatClientAgent.builder(chatClient)
			.interceptor(approvalInterceptor)
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build()
			.resumeResult(RUN_IDENTIFICATION, "approved")
			.output()).isEqualTo("Sunny in Paris and Lyon");

		assertThat(this.weatherTools.invocations).hasValue(2);
		// The model is not asked again for the tool call it requested before the question
		assertThat(chatModel.getPrompts()).hasSize(3);
		assertThat(this.turnService.status("trip-1").stopReason()).isEqualTo(StopReason.END_TURN);
		assertThat(this.sessionService.getActiveMessages("trip-1")).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL, MessageType.ASSISTANT,
					MessageType.TOOL, MessageType.ASSISTANT);
	}

	@Test
	void chatClientAgentThatAsksInItsFirstRoundGoesOnWithAnswer() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");

		assertThatExceptionOfType(InteractionRequiredException.class).isThrownBy(
				() -> createApprovingChatClientAgent(chatModel).result("Weather in Paris?", RUN_IDENTIFICATION));

		// The request of the model is in the checkpoint, so the run can park before its
		// first tool call, and the log holds no tool call without a result
		assertThat(this.turnService.status("trip-1").isParked()).isTrue();
		assertThat(readSessionLog()).containsExactly("TURN.STATUS RUNNING", "AGENT.RUN", "USER",
				"AGENT.CHECKPOINT turn", "TURN.QUESTION", "TURN.STATUS IDLE REQUIRES_ACTION");
		assertThat(this.weatherTools.invocations).hasValue(0);

		// Another agent instance, as after a restart
		assertThat(createApprovingChatClientAgent(chatModel).resumeResult(RUN_IDENTIFICATION, "approved").output())
			.isEqualTo("Sunny in Paris");

		// The tool call that runs is the one the question was about: the model is not
		// asked for it again
		assertThat(chatModel.getPrompts()).hasSize(2);
		assertThat(this.weatherTools.invocations).hasValue(1);
		assertThat(this.sessionService.getActiveMessages("trip-1")).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL, MessageType.ASSISTANT);
	}

	@Test
	void chatClientAgentDoesNotAskModelAgainAfterToolCallFailed() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");

		AtomicBoolean shouldFail = new AtomicBoolean(true);
		ToolCallInterceptor failingInterceptor = (joinpoint, toolName, arguments, context) -> {
			if (shouldFail.get()) {
				throw new IllegalStateException("tool down");
			}
			return joinpoint.proceed(toolName, arguments, context);
		};

		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(this.weatherTools).build();
		Agent<String, String> agent = ChatClientAgent.builder(chatClient)
			.interceptor(failingInterceptor)
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?", RUN_IDENTIFICATION));
		assertThat(readNewestRunError()).contains("tool down");
		shouldFail.set(false);

		assertThat(agent.result("Weather in Paris?", RUN_IDENTIFICATION).output()).isEqualTo("Sunny in Paris");

		// The second attempt starts with the tool call of the first one
		assertThat(chatModel.getPrompts()).hasSize(2);
		assertThat(this.weatherTools.invocations).hasValue(1);
	}

	@Test
	void chatClientAgentGoesOnInsideGraphWithItsPrivateConversation() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.failure("model down")
			.reply("Sunny in Paris");

		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(this.weatherTools).build();

		Graph<String, String> graph = Graph.builder().inputType(String.class).outputType(String.class).build(g -> {
			var researchNode = AgentNodes.subAgent("research", ChatClientAgent.of(chatClient));
			g.edge(g.start, researchNode).edge(researchNode, g.end);
		});

		Agent<String, String> agent = GraphAgent.builder(graph)
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("Weather in Paris?", RUN_IDENTIFICATION));
		// The request for the tool call, then the round. Both are in a checkpoint: the
		// conversation of the subagent is its own
		assertThat(readSessionLog()).containsExactly("TURN.STATUS RUNNING", "AGENT.RUN", "AGENT.CHECKPOINT research",
				"AGENT.CHECKPOINT research", "AGENT.RUN", "TURN.STATUS IDLE ERROR");

		assertThat(agent.result("Weather in Paris?", RUN_IDENTIFICATION).output()).isEqualTo("Sunny in Paris");

		assertThat(this.weatherTools.invocations).hasValue(1);
		assertThat(chatModel.lastPrompt().getInstructions()).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL);
	}

	@Test
	void stoppedRunDoesNotStartItsNextNode() {
		AtomicInteger secondNodeRunCount = new AtomicInteger();

		Node<String, String> firstNode = AgentNodes.builder("first")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> text + " 1")
			.build();

		Node<String, String> secondNode = AgentNodes.builder("second")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> {
				secondNodeRunCount.incrementAndGet();
				return text + " 2";
			})
			.build();

		// The stop arrives between the two nodes
		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, firstNode).edge(firstNode, secondNode, text -> true, text -> {
				this.turnService.stop("trip-1", "stop button");
				return text;
			}).edge(secondNode, g.end));

		Agent<String, String> agent = GraphAgent.builder(graph)
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("step", RUN_IDENTIFICATION))
			.withCauseInstanceOf(TurnNoLongerRunsException.class);

		assertThat(secondNodeRunCount).hasValue(0);
		assertThat(readSessionLog()).containsExactly("TURN.STATUS RUNNING", "AGENT.RUN", "AGENT.CHECKPOINT first",
				"TURN.STOP", "TURN.STATUS IDLE STOPPED");
	}

	@Test
	void stoppedChatClientAgentDoesNotRunNextToolCallOfModelReply() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply(createReplyWithTwoWeatherToolCalls());
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(this.weatherTools).build();

		Agent<String, String> agent = ChatClientAgent.builder(chatClient)
			.interceptor(createInterceptorStoppingRunDuringFirstToolCall())
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("Weather in Paris and Rome?", RUN_IDENTIFICATION))
			.withCauseInstanceOf(TurnNoLongerRunsException.class);

		// The stop arrived during the first tool call: the second did not run
		assertThat(this.weatherTools.invocations).hasValue(1);
		assertThat(this.turnService.status("trip-1").stopReason()).isEqualTo(StopReason.STOPPED);
	}

	@Test
	void stoppedGraphAgentDoesNotRunNextToolCallOfModelReply() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply(createReplyWithTwoWeatherToolCalls());

		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.tools(this.weatherTools)
			.interceptor(createInterceptorStoppingRunDuringFirstToolCall())
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("Weather in Paris and Rome?", RUN_IDENTIFICATION))
			.withCauseInstanceOf(TurnNoLongerRunsException.class);

		// Both tool calls are executed by one node, so the check before a node does not
		// stand between them
		assertThat(this.weatherTools.invocations).hasValue(1);
		assertThat(this.turnService.status("trip-1").stopReason()).isEqualTo(StopReason.STOPPED);
	}

	@Test
	void stoppedRunDoesNotRunNextToolCallInParallelBranch() {
		List<AssistantMessage.ToolCall> toolCalls = createReplyWithTwoWeatherToolCalls().getToolCalls();

		Node<String, String> weatherBranch = AgentNodes.builder("weather")
			.inputType(String.class)
			.outputType(String.class)
			.actionWithModel((text, ctx) -> ctx.executeToolCalls(toolCalls).getResponses().get(0).responseData())
			.build();

		Node<String, String> otherBranch = AgentNodes.builder("other")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> text)
			.build();

		Node<String, List<String>> parallelNode = AgentNodes.parallel("both", List.of(weatherBranch, otherBranch),
				SelectionPolicy.all());

		Agent<String, List<String>> agent = ModelGraphAgent
			.builder(Graph.sequence(parallelNode).build(), new ScriptedChatModel())
			.tools(this.weatherTools)
			.interceptor(createInterceptorStoppingRunDuringFirstToolCall())
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("Weather in Paris and Rome?", RUN_IDENTIFICATION))
			.havingRootCause()
			.isInstanceOf(TurnNoLongerRunsException.class);

		assertThat(this.weatherTools.invocations).hasValue(1);
		assertThat(this.turnService.status("trip-1").stopReason()).isEqualTo(StopReason.STOPPED);
	}

	@Test
	void sessionFeatureNextToItIsRefused() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Paris is lovely");

		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.enable(new SessionFeature(this.sessionService))
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("I am going to Paris", RUN_IDENTIFICATION))
			.withMessageContaining("remove SessionFeature");

		assertThat(readSessionLog()).isEmpty();
		assertThat(chatModel.getPrompts()).isEmpty();
	}

	@Test
	void checkpointFeatureNextToItIsRefused() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Paris is lovely");

		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.enable(new SessionCheckpointFeature(this.sessionService))
			.enable(new CheckpointFeature())
			.build();

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.result("I am going to Paris", RUN_IDENTIFICATION))
			.withMessageContaining("remove CheckpointFeature");

		assertThat(readSessionLog()).isEmpty();
		assertThat(chatModel.getPrompts()).isEmpty();
	}

	@Test
	void parallelNodeIsOneStep() {
		// Branches made of several nodes, at any depth
		Node<Integer, Integer> innerNode = AgentNodes.subgraph("inner",
				Graph.sequence(createIntegerNode("x", n -> n * 2)).then(createIntegerNode("y", n -> n * 3)).build());
		Node<Integer, Integer> subgraphNode = AgentNodes.subAgent("sub",
				GraphAgent.builder(Graph.sequence(createIntegerNode("z", n -> n * 5)).build()).build());
		Node<Integer, List<Integer>> parallelNode = AgentNodes.parallel("both", List.of(innerNode, subgraphNode),
				SelectionPolicy.all());

		Agent<Integer, List<Integer>> agent = GraphAgent
			.builder(Graph.sequence(createIntegerNode("first", n -> n + 1)).then(parallelNode).build())
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();

		assertThat(agent.result(1, RUN_IDENTIFICATION).output()).containsExactly(12, 10);

		assertThat(readSessionLog()).containsExactly("TURN.STATUS RUNNING", "AGENT.RUN", "AGENT.CHECKPOINT first",
				"AGENT.CHECKPOINT both", "TURN.STATUS IDLE END_TURN");
	}

	@Test
	void failureInParallelBranchRunsWholeNodeAgain() {
		AtomicInteger firstNodeRunCount = new AtomicInteger();
		AtomicInteger branchARunCount = new AtomicInteger();
		AtomicInteger branchBRunCount = new AtomicInteger();
		AtomicBoolean shouldFail = new AtomicBoolean(true);
		CompletableFuture<Void> branchAStarted = new CompletableFuture<>();

		Node<Integer, Integer> firstNode = createIntegerNode("first", n -> {
			firstNodeRunCount.incrementAndGet();
			return n + 1;
		});

		Node<Integer, Integer> branchA = createIntegerNode("a", n -> {
			branchARunCount.incrementAndGet();
			branchAStarted.complete(null);
			return n * 10;
		});

		Node<Integer, Integer> branchB = createIntegerNode("b", n -> {
			branchBRunCount.incrementAndGet();
			if (shouldFail.get()) {
				branchAStarted.orTimeout(5, TimeUnit.SECONDS).join();
				throw new IllegalStateException("branch down");
			}
			return n * 100;
		});

		Node<Integer, List<Integer>> parallelNode = AgentNodes.parallel("both", List.of(branchA, branchB),
				SelectionPolicy.all());

		Agent<Integer, List<Integer>> agent = GraphAgent.builder(Graph.sequence(firstNode).then(parallelNode).build())
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result(1, RUN_IDENTIFICATION));

		shouldFail.set(false);

		assertThat(agent.result(1, RUN_IDENTIFICATION).output()).containsExactly(20, 200);
		// The run went on after the node before the parallel one
		assertThat(firstNodeRunCount).hasValue(1);
		assertThat(branchARunCount).hasValue(2);
		assertThat(branchBRunCount).hasValue(2);
	}

	private static Node<Integer, Integer> createIntegerNode(String name, Function<Integer, Integer> action) {
		return AgentNodes.builder(name).inputType(Integer.class).outputType(Integer.class).action(action).build();
	}

	/**
	 * Create the store the tests run on. Called while the fields are initialized.
	 */
	SessionRepository createSessionRepository() {
		return InMemorySessionRepository.builder().build();
	}

	/**
	 * Create an agent that talks to the model in the main conversation, and then runs a
	 * subagent that starts from a copy of that conversation. The subagent asks the model,
	 * fails while {@code shouldFail} is set, and asks the model again.
	 * @param inSubgraph whether the subagent does this in a subgraph
	 */
	private Agent<String, String> createResearchingAgent(ScriptedChatModel chatModel, AtomicBoolean shouldFail,
			boolean inSubgraph) {
		return createResearchingAgent(chatModel, shouldFail, inSubgraph, ExecutionContextPropagation.FORKED);
	}

	/**
	 * Create the researching agent with a subagent whose conversation starts as the given
	 * propagation mode says.
	 */
	private Agent<String, String> createResearchingAgent(ScriptedChatModel chatModel, AtomicBoolean shouldFail,
			boolean inSubgraph, ExecutionContextPropagation subagentPropagation) {
		Node<String, String> introNode = AgentNodes.builder("intro")
			.inputType(String.class)
			.outputType(String.class)
			.actionWithModel((text, ctx) -> {
				ctx.call(new UserMessage(text));
				return "Weather in Paris?";
			})
			.build();

		Node<String, String> askNode = AgentNodes.builder("ask")
			.inputType(String.class)
			.outputType(String.class)
			.actionWithModel((question, ctx) -> ctx.call(new UserMessage(question)).getText())
			.build();

		Node<String, String> mayFailNode = AgentNodes.builder("mayFail")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> {
				if (shouldFail.get()) {
					throw new IllegalStateException("simulated failure");
				}
				return "And tomorrow?";
			})
			.build();

		var followUpNode = AgentNodes.callModel("followUp");

		Graph<String, String> stepsGraph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, askNode)
				.edge(askNode, mayFailNode)
				.edge(mayFailNode, followUpNode)
				.transformingEdge(followUpNode, g.end, AssistantMessage::getText));

		Node<String, String> detailsNode = AgentNodes.subgraph("details", stepsGraph);

		Graph<String, String> innerGraph = (!inSubgraph) ? stepsGraph
				: Graph.builder()
					.inputType(String.class)
					.outputType(String.class)
					.build(g -> g.edge(g.start, detailsNode).edge(detailsNode, g.end));

		Agent<String, String> researcherAgent = ModelGraphAgent.builder(innerGraph, chatModel).build();
		Node<String, String> researchNode = AgentNodes.subAgent("research", researcherAgent, subagentPropagation);

		Graph<String, String> outerGraph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, introNode).edge(introNode, researchNode).edge(researchNode, g.end));

		return ModelGraphAgent.builder(outerGraph, chatModel)
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();
	}

	private Agent<String, String> createChatClientAgent(ScriptedChatModel chatModel) {
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(this.weatherTools).build();
		return ChatClientAgent.builder(chatClient).enable(new SessionCheckpointFeature(this.sessionService)).build();
	}

	private Agent<String, String> createWeatherAgent(ScriptedChatModel chatModel) {
		return ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.tools(this.weatherTools)
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();
	}

	/**
	 * Create an agent that compacts its session to the last turn when a run completes.
	 */
	private Agent<String, String> createCompactingWeatherAgent(ScriptedChatModel chatModel) {
		return ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.tools(this.weatherTools)
			.enable(createCompactingFeature())
			.build();
	}

	/**
	 * Create a feature that compacts a session to its last turn when a run completes.
	 */
	private SessionCheckpointFeature createCompactingFeature() {
		return new SessionCheckpointFeature(this.sessionService, request -> true,
				WindowCompactionStrategy.builder().lastTurns(1).build());
	}

	/**
	 * Create an agent whose tool calls need the approval of a person.
	 */
	private Agent<String, String> createApprovingAgent(ScriptedChatModel chatModel) {
		return ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.tools(this.weatherTools)
			.interceptor(createApprovalInterceptor())
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();
	}

	/**
	 * Create a {@link ChatClientAgent} whose tool calls need the approval of a person.
	 */
	private Agent<String, String> createApprovingChatClientAgent(ScriptedChatModel chatModel) {
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(this.weatherTools).build();
		return ChatClientAgent.builder(chatClient)
			.interceptor(createApprovalInterceptor())
			.enable(new SessionCheckpointFeature(this.sessionService))
			.build();
	}

	/**
	 * Create a model reply that requests the weather of two cities, as two tool calls.
	 */
	private static AssistantMessage createReplyWithTwoWeatherToolCalls() {
		return AssistantMessage.builder()
			.content("")
			.properties(Map.of())
			.toolCalls(
					List.of(new AssistantMessage.ToolCall("call-1", "function", "getWeather", "{\"city\":\"Paris\"}"),
							new AssistantMessage.ToolCall("call-2", "function", "getWeather", "{\"city\":\"Rome\"}")))
			.build();
	}

	/**
	 * Create an interceptor that stops the run from outside while its first tool call is
	 * executed, as a person does with a stop button.
	 */
	private ToolCallInterceptor createInterceptorStoppingRunDuringFirstToolCall() {
		AtomicBoolean shouldStop = new AtomicBoolean(true);
		return (joinpoint, toolName, arguments, context) -> {
			String toolResult = joinpoint.proceed(toolName, arguments, context);
			if (shouldStop.compareAndSet(true, false)) {
				this.turnService.stop("trip-1", "stop button");
			}
			return toolResult;
		};
	}

	/**
	 * Create an interceptor that asks a person before a tool call, and lets the call run
	 * when the run is resumed with an answer.
	 */
	private static ToolCallInterceptor createApprovalInterceptor() {
		return (joinpoint, toolName, arguments, context) -> {
			String approvalAnswer = context.consumeResumeValue(ParameterizedTypeReference.forType(String.class));
			if (approvalAnswer == null) {
				throw new InteractionRequiredException("Approve " + toolName + "?", context.getRunId(),
						context.getPath());
			}
			return joinpoint.proceed(toolName, arguments, context);
		};
	}

	/**
	 * Wrap the service in a view that counts its appends, fails the one
	 * {@link #failingAppendNumber} names, compacts the session before the one
	 * {@link #compactingBeforeAppendNumber} names, can refuse to append on an interrupted
	 * thread, can create the session behind a lookup that did not find it, as
	 * {@link #creatingSessionAfterNextLookup} says, and can let something happen right
	 * after a run completes, as {@link #afterNextCompletionAppend} says.
	 */
	private SessionService injectFaults(SessionService delegate) {
		return (SessionService) Proxy.newProxyInstance(SessionService.class.getClassLoader(),
				new Class<?>[] { SessionService.class }, (proxy, method, args) -> {
					if (method.getName().equals("appendEvents")) {
						if (this.refusingInterruptedThreads.get() && Thread.currentThread().isInterrupted()) {
							throw new IllegalStateException("interrupted");
						}
						int appendNumber = this.appendCount.incrementAndGet();
						if (appendNumber == this.failingAppendNumber.get()) {
							throw new IllegalStateException("store down");
						}
						if (appendNumber == this.compactingBeforeAppendNumber.get()) {
							delegate.compact((String) args[0], request -> true,
									WindowCompactionStrategy.builder().lastTurns(1).build());
						}
					}
					if (method.getName().equals("findOrCreate")) {
						// Run this default method of the interface on the proxy, so that
						// the findById and create calls it makes pass through these
						// faults. On the delegate they would bypass them.
						return InvocationHandler.invokeDefault(proxy, method, args);
					}
					if (method.getName().equals("findById") && delegate.findById((String) args[0]) == null
							&& this.creatingSessionAfterNextLookup.compareAndSet(true, false)) {
						// Play another run that creates the session right after this
						// lookup: the session exists now, but the caller is told that it
						// does not, as it was true when it looked.
						delegate.create(CreateSessionRequest.builder().id((String) args[0]).build());
						return null;
					}
					try {
						Object result = method.invoke(delegate, args);
						if (method.getName().equals("appendEvents") && completesRun((List<SessionEvent>) args[1])) {
							Runnable afterCompletion = this.afterNextCompletionAppend.getAndSet(null);
							if (afterCompletion != null) {
								afterCompletion.run();
							}
						}
						return result;
					}
					catch (InvocationTargetException ex) {
						throw ex.getCause();
					}
				});
	}

	/**
	 * Whether the given events of one append end a session turn with a completed run.
	 */
	private static boolean completesRun(List<SessionEvent> appendedEvents) {
		return appendedEvents.stream()
			.anyMatch(event -> event.getType().equals(TurnEventTypes.STATUS)
					&& "END_TURN".equals(String.valueOf(event.getPayload().get("stopReason"))));
	}

	/**
	 * Read the events of the session, oldest first, as one short text each.
	 */
	private List<String> readSessionLog() {
		return this.sessionService.getEvents("trip-1")
			.stream()
			.map(SessionCheckpointFeatureTests::describeEvent)
			.toList();
	}

	private static String describeEvent(SessionEvent event) {
		if (event.hasMessage()) {
			return event.getMessageType().name();
		}

		String eventTypeName = event.getType().name();
		Map<String, Object> eventPayload = event.getPayload();

		if (event.getType().equals(TurnEventTypes.STATUS)) {
			Object storedStopReason = eventPayload.get("stopReason");
			return eventTypeName + " " + eventPayload.get("status")
					+ ((storedStopReason != null) ? " " + storedStopReason : "");
		}

		if (event.getType().equals(AgentEventTypes.CHECKPOINT)) {
			Map<?, ?> checkpointState = (Map<?, ?>) eventPayload.get(AgentEventTypes.PAYLOAD_STATE);
			return eventTypeName + " " + checkpointState.get("name");
		}

		return eventTypeName;
	}

	/**
	 * Get the level below the root level in the resume state of a checkpoint.
	 */
	@SuppressWarnings("unchecked")
	private static Map<String, Object> getSubagentLevel(SessionEvent checkpoint) {
		Map<String, Object> rootLevel = (Map<String, Object>) checkpoint.getPayload()
			.get(AgentEventTypes.PAYLOAD_STATE);
		Object childLevel = rootLevel.get("child");
		return (childLevel != null) ? (Map<String, Object>) childLevel : Map.of();
	}

	private SessionEvent findNewestEventOfType(EventType eventType) {
		List<SessionEvent> matchingEvents = this.sessionService.getEvents("trip-1")
			.stream()
			.filter(event -> event.getType().equals(eventType))
			.toList();

		return matchingEvents.get(matchingEvents.size() - 1);
	}

	/**
	 * Read the resume state of the newest checkpoint: its root level.
	 */
	@SuppressWarnings("unchecked")
	private Map<String, Object> readNewestCheckpointState() {
		SessionEvent newestCheckpoint = findNewestEventOfType(AgentEventTypes.CHECKPOINT);
		return (Map<String, Object>) newestCheckpoint.getPayload().get(AgentEventTypes.PAYLOAD_STATE);
	}

	/**
	 * Read why the newest attempt ended, from its run event.
	 */
	private String readNewestRunError() {
		SessionEvent newestRunEvent = findNewestEventOfType(AgentEventTypes.RUN);
		return (String) newestRunEvent.getPayload().get(AgentEventTypes.PAYLOAD_ERROR);
	}

	/**
	 * An input with more than a text: a number and a list.
	 */
	record TripRequest(String city, long budgetInCents, List<String> travellers) {
	}

}
