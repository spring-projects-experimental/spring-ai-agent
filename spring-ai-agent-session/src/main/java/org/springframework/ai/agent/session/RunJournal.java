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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

import org.jspecify.annotations.Nullable;
import org.springaicommunity.session.turn.Question;
import org.springaicommunity.session.turn.StopReason;
import org.springaicommunity.session.turn.TurnNoLongerRunsException;
import org.springaicommunity.session.turn.TurnService;
import org.springaicommunity.session.turn.TurnStatus;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.ResumeState;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.session.EventFilter;
import org.springframework.ai.session.EventType;
import org.springframework.ai.session.Session;
import org.springframework.ai.session.SessionEvent;
import org.springframework.ai.session.SessionService;
import org.springframework.ai.session.compaction.CompactionRequest;
import org.springframework.ai.session.compaction.CompactionResult;
import org.springframework.ai.session.compaction.CompactionStrategy;
import org.springframework.ai.session.compaction.CompactionTrigger;
import org.springframework.util.Assert;

/**
 * What one attempt of a run writes to its session, and reads from it when it starts.
 *
 * <p>
 * The taxonomy used in this class:
 * <ul>
 * <li><b>Run</b>: one call of the top-level agent, named by its run id.
 * <li><b>Attempt</b>: one try to execute a run. A run that failed, was stopped, or waits
 * for an answer is attempted again under the same run id. An attempt holds one session
 * turn.
 * <li><b>Attempt series</b>: the attempts of a run that go on with the same work. A run
 * id that completed and is called again starts a new attempt series. The id of an attempt
 * series is the id of the status event that started its first attempt.
 * <li><b>Session turn</b>: the time one attempt holds the session. The
 * {@link TurnService} keeps it, and lets one run at a time hold a session. In the names
 * of this class, "turn" means the session turn.
 * <li><b>Client turn</b>: one call of a
 * {@link org.springframework.ai.agent.chatclient.ChatClientAgent}, with its tool rounds.
 * It is what the agent API calls a turn, as in
 * {@link org.springframework.ai.agent.chatclient.TurnHook}.
 * <li><b>Step</b>: a completed graph node, or a progress of a client turn: a point the
 * agent reports through {@link org.springframework.ai.agent.chatclient.TurnHook}, from
 * which the client turn can be resumed. A step is one append to the session: the new
 * messages, then a checkpoint.
 * <li><b>Checkpoint</b>: the event that holds the state to resume the run after a step.
 * {@link CheckpointStateConverter} converts that state, and has the terms for it.
 * <li><b>Main conversation</b>: the conversation of the top-level agent. The session
 * holds it as message events.
 * <li><b>Parked</b>: the session waits for the answer of a person to a question of the
 * run. The agent API calls such a run interrupted.
 * </ul>
 *
 * <p>
 * The journal holds the session turn of its attempt and writes every step against it, so
 * an attempt that was stopped or replaced writes nothing more.
 *
 * <p>
 * Not thread-safe: the steps of a run are written one after the other. With model
 * streaming a client turn may report its progress on another thread than the one of the
 * agent, which waits for it. Only {@link #assertTurnStillRuns()} may be called from
 * several threads at once, as the branches of a parallel node do.
 *
 * @author Christian Tzolov
 */
final class RunJournal {

	private final SessionService sessionService;

	private final TurnService turnService;

	private final String sessionId;

	private final String runId;

	/**
	 * Whether the attempt was started by a resume call.
	 */
	private final boolean resumption;

	/**
	 * The session turn of this attempt, set when the attempt starts.
	 */
	private @Nullable TurnStatus turn;

	/**
	 * The attempt series this attempt belongs to, set when the attempt starts.
	 */
	private @Nullable String attemptSeriesId;

	/**
	 * The status that ended the session turn of the completed run, set when the run
	 * completes.
	 */
	private @Nullable TurnStatus completionStatus;

	/**
	 * How many messages of the main conversation the session already holds.
	 */
	private int writtenMessageCount;

	/**
	 * Whether the attempt series has a checkpoint to resume from.
	 */
	private boolean attemptSeriesHasCheckpoint;

	/**
	 * The input the run was started with, as the checkpoint this attempt goes on from
	 * holds it. It is {@code null} when the attempt starts from the beginning.
	 */
	private @Nullable JsonNode storedRunInput;

	/**
	 * Whether the session turn is over for this attempt: ended, parked, or no longer its
	 * own. The check before a tool call sets it from the thread of a parallel branch.
	 */
	private volatile boolean turnOver;

	RunJournal(SessionService sessionService, TurnService turnService, RunIdentification runIdentification,
			boolean resumption) {
		this.sessionService = sessionService;
		this.turnService = turnService;
		this.sessionId = runIdentification.sessionId();
		this.runId = runIdentification.runId();
		this.resumption = resumption;
	}

	/**
	 * Start the session turn of this attempt.
	 * @throws RuntimeException of the turn service if the session is held by another run
	 * or waits for an answer, or {@link IllegalStateException} if a resume call finds
	 * nothing to resume. Nothing was written
	 */
	void startTurn() {

		// Only a resume call can answer a question, so only a resume call reads the
		// status, to know whether the session is parked.
		if (this.resumption && this.turnService.status(this.sessionId).isParked()) {
			// A resume call on a parked session answers its question. The hook does not
			// know the answer yet, so the answer is not stored.
			this.turn = this.turnService.resume(this.sessionId, this.runId, null, null, this::createResumeEvents);
		}
		else {
			// Any other call starts the run, attempts it again, or takes it over.
			this.turn = this.turnService.restart(this.sessionId, this.runId, this::createRestartEvents);
		}
	}

	/**
	 * Create the events that start an attempt on a session that is not parked, and decide
	 * which attempt series the attempt belongs to. The turn service calls this inside its
	 * write.
	 *
	 * <p>
	 * An attempt joins the attempt series of its run unless the run completed: the run
	 * still holds the session, or it failed, was cancelled or was stopped on it.
	 * Otherwise the attempt starts a new attempt series.
	 * @param currentStatus the status of the session before the attempt
	 * @param nextStatus the status that starts the session turn of the attempt
	 * @return the events to write with the new status
	 * @throws IllegalStateException if a resume call finds nothing to resume. Nothing was
	 * written
	 */
	private List<SessionEvent> createRestartEvents(TurnStatus currentStatus, TurnStatus nextStatus) {

		// 1. Find the attempt series to go on with, if there is one.
		boolean sameRun = this.runId.equals(currentStatus.runId());
		// A parked session refuses a restart, so the session turn has ended.
		boolean unfinished = currentStatus.stopReason() != StopReason.END_TURN;
		String earlierAttemptSeriesId = (sameRun && unfinished) ? findAttemptSeriesIdOfNewestRunEvent() : null;

		// 2. Refuse a resume call that has nothing to resume, before anything is written.
		if (this.resumption
				&& (earlierAttemptSeriesId == null || !hasCheckpointOfAttemptSeries(earlierAttemptSeriesId))) {
			String stopReasonText = (currentStatus.stopReason() != null) ? " with " + currentStatus.stopReason() : "";
			String checkpointText = (earlierAttemptSeriesId != null) ? ", and the run has no checkpoint" : "";

			throw new IllegalStateException("Run '%s' has nothing to resume on session '%s': the session is %s%s%s"
				.formatted(this.runId, this.sessionId, currentStatus.status(), stopReasonText, checkpointText));
		}

		// 3. Go on with the earlier attempt series, or start a new one.
		String startedAttemptSeriesId = nextStatus.eventId();
		Assert.state(startedAttemptSeriesId != null, "The status that starts a turn has an event id");
		this.attemptSeriesId = (earlierAttemptSeriesId != null) ? earlierAttemptSeriesId : startedAttemptSeriesId;

		// 4. Record the attempt.
		List<SessionEvent> startEvents = new ArrayList<>(2);
		startEvents.add(createRunEvent(null));

		// 5. A new attempt series first answers the tool calls an earlier run left
		// open. An attempt that joins a series has their results in its checkpoint.
		if (earlierAttemptSeriesId == null) {
			SessionEvent toolCallAnswers = createAnswerForOpenToolCalls();
			if (toolCallAnswers != null) {
				startEvents.add(toolCallAnswers);
			}
		}

		return startEvents;
	}

	/**
	 * Create the event that answers the tool calls the conversation ends with, when a run
	 * that did not finish left them without results. A new attempt series would otherwise
	 * start with a conversation that no model accepts.
	 * @return the event with the tool results, or {@code null} if the conversation does
	 * not end with open tool calls
	 */
	private @Nullable SessionEvent createAnswerForOpenToolCalls() {

		// 1. Read the newest message of the session. The session extends a window on
		// messages back to a turn start (SessionEvent#isTurnStart), so the newest
		// message is the last one.
		List<SessionEvent> newestMessageEvents = this.sessionService.getEvents(this.sessionId,
				EventFilter.active().toBuilder().lastN(1).build());
		SessionEvent newestMessageEvent = newestMessageEvents.isEmpty() ? null
				: newestMessageEvents.get(newestMessageEvents.size() - 1);

		// 2. There is nothing to answer unless it is a model reply with tool calls.
		if (newestMessageEvent == null || !(newestMessageEvent.getMessage() instanceof AssistantMessage assistantReply)
				|| !assistantReply.hasToolCalls()) {
			return null;
		}

		// 3. Answer every tool call with the same fixed result.
		List<ToolResponseMessage.ToolResponse> toolResponses = assistantReply.getToolCalls()
			.stream()
			.map(toolCall -> new ToolResponseMessage.ToolResponse(toolCall.id(), toolCall.name(),
					SessionCheckpointFeature.UNANSWERED_TOOL_RESULT))
			.toList();
		ToolResponseMessage toolResponseMessage = ToolResponseMessage.builder().responses(toolResponses).build();

		// 4. Use the event id the session advisors use for this case, so that a tool
		// call is answered only once.
		return SessionEvent.builder()
			.id(newestMessageEvent.getId() + "-unanswered")
			.sessionId(this.sessionId)
			.message(toolResponseMessage)
			.metadata(AgentEventTypes.METADATA_RUN_ID, this.runId)
			.build();
	}

	/**
	 * Create the events that start an attempt on a parked session. The turn service calls
	 * this inside its write. Only the run that asked can go on with the answer.
	 * @param currentStatus the status of the parked session
	 * @param nextStatus the status that starts the session turn of the attempt
	 * @return the events to write with the new status
	 */
	private List<SessionEvent> createResumeEvents(TurnStatus currentStatus, TurnStatus nextStatus) {

		Assert.state(this.runId.equals(currentStatus.runId()),
				() -> "Session '%s' waits for an answer to run '%s', not to run '%s'".formatted(this.sessionId,
						currentStatus.runId(), this.runId));

		// The attempt goes on with the attempt series that asked the question.
		String earlierAttemptSeriesId = findAttemptSeriesIdOfNewestRunEvent();
		Assert.state(earlierAttemptSeriesId != null,
				() -> "Run '%s' parked session '%s' but left no record of its attempt series".formatted(this.runId,
						this.sessionId));
		this.attemptSeriesId = earlierAttemptSeriesId;

		return List.of(createRunEvent(null));
	}

	/**
	 * Set the main conversation of the run from the session, and the state to resume from
	 * when the attempt series has a checkpoint.
	 * @param context the root context of the run
	 * @throws IllegalStateException if a resume call finds no checkpoint, or if the
	 * checkpoint cannot be read
	 */
	void restoreRunState(ExecutionContext context) {

		// 1. Read the main conversation and the newest checkpoint of the session.
		List<Message> activeMessages = this.sessionService.getActiveMessages(this.sessionId);
		SessionEvent checkpoint = findNewestEventOfType(AgentEventTypes.CHECKPOINT);

		// 2. An attempt that goes on with an earlier attempt series must not take a
		// damaged checkpoint for a missing one, and start again on top of its steps.
		if (checkpoint != null && continuesAttemptSeries()) {
			assertCheckpointIsReadable(checkpoint);
		}

		if (checkpoint != null && belongsToAttemptSeries(checkpoint, requireAttemptSeriesId())) {
			// 3a. Go on from the checkpoint, which sets the conversation of each level.
			ResumeState resumeState = CheckpointStateConverter.toResumeState(checkpoint, activeMessages,
					context.getJsonMapper());
			context.setResumeState(resumeState);
			this.attemptSeriesHasCheckpoint = true;
			this.storedRunInput = CheckpointStateConverter.readRunInput(checkpoint, context.getJsonMapper());
		}
		else {
			// 3b. Start from the beginning, with the messages the session holds.
			Assert.state(!this.resumption, () -> "Run '%s' has no checkpoint to resume from on session '%s'"
				.formatted(this.runId, this.sessionId));
			context.getConversation().reset(activeMessages);
		}

		// 4. The session already holds these messages, so no step writes them again.
		this.writtenMessageCount = activeMessages.size();
	}

	/**
	 * Refuse a call that goes on with the run but has another input than the run was
	 * started with. The run goes on from its checkpoint, so the input of such a call
	 * would be dropped without a word.
	 *
	 * <p>
	 * A resume call has no input, and an attempt that starts from the beginning has no
	 * stored one: both pass.
	 * @param rootContext the root context of the run, after its initialization
	 * @throws IllegalStateException if the inputs differ
	 */
	void assertRunInputIsUnchanged(ExecutionContext rootContext) {

		Object callInput = rootContext.getInputValue();
		if (this.storedRunInput == null || callInput == null) {
			return;
		}

		boolean sameInput = CheckpointStateConverter.isSameRunInput(this.storedRunInput, callInput,
				rootContext.getJsonMapper());
		Assert.state(sameInput,
				() -> "Run '%s' on session '%s' was started with another input, and goes on with that one. Call it again with the input it was started with, or start a new run under another run id"
					.formatted(this.runId, this.sessionId));
	}

	/**
	 * Whether this attempt goes on with an attempt series that an earlier attempt
	 * started. A new attempt series has the id of the status event that started this
	 * attempt.
	 */
	private boolean continuesAttemptSeries() {
		return !requireAttemptSeriesId().equals(requireTurn().eventId());
	}

	/**
	 * Fail when the payload of a checkpoint was lost. The session reads a damaged payload
	 * as an empty one, so such a checkpoint says neither which run wrote it nor what its
	 * state is.
	 * @param checkpoint the newest checkpoint of the session
	 * @throws IllegalStateException if the checkpoint cannot be read
	 */
	private void assertCheckpointIsReadable(SessionEvent checkpoint) {

		Map<String, Object> checkpointPayload = checkpoint.getPayload();
		boolean isReadable = checkpointPayload.get(AgentEventTypes.PAYLOAD_RUN_ID) != null
				&& checkpointPayload.get(AgentEventTypes.PAYLOAD_ATTEMPT_SERIES_ID) != null;

		Assert.state(isReadable,
				() -> "Run '%s' cannot go on: the newest checkpoint '%s' of session '%s' cannot be read. Start a new run under another run id"
					.formatted(this.runId, checkpoint.getId(), this.sessionId));
	}

	/**
	 * Whether the given checkpoint was written by the given attempt series of this run. A
	 * run id can be executed again after it completed, so the run id alone does not tell.
	 */
	private boolean belongsToAttemptSeries(SessionEvent checkpoint, String attemptSeriesId) {
		Map<String, Object> checkpointPayload = checkpoint.getPayload();
		return this.runId.equals(checkpointPayload.get(AgentEventTypes.PAYLOAD_RUN_ID))
				&& attemptSeriesId.equals(checkpointPayload.get(AgentEventTypes.PAYLOAD_ATTEMPT_SERIES_ID));
	}

	/**
	 * Whether the newest checkpoint of the session is one of the given earlier attempt
	 * series.
	 * @throws IllegalStateException if the checkpoint cannot be read
	 */
	private boolean hasCheckpointOfAttemptSeries(String attemptSeriesId) {

		SessionEvent checkpoint = findNewestEventOfType(AgentEventTypes.CHECKPOINT);
		if (checkpoint == null) {
			return false;
		}

		assertCheckpointIsReadable(checkpoint);
		return belongsToAttemptSeries(checkpoint, attemptSeriesId);
	}

	private String requireAttemptSeriesId() {
		Assert.state(this.attemptSeriesId != null, "The attempt series of the run was not decided");
		return this.attemptSeriesId;
	}

	/**
	 * Fail before a graph node or a tool call when the session turn of this attempt no
	 * longer runs, so that a stopped or replaced attempt does not do that work. One read
	 * of the status.
	 * @throws TurnNoLongerRunsException if the attempt was stopped or replaced
	 */
	void assertTurnStillRuns() {
		TurnStatus turnStatus = this.turnService.status(this.sessionId);
		if (!turnStatus.stillRuns(requireTurn())) {
			this.turnOver = true;
			throw new TurnNoLongerRunsException(this.sessionId, requireTurn(), turnStatus);
		}
	}

	/**
	 * Write a completed graph node as one step: the messages the main conversation gained
	 * since the last write, then the checkpoint to resume after the node.
	 * @param nodeName the name of the completed node
	 * @param nodeOutput the output of the node
	 * @param context the context the node ran in
	 * @throws TurnNoLongerRunsException if the attempt was stopped or replaced. Nothing
	 * was written
	 */
	void writeNodeStep(String nodeName, @Nullable Object nodeOutput, ExecutionContext context) {

		// 1. Convert the state to resume after the node to its stored form.
		JsonNode storedState = CheckpointStateConverter.toStoredNodeState(nodeName, nodeOutput, context,
				this.storedRunInput);

		// 2. Write the new messages and the checkpoint in one append.
		writeStep(storedState, context);
	}

	/**
	 * Write a progress of a client turn as one step: the messages the main conversation
	 * gained since the last write, then the checkpoint to resume the client turn from
	 * there.
	 * @param step the name of the step to resume
	 * @param context the context of the client turn
	 * @throws TurnNoLongerRunsException if the attempt was stopped or replaced. Nothing
	 * was written
	 */
	void writeClientTurnStep(String step, ExecutionContext context) {

		// 1. Convert the state to resume the client turn to its stored form.
		JsonNode storedState = CheckpointStateConverter.toStoredClientTurnState(step, context, this.storedRunInput);

		// 2. Write the new messages and the checkpoint in one append.
		writeStep(storedState, context);
	}

	/**
	 * Write a step that completed in the given context.
	 * @param storedState the state to resume after the step, in its stored form
	 * @param context the context of the step
	 */
	private void writeStep(JsonNode storedState, ExecutionContext context) {

		// 1. Create the events of the step: the new messages, then the checkpoint.
		List<Message> mainMessages = context.getRoot().getConversation().getMessages();
		List<SessionEvent> stepEvents = new ArrayList<>(createUnwrittenMessageEvents(mainMessages));
		stepEvents.add(createCheckpointEvent(storedState, context.getJsonMapper()));

		// 2. Write them in one append.
		performWrite(() -> this.turnService.append(this.sessionId, requireTurn(), stepEvents));

		this.writtenMessageCount = mainMessages.size();
		this.attemptSeriesHasCheckpoint = true;
	}

	private SessionEvent createCheckpointEvent(JsonNode storedState, JsonMapper jsonMapper) {
		return SessionEvent.builder()
			.sessionId(this.sessionId)
			.type(AgentEventTypes.CHECKPOINT)
			.payload(AgentEventTypes.PAYLOAD_RUN_ID, this.runId)
			.payload(AgentEventTypes.PAYLOAD_ATTEMPT_SERIES_ID, requireAttemptSeriesId())
			.payload(AgentEventTypes.PAYLOAD_STATE, jsonMapper.treeToValue(storedState, Map.class))
			.build();
	}

	/**
	 * End the session turn of a completed run, with the messages no step has written yet.
	 * @param context a context of the run
	 * @throws TurnNoLongerRunsException if the attempt was stopped or replaced. Nothing
	 * was written
	 */
	void completeRun(ExecutionContext context) {
		performTerminalWrite(() -> {
			List<Message> mainMessages = context.getRoot().getConversation().getMessages();
			List<SessionEvent> unwrittenEvents = createUnwrittenMessageEvents(mainMessages);

			this.completionStatus = this.turnService.end(this.sessionId, requireTurn(), StopReason.END_TURN,
					(currentStatus, nextStatus) -> unwrittenEvents);
		});
	}

	/**
	 * Compact the main conversation after the run completed, unless anything was written
	 * to the session since. A run that started meanwhile restored the conversation as it
	 * was, and may resume from a checkpoint that counts on its messages. The compaction
	 * is then dropped, and tried again when the next run completes.
	 *
	 * <p>
	 * This is why {@link SessionService#compact} is not used here: it writes the
	 * compaction on top of the events appended since it read the conversation.
	 * @param compactionTrigger decides whether the conversation is compacted
	 * @param compactionStrategy decides which messages leave the conversation
	 */
	void compactAfterCompletion(CompactionTrigger compactionTrigger, CompactionStrategy compactionStrategy) {

		Assert.state(this.completionStatus != null, "The run did not complete");

		// 1. Read the version before anything else. The compaction is written against
		// it, so an append after this read drops the compaction.
		long sessionVersion = this.sessionService.getEventVersion(this.sessionId);

		// 2. Give up if another run has started on the session since the completion.
		TurnStatus currentStatus = this.turnService.status(this.sessionId);
		if (!Objects.equals(currentStatus.eventId(), this.completionStatus.eventId())) {
			return;
		}

		// 3. Let the trigger and the strategy decide on the active view.
		Session session = this.sessionService.findById(this.sessionId);
		if (session == null) {
			return;
		}
		List<SessionEvent> activeMessageEvents = this.sessionService.getEvents(this.sessionId, EventFilter.active());
		CompactionRequest compactionRequest = CompactionRequest.of(session, activeMessageEvents);

		if (!compactionTrigger.shouldCompact(compactionRequest)) {
			return;
		}
		CompactionResult compactionResult = compactionStrategy.compact(compactionRequest);
		if (compactionResult.isUnchanged()) {
			return;
		}

		// 4. Write the compaction, unless the session changed since step 1.
		this.sessionService.appendEvents(this.sessionId, compactionResult.toEvents(this.sessionId), sessionVersion);
	}

	/**
	 * End the session turn of a failed attempt and record why. Does nothing when the
	 * session turn is already over for this attempt.
	 * @param reason why the attempt failed
	 */
	void failRun(String reason) {
		endTurn(StopReason.ERROR, reason);
	}

	/**
	 * End the session turn after the given failure, which stays the one to report: a
	 * failure to end the session turn is added to it.
	 * @param failure the failure that ends the attempt
	 */
	void failRunAfter(RuntimeException failure) {
		try {
			failRun(failure.toString());
		}
		catch (RuntimeException ex) {
			failure.addSuppressed(ex);
		}
	}

	/**
	 * End the session turn of a cancelled attempt.
	 */
	void cancelRun() {
		endTurn(StopReason.CANCELLED, "The run was cancelled");
	}

	/**
	 * End the session turn of this attempt with the given stop reason, and record the
	 * reason in a run event. Does nothing when the session turn is already over for this
	 * attempt.
	 *
	 * <p>
	 * This is the last write of an attempt that did not complete, so it is made on an
	 * interrupted thread too: the thread of a cancelled run may be interrupted, and a
	 * store may refuse to work on an interrupted thread.
	 */
	private void endTurn(StopReason stopReason, String reason) {

		if (this.turnOver || this.turn == null) {
			return;
		}

		// Clear the interrupt status for the write, and set it again after it.
		boolean wasInterrupted = Thread.interrupted();

		try {
			this.turnService.end(this.sessionId, this.turn, stopReason,
					(currentStatus, nextStatus) -> List.of(createRunEvent(reason)));
		}
		catch (TurnNoLongerRunsException ex) {
			// The attempt was stopped from outside or replaced by another attempt. The
			// session turn already has an end, and that end is kept.
		}
		finally {
			if (wasInterrupted) {
				Thread.currentThread().interrupt();
			}
		}

		// Not reached if the write failed otherwise: the session turn still runs then.
		this.turnOver = true;
	}

	/**
	 * Park the session on the question of an interrupted run. A run without a checkpoint
	 * cannot go on after the answer, so its session turn ends with an error.
	 * @param interruption the question of the run
	 * @param jsonMapper the JSON mapper of the run
	 * @throws TurnNoLongerRunsException if the attempt was stopped or replaced. Nothing
	 * was written
	 */
	void interruptRun(InteractionRequiredException interruption, JsonMapper jsonMapper) {

		if (!this.attemptSeriesHasCheckpoint) {
			failRun("The run was interrupted before its first checkpoint and cannot be resumed");
			return;
		}

		performTerminalWrite(() -> {

			// 1. Describe the question: where the run stopped, and what it asks.
			Map<String, Object> questionPayload = new LinkedHashMap<>();
			questionPayload.put(AgentEventTypes.QUESTION_PATH, interruption.getPath());

			// A payload that cannot be stored fails here, inside the guard of the write.
			Object interruptionPayload = jsonMapper.convertValue(interruption.getPayload(), Object.class);
			if (interruptionPayload != null) {
				questionPayload.put(AgentEventTypes.QUESTION_PAYLOAD, interruptionPayload);
			}

			Question question = new Question(AgentEventTypes.QUESTION_KIND, questionPayload);

			// 2. Park the session on it.
			this.turnService.park(this.sessionId, requireTurn(), question);
		});
	}

	/**
	 * Run a write of this attempt, and note when the session turn is no longer the one of
	 * this attempt.
	 * @param writeAction the write
	 * @throws TurnNoLongerRunsException if the attempt was stopped or replaced
	 */
	private void performWrite(Runnable writeAction) {
		try {
			writeAction.run();
		}
		catch (TurnNoLongerRunsException ex) {
			// Another attempt holds the session turn now: this attempt must not end it.
			this.turnOver = true;
			throw ex;
		}
	}

	/**
	 * Run the write that ends or parks the session turn, with what it needs to prepare. A
	 * hook whose terminal callback throws gets no failure callback, so when this fails
	 * the session turn is ended here, with an error. Otherwise the session would stay
	 * running under a run that is over.
	 * @param writeAction the write
	 * @throws TurnNoLongerRunsException if the attempt was stopped or replaced
	 */
	private void performTerminalWrite(Runnable writeAction) {
		try {
			performWrite(writeAction);
		}
		catch (TurnNoLongerRunsException ex) {
			throw ex;
		}
		catch (RuntimeException ex) {
			failRunAfter(ex);
			throw ex;
		}

		this.turnOver = true;
	}

	private TurnStatus requireTurn() {
		Assert.state(this.turn != null, "The turn of the run was not started");
		return this.turn;
	}

	/**
	 * Create the message events for the messages of the main conversation that the
	 * session does not hold yet.
	 * @param mainMessages all messages of the main conversation
	 * @return one event per new message
	 */
	private List<SessionEvent> createUnwrittenMessageEvents(List<Message> mainMessages) {

		Assert.state(mainMessages.size() >= this.writtenMessageCount,
				() -> "The main conversation of run '%s' lost messages the session already holds"
					.formatted(this.runId));

		List<Message> unwrittenMessages = mainMessages.subList(this.writtenMessageCount, mainMessages.size());

		return unwrittenMessages.stream()
			.map(message -> SessionEvent.builder()
				.sessionId(this.sessionId)
				.message(message)
				.metadata(AgentEventTypes.METADATA_RUN_ID, this.runId)
				.build())
			.toList();
	}

	/**
	 * Create the event that records an attempt of the run, or the end of one.
	 * @param errorMessage why the attempt ended, or {@code null} for the start of one
	 */
	private SessionEvent createRunEvent(@Nullable String errorMessage) {

		SessionEvent.Builder runEventBuilder = SessionEvent.builder()
			.sessionId(this.sessionId)
			.type(AgentEventTypes.RUN)
			.payload(AgentEventTypes.PAYLOAD_RUN_ID, this.runId)
			.payload(AgentEventTypes.PAYLOAD_ATTEMPT_SERIES_ID, requireAttemptSeriesId());

		if (errorMessage != null) {
			runEventBuilder.payload(AgentEventTypes.PAYLOAD_ERROR, errorMessage);
		}

		return runEventBuilder.build();
	}

	/**
	 * Find the attempt series of the newest attempt on the session.
	 * @return the attempt series id, or {@code null} if the newest attempt was not one of
	 * this run
	 */
	private @Nullable String findAttemptSeriesIdOfNewestRunEvent() {

		SessionEvent newestRunEvent = findNewestEventOfType(AgentEventTypes.RUN);
		if (newestRunEvent == null
				|| !this.runId.equals(newestRunEvent.getPayload().get(AgentEventTypes.PAYLOAD_RUN_ID))) {
			return null;
		}

		Object storedAttemptSeriesId = newestRunEvent.getPayload().get(AgentEventTypes.PAYLOAD_ATTEMPT_SERIES_ID);
		return (storedAttemptSeriesId != null) ? storedAttemptSeriesId.toString() : null;
	}

	private @Nullable SessionEvent findNewestEventOfType(EventType eventType) {
		List<SessionEvent> newestEvents = this.sessionService.getEvents(this.sessionId,
				EventFilter.builder().eventTypes(Set.of(eventType)).lastN(1).build());
		return newestEvents.isEmpty() ? null : newestEvents.get(0);
	}

}
