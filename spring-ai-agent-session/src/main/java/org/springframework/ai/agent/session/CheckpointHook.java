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

import org.springaicommunity.session.turn.Question;
import org.springaicommunity.session.turn.StopReason;
import org.springaicommunity.session.turn.TurnNoLongerRunsException;
import org.springaicommunity.session.turn.TurnService;
import org.springaicommunity.session.turn.TurnStatus;

import org.springframework.ai.agent.AttributeKey;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.ParallelExecution;
import org.springframework.ai.agent.ResumeState;
import org.springframework.ai.agent.RunException;
import org.springframework.ai.agent.RunHook;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.TurnHook;
import org.springframework.ai.session.CreateSessionRequest;
import org.springframework.ai.session.SessionEvent;
import org.springframework.ai.session.SessionService;
import org.springframework.util.Assert;

/**
 * Hook that stores the conversation and the checkpoints of a run in its session while it
 * executes, and restores them when the run starts again or is resumed.
 *
 * <p>
 * An attempt of a run holds its session from its start to its end, which is recorded as a
 * single turn of the {@link TurnService}, whatever the number of turns of its agents. The
 * session is held by one attempt at a time, and refuses the writes of an attempt which
 * does not hold it anymore.
 *
 * <p>
 * The messages appended to the main conversation are stored in a single write with the
 * {@link CheckpointEvents checkpoint} following them, so that they always match.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 * @see SessionFeature
 */
final class CheckpointHook implements RunHook, TurnHook {

	/**
	 * The status recorded when the current attempt of the run started, which identifies
	 * it in the calls to the {@link TurnService}. It is an attribute of the root context.
	 */
	private static final AttributeKey<TurnStatus> TURN_STATUS = AttributeKey
		.of(CheckpointHook.class.getName() + ".turnStatus", TurnStatus.class);

	private final SessionService sessionService;

	private final TurnService turnService;

	CheckpointHook(SessionService sessionService) {
		this.sessionService = sessionService;
		this.turnService = new TurnService(sessionService);
	}

	@Override
	public void onRunStart(ExecutionContext context) {
		ConversationTracker.assertNotRestored(context);
		RunIdentification runId = context.getRunId();
		context.setAttribute(TURN_STATUS, (context.getInputValue() != null) ? startTurn(runId) : resumeTurn(runId));
		try {
			ConversationTracker.restore(this.sessionService, context);
			ResumeState state = CheckpointEvents.findState(this.sessionService, runId);
			if (state != null) {
				context.setResumeState(state);
			}
		}
		catch (RuntimeException ex) {
			// No other callback is invoked on a hook that failed to start
			endFailedTurn(context, ex);
			throw ex;
		}
	}

	/**
	 * Hold the session for a run called with an input: a new run, or another attempt of a
	 * failed one, taking over the previous attempt if it is still recorded as running,
	 * like after a crash.
	 */
	private TurnStatus startTurn(RunIdentification runId) {
		this.sessionService.findOrCreate(CreateSessionRequest.builder().id(runId.sessionId()).build());
		return this.turnService.restart(runId.sessionId(), runId.runId());
	}

	/**
	 * Hold the session for a run called with an answer, without writing anything if it
	 * has nothing to resume, or if its session does not wait for this answer.
	 */
	private TurnStatus resumeTurn(RunIdentification runId) {
		Assert.state(CheckpointEvents.findState(this.sessionService, runId) != null,
				() -> "Run " + runId + " has nothing to resume");
		// TODO: Record the answer, once run hooks can access the resume value
		return this.turnService.resume(runId.sessionId(), runId.runId(), null, null, (current, next) -> {
			Assert.state(runId.runId().equals(current.runId()),
					() -> "Session '" + runId.sessionId() + "' waits for the answer to another run than " + runId);
			return List.of();
		});
	}

	@Override
	public void onTurnProgress(String step, ExecutionContext context) {
		if (context.getAttribute(ParallelExecution.BRANCH) != null) {
			// A parallel node is executed again as a whole on resume
			return;
		}
		ConversationTracker tracker = ConversationTracker.of(context);
		List<SessionEvent> events = tracker.eventsToStore();
		events.add(CheckpointEvents.progress(context));
		this.turnService.append(context.getRunId().sessionId(), turnStatus(context), events);
		tracker.markStored();
	}

	@Override
	public void onRunCompletion(Object output, ExecutionContext context) {
		RunIdentification runId = context.getRunId();
		endTurn(context, () -> {
			List<SessionEvent> events = ConversationTracker.of(context).eventsToStore();
			events.add(CheckpointEvents.completion(runId));
			this.turnService.end(runId.sessionId(), turnStatus(context), StopReason.END_TURN,
					(current, next) -> events);
		});
	}

	@Override
	public void onRunInterruption(InteractionRequiredException interruption, ExecutionContext context) {
		RunIdentification runId = context.getRunId();
		endTurn(context, () -> {
			if (CheckpointEvents.findState(this.sessionService, runId) == null) {
				// It cannot be resumed, so the session must not wait for an answer
				this.turnService.end(runId.sessionId(), turnStatus(context), StopReason.ERROR);
				return;
			}
			Object payload = context.getJsonMapper().convertValue(interruption.getPayload(), Object.class);
			this.turnService.park(runId.sessionId(), turnStatus(context),
					new Question(SessionFeature.QUESTION_KIND, payload));
		});
	}

	@Override
	public void onRunFailure(RunException error, ExecutionContext context) {
		end(context, StopReason.ERROR);
	}

	@Override
	public void onRunCancellation(RunException error, ExecutionContext context) {
		end(context, StopReason.CANCELLED);
	}

	/**
	 * End the turn with the given write, or as failed if it cannot be written: the run
	 * fails then, without another callback on this hook.
	 */
	private void endTurn(ExecutionContext context, Runnable write) {
		withoutInterrupt(() -> {
			try {
				write.run();
			}
			catch (RuntimeException ex) {
				endFailedTurn(context, ex);
				throw ex;
			}
		});
	}

	private void endFailedTurn(ExecutionContext context, RuntimeException failure) {
		try {
			end(context, StopReason.ERROR);
		}
		catch (RuntimeException ex) {
			failure.addSuppressed(ex);
		}
	}

	private void end(ExecutionContext context, StopReason stopReason) {
		withoutInterrupt(() -> {
			try {
				this.turnService.end(context.getRunId().sessionId(), turnStatus(context), stopReason);
			}
			catch (TurnNoLongerRunsException ex) {
				// Stopped from outside, or taken over by another attempt
			}
		});
	}

	/**
	 * Execute the last write of an attempt even if its thread is interrupted, typically
	 * by a cancellation, which would make some repositories fail.
	 */
	private static void withoutInterrupt(Runnable write) {
		boolean interrupted = Thread.interrupted();
		try {
			write.run();
		}
		finally {
			if (interrupted) {
				Thread.currentThread().interrupt();
			}
		}
	}

	private static TurnStatus turnStatus(ExecutionContext context) {
		return context.getRoot().requireAttribute(TURN_STATUS);
	}

}
