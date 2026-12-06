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

import org.apache.commons.logging.Log;
import org.apache.commons.logging.LogFactory;
import org.jspecify.annotations.Nullable;
import org.springaicommunity.session.turn.TurnService;

import org.springframework.ai.agent.AgentLifecycleHook;
import org.springframework.ai.agent.AttributeKey;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ExecutionPipeline;
import org.springframework.ai.agent.Feature;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.ParallelExecution;
import org.springframework.ai.agent.RunException;
import org.springframework.ai.agent.RunHook;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.chatclient.TurnHook;
import org.springframework.ai.agent.conversation.ConversationInterceptor;
import org.springframework.ai.agent.graph.NodeInterceptor;
import org.springframework.ai.agent.tools.ToolCallInterceptor;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.graph.Node;
import org.springframework.ai.session.CreateSessionRequest;
import org.springframework.ai.session.SessionService;
import org.springframework.ai.session.compaction.CompactionStrategy;
import org.springframework.ai.session.compaction.CompactionTrigger;
import org.springframework.util.Assert;

/**
 * {@link Feature} that keeps a run state in its session: it stores the main conversation,
 * and after each step a checkpoint to resume from.
 *
 * <p>
 * A step is a completed graph node, or a progress of a client turn that an agent like a
 * {@link org.springframework.ai.agent.chatclient.ChatClientAgent} reports through
 * {@link TurnHook}: a point the turn can be resumed from. A step is one append to the
 * session: the messages the step added, then the checkpoint. So the log never holds a
 * step in part, and a run goes on from its newest checkpoint after a failure, after a
 * restart of the process, or after an answer to its question.
 *
 * <p>
 * A parallel node is one step: what its branches do is not written, and after a failure
 * the whole node runs again.
 *
 * <p>
 * Each attempt of a run holds one session turn of the {@link TurnService}. So the status
 * of a run is the turn status of its session: one run at a time holds a session, a run
 * that needs a person parks it, and a run that was stopped or replaced writes nothing
 * more: it fails before its next graph node or tool call, or at its next write. In this
 * class "turn" means that session turn, except in {@link TurnHook}, where it is a client
 * turn: one call of a {@code ChatClientAgent} with its tool rounds.
 *
 * <p>
 * A call that goes on with a run brings the input the run was started with, or none, as a
 * resume call does. A call with another input fails, and so does its attempt: the run
 * would go on from its checkpoint, and the new input would be dropped without a word.
 *
 * <p>
 * With a trigger and a strategy, the conversation of the session is compacted when a run
 * completes, after its session turn has ended, as {@link SessionFeature} does. A run that
 * failed, was stopped or cancelled, or waits for an answer may still go on, so it is not
 * followed by a compaction. For the same reason a compaction is dropped when anything was
 * written to the session since the run completed: another run may have started on the
 * conversation as it was. A compaction that is dropped, or that fails, which is logged,
 * is tried again when the next run completes. A compaction covers messages only: the
 * checkpoints stay in the session.
 *
 * <p>
 * Enable exactly one instance on the top-level agent. A run is refused when a
 * {@link SessionFeature} or a checkpoint feature is enabled next to it.
 *
 * <p>
 * Enable it after the features that install other {@link RunHook run hooks}. Run hooks
 * are called in the order their features are enabled. So when a hook after this one fails
 * as the run completes or is interrupted, the call fails, but the session already records
 * the run as completed, or waits for an answer.
 *
 * @author Christian Tzolov
 * @see AgentEventTypes
 */
public class SessionCheckpointFeature implements Feature, RunHook, AgentLifecycleHook, TurnHook, NodeInterceptor {

	/**
	 * The result given to a tool call that a run left without one. A run that starts on
	 * such a session answers the call with this text before its first step, so that the
	 * conversation is one a model accepts. It is the text the session advisors of Spring
	 * AI use for the same case.
	 */
	public static final String UNANSWERED_TOOL_RESULT = "No result was recorded for this tool call.";

	private static final Log logger = LogFactory.getLog(SessionCheckpointFeature.class);

	/**
	 * The journal of the run, only set on the root context of a run this feature started.
	 */
	private static final AttributeKey<RunJournal> RUN_JOURNAL = AttributeKey
		.of(SessionCheckpointFeature.class.getName() + ".journal", RunJournal.class);

	/**
	 * The feature of another module that keeps the state of a run too. It is known by its
	 * class name, since this module does not depend on that module.
	 */
	private static final String CHECKPOINT_FEATURE_CLASS_NAME = "org.springframework.ai.agent.checkpoint.CheckpointFeature";

	private final SessionService sessionService;

	private final TurnService turnService;

	private final @Nullable CompactionTrigger compactionTrigger;

	private final @Nullable CompactionStrategy compactionStrategy;

	/**
	 * Keep runs in the sessions of the given service, without compaction.
	 * @param sessionService the service that holds the sessions
	 */
	public SessionCheckpointFeature(SessionService sessionService) {
		Assert.notNull(sessionService, "sessionService must not be null");
		this.sessionService = sessionService;
		this.turnService = new TurnService(sessionService);
		this.compactionTrigger = null;
		this.compactionStrategy = null;
	}

	/**
	 * Keep runs in the sessions of the given service, and compact the conversation of a
	 * session with {@code compactionStrategy} when a run completes and
	 * {@code compactionTrigger} says so.
	 * @param sessionService the service that holds the sessions
	 * @param compactionTrigger decides whether a session is compacted
	 * @param compactionStrategy decides which messages leave the conversation. A summary
	 * it adds is stored through the session service, which refuses a system message
	 * unless it is set up to store them
	 */
	public SessionCheckpointFeature(SessionService sessionService, CompactionTrigger compactionTrigger,
			CompactionStrategy compactionStrategy) {
		Assert.notNull(sessionService, "sessionService must not be null");
		Assert.notNull(compactionTrigger, "compactionTrigger must not be null");
		Assert.notNull(compactionStrategy, "compactionStrategy must not be null");
		this.sessionService = sessionService;
		this.turnService = new TurnService(sessionService);
		this.compactionTrigger = compactionTrigger;
		this.compactionStrategy = compactionStrategy;
	}

	@Override
	public void install(ExecutionPipeline.Builder pipeline) {
		pipeline.installHook(this);
		pipeline.installInterceptor(this);
		pipeline.installInterceptor((ConversationInterceptor) SessionCheckpointFeature::assertAppendOnly);
		pipeline.installInterceptor((ToolCallInterceptor) this::aroundToolCall);
		pipeline.resumable();
	}

	/**
	 * Refuse an update of a conversation that changes or removes messages. A session is a
	 * log: the messages it holds cannot be changed.
	 * @param joinpoint the next interceptor
	 * @param oldMessages the messages before the update
	 * @param newMessages the messages after the update
	 * @param runId the run that updates the conversation
	 * @return the messages after the update
	 */
	private static List<Message> assertAppendOnly(ConversationInterceptor.Joinpoint joinpoint,
			List<Message> oldMessages, List<Message> newMessages, RunIdentification runId) {

		boolean keepsOldMessages = newMessages.size() >= oldMessages.size()
				&& newMessages.subList(0, oldMessages.size()).equals(oldMessages);
		Assert.state(keepsOldMessages, "Only appending messages to a conversation kept in a session is supported");

		return joinpoint.proceed(oldMessages, newMessages, runId);
	}

	@Override
	public void onRunStart(ExecutionContext context) {

		// 1. Refuse a second durability feature, before anything is written.
		context.getPipeline().invokeHooks(RunHook.class, this::refuseOtherDurabilityFeature);

		// 2. Create the session of the run, unless it exists. A resume call needs an
		// existing one.
		RunIdentification runIdentification = context.getRunId();
		String sessionId = runIdentification.sessionId();
		if (context.isResumption()) {
			Assert.state(this.sessionService.findById(sessionId) != null,
					() -> "Run '%s' has nothing to resume: session '%s' does not exist"
						.formatted(runIdentification.runId(), sessionId));
		}
		else {
			// Another run may create the session at the same time.
			this.sessionService.findOrCreate(CreateSessionRequest.builder().id(sessionId).build());
		}

		// 3. Start the session turn of this attempt.
		RunJournal runJournal = new RunJournal(this.sessionService, this.turnService, runIdentification,
				context.isResumption());
		runJournal.startTurn();

		// 4. Restore the main conversation and the resume state of the run.
		try {
			runJournal.restoreRunState(context);
		}
		catch (RuntimeException ex) {
			// A hook that fails here gets no failure callback, so the session turn is
			// ended here.
			runJournal.failRunAfter(ex);
			throw ex;
		}

		// 5. Keep the journal for the steps and the end of the run.
		context.setAttribute(RUN_JOURNAL, runJournal);
	}

	@Override
	public void onAgentStart(ExecutionContext context) {

		// Only the top-level agent has the input of the run.
		if (context.getParent() != null) {
			return;
		}

		// The input of the call is known only now: the context is initialized after the
		// run hooks have started.
		RunJournal runJournal = getRunJournal(context);
		if (runJournal != null) {
			runJournal.assertRunInputIsUnchanged(context);
		}
	}

	/**
	 * Refuse a run that has a second feature keeping its conversation or its state. Such
	 * a feature would write the messages twice, or restore a state the session does not
	 * know.
	 * @param otherHook a run hook of the run
	 */
	private void refuseOtherDurabilityFeature(RunHook otherHook) {

		boolean isOtherInstance = otherHook instanceof SessionCheckpointFeature && otherHook != this;
		Assert.state(!isOtherInstance, "Only one SessionCheckpointFeature can be enabled on an agent");

		boolean keepsRunState = otherHook instanceof SessionFeature || isCheckpointFeature(otherHook);
		Assert.state(!keepsRunState,
				() -> "SessionCheckpointFeature keeps the conversation and the state of a run itself: remove "
						+ otherHook.getClass().getSimpleName() + " from the agent");
	}

	private static boolean isCheckpointFeature(RunHook hook) {
		for (Class<?> hookType = hook.getClass(); hookType != null; hookType = hookType.getSuperclass()) {
			if (hookType.getName().equals(CHECKPOINT_FEATURE_CLASS_NAME)) {
				return true;
			}
		}
		return false;
	}

	@Override
	public Object aroundNode(NodeInterceptor.Joinpoint joinpoint, Node<Object, Object> node, Object nodeInput,
			ExecutionContext context) {

		RunJournal runJournal = getRunJournalForSteps(context);

		// 1. Do not start the node when the attempt was stopped or replaced.
		if (runJournal != null) {
			runJournal.assertTurnStillRuns();
		}

		// 2. Run the node.
		Object nodeOutput = joinpoint.proceed(node, nodeInput, context);

		// 3. Write the completed node as one step.
		if (runJournal != null) {
			runJournal.writeNodeStep(node.getName(), nodeOutput, context);
		}

		return nodeOutput;
	}

	/**
	 * Refuse a tool call when the attempt was stopped or replaced, so that such a run
	 * does not execute the tool calls that follow, like the other calls of the same model
	 * reply. This also holds inside a parallel branch: the check writes nothing.
	 * @param joinpoint the next interceptor
	 * @param toolName the name of the tool
	 * @param arguments the arguments of the call
	 * @param context the context of the agent that calls the tool
	 * @return the result of the tool call
	 */
	private String aroundToolCall(ToolCallInterceptor.Joinpoint joinpoint, String toolName, String arguments,
			ExecutionContext context) {

		RunJournal runJournal = getRunJournal(context);
		if (runJournal != null) {
			runJournal.assertTurnStillRuns();
		}

		return joinpoint.proceed(toolName, arguments, context);
	}

	@Override
	public void onTurnProgress(String step, ExecutionContext context) {
		// Write the progress of the client turn as one step.
		RunJournal runJournal = getRunJournalForSteps(context);
		if (runJournal != null) {
			runJournal.writeClientTurnStep(step, context);
		}
	}

	/**
	 * Get the journal to write a step of the given context to. The steps of a parallel
	 * branch are not written: a parallel node is executed again as a whole on resume, and
	 * its branches run on threads of their own.
	 * @param context the context of the step
	 * @return the journal, or {@code null} if the step is not written
	 */
	private @Nullable RunJournal getRunJournalForSteps(ExecutionContext context) {
		boolean inParallelBranch = context.getAttribute(ParallelExecution.BRANCH) != null;
		return inParallelBranch ? null : getRunJournal(context);
	}

	/**
	 * Get the journal of the run of the given context. It is the one this feature
	 * created: a run has no second instance of the feature, and none on a subagent, where
	 * the agent API refuses run hooks.
	 * @param context a context of the run
	 * @return the journal, or {@code null} if the run did not start
	 */
	private @Nullable RunJournal getRunJournal(ExecutionContext context) {
		return context.getRoot().getAttribute(RUN_JOURNAL);
	}

	@Override
	public void onRunCompletion(Object nodeOutput, ExecutionContext context) {
		RunJournal runJournal = getRunJournal(context);
		if (runJournal != null) {
			// 1. End the session turn of the completed run.
			runJournal.completeRun(context);

			// 2. Compact the conversation, unless another run started on it meanwhile.
			compactSession(runJournal, context.getRunId().sessionId());
		}
	}

	/**
	 * Compact the conversation of the session of a completed run, when compaction is
	 * configured. A failure is logged and not thrown: the run has completed, and the next
	 * completion compacts.
	 * @param runJournal the journal of the completed run
	 * @param sessionId the session of the run
	 */
	private void compactSession(RunJournal runJournal, String sessionId) {

		if (this.compactionTrigger == null || this.compactionStrategy == null) {
			return;
		}

		try {
			runJournal.compactAfterCompletion(this.compactionTrigger, this.compactionStrategy);
		}
		catch (RuntimeException ex) {
			logger.warn("Compaction of session '%s' failed. It is tried again when the next run completes"
				.formatted(sessionId), ex);
		}
	}

	@Override
	public void onRunFailure(RunException error, ExecutionContext context) {
		RunJournal runJournal = getRunJournal(context);
		if (runJournal != null) {
			Throwable failureCause = (error.getCause() != null) ? error.getCause() : error;
			runJournal.failRun(failureCause.toString());
		}
	}

	@Override
	public void onRunCancellation(RunException error, ExecutionContext context) {
		RunJournal runJournal = getRunJournal(context);
		if (runJournal != null) {
			runJournal.cancelRun();
		}
	}

	@Override
	public void onRunInterruption(InteractionRequiredException interruption, ExecutionContext context) {
		RunJournal runJournal = getRunJournal(context);
		if (runJournal != null) {
			runJournal.interruptRun(interruption, context.getJsonMapper());
		}
	}

}
