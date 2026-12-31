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

import org.jspecify.annotations.Nullable;
import org.springaicommunity.session.turn.Question;
import org.springaicommunity.session.turn.TurnService;

import org.springframework.ai.agent.ExecutionPipeline;
import org.springframework.ai.agent.Feature;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.TurnHook;
import org.springframework.ai.agent.conversation.Conversation;
import org.springframework.ai.agent.conversation.ConversationInterceptor;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.session.SessionService;
import org.springframework.ai.session.compaction.CompactionStrategy;
import org.springframework.ai.session.compaction.CompactionTrigger;
import org.springframework.util.Assert;

/**
 * {@link Feature} that keeps the main {@link Conversation} in a session of a
 * {@link SessionService}, and optionally the checkpoints to resume runs from.
 *
 * <p>
 * Runs with the same {@link RunIdentification#sessionId() session identifier} continue
 * the conversation, restored when a run starts. The conversation can be compacted after
 * each completed run, see {@link Builder#compaction}. Failing to do so does not fail the
 * run.
 *
 * <p>
 * By default, only the conversation is kept: the messages of a run are appended to its
 * session, in a single write, once it completes. A run that fails or is interrupted
 * leaves the session unchanged, and cannot be resumed. The messages of concurrent runs on
 * the same session are all kept, in the order the runs complete.
 *
 * <p>
 * With {@link Builder#checkpointing checkpointing}, each step of a run, reported to a
 * {@link TurnHook}, like a completed graph node, or a tool call request or completed tool
 * round of a chat client, subgraphs and subagents included, is stored in the session when
 * it completes, with its messages:
 * <ul>
 * <li>A run called again with the same {@link RunIdentification}, after a failure, a
 * cancellation or a crash, resumes after its last completed step. Its input is then
 * ignored.</li>
 * <li>A run interrupted by an {@link InteractionRequiredException} resumes from its last
 * completed step too, executing again the one that interrupted it, so it can only be
 * resumed if a graph node completed, or the model of a chat client requested tool calls,
 * before. The tool calls of an interrupted request that completed before the interruption
 * are not executed again.</li>
 * <li>An answer is refused unless the session waits for it. A run that failed, even after
 * an answer, only resumes when called again with its input, and asks its question again
 * if the answered step did not complete.</li>
 * <li>The parallel nodes of a graph are atomic: nothing is stored within their branches,
 * so they are executed again as a whole.</li>
 * <li>The messages of the completed steps of a failed run stay in the conversation.</li>
 * <li>A session has one run at a time, whose status is given by a {@link TurnService} on
 * the same {@link SessionService}. Another run is refused while one executes, or waits
 * for the answer to its interruption, recorded as a {@link Question} of kind
 * {@link #QUESTION_KIND}.</li>
 * <li>A run {@link TurnService#stop stopped} from outside fails when its current step
 * completes. This also frees the session of a run whose process died, if it is not called
 * again. A session waiting for an answer has no turn to stop: it is freed by the answer,
 * or by {@link TurnService#resume resuming} then {@link TurnService#end ending} its
 * turn.</li>
 * </ul>
 * The tool calls to execute are read from the session, so end users must not have write
 * access to it.
 *
 * <p>
 * Conversation updates must be append-only. The private conversations of subagents are
 * not part of the one of the session, only held by the checkpoints taken inside them.
 * Agent system instructions are not persisted.
 *
 * <p>
 * Enable exactly one instance on the top-level agent: invoking a subagent with this
 * feature enabled fails, since its run hooks would not be invoked.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 */
public final class SessionFeature implements Feature {

	/**
	 * The {@link Question#kind() kind} of the question a session waits on when its run is
	 * interrupted by an {@link InteractionRequiredException}. The
	 * {@link Question#payload() payload} of the question is the one of the exception, as
	 * JSON values.
	 */
	public static final String QUESTION_KIND = "interactionRequired";

	private final SessionService sessionService;

	private final boolean checkpointing;

	private final @Nullable CompactionRunHook compactionHook;

	private SessionFeature(Builder builder) {
		this.sessionService = builder.sessionService;
		this.checkpointing = builder.checkpointing;
		this.compactionHook = builder.compactionHook;
	}

	/**
	 * Create a builder for a feature keeping conversations in the given service.
	 */
	public static Builder builder(SessionService sessionService) {
		return new Builder(sessionService);
	}

	@Override
	public void install(ExecutionPipeline.Builder pipeline) {
		pipeline.installInterceptor((ConversationInterceptor) SessionFeature::appendOnly);
		if (this.checkpointing) {
			pipeline.installHook(new CheckpointHook(this.sessionService));
			pipeline.resumable();
		}
		else {
			pipeline.installHook(new ConversationRunHook(this.sessionService));
		}
		if (this.compactionHook != null) {
			// Invoked after the hook storing the messages of the run
			pipeline.installHook(this.compactionHook);
		}
	}

	private static List<Message> appendOnly(ConversationInterceptor.Joinpoint jp, List<Message> oldMessages,
			List<Message> newMessages, RunIdentification runId) {
		List<Message> messages = jp.proceed(oldMessages, newMessages, runId);
		Assert.state(
				messages.size() >= oldMessages.size() && messages.subList(0, oldMessages.size()).equals(oldMessages),
				"Only appending messages to a conversation kept in a session is supported");
		return messages;
	}

	/**
	 * Builder for {@link SessionFeature}.
	 */
	public static final class Builder {

		private final SessionService sessionService;

		private boolean checkpointing;

		private @Nullable CompactionRunHook compactionHook;

		private Builder(SessionService sessionService) {
			Assert.notNull(sessionService, "sessionService must not be null");
			this.sessionService = sessionService;
		}

		/**
		 * Whether to store each step of a run in its session when it completes, with a
		 * checkpoint to resume the run from after a failure or an interruption, rather
		 * than only the conversation of completed runs. {@code false} by default.
		 */
		public Builder checkpointing(boolean checkpointing) {
			this.checkpointing = checkpointing;
			return this;
		}

		/**
		 * Compact the conversation of the session after each completed run. There is no
		 * compaction by default.
		 * @param trigger decides whether the conversation is compacted
		 * @param strategy compacts the conversation
		 */
		public Builder compaction(CompactionTrigger trigger, CompactionStrategy strategy) {
			Assert.notNull(trigger, "trigger must not be null");
			Assert.notNull(strategy, "strategy must not be null");
			this.compactionHook = new CompactionRunHook(this.sessionService, trigger, strategy);
			return this;
		}

		/**
		 * Create the feature.
		 */
		public SessionFeature build() {
			return new SessionFeature(this);
		}

	}

}
