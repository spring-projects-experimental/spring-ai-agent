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

package org.springframework.ai.agent;

/**
 * Lifecycle event for a top-level agent run.
 *
 * <p>
 * Subagent boundaries are reported by {@link AgentLifecycleEvent}. See
 * {@link AgentRun#events()} for terminal event and stream completion semantics.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 * @see RunListener
 * @see RunLifecycle
 */
public sealed interface RunEvent extends AgentEvent {

	/**
	 * A run that starts, or is resumed, once the attributes of its root context are set.
	 *
	 * @param path the path of the root context of the run
	 * @param runId the run identification
	 */
	record RunStartedEvent(String path, RunIdentification runId) implements RunEvent {
	}

	/**
	 * A run that completed, published once, right before the stream completes.
	 *
	 * @param path the path of the root context of the run
	 * @param runId the run identification
	 * @param result the result of the run, with the output of the agent, the messages of
	 * the main conversation and the usage of the model calls
	 */
	record RunCompletedEvent(String path, RunIdentification runId, AgentRunResult<?> result) implements RunEvent {

		/**
		 * The output of the agent, shortcut for {@code result().output()}.
		 */
		public Object output() {
			return this.result.output();
		}

	}

	/**
	 * A run that failed, published right before the exception is thrown to the caller.
	 *
	 * @param path the path of the root context of the run
	 * @param error the exception thrown to the caller
	 */
	record RunFailedEvent(String path, RunException error) implements RunEvent {
	}

	/**
	 * The interruption of the run by an {@link InteractionRequiredException}, published
	 * once, right before the stream completes normally. The run can be resumed, as a new
	 * run, with {@link AgentRun#resume(Object)}.
	 *
	 * @param path the {@link InteractionRequiredException#getPath() full path} of the
	 * element that triggered the interruption
	 * @param runId the run identification
	 * @param payload the payload describing what is expected to resume
	 */
	record RunInterruptedEvent(String path, RunIdentification runId, Object payload) implements RunEvent {

		/**
		 * Create the event of the given interruption.
		 */
		public RunInterruptedEvent(InteractionRequiredException ex) {
			this(ex.getPath(), ex.getRunId(), ex.getPayload());
		}

	}

}
