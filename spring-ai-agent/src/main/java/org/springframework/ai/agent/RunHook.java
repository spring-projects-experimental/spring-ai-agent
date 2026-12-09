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
 * Hook for the lifecycle of a top-level run, with access to its root context.
 *
 * <p>
 * Only invoked for the top-level agent: invoking a subagent with run hooks fails with an
 * {@link IllegalStateException}. Use {@link AgentLifecycleHook} for callbacks on every
 * agent invocation.
 *
 * <p>
 * For normal completion, runtime failure, cancellation, or interruption, each hook whose
 * {@link #onRunStart} returned normally receives one terminal callback. Release resources
 * in all terminal callbacks and before throwing from {@code onRunStart}.
 *
 * <p>
 * Exceptions from start, completion, or interruption callbacks fail the run. Exceptions
 * from {@link #onRunFailure} and {@link #onRunCancellation} are suppressed on the
 * failure.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 * @see RunLifecycle
 */
public interface RunHook extends AgentHook {

	/**
	 * Called when a run starts or is resumed, before the root context is initialized by
	 * the agent and the {@link RunEvent.RunStartedEvent} is published. Typically used to
	 * set attributes or a resume state on the root context, from which the attributes
	 * configured on the agent builder can derive their value.
	 * <p>
	 * Those attributes and the resume value of the run are not set yet, so they are not
	 * available to this method, nor to {@link #onRunFailure} when a run hook or the
	 * initialization fails.
	 * @param context the root context of the run
	 */
	default void onRunStart(ExecutionContext context) {
	}

	/**
	 * Called when the agent returns its output, before the
	 * {@link RunEvent.RunCompletedEvent} is published.
	 * @param output the output of the agent
	 * @param context the root context of the run
	 */
	default void onRunCompletion(Object output, ExecutionContext context) {
	}

	/**
	 * Called when a run fails, before the {@link RunEvent.RunFailedEvent} is published
	 * and the exception is thrown to the caller.
	 * @param error the exception thrown to the caller
	 * @param context the root context of the run
	 */
	default void onRunFailure(RunException error, ExecutionContext context) {
	}

	/**
	 * Called in place of {@link #onRunFailure} when a run is cancelled, with
	 * {@link AgentRun#cancel()} or {@link AgentRun#close()}, before the exception is
	 * thrown to the caller. No event is published for a cancelled run.
	 * <p>
	 * By default, calls {@link #onRunFailure}, for a hook that treats a cancellation like
	 * any other failure. Override it to tell the two apart.
	 * <p>
	 * The thread may be interrupted, so blocking calls can fail unless the hook clears
	 * the interrupt status and sets it again when it is done.
	 * @param error the exception thrown to the caller
	 * @param context the root context of the run
	 */
	default void onRunCancellation(RunException error, ExecutionContext context) {
		onRunFailure(error, context);
	}

	/**
	 * Called when a run is interrupted by an {@link InteractionRequiredException}, before
	 * the {@link RunEvent.RunInterruptedEvent} is published and the exception is thrown
	 * to the caller.
	 * @param interruption the interruption
	 * @param context the root context of the run
	 */
	default void onRunInterruption(InteractionRequiredException interruption, ExecutionContext context) {
	}

}
