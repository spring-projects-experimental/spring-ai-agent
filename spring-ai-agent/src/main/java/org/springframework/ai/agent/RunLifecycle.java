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

import java.util.function.Consumer;
import java.util.function.Function;

import org.jspecify.annotations.Nullable;

import org.springframework.ai.agent.RunEvent.RunCompletedEvent;
import org.springframework.ai.agent.RunEvent.RunFailedEvent;
import org.springframework.ai.agent.RunEvent.RunInterruptedEvent;
import org.springframework.ai.agent.RunEvent.RunStartedEvent;

/**
 * Delegate for executing a top-level run with lifecycle hooks and events.
 *
 * <p>
 * Invoke {@link RunHook#onRunStart}, initialize the root context, and publish
 * {@link RunStartedEvent}. Execute the agent through {@link AgentLifecycle}, then invoke
 * {@link RunHook#onRunCompletion} and publish {@link RunCompletedEvent}.
 *
 * <p>
 * Runtime failures are wrapped in {@link RunException}, reported to failure hooks, and
 * published as {@link RunFailedEvent}. Agent interruptions are reported to interruption
 * hooks and published as {@link RunInterruptedEvent}. An interruption thrown by
 * initialization or a hook is treated as a failure.
 *
 * <p>
 * Cancellation is reported to cancellation hooks, which are the failure hooks by default,
 * and does not publish a failure event. A failure publishing a terminal event does not
 * produce another terminal event. {@link Error Errors} propagate without terminal hooks
 * or events.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 * @see RunHook
 * @see AgentLifecycle#nested
 */
public final class RunLifecycle {

	private RunLifecycle() {
	}

	/**
	 * Execute a top-level run or resumption on its root context.
	 * @param context the root context of the run
	 * @param input the agent input, or {@code null} when resuming
	 * @param initialize context initialization after {@link RunHook#onRunStart}
	 * @param body the agent execution
	 * @return the result of the run
	 * @throws RunException if the run fails
	 * @throws InteractionRequiredException if the agent requires a human interaction
	 */
	public static <O> AgentRunResult<O> execute(ExecutionContext context, @Nullable Object input,
			Consumer<ExecutionContext> initialize, Function<ExecutionContext, O> body) {
		ExecutionPipeline pipeline = context.getPipeline();
		LifecycleHooks<RunHook> hooks = new LifecycleHooks<>(pipeline, RunHook.class);
		if (input == null) {
			// Set before the run hooks start. The resume value is only set by initialize,
			// so without the mark onRunStart could not tell a resume call from a new run
			context.markResumption();
		}
		try {
			hooks.start(hook -> hook.onRunStart(context));
			initialize.accept(context);
			pipeline.publish(new RunStartedEvent(context.getPath(), context.getRunId()));
		}
		catch (RuntimeException ex) {
			throw fail(context, hooks, ex, null);
		}
		O output;
		try {
			output = AgentLifecycle.invoke(context, input, body);
		}
		catch (InteractionRequiredException ex) {
			throw interrupt(context, hooks, ex);
		}
		catch (RuntimeException ex) {
			throw fail(context, hooks, ex, null);
		}
		try {
			hooks.end(hook -> hook.onRunCompletion(output, context));
		}
		catch (RuntimeException ex) {
			throw fail(context, hooks, ex, null);
		}
		AgentRunResult<O> result = AgentRunResult.of(context, output);
		pipeline.publish(new RunCompletedEvent(context.getPath(), context.getRunId(), result));
		return result;
	}

	private static RuntimeException interrupt(ExecutionContext context, LifecycleHooks<RunHook> hooks,
			InteractionRequiredException interruption) {
		try {
			hooks.end(hook -> hook.onRunInterruption(interruption, context));
		}
		catch (RuntimeException ex) {
			return fail(context, hooks, ex, interruption);
		}
		context.getPipeline().publish(new RunInterruptedEvent(interruption));
		return interruption;
	}

	private static RunException fail(ExecutionContext context, LifecycleHooks<RunHook> hooks, RuntimeException ex,
			@Nullable Throwable suppressed) {
		// A RunException of another run, like a separate run invoked by a tool, is
		// wrapped, so that the exception thrown identifies this run
		boolean ofThisRun = (ex instanceof RunException runException
				&& runException.getRunId().equals(context.getRunId()));
		RunException error = (ofThisRun ? (RunException) ex : new RunException(context.getRunId(), ex));
		if (suppressed != null) {
			error.addSuppressed(suppressed);
		}
		// Decided before the hooks run, as a hook may clear the interrupt status
		boolean cancelled = AgentRun.isCancellation(ex);
		hooks.fail(hook -> {
			if (cancelled) {
				hook.onRunCancellation(error, context);
			}
			else {
				hook.onRunFailure(error, context);
			}
		}, error);
		// Asked again: the run may have been cancelled while its hooks ran
		if (!cancelled && !AgentRun.isCancellation(ex)) {
			// Otherwise the consumer is gone, and publishing would fail again
			context.getPipeline().publish(new RunFailedEvent(context.getPath(), error));
		}
		return error;
	}

}
