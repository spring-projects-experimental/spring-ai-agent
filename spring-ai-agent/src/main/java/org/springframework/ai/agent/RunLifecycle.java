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

import java.util.List;
import java.util.function.Consumer;
import java.util.function.Function;

import org.jspecify.annotations.Nullable;
import tools.jackson.databind.JsonNode;

import org.springframework.ai.agent.RunEvent.RunCompletedEvent;
import org.springframework.ai.agent.RunEvent.RunFailedEvent;
import org.springframework.ai.agent.RunEvent.RunInterruptedEvent;
import org.springframework.ai.agent.RunEvent.RunStartedEvent;

/**
 * The lifecycle of a top-level run, shared by the agent implementations: it invokes the
 * {@link RunHook run hooks} installed by the features of the run and publishes the
 * {@link RunEvent run events}, in this order:
 * <ol>
 * <li>{@link RunHook#onRunStart}, then the initialization of the root context, like
 * setting its resume value and the attributes of the agent, then
 * {@link RunStartedEvent};</li>
 * <li>the {@link AgentLifecycle#invoke invocation} of the agent, with its
 * {@link AgentLifecycleHook agent lifecycle hooks} and {@link AgentLifecycleEvent events}
 * around its execution;</li>
 * <li>{@link RunHook#onRunCompletion}, then {@link RunCompletedEvent}.</li>
 * </ol>
 * A run ends with exactly one terminal event, and each run hook whose
 * {@link RunHook#onRunStart} returned normally gets exactly one terminal callback, while
 * the others get none:
 * <ul>
 * <li>A {@link RuntimeException} thrown by any of these steps, other than the
 * interruption of the agent, fails the run: the exception is wrapped in a
 * {@link RunException}, unless it is already one of this run, then
 * {@link RunHook#onRunFailure} is invoked on the started hooks that have not had a
 * terminal callback yet, the exceptions it throws being added as suppressed to the
 * failure, then {@link RunFailedEvent} is published and the failure is thrown. An
 * {@link InteractionRequiredException} thrown by a hook or by the initialization is a
 * failure, not an interruption. When a run hook or the initialization fails, the root
 * context given to {@link RunHook#onRunFailure} may lack the attributes of the agent and
 * its resume value.</li>
 * <li>An {@link InteractionRequiredException} thrown by the agent interrupts the run: the
 * input of the run is serialized and given to {@link ResumeHook#saveInput}, if the
 * features of the run installed resume hooks, then {@link RunHook#onRunInterruption} is
 * invoked, then {@link RunInterruptedEvent} is published and the interruption is thrown.
 * If the serialization or a hook throws, the run fails with that exception instead,
 * wrapped like any failure, the interruption being added as suppressed to the
 * failure.</li>
 * <li>When the run is cancelled, typically because the consumer of its stream closed it,
 * no {@link RunFailedEvent} is published, since nobody would receive it.</li>
 * </ul>
 * The failure or the interruption of the agent itself is first handled by
 * {@link AgentLifecycle}, then by the run. A failure while publishing the terminal event
 * itself, typically a cancellation, propagates without another terminal event, and
 * {@link Error}s propagate without hooks nor events.
 * <p>
 * Sub agents do not go through this lifecycle, since they have no run of their own, but
 * through {@link AgentLifecycle#nested}.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
public final class RunLifecycle {

	private RunLifecycle() {
	}

	/**
	 * Execute a top-level run, or one of its resumptions, on its root context.
	 * @param context the root context of the run
	 * @param input the input of the agent, published with the
	 * {@link AgentLifecycleEvent.AgentStartedEvent}, and saved by the {@link ResumeHook
	 * resume hooks} when the run is interrupted
	 * @param initialize the initialization of the root context, after the
	 * {@link RunHook#onRunStart} hooks, so that the attributes of the agent can derive
	 * their value from the ones set by the features of the run, like the ones of a nested
	 * agent derive from the attributes of its parent context
	 * @param body the execution of the agent, returning its output
	 * @return the result of the run, with the output of the agent
	 * @throws RunException if the run fails
	 * @throws InteractionRequiredException if the agent requires a human interaction
	 */
	public static <O> AgentRunResult<O> execute(ExecutionContext context, Object input,
			Consumer<ExecutionContext> initialize, Function<ExecutionContext, O> body) {
		ExecutionPipeline pipeline = context.getPipeline();
		LifecycleHooks<RunHook> hooks = new LifecycleHooks<>(pipeline, RunHook.class);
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
			throw interrupt(context, input, hooks, ex);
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

	private static RuntimeException interrupt(ExecutionContext context, Object input, LifecycleHooks<RunHook> hooks,
			InteractionRequiredException interruption) {
		try {
			List<ResumeHook> resumeHooks = context.getPipeline().hooks(ResumeHook.class);
			if (!resumeHooks.isEmpty()) {
				JsonNode serializedInput = context.getJsonMapper().valueToTree(input);
				resumeHooks.forEach(hook -> hook.saveInput(serializedInput, context));
			}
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
		hooks.fail(hook -> hook.onRunFailure(error, context), error);
		if (!AgentRun.isCancellation(ex)) {
			// Otherwise the consumer is gone, and publishing would fail again
			context.getPipeline().publish(new RunFailedEvent(context.getPath(), error));
		}
		return error;
	}

}
