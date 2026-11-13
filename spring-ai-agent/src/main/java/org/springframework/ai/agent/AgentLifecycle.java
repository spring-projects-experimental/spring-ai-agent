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

import java.util.Objects;
import java.util.function.Consumer;
import java.util.function.Function;

import org.jspecify.annotations.Nullable;

import org.springframework.ai.agent.AgentLifecycleEvent.AgentCompletedEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentFailedEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentInterruptedEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentResumedEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentStartedEvent;
import org.springframework.util.Assert;

/**
 * Delegate for invoking an agent with lifecycle hooks and events.
 *
 * <p>
 * Invoke {@link AgentLifecycleHook#onAgentStart} before {@link AgentStartedEvent} or,
 * when a resume state is pending, {@link AgentResumedEvent}. Then execute or resume the
 * agent, complete nested propagation, and invoke
 * {@link AgentLifecycleHook#onAgentCompletion} before {@link AgentCompletedEvent}.
 *
 * <p>
 * Failures invoke failure hooks and publish {@link AgentFailedEvent} before propagating.
 * Agent interruptions invoke interruption hooks and publish
 * {@link AgentInterruptedEvent}. Hook exceptions fail the invocation; failure-hook
 * exceptions are suppressed on the original failure.
 *
 * <p>
 * Cancellation does not publish a failure event. {@link Error Errors} propagate without
 * terminal hooks or events.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 * @see AgentLifecycleHook
 * @see RunLifecycle
 */
public final class AgentLifecycle {

	private AgentLifecycle() {
	}

	/**
	 * Invoke an agent on its context, already initialized, with its lifecycle hooks and
	 * events around its execution.
	 * @param context the context of the agent, root or nested
	 * @param input the input of the agent, published with the {@link AgentStartedEvent},
	 * {@code null} when resuming
	 * @param body the execution of the agent, returning its output
	 * @return the output of the agent
	 * @throws InteractionRequiredException if the agent requires a human interaction
	 */
	public static <O> O invoke(ExecutionContext context, @Nullable Object input, Function<ExecutionContext, O> body) {
		ExecutionPipeline pipeline = context.getPipeline();
		LifecycleHooks<AgentLifecycleHook> hooks = new LifecycleHooks<>(pipeline, AgentLifecycleHook.class);
		// Before the hooks, which could restore it
		boolean resuming = context.hasResumeState();
		try {
			hooks.start(noInterruption(context, hook -> hook.onAgentStart(context)));
			pipeline.publish(resuming ? new AgentResumedEvent(context.getPath())
					: new AgentStartedEvent(context.getPath(), Objects.requireNonNull(input)));
		}
		catch (RuntimeException ex) {
			throw fail(context, hooks, ex);
		}
		O output;
		try {
			output = body.apply(context);
		}
		catch (InteractionRequiredException ex) {
			throw interrupt(context, hooks, ex);
		}
		catch (RuntimeException ex) {
			throw fail(context, hooks, ex);
		}
		try {
			hooks.end(noInterruption(context, hook -> hook.onAgentCompletion(output, context)));
		}
		catch (RuntimeException ex) {
			throw fail(context, hooks, ex);
		}
		pipeline.publish(new AgentCompletedEvent(context.getPath(), output));
		return output;
	}

	/**
	 * Create the nested context of a subagent, invoke it, and complete its propagation.
	 * <p>
	 * Bind listeners for the duration of the invocation. Context creation failures
	 * propagate without lifecycle hooks or events.
	 * @param pipeline the pipeline of the agent, made of its own features
	 * @param propagation the propagation the nested context is created with
	 * @param contextFactory creates and initializes the nested context with
	 * {@link ExecutionContext#nested(ExecutionContext, ExecutionPipeline, String, ExecutionContextPropagation)}
	 * or a variant, given the pipeline bound to the invocation
	 * @param input the input of the agent, ignored when resuming
	 * @param body the execution of the agent, returning its output
	 * @return the result of the agent, made of its output and of the conversation and
	 * usage of its nested context
	 * @throws InteractionRequiredException if the agent requires a human interaction
	 * @throws IllegalStateException if the factory does not create the context of a
	 * subagent, with a parent and a conversation of its own
	 */
	public static <O> AgentRunResult<O> nested(ExecutionPipeline pipeline, ExecutionContextPropagation propagation,
			Function<ExecutionPipeline, ExecutionContext> contextFactory, Object input,
			Function<ExecutionContext, O> body) {
		return pipeline.withListeners(agentPipeline -> {
			ExecutionContext context = contextFactory.apply(agentPipeline);
			ExecutionContext parent = context.getParent();
			// Every ExecutionContextPropagation creates a conversation for the context of
			// a
			// subagent, while the nested context of a subgraph shares the one of its
			// parent
			Assert.state(parent != null && context.getConversation() != parent.getConversation(),
					() -> "The context of a subagent must be nested with its own conversation: " + context);
			O output = invoke(context, input, ctx -> {
				O result = body.apply(ctx);
				propagation.complete(ctx);
				return result;
			});
			return AgentRunResult.of(context, output);
		});
	}

	/**
	 * Wrap an {@link InteractionRequiredException} thrown by a hook in a
	 * {@link RunException}, since a hook cannot interrupt the agent.
	 */
	private static Consumer<AgentLifecycleHook> noInterruption(ExecutionContext context,
			Consumer<AgentLifecycleHook> callback) {
		return hook -> {
			try {
				callback.accept(hook);
			}
			catch (InteractionRequiredException ex) {
				throw new RunException(context.getRunId(), ex);
			}
		};
	}

	private static RuntimeException interrupt(ExecutionContext context, LifecycleHooks<AgentLifecycleHook> hooks,
			InteractionRequiredException interruption) {
		try {
			hooks.end(noInterruption(context, hook -> hook.onAgentInterruption(interruption, context)));
		}
		catch (RuntimeException ex) {
			ex.addSuppressed(interruption);
			return fail(context, hooks, ex);
		}
		context.getPipeline().publish(new AgentInterruptedEvent(context.getPath(), interruption.getPayload()));
		return interruption;
	}

	private static RuntimeException fail(ExecutionContext context, LifecycleHooks<AgentLifecycleHook> hooks,
			RuntimeException error) {
		hooks.fail(hook -> hook.onAgentFailure(error, context), error);
		if (!AgentRun.isCancellation(error)) {
			// Otherwise the consumer is gone, and publishing would fail again
			context.getPipeline().publish(new AgentFailedEvent(context.getPath(), error));
		}
		return error;
	}

}
