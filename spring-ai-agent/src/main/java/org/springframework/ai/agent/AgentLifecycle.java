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

import org.springframework.ai.agent.AgentLifecycleEvent.AgentCompletedEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentFailedEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentInterruptedEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentStartedEvent;
import org.springframework.util.Assert;

/**
 * The lifecycle of each agent invocation, top-level or nested, shared by the agent
 * implementations: it invokes the {@link AgentLifecycleHook agent lifecycle hooks}, the
 * ones of the outer agents first, and publishes the {@link AgentLifecycleEvent agent
 * lifecycle events}, in this order:
 * <ol>
 * <li>{@link AgentLifecycleHook#onAgentStart}, then {@link AgentStartedEvent};</li>
 * <li>the execution of the agent, followed for a sub agent by the
 * {@link ExecutionContextPropagation#complete completion} of its propagation;</li>
 * <li>{@link AgentLifecycleHook#onAgentCompletion}, then
 * {@link AgentCompletedEvent}.</li>
 * </ol>
 * The top-level agent is invoked by {@link RunLifecycle}, within its run, and a nested
 * agent with {@link #nested}. Each hook whose {@link AgentLifecycleHook#onAgentStart}
 * returned normally gets exactly one terminal callback, the others none:
 * <ul>
 * <li>A {@link RuntimeException}, other than the interruption of the agent, invokes
 * {@link AgentLifecycleHook#onAgentFailure}, whose exceptions are added as suppressed,
 * publishes {@link AgentFailedEvent} and propagates as is. An
 * {@link InteractionRequiredException} thrown by a hook is wrapped in a
 * {@link RunException}, since a hook cannot interrupt the agent.</li>
 * <li>An {@link InteractionRequiredException} thrown by the agent invokes
 * {@link AgentLifecycleHook#onAgentInterruption}, publishes {@link AgentInterruptedEvent}
 * and propagates as is, unless a hook throws, which fails the invocation instead.</li>
 * <li>A cancellation publishes no {@link AgentFailedEvent}, since nobody would receive
 * it.</li>
 * </ul>
 * {@link Error}s propagate without hooks nor events.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
public final class AgentLifecycle {

	private AgentLifecycle() {
	}

	/**
	 * Invoke an agent on its context, already initialized, with its lifecycle hooks and
	 * events around its execution.
	 * @param context the context of the agent, root or nested
	 * @param input the input of the agent, published with the {@link AgentStartedEvent}
	 * @param body the execution of the agent, returning its output
	 * @return the output of the agent
	 * @throws InteractionRequiredException if the agent requires a human interaction
	 */
	public static <O> O invoke(ExecutionContext context, Object input, Function<ExecutionContext, O> body) {
		ExecutionPipeline pipeline = context.getPipeline();
		LifecycleHooks<AgentLifecycleHook> hooks = new LifecycleHooks<>(pipeline, AgentLifecycleHook.class);
		try {
			hooks.start(noInterruption(context, hook -> hook.onAgentStart(context)));
			pipeline.publish(new AgentStartedEvent(context.getPath(), input));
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
	 * Invoke a sub agent, typically from
	 * {@link Agent#nestedResult(Object, ExecutionContext, String, ExecutionContextPropagation)}:
	 * create its nested context with the pipeline bound to the invocation, see
	 * {@link ExecutionPipeline#withListeners(Function)}, then {@link #invoke invoke} it
	 * and {@link ExecutionContextPropagation#complete complete} its propagation. A
	 * failure while creating the context propagates without hooks nor events.
	 * @param pipeline the pipeline of the agent, made of its own features
	 * @param propagation the propagation the nested context is created with
	 * @param contextFactory creates and initializes the nested context with
	 * {@link ExecutionContext#nested(ExecutionContext, ExecutionPipeline, String, ExecutionContextPropagation)}
	 * or a variant, given the pipeline bound to the invocation
	 * @param input the input of the agent
	 * @param body the execution of the agent, returning its output
	 * @return the result of the agent, made of its output and of the conversation and
	 * usage of its nested context
	 * @throws InteractionRequiredException if the agent requires a human interaction
	 * @throws IllegalStateException if the factory does not create a
	 * {@link ExecutionContext#isNested() nested} context
	 */
	public static <O> AgentRunResult<O> nested(ExecutionPipeline pipeline, ExecutionContextPropagation propagation,
			Function<ExecutionPipeline, ExecutionContext> contextFactory, Object input,
			Function<ExecutionContext, O> body) {
		return pipeline.withListeners(agentPipeline -> {
			ExecutionContext context = contextFactory.apply(agentPipeline);
			Assert.state(context.isNested(), () -> "The context of a nested agent must be nested: " + context);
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
