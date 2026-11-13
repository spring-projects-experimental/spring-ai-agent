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
 * Hook for the lifecycle of every agent invocation, the top-level agent and subagents.
 *
 * <p>
 * The context of the top-level agent is the {@link ExecutionContext#getRoot() root} one,
 * without {@link ExecutionContext#getParent() parent}, so a hook only handling subagents
 * checks {@code context.getParent() != null}. For normal completion, runtime failure, or
 * interruption, each hook whose {@link #onAgentStart} returned normally receives one
 * terminal callback. Release resources in all terminal callbacks and before throwing from
 * {@code onAgentStart}.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 * @see AgentLifecycleListener
 * @see AgentLifecycle
 */
public interface AgentLifecycleHook extends AgentHook {

	/**
	 * Invoked after context initialization, before the agent start or resume event.
	 * <p>
	 * For the top-level agent, this follows {@link RunHook#onRunStart}.
	 * @param context the context of the agent
	 */
	default void onAgentStart(ExecutionContext context) {
	}

	/**
	 * Invoked with the agent output, before the agent completion event.
	 * <p>
	 * For the top-level agent, this precedes {@link RunHook#onRunCompletion}.
	 * @param output the output of the agent
	 * @param context the context of the agent
	 */
	default void onAgentCompletion(Object output, ExecutionContext context) {
	}

	/**
	 * Invoked before the agent failure event and exception propagation.
	 * <p>
	 * For the top-level agent, this precedes {@link RunHook#onRunFailure}.
	 * @param error the exception the agent failed with
	 * @param context the context of the agent
	 */
	default void onAgentFailure(RuntimeException error, ExecutionContext context) {
	}

	/**
	 * Invoked before the agent interruption event and exception propagation.
	 * <p>
	 * For the top-level agent, this precedes {@link RunHook#onRunInterruption}.
	 * @param interruption the interruption
	 * @param context the context of the agent
	 */
	default void onAgentInterruption(InteractionRequiredException interruption, ExecutionContext context) {
	}

}
