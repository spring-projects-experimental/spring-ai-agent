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

import org.jspecify.annotations.Nullable;

import org.springframework.core.ParameterizedTypeReference;
import org.springframework.core.retry.RetryTemplate;

/**
 * An agent that accepts an input of type {@code I} and produces an output of type
 * {@code O}.
 *
 * <p>
 * Use {@link #result(Object)} for a blocking invocation or {@link #run(Object)} for an
 * event stream. Overloads accepting a {@link RunIdentification} support continuing a
 * session or resuming a run.
 *
 * <p>
 * Agents compose through {@link #nestedResult(Object, ExecutionContext, String)
 * subagents}, either as graph nodes or as model-callable tools.
 *
 * <p>
 * Agent instances can be reused concurrently with distinct session identifiers.
 * Implementations typically extend {@link AbstractAgent}.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 * @see org.springframework.ai.agent.graph.GraphAgent
 * @see org.springframework.ai.agent.graph.ModelGraphAgent
 * @see org.springframework.ai.agent.chatclient.ChatClientAgent
 * @see org.springframework.ai.agent.tools.AgentTools
 */
public interface Agent<I, O> {

	/**
	 * Return the agent name, or {@code null} if none was specified.
	 * @see org.springframework.ai.agent.tools.AgentTools#asToolCallback(Agent, Class)
	 */
	@Nullable String getName();

	/**
	 * Return the agent description, or {@code null} if none was specified.
	 * @see org.springframework.ai.agent.tools.AgentTools#asToolCallback(Agent, Class)
	 */
	@Nullable String getDescription();

	/**
	 * Return the agent input type.
	 */
	ParameterizedTypeReference<I> getInputType();

	/**
	 * Return the agent output type.
	 */
	ParameterizedTypeReference<O> getOutputType();

	/**
	 * Variant of {@link #result(Object, RunIdentification)} in a new session.
	 */
	default AgentRunResult<O> result(I input) {
		return result(input, RunIdentification.random());
	}

	/**
	 * Invoke the agent on the caller's thread and return its result.
	 * <p>
	 * Model responses are requested without streaming. Events are delivered to registered
	 * listeners.
	 * <p>
	 * Reuse the identification when retrying, for example with a {@link RetryTemplate}.
	 * With checkpointing enabled, a failed run resumes from its last checkpoint.
	 * @param input the agent input
	 * @param runId the run identification
	 * @return the result of the run
	 * @throws RunException if the run fails
	 * @throws InteractionRequiredException if the agent requires a human interaction, see
	 * {@link #resumeResult(RunIdentification, Object)}
	 * @see RunIdentification
	 */
	AgentRunResult<O> result(I input, RunIdentification runId);

	/**
	 * Variant of {@link #run(Object, RunIdentification, boolean)} in a new session,
	 * asking the model to stream its responses.
	 */
	default AgentRun<I, O> run(I input) {
		return run(input, RunIdentification.random());
	}

	/**
	 * Variant of {@link #run(Object, RunIdentification, boolean)} asking the model to
	 * stream its responses.
	 */
	default AgentRun<I, O> run(I input, RunIdentification runId) {
		return run(input, runId, true);
	}

	/**
	 * Start the agent on a producer thread and return a handle to its event stream.
	 * @param input the agent input
	 * @param runId the run identification
	 * @param streaming whether the model is asked to stream its responses, published as
	 * delta {@link org.springframework.ai.agent.model.ModelEvent.ModelFrameEvent frames}
	 * before the complete ones: otherwise, only the complete frames are published
	 * @return the started run
	 * @see AgentRun
	 */
	AgentRun<I, O> run(I input, RunIdentification runId, boolean streaming);

	/**
	 * Invoke the agent as a subagent, on a context nested in the given parent context, on
	 * the caller's thread.
	 * <p>
	 * The invocation shares the parent's run identification and event stream. Parent
	 * features and this agent's features apply, except this agent's {@link RunHook run
	 * hooks}. Its listeners finish before this method returns.
	 * <p>
	 * The {@code propagation} determines the conversation of the subagent, attribute
	 * overrides, and messages contributed to the parent on completion.
	 * @param input the agent input
	 * @param parentContext the context of the outer agent or graph node
	 * @param name the name of the nested context, appended to the
	 * {@link ExecutionContext#getPath() path} of {@code parentContext}, which must be
	 * unique among the contexts nested in it
	 * @param propagation how the nested context is derived from {@code parentContext}
	 * @return the result of the subagent
	 * @throws InteractionRequiredException if the agent requires a human interaction
	 * @see ExecutionContextPropagation
	 * @see AgentLifecycleHook
	 */
	AgentRunResult<O> nestedResult(I input, ExecutionContext parentContext, String name,
			ExecutionContextPropagation propagation);

	/**
	 * Shortcut for
	 * {@link #nestedResult(Object, ExecutionContext, String, ExecutionContextPropagation)
	 * nestedResult(input, parentContext, name, ExecutionContextPropagation.DELEGATED)}.
	 */
	default AgentRunResult<O> nestedResult(I input, ExecutionContext parentContext, String name) {
		return nestedResult(input, parentContext, name, ExecutionContextPropagation.DELEGATED);
	}

	/**
	 * Resume an interrupted run on the caller's thread and return its result.
	 * <p>
	 * Requires a feature making runs {@link ExecutionPipeline.Builder#resumable()
	 * resumable}, such as {@code CheckpointerFeature}. Execution resumes from the
	 * interrupted step without supplying the original input.
	 * @param runId the identification of the interrupted run
	 * @param value the value expected to resume, as described by the
	 * {@link InteractionRequiredException#getPayload() payload} of the interruption
	 * @return the result of the run
	 * @throws IllegalStateException if the agent has no feature making runs
	 * {@link ExecutionPipeline.Builder#resumable() resumable}
	 * @throws RunException if the run fails, including when it has nothing to resume
	 * from, its cause being an {@link IllegalStateException}
	 * @throws InteractionRequiredException if the agent requires another human
	 * interaction
	 * @see AgentRun#resume(Object)
	 */
	<R> AgentRunResult<O> resumeResult(RunIdentification runId, R value);

}
