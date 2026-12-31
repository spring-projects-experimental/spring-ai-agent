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
 * Use {@link #result(Object)} for a synchronous run, on the caller's thread, or
 * {@link #run(Object)} for an asynchronous run, on a thread of its own, consumed through
 * its {@link AgentRun event stream, message stream, output or result}. Independently, the
 * model is asked to stream its responses or not, see
 * {@link #run(Object, RunIdentification, boolean) model streaming}. Overloads accepting a
 * {@link RunIdentification} support continuing a session or resuming a run.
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
 * @see org.springframework.ai.agent.tools.AgentTools
 */
public interface Agent<I, O> {

	/**
	 * Return the agent name, or {@code null} if none was specified.
	 * @see org.springframework.ai.agent.tools.AgentTools#asToolCallback(Agent)
	 */
	@Nullable String getName();

	/**
	 * Return the agent description, or {@code null} if none was specified.
	 * @see org.springframework.ai.agent.tools.AgentTools#asToolCallback(Agent)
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
	 * Run the agent synchronously, on the caller's thread, and return its result.
	 * <p>
	 * Model responses are requested without model streaming. Events are delivered to
	 * registered listeners.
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
	 * Variant of {@link #run(Object, RunIdentification, boolean)} in a new session, with
	 * model streaming.
	 */
	default AgentRun<O> run(I input) {
		return run(input, RunIdentification.random());
	}

	/**
	 * Variant of {@link #run(Object, RunIdentification, boolean)} with model streaming.
	 */
	default AgentRun<O> run(I input, RunIdentification runId) {
		return run(input, runId, true);
	}

	/**
	 * Run the agent asynchronously, on a producer thread, and return a handle to consume
	 * its event stream, message stream, output or result.
	 * <p>
	 * This method returns immediately, while consuming the returned {@link AgentRun}
	 * blocks the consumer thread, so prefer a virtual thread.
	 * <p>
	 * Reuse the identification when retrying, for example with a {@link RetryTemplate}.
	 * With checkpointing enabled, a failed run resumes from its last checkpoint.
	 * @param input the agent input
	 * @param runId the run identification
	 * @param modelStreaming whether the model is asked to stream its responses, published
	 * as delta {@link org.springframework.ai.agent.model.ModelEvent.ModelFrameEvent
	 * frames} before the complete ones: otherwise, only the complete frames are published
	 * @return the started run
	 * @see AgentRun
	 */
	AgentRun<O> run(I input, RunIdentification runId, boolean modelStreaming);

	/**
	 * Invoke the agent as a subagent, on a context nested in the given parent context, on
	 * the caller's thread.
	 * <p>
	 * The invocation shares the parent's run identification, listeners and, for an
	 * asynchronous run, event stream. Parent features and this agent's features apply,
	 * the latter installing no {@link RunHook run hooks}, which are only invoked for the
	 * top-level agent. Its listeners finish before this method returns.
	 * <p>
	 * The {@code propagation} determines the conversation of the subagent, attribute
	 * overrides, and messages contributed to the parent on completion.
	 * <p>
	 * If the parent context has a pending resume state, the subagent resumes from it,
	 * ignoring the input.
	 * @param input the agent input
	 * @param parentContext the context of the outer agent or graph node
	 * @param name the name of the nested context, appended to the
	 * {@link ExecutionContext#getPath() path} of {@code parentContext}, which must be
	 * unique among the contexts nested in it
	 * @param propagation how the nested context is derived from {@code parentContext}
	 * @return the result of the subagent
	 * @throws InteractionRequiredException if the agent requires a human interaction
	 * @throws IllegalStateException if this agent has run hooks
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
	 * Variant of
	 * {@link #nestedResult(Object, ExecutionContext, String, ExecutionContextPropagation)}
	 * resuming the subagent without input, from the resume state pending on the parent
	 * context, typically from the {@link AbstractAgent#resume(ExecutionContext) resume}
	 * method of an agent wrapping it.
	 * @param parentContext the context of the outer agent or graph node, with a pending
	 * resume state
	 * @param name the name of the nested context, appended to the
	 * {@link ExecutionContext#getPath() path} of {@code parentContext}
	 * @param propagation how the nested context is derived from {@code parentContext}
	 * @param value the value the subagent is resumed with, or {@code null} for none
	 * @return the result of the subagent
	 * @throws InteractionRequiredException if the agent requires another human
	 * interaction
	 * @throws IllegalStateException if the parent context has no pending resume state, if
	 * the resume value of the run has not been consumed, or if this agent has run hooks
	 */
	<R> AgentRunResult<O> resumeNestedResult(ExecutionContext parentContext, String name,
			ExecutionContextPropagation propagation, @Nullable R value);

	/**
	 * Variant of
	 * {@link #resumeNestedResult(ExecutionContext, String, ExecutionContextPropagation, Object)}
	 * with {@link ExecutionContextPropagation#DELEGATED}.
	 */
	default <R> AgentRunResult<O> resumeNestedResult(ExecutionContext parentContext, String name, @Nullable R value) {
		return resumeNestedResult(parentContext, name, ExecutionContextPropagation.DELEGATED, value);
	}

	/**
	 * Resume an interrupted run synchronously, on the caller's thread, and return its
	 * result.
	 * <p>
	 * Requires a feature making runs {@link ExecutionPipeline.Builder#resumable()
	 * resumable}, such as a {@code SessionFeature} with checkpointing enabled. Execution
	 * resumes from the interrupted step without supplying the original input.
	 * <p>
	 * Like {@link #result(Object, RunIdentification)}, model responses are requested
	 * without model streaming, whatever the interrupted run used.
	 * @param runId the identification of the interrupted run
	 * @param value the value expected to resume, as described by the
	 * {@link InteractionRequiredException#getPayload() payload} of the interruption
	 * @return the result of the run
	 * @throws IllegalStateException if the agent has no feature making runs
	 * {@link ExecutionPipeline.Builder#resumable() resumable}
	 * @throws RunException if the run fails, including when it has nothing to resume from
	 * or does not wait for a value, its cause being an {@link IllegalStateException}
	 * @throws InteractionRequiredException if the agent requires another human
	 * interaction
	 * @see #resumeRun(RunIdentification, Object, boolean)
	 */
	<R> AgentRunResult<O> resumeResult(RunIdentification runId, R value);

	/**
	 * Variant of {@link #resumeRun(RunIdentification, Object, boolean)} with model
	 * streaming.
	 */
	default <R> AgentRun<O> resumeRun(RunIdentification runId, R value) {
		return resumeRun(runId, value, true);
	}

	/**
	 * Resume an interrupted run asynchronously, on a producer thread, and return a handle
	 * to consume its event stream, message stream, output or result.
	 * <p>
	 * Like {@link #resumeResult(RunIdentification, Object)}, but asynchronous like
	 * {@link #run(Object, RunIdentification, boolean)}, whether the interrupted run was
	 * synchronous or not. The {@link AgentRun} of the interrupted run is not required, so
	 * a run can be resumed after a restart or from another request, given the
	 * {@link RunEvent.RunInterruptedEvent#runId() identification} of the interrupted run.
	 * @param runId the identification of the interrupted run
	 * @param value the value expected to resume, as described by the
	 * {@link InteractionRequiredException#getPayload() payload} of the interruption
	 * @param modelStreaming whether the model is asked to stream its responses
	 * @return the new run
	 * @throws IllegalStateException if the agent has no feature making runs
	 * {@link ExecutionPipeline.Builder#resumable() resumable}
	 * @see #resumeResult(RunIdentification, Object)
	 */
	<R> AgentRun<O> resumeRun(RunIdentification runId, R value, boolean modelStreaming);

}
