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
 * An agent processes an input of type {@code I} and returns an output of type {@code O}.
 *
 * <p>
 * An agent can be invoked in two ways, which run the same code:
 * <ul>
 * <li>blocking: {@link #result(Object)} and its overloads run the agent on the caller's
 * thread and return its {@link AgentRunResult result}: its output, with the messages and
 * the usage of the run. The model is asked for whole responses, and the {@link AgentEvent
 * events} are only published to the listeners of the {@link Feature features};</li>
 * <li>streamed: {@link #run(Object)} and its overloads start the agent on a producer
 * thread and immediately return an {@link AgentRun}, which exposes the events of the run
 * as a stream (model response frames, messages, tool calls, node boundaries), along with
 * its final output.</li>
 * </ul>
 * <p>
 * Each invocation is identified by a {@link RunIdentification}:
 * <ul>
 * <li>its {@code sessionId} correlates the successive runs of a conversation, whose
 * history is persisted and restored between successful runs if the related feature is
 * enabled;</li>
 * <li>its {@code runId} correlates the attempts of a single run: invoking the agent again
 * with the identification of a run that failed with a {@link RunException} resumes it
 * from its last checkpoint if a durability feature is enabled, and a run interrupted by
 * an {@link InteractionRequiredException} (human-in-the-loop) is resumed with
 * {@link #resumeResult(RunIdentification, Object)} or {@link AgentRun#resume(Object)},
 * which requires a feature with a {@link ResumeHook}, like
 * {@code CheckpointerFeature}.</li>
 * </ul>
 * Overloads without a {@link RunIdentification} generate a
 * {@link RunIdentification#random() random} one, so they do not continue a previous
 * conversation: the generated identification is available from
 * {@link RunException#getRunId()}, {@link AgentRunResult#runId()} and
 * {@link AgentRun#getRunId()}. To continue a conversation with a new run, use
 * {@link RunIdentification#forSession(String)}.
 * <p>
 * A single agent instance can be invoked both sequentially and concurrently, as long as
 * concurrent invocations use different {@code sessionId}s. It can also be invoked nested
 * in another agent or graph node, see
 * {@link #nestedResult(Object, ExecutionContext, String, ExecutionContextPropagation)}.
 * <p>
 * Implementations typically extend {@link AbstractAgent} and
 * {@link AbstractAgentBuilder}.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 */
public interface Agent<I, O> {

	/**
	 * The name of this agent, {@code null} if none was specified, used for instance as
	 * the name of the tool created by
	 * {@link org.springframework.ai.agent.tools.AgentTools#asToolCallback(Agent, Class)
	 * AgentTools.asToolCallback(..)}.
	 */
	@Nullable String getName();

	/**
	 * The description of this agent, {@code null} if none was specified, used for
	 * instance as the description of the tool created by
	 * {@link org.springframework.ai.agent.tools.AgentTools#asToolCallback(Agent, Class)
	 * AgentTools.asToolCallback(..)}.
	 */
	@Nullable String getDescription();

	/**
	 * The type of the input of this agent, used for instance to decode the input of a
	 * graph node running this agent when a run is resumed.
	 */
	ParameterizedTypeReference<I> getInputType();

	/**
	 * The type of the output of this agent, used for instance to decode the output of a
	 * graph node running this agent when a run is resumed.
	 */
	ParameterizedTypeReference<O> getOutputType();

	/**
	 * Variant of {@link #result(Object, RunIdentification)} in a new session.
	 */
	default AgentRunResult<O> result(I input) {
		return result(input, RunIdentification.random());
	}

	/**
	 * Invoke the agent on the caller's thread and wait for its {@link AgentRunResult
	 * result}: its output, along with the messages and the usage of the run.
	 * <p>
	 * Since attempts with the same identification are attempts of the same run, this
	 * method is a good candidate to being invoked via a {@link RetryTemplate}.
	 * @param input the agent input
	 * @param runId the run identification
	 * @return the result of the run
	 * @throws RunException if the run fails
	 * @throws InteractionRequiredException if the agent requires a human interaction, see
	 * {@link #resumeResult(RunIdentification, Object)}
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
	 * Start the agent on a producer thread and return the {@link AgentRun} streaming its
	 * events, see {@link AgentRun} for how to consume and close it.
	 * @param input the agent input
	 * @param runId the run identification
	 * @param streaming whether the model is asked to stream its responses, published as
	 * delta {@link org.springframework.ai.agent.model.ModelEvent.ModelFrameEvent frames}
	 * before the complete ones: otherwise, only the complete frames are published
	 * @return the started run
	 */
	AgentRun<I, O> run(I input, RunIdentification runId, boolean streaming);

	/**
	 * Invoke the agent nested in another agent or graph node, whose context is
	 * {@code parentContext}, on the caller's thread, and return its {@link AgentRunResult
	 * result}.
	 * <p>
	 * The sub agent is part of the run of {@code parentContext}: it shares its run
	 * identification, and publishes its events into the same run, including its stream if
	 * the outer agent was {@link #run(Object) started} as one, under its own
	 * {@link ExecutionContext#getPath() path}. The features of the outer agents observe
	 * the nested execution, and the features of this agent apply to it too, except its
	 * {@link RunHook run hooks} since it has no run of its own: only
	 * {@link AgentLifecycleEvent agent lifecycle events} are published for it. Its
	 * listeners are done when this method returns or throws.
	 * <p>
	 * The conversation and attributes of the nested context are derived from
	 * {@code parentContext} according to {@code propagation}, which also defines what is
	 * appended to the parent conversation once the agent completes. The messages of the
	 * result are the ones of the conversation of the nested context, which depending on
	 * {@code propagation} start with a copy of the parent conversation.
	 * @param input the agent input
	 * @param parentContext the context of the outer agent or graph node
	 * @param name the name of the nested run, appended to the
	 * {@link ExecutionContext#getPath() path} of {@code parentContext}, which must be
	 * unique among the runs nested in it
	 * @param propagation how the context of this run is derived from
	 * {@code parentContext}
	 * @return the result of the nested run
	 * @throws InteractionRequiredException if the agent requires a human interaction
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
	 * Resume a run interrupted by an {@link InteractionRequiredException} on the caller's
	 * thread, and wait for its {@link AgentRunResult result}. See
	 * {@link AgentRun#resume(Object)} to resume as a streamed run.
	 * <p>
	 * Resuming requires a feature with a {@link ResumeHook}, like
	 * {@code CheckpointerFeature}, which persists the input of the interrupted run and
	 * the state it resumes from.
	 * @param runId the identification of the interrupted run
	 * @param value the value expected to resume, as described by the
	 * {@link InteractionRequiredException#getPayload() payload} of the interruption
	 * @return the result of the run
	 * @throws IllegalStateException if the agent has no feature with a
	 * {@link ResumeHook}, or if the run has nothing to resume
	 * @throws RunException if the run fails
	 * @throws InteractionRequiredException if the agent requires another human
	 * interaction
	 */
	<R> AgentRunResult<O> resumeResult(RunIdentification runId, R value);

}
