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

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.function.Function;

import org.jspecify.annotations.Nullable;

import org.springframework.core.ParameterizedTypeReference;
import org.springframework.util.Assert;

/**
 * Base class for {@link Agent} implementations with run and agent lifecycle support.
 *
 * <p>
 * Subclasses implement {@link #execute(Object, ExecutionContext)} and, to support
 * resuming, {@link #resume(ExecutionContext)}. Both methods update the conversation,
 * publish events through the pipeline, and honor
 * {@link ExecutionContext#isModelStreaming()}. Context creation may be overridden to
 * provide additional capabilities.
 *
 * @author Sebastien Deleuze
 * @param <I> the agent input type
 * @param <O> the agent output type
 * @see AbstractAgentBuilder
 */
public abstract class AbstractAgent<I, O> implements Agent<I, O> {

	private final @Nullable String name;

	private final @Nullable String description;

	private final ParameterizedTypeReference<I> inputType;

	private final ParameterizedTypeReference<O> outputType;

	private final Map<AttributeKey<?>, Function<ExecutionContext, ?>> attributes;

	private final ExecutionPipeline pipeline;

	/**
	 * Create an agent configured by the given builder.
	 * @param builder the agent builder
	 * @param inputType the agent input type
	 * @param outputType the agent output type
	 */
	protected AbstractAgent(AbstractAgentBuilder<?> builder, ParameterizedTypeReference<I> inputType,
			ParameterizedTypeReference<O> outputType) {
		this(builder.getName(), builder.getDescription(), inputType, outputType, builder.getAttributes(),
				builder.buildPipeline());
	}

	/**
	 * Create an agent without builder.
	 * @param name the agent name, if any
	 * @param description the agent description, if any
	 * @param inputType the agent input type
	 * @param outputType the agent output type
	 * @param attributes the attribute factories applied to each context the agent creates
	 * @param pipeline the agent pipeline, built with {@link ExecutionPipeline#builder()},
	 * without hooks, listeners and interceptors if it has no features
	 */
	protected AbstractAgent(@Nullable String name, @Nullable String description,
			ParameterizedTypeReference<I> inputType, ParameterizedTypeReference<O> outputType,
			Map<AttributeKey<?>, Function<ExecutionContext, ?>> attributes, ExecutionPipeline pipeline) {
		Assert.notNull(inputType, "inputType must not be null");
		Assert.notNull(outputType, "outputType must not be null");
		Assert.notNull(attributes, "attributes must not be null");
		Assert.notNull(pipeline, "pipeline must not be null");
		this.name = name;
		this.description = description;
		this.inputType = inputType;
		this.outputType = outputType;
		this.attributes = Collections.unmodifiableMap(new LinkedHashMap<>(attributes));
		this.pipeline = pipeline;
	}

	@Override
	public @Nullable String getName() {
		return this.name;
	}

	@Override
	public @Nullable String getDescription() {
		return this.description;
	}

	@Override
	public ParameterizedTypeReference<I> getInputType() {
		return this.inputType;
	}

	@Override
	public ParameterizedTypeReference<O> getOutputType() {
		return this.outputType;
	}

	@Override
	public AgentRunResult<O> result(I input, RunIdentification runIdentification) {
		return invokeObserved(input, runIdentification, null);
	}

	@Override
	public AgentRun<O> run(I input, RunIdentification runIdentification, boolean modelStreaming) {
		return AgentRun.start(runIdentification, modelStreaming, this.pipeline,
				(runPipeline, streamModel) -> doInvoke(input, runIdentification, null, runPipeline, streamModel));
	}

	@Override
	public AgentRunResult<O> nestedResult(I input, ExecutionContext parentContext, String name,
			ExecutionContextPropagation propagation) {
		return AgentLifecycle.nested(this.pipeline, propagation, agentPipeline -> {
			ExecutionContext context = createNestedContext(parentContext, agentPipeline, name, propagation);
			context.setAttributes(this.attributes);
			context.setInputValue(input);
			return context;
		}, input, context -> executeOrResume(input, context));
	}

	@Override
	public <R> AgentRunResult<O> resumeNestedResult(ExecutionContext parentContext, String name,
			ExecutionContextPropagation propagation, @Nullable R value) {
		return AgentLifecycle.nested(this.pipeline, propagation, agentPipeline -> {
			ExecutionContext context = createNestedContext(parentContext, agentPipeline, name, propagation);
			Assert.state(context.hasResumeState(), () -> "The context at path '" + parentContext.getPath() + "' of run "
					+ parentContext.getRunId() + " has no resume state to resume '" + name + "' from");
			context.setResumeValue(value);
			context.setAttributes(this.attributes);
			return context;
		}, null, context -> completeTurn(resume(context), context));
	}

	@Override
	public <R> AgentRunResult<O> resumeResult(RunIdentification runId, R value) {
		this.pipeline.assertResumable(runId);
		return invokeObserved(null, runId, value);
	}

	@Override
	public <R> AgentRun<O> resumeRun(RunIdentification runId, R value, boolean modelStreaming) {
		this.pipeline.assertResumable(runId);
		return AgentRun.start(runId, modelStreaming, this.pipeline,
				(runPipeline, streamModel) -> doInvoke(null, runId, value, runPipeline, streamModel));
	}

	/**
	 * Execute the agent on a root or nested context.
	 * <p>
	 * Implementations update the {@link ExecutionContext#getConversation() conversation},
	 * which publishes a
	 * {@link org.springframework.ai.agent.conversation.ConversationEvent.MessageEvent
	 * MessageEvent} for each appended message, and publish other events through the
	 * {@link ExecutionContext#getPipeline() pipeline}. Model calls should honor
	 * {@link ExecutionContext#isModelStreaming()}.
	 * <p>
	 * Cancelling an {@link AgentRun} interrupts the thread executing the agent. Results
	 * delivered on other threads, like the callbacks of a client, should be handed over
	 * to this thread, for example through a stream-source {@code Exchange}, so that their
	 * handling stops with it.
	 * @param input the agent input
	 * @param context the execution context
	 * @return the agent output
	 */
	protected abstract O execute(I input, ExecutionContext context);

	/**
	 * Resume the agent, without input, from the resume state pending on the given
	 * context, see {@link ExecutionContext#restoreResumeState(Class)}. Throws an
	 * {@link IllegalStateException} by default.
	 * <p>
	 * Consume the {@link ExecutionContext#consumeResumeValue(ParameterizedTypeReference)
	 * resume value} when continuing after an {@link InteractionRequiredException}.
	 * @param context the execution context
	 * @return the agent output
	 */
	protected O resume(ExecutionContext context) {
		throw new IllegalStateException("Agent " + (this.name != null ? "'" + this.name + "' " : "")
				+ "cannot resume from its resume state at '" + context.getPath() + "'");
	}

	/**
	 * Create the context of a top-level run, a plain
	 * {@link ExecutionContext#root(RunIdentification, ExecutionPipeline, boolean) root}
	 * one by default.
	 */
	protected ExecutionContext createRootContext(RunIdentification runId, ExecutionPipeline pipeline,
			boolean modelStreaming) {
		return ExecutionContext.root(runId, pipeline, modelStreaming);
	}

	/**
	 * Create the nested context of this agent running as a subagent, a plain
	 * {@link ExecutionContext#nested(ExecutionContext, ExecutionPipeline, String, ExecutionContextPropagation)
	 * nested} one by default.
	 */
	protected ExecutionContext createNestedContext(ExecutionContext parentContext, ExecutionPipeline pipeline,
			String name, ExecutionContextPropagation propagation) {
		return ExecutionContext.nested(parentContext, pipeline, name, propagation);
	}

	private AgentRunResult<O> invokeObserved(@Nullable I input, RunIdentification runIdentification,
			@Nullable Object value) {
		return this.pipeline
			.withListeners(runPipeline -> doInvoke(input, runIdentification, value, runPipeline, false));
	}

	private AgentRunResult<O> doInvoke(@Nullable I input, RunIdentification runIdentification, @Nullable Object value,
			ExecutionPipeline runPipeline, boolean modelStreaming) {
		ExecutionContext rootContext = createRootContext(runIdentification, runPipeline, modelStreaming);
		return RunLifecycle.execute(rootContext, input, context -> {
			// Without input, the run resumes from the state restored by the features
			Assert.state(input != null || (context.hasResumeState() && value != null),
					() -> "Run " + runIdentification + " has nothing to resume");
			if (context.hasResumeState()) {
				context.setResumeValue(value);
			}
			context.setAttributes(this.attributes);
			context.setInputValue(input);
		}, context -> executeOrResume(input, context));
	}

	/**
	 * Resume the agent if a resume state is pending, execute it otherwise.
	 */
	private O executeOrResume(@Nullable I input, ExecutionContext context) {
		if (context.hasResumeState()) {
			return completeTurn(resume(context), context);
		}
		// Guaranteed by doInvoke for a root context, always set for a nested one
		Assert.state(input != null, "No input");
		return completeTurn(execute(input, context), context);
	}

	private O completeTurn(O output, ExecutionContext context) {
		context.completeTurn();
		return output;
	}

}
