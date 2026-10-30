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
import java.util.List;
import java.util.Map;
import java.util.function.Function;

import org.jspecify.annotations.Nullable;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import org.springframework.core.ParameterizedTypeReference;
import org.springframework.util.Assert;

/**
 * Base class for {@link Agent} implementations, which provide the input and output types
 * to the constructor and implement {@link #execute(Object, ExecutionContext)}. The base
 * class handles the run and agent lifecycles for blocking, streamed, resumed and nested
 * invocations.
 * <p>
 * {@code execute} is expected to update the {@link ExecutionContext#getConversation()
 * conversation}, publish its {@link AgentEvent events} through the
 * {@link ExecutionContext#getPipeline() pipeline}, stream model responses when
 * {@link ExecutionContext#isStreaming()} is {@code true}, and support resuming from the
 * {@link ExecutionContext#restoreResumeState(Class) resume state} or, after throwing an
 * {@link InteractionRequiredException}, the
 * {@link ExecutionContext#consumeResumeValue(ParameterizedTypeReference) resume value}.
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
	 * @param pipeline the agent pipeline, {@link ExecutionPipeline#NONE} if it has no
	 * features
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
	public AgentRun<I, O> run(I input, RunIdentification runIdentification, boolean streaming) {
		return startRun(input, runIdentification, null, streaming);
	}

	@Override
	public AgentRunResult<O> nestedResult(I input, ExecutionContext parentContext, String name,
			ExecutionContextPropagation propagation) {
		return AgentLifecycle.nested(this.pipeline, propagation, agentPipeline -> {
			ExecutionContext context = createNestedContext(parentContext, agentPipeline, name, propagation);
			context.setAttributes(this.attributes);
			return context;
		}, input, context -> execute(input, context));
	}

	@Override
	public <R> AgentRunResult<O> resumeResult(RunIdentification runId, R value) {
		return invokeObserved(loadInput(runId), runId, value);
	}

	/**
	 * Execute the agent on the given context, whether it runs at the top level or nested.
	 * @param input the agent input
	 * @param context the execution context
	 * @return the agent output
	 */
	protected abstract O execute(I input, ExecutionContext context);

	/**
	 * Create the context of a top-level run, a plain
	 * {@link ExecutionContext#root(RunIdentification, ExecutionPipeline, boolean) root}
	 * one by default.
	 */
	protected ExecutionContext createRootContext(RunIdentification runId, ExecutionPipeline pipeline,
			boolean streaming) {
		return ExecutionContext.root(runId, pipeline, streaming);
	}

	/**
	 * Create the context of a nested run, a plain
	 * {@link ExecutionContext#nested(ExecutionContext, ExecutionPipeline, String, ExecutionContextPropagation)
	 * nested} one by default.
	 */
	protected ExecutionContext createNestedContext(ExecutionContext parentContext, ExecutionPipeline pipeline,
			String name, ExecutionContextPropagation propagation) {
		return ExecutionContext.nested(parentContext, pipeline, name, propagation);
	}

	private <R> AgentRun<I, O> startRun(I input, RunIdentification runIdentification, @Nullable R value,
			boolean streaming) {
		return AgentRun.start(
				resumeValue -> startRun(loadInput(runIdentification), runIdentification, resumeValue, streaming),
				runIdentification, input, streaming, this.pipeline, (runPipeline, modelStreaming) -> doInvoke(input,
						runIdentification, value, runPipeline, modelStreaming));
	}

	/**
	 * Load the input of the interrupted run to resume, persisted by the
	 * {@link ResumeHook} of the pipeline.
	 */
	private I loadInput(RunIdentification runId) {
		List<ResumeHook> hooks = this.pipeline.hooks(ResumeHook.class);
		Assert.state(!hooks.isEmpty(), () -> "Resuming run " + runId
				+ " requires a feature persisting the input of interrupted runs, like CheckpointerFeature");
		Assert.state(hooks.size() == 1, () -> "Resuming run " + runId
				+ " requires a single feature persisting the input of interrupted runs, but found " + hooks.size());
		JsonNode serializedInput = hooks.get(0).loadInput(runId);
		Assert.state(serializedInput != null, () -> "Run " + runId + " has no interruption to resume");
		JsonMapper jsonMapper = ExecutionContext.JSON_MAPPER;
		I input = jsonMapper.treeToValue(serializedInput, jsonMapper.constructType(getInputType().getType()));
		Assert.state(input != null, () -> "The restored input of run " + runId + " cannot be null");
		return input;
	}

	private <R> AgentRunResult<O> invokeObserved(I input, RunIdentification runIdentification, @Nullable R value) {
		return this.pipeline
			.withListeners(runPipeline -> doInvoke(input, runIdentification, value, runPipeline, false));
	}

	private <R> AgentRunResult<O> doInvoke(I input, RunIdentification runIdentification, @Nullable R value,
			ExecutionPipeline runPipeline, boolean streaming) {
		return RunLifecycle.execute(createRootContext(runIdentification, runPipeline, streaming), input, context -> {
			context.setResumeValue(value);
			context.setAttributes(this.attributes);
		}, context -> execute(input, context));
	}

}
