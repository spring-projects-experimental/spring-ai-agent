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

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.function.Function;

import org.jspecify.annotations.Nullable;

import org.springframework.util.Assert;

/**
 * Base class for {@link AbstractAgent} builders, holding the agent name, description,
 * attributes and features.
 *
 * @author Sebastien Deleuze
 * @param <B> the builder type
 */
public abstract class AbstractAgentBuilder<B extends AbstractAgentBuilder<B>> {

	private final ExecutionPipeline.Builder pipelineBuilder;

	private final Map<AttributeKey<?>, Function<ExecutionContext, ?>> attributes;

	private @Nullable String name;

	private @Nullable String description;

	protected AbstractAgentBuilder() {
		this.pipelineBuilder = ExecutionPipeline.builder();
		this.attributes = new LinkedHashMap<>();
	}

	/**
	 * Create a builder initialized with an independent copy of the configuration of
	 * {@code other}, typically to change its type parameters.
	 */
	protected AbstractAgentBuilder(AbstractAgentBuilder<?> other) {
		this.pipelineBuilder = other.pipelineBuilder.copy();
		this.attributes = new LinkedHashMap<>(other.attributes);
		this.name = other.name;
		this.description = other.description;
	}

	/**
	 * Set the {@link Agent#getName() name} of this agent.
	 */
	public B name(String name) {
		Assert.hasText(name, "name must not be empty");
		this.name = name;
		return self();
	}

	/**
	 * Set the {@link Agent#getDescription() description} of this agent.
	 */
	public B description(String description) {
		Assert.hasText(description, "description must not be empty");
		this.description = description;
		return self();
	}

	/**
	 * Set an {@link ExecutionContext#getAttribute(AttributeKey) attribute} computed by
	 * {@code factory} on each context this agent creates, as the top-level agent or as a
	 * subagent. The run fails if a feature of this agent sets the same attribute, and the
	 * factory is skipped when the nesting {@link ExecutionContextPropagation} overrides
	 * it.
	 */
	public <T> B attribute(AttributeKey<T> key, Function<ExecutionContext, T> factory) {
		Assert.notNull(key, "key must not be null");
		Assert.notNull(factory, "factory must not be null");
		this.attributes.put(key, factory);
		return self();
	}

	/**
	 * Enable a feature, applied on top of the features of the outer agent, except its run
	 * hooks, when running as a subagent.
	 */
	public B enable(Feature feature) {
		feature.install(this.pipelineBuilder);
		return self();
	}

	/**
	 * Install a hook, invoked inline.
	 */
	public B hook(AgentHook hook) {
		this.pipelineBuilder.installHook(hook);
		return self();
	}

	/**
	 * Install a listener, notified asynchronously.
	 */
	public B listener(AgentListener<?> listener) {
		this.pipelineBuilder.installListener(listener);
		return self();
	}

	/**
	 * Install an interceptor, invoked inline.
	 */
	public B interceptor(AgentInterceptor<?> interceptor) {
		this.pipelineBuilder.installInterceptor(interceptor);
		return self();
	}

	/**
	 * The name of the agent, if set.
	 */
	protected @Nullable String getName() {
		return this.name;
	}

	/**
	 * The description of the agent, if set.
	 */
	protected @Nullable String getDescription() {
		return this.description;
	}

	/**
	 * The attribute factories, in insertion order.
	 */
	protected Map<AttributeKey<?>, Function<ExecutionContext, ?>> getAttributes() {
		return this.attributes;
	}

	/**
	 * Build the pipeline of the enabled features.
	 */
	protected ExecutionPipeline buildPipeline() {
		return this.pipelineBuilder.build();
	}

	/**
	 * Return this builder cast to the concrete builder type, to enable method chaining in
	 * subclasses.
	 */
	@SuppressWarnings("unchecked")
	protected B self() {
		return (B) this;
	}

}
