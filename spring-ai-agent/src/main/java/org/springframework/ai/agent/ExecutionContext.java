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

import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Function;

import org.jspecify.annotations.Nullable;
import tools.jackson.databind.json.JsonMapper;

import org.springframework.ai.agent.conversation.Conversation;
import org.springframework.ai.agent.serialization.MessageModule;
import org.springframework.ai.agent.serialization.SerializableStorage;
import org.springframework.ai.chat.metadata.DefaultUsage;
import org.springframework.ai.chat.metadata.Usage;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.util.Assert;

/**
 * An {@link ExecutionContext} is a data structure threaded along the whole execution of
 * an {@link Agent#result(Object) agent run}, agnostic of how the agent is implemented.
 * <p>
 * This class provides the following capabilities:
 * <ul>
 * <li>access to the run unique {@link #getRunId() identifier},</li>
 * <li>a {@link Conversation} that accumulates the messages exchanged with model(s),</li>
 * <li>an all-purpose {@link #getStorage() storage} for the data produced by the run,
 * which can survive agent crashes and restarts,</li>
 * <li>typed {@link #getAttribute(AttributeKey) attributes}, run-scoped objects given to
 * the run from outside, like a tenant or services, see {@link AttributeKey} for when to
 * use them rather than the storage,</li>
 * <li>the {@link #getPipeline() pipeline} of the run, made of the hooks, listeners and
 * interceptors installed by its features, to which {@link AgentEvent events} are
 * {@link ExecutionPipeline#publish(AgentEvent) published},</li>
 * <li>the {@link #getUsage() usage} of the model calls,</li>
 * <li>a {@link #getPath() path} identifying where in a hierarchy of sub agents (and
 * graphs) the execution currently is,</li>
 * <li>a pending {@link ResumeState resume state}, handed over from parent to nested
 * context.</li>
 * </ul>
 * <p>
 * Contexts form a tree: each agent run creates its own context, either a root one, or a
 * {@link #nested(ExecutionContext, ExecutionPipeline, String, ExecutionContextPropagation)
 * nested} one when the agent
 * {@link Agent#nestedResult(Object, ExecutionContext, String, ExecutionContextPropagation)
 * runs} inside another agent, as a sub agent. A nested context shares the run
 * identification of its parent context, has a pipeline inheriting from the parent one,
 * inherits its attributes, and derives its own conversation and attribute overrides from
 * the parent context according to an {@link ExecutionContextPropagation}. A part of the
 * same agent, like a subgraph, runs on a {@link #child(String) child} context instead,
 * which shares the conversation and the pipeline of its parent. Only the former is
 * {@link #isNested() nested}.
 * <p>
 * A context is not meant to be updated concurrently: it belongs to a single run, which
 * executes sequentially, possibly across threads. Parallel work should run on contexts of
 * its own, merged back explicitly.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 */
public class ExecutionContext {

	/**
	 * The key under which the current {@link ExecutionContext} is available in the
	 * context map of a {@link org.springframework.ai.chat.client.ChatClientRequest}
	 * (advisors) or of a {@link org.springframework.ai.chat.model.ToolContext} (tools).
	 * @see #from(Map)
	 */
	public static final String KEY = "spring-ai-agent-execution-context";

	private static final JsonMapper JSON_MAPPER = JsonMapper.builder().addModule(new MessageModule()).build();

	private final SerializableStorage storage = new SerializableStorage(JSON_MAPPER);

	private final RunIdentification runId;

	private final ExecutionPipeline pipeline;

	private final Conversation conversation;

	private final boolean streaming;

	private final AtomicReference<Usage> usage = new AtomicReference<>(new DefaultUsage(0, 0));

	private final Map<AttributeKey<?>, Object> attributes = new ConcurrentHashMap<>();

	private final Set<AttributeKey<?>> propagatedAttributeKeys;

	private final @Nullable ExecutionContext parent;

	private final ExecutionContext root;

	private final String name;

	private @Nullable ResumeState resumeState;

	private @Nullable Object resumeValue;

	/**
	 * Constructor for root contexts.
	 * @param runId the run identification
	 * @param pipeline the pipeline of the run, typically bound to it, see
	 * {@link ExecutionPipeline#withListeners(java.util.function.Function)}
	 * @param streaming whether the model is asked to stream its responses
	 * @throws IllegalArgumentException if the pipeline has listeners and is not bound to
	 * the run
	 */
	protected ExecutionContext(RunIdentification runId, ExecutionPipeline pipeline, boolean streaming) {
		pipeline.assertPublishable();
		this.runId = runId;
		this.pipeline = pipeline;
		this.conversation = new Conversation(this.pipeline, runId);
		this.streaming = streaming;
		this.parent = null;
		this.root = this;
		this.name = "";
		this.propagatedAttributeKeys = Set.of();
	}

	/**
	 * Constructor for nested contexts, see
	 * {@link #nested(ExecutionContext, ExecutionPipeline, String, ExecutionContextPropagation)}.
	 * @param parent the parent context
	 * @param pipeline the pipeline of the nested context, bound to its invocation if it
	 * has listeners, see
	 * {@link ExecutionPipeline#withListeners(java.util.function.Function)}
	 * @param name the name of the nested context, appended to the parent
	 * {@link #getPath() path}
	 * @param propagation how the nested context is derived from its parent
	 */
	protected ExecutionContext(ExecutionContext parent, ExecutionPipeline pipeline, String name,
			ExecutionContextPropagation propagation) {
		this(parent, pipeline.inheritingFrom(parent.pipeline), propagation.conversation(parent),
				propagation.attributes(parent), name);
	}

	/**
	 * Constructor for child contexts, see {@link #child(String)}.
	 * @param parent the parent context
	 * @param name the name of the child context, appended to the parent {@link #getPath()
	 * path}
	 */
	protected ExecutionContext(ExecutionContext parent, String name) {
		this(parent, parent.pipeline, parent.conversation, Map.of(), name);
	}

	private ExecutionContext(ExecutionContext parent, ExecutionPipeline pipeline, Conversation conversation,
			Map<AttributeKey<?>, Object> propagatedAttributes, String name) {
		pipeline.assertPublishable();
		this.runId = parent.runId;
		this.pipeline = pipeline;
		this.conversation = conversation;
		this.streaming = parent.streaming;
		this.parent = parent;
		this.root = parent.root;
		this.name = name;
		this.resumeState = parent.resumeState;
		parent.resumeState = null;
		this.attributes.putAll(propagatedAttributes);
		this.propagatedAttributeKeys = Set.copyOf(propagatedAttributes.keySet());
	}

	/**
	 * Variant of {@link #root(RunIdentification, ExecutionPipeline, boolean)} whose model
	 * is not asked to stream its responses.
	 */
	public static ExecutionContext root(RunIdentification runId, ExecutionPipeline pipeline) {
		return root(runId, pipeline, false);
	}

	/**
	 * Create a root context, typically the context of a top-level agent run.
	 * @param runId the run identification
	 * @param pipeline the pipeline of the run, typically bound to it, see
	 * {@link ExecutionPipeline#withListeners(java.util.function.Function)}
	 * @param streaming whether the model is asked to stream its responses, typically when
	 * the run is {@link AgentRun#isStreaming() streamed} with model streaming
	 * @throws IllegalArgumentException if the pipeline has listeners and is not bound to
	 * the run
	 */
	public static ExecutionContext root(RunIdentification runId, ExecutionPipeline pipeline, boolean streaming) {
		return new ExecutionContext(runId, pipeline, streaming);
	}

	/**
	 * Create a nested context, typically the context of an agent run inside another
	 * agent.
	 * @param parentContext the parent context
	 * @param pipeline the pipeline of the nested context
	 * @param name the name of the nested context, appended to the parent
	 * {@link #getPath() path}
	 * @param propagation how the nested context is derived from its parent
	 */
	public static ExecutionContext nested(ExecutionContext parentContext, ExecutionPipeline pipeline, String name,
			ExecutionContextPropagation propagation) {
		return new ExecutionContext(parentContext, pipeline, name, propagation);
	}

	/**
	 * Create a child context for a part of the same agent, like a
	 * {@link org.springframework.ai.agent.graph.builtins.AgentNodes#subgraph subgraph},
	 * sharing the conversation and the pipeline of this context, and taking over its
	 * pending resume state.
	 * <p>
	 * The child context is of the same kind as this context, keeping its capabilities,
	 * e.g. the model, tools and instructions of a {@link ModelExecutionContext}:
	 * subclasses override this method accordingly.
	 * @param name the name of the child context, appended to the {@link #getPath() path}
	 */
	public ExecutionContext child(String name) {
		return new ExecutionContext(this, name);
	}

	/**
	 * Return the context available under {@link #KEY} in the given map, typically the
	 * context map of a {@link org.springframework.ai.chat.client.ChatClientRequest} or of
	 * a {@link org.springframework.ai.chat.model.ToolContext}, or {@code null} if none.
	 */
	public static @Nullable ExecutionContext from(Map<String, ?> map) {
		return (map.get(KEY) instanceof ExecutionContext context ? context : null);
	}

	public RunIdentification getRunId() {
		return this.runId;
	}

	/**
	 * Return the pipeline of this context, which also applies the hooks, listeners and
	 * interceptors of the parent contexts.
	 */
	public ExecutionPipeline getPipeline() {
		return this.pipeline;
	}

	/**
	 * Whether the model is asked to stream its responses, the same for all the contexts
	 * of a run.
	 */
	public boolean isStreaming() {
		return this.streaming;
	}

	public Conversation getConversation() {
		return this.conversation;
	}

	/**
	 * Return the sum of the usages of the model calls made so far on this context and its
	 * descendant contexts, i.e. the usage of the whole run for a root context. Restored
	 * from the checkpoint a run resumes from.
	 */
	public Usage getUsage() {
		return this.usage.get();
	}

	/**
	 * Add a completed model call to the {@link #getUsage() usage} of this context and of
	 * its parent contexts, up to the root one, typically right before publishing its
	 * {@link org.springframework.ai.agent.model.ModelEvent.ModelCallCompletedEvent}.
	 * @param usage the usage reported by the response of the model call
	 */
	public void addToUsage(Usage usage) {
		this.usage.updateAndGet(current -> new DefaultUsage(current.getPromptTokens() + usage.getPromptTokens(),
				current.getCompletionTokens() + usage.getCompletionTokens(),
				current.getTotalTokens() + usage.getTotalTokens(), null,
				sum(current.getCacheReadInputTokens(), usage.getCacheReadInputTokens()),
				sum(current.getCacheWriteInputTokens(), usage.getCacheWriteInputTokens())));
		if (this.parent != null) {
			this.parent.addToUsage(usage);
		}
	}

	private static @Nullable Long sum(@Nullable Long tokens, @Nullable Long added) {
		if (tokens == null) {
			return added;
		}
		return (added != null ? tokens + added : tokens);
	}

	/**
	 * Return the storage of this context, holding the data produced by the run, like an
	 * intermediate result or a count of what it has done so far, serialized with the
	 * checkpoints of the run and restored when it resumes.
	 * <p>
	 * Unlike attributes, the storage is not inherited: nested and child contexts each
	 * have their own. The data of the whole run is kept in the storage of the
	 * {@link #getRoot() root context}, and the one of a sub agent in the storage of its
	 * nested context, like the count of node executions of
	 * {@link org.springframework.ai.agent.graph.GraphWalker#countIteration(ExecutionContext)}.
	 */
	public SerializableStorage getStorage() {
		return this.storage;
	}

	/**
	 * Return the mapper used to serialize the conversation, the storage and the outputs
	 * of graph nodes to {@link tools.jackson.databind.JsonNode JSON nodes}, with the
	 * {@link MessageModule} registered.
	 */
	public JsonMapper getJsonMapper() {
		return JSON_MAPPER;
	}

	public @Nullable ExecutionContext getParent() {
		return this.parent;
	}

	/**
	 * Return the root context of the run, this context if it is the root one.
	 */
	public ExecutionContext getRoot() {
		return this.root;
	}

	/**
	 * Whether this context is the context of a sub agent, created with
	 * {@link #nested(ExecutionContext, ExecutionPipeline, String, ExecutionContextPropagation)},
	 * as opposed to a root context or a {@link #child(String) child} context, like the
	 * one of a subgraph. Typically used by an {@link AgentLifecycleHook} to only handle
	 * sub agents.
	 */
	public boolean isNested() {
		// A child context shares the conversation of its parent, while every
		// ExecutionContextPropagation creates a new one for a nested context
		return (this.parent != null && this.conversation != this.parent.conversation);
	}

	/**
	 * Return the value of an attribute, set on this context or overridden by its
	 * {@link ExecutionContextPropagation}, or else inherited from its parent context, or
	 * {@code null} if none.
	 */
	public <T> @Nullable T getAttribute(AttributeKey<T> key) {
		for (ExecutionContext context = this; context != null; context = context.parent) {
			Object value = context.attributes.get(key);
			if (value != null) {
				return key.type().cast(value);
			}
		}
		return null;
	}

	/**
	 * Variant of {@link #getAttribute(AttributeKey)} failing if the attribute is not
	 * available.
	 * @throws IllegalStateException if the attribute is not available
	 */
	public <T> T requireAttribute(AttributeKey<T> key) {
		T value = getAttribute(key);
		Assert.state(value != null,
				() -> "Attribute '%s' is not available in run %s".formatted(key.name(), this.runId));
		return value;
	}

	/**
	 * Set an attribute on this context, visible to this context and its descendant
	 * contexts, but not to its parent context. Typically used by features on
	 * {@link RunHook#onRunStart}: attributes are not serialized, so they must be set
	 * again when a run is resumed.
	 * <p>
	 * An attribute is immutable once set: it can not be set again on the same context,
	 * only overridden on a nested context. A value changing during the run belongs to the
	 * {@link #getStorage() storage}.
	 * @throws IllegalStateException if the attribute is already set on this context, by
	 * the agent builder, a feature or the {@link ExecutionContextPropagation}
	 */
	public <T> void setAttribute(AttributeKey<T> key, T value) {
		Assert.notNull(value, "value must not be null");
		putAttribute(key, value);
	}

	/**
	 * Set the attributes returned by the given factories on this context, in order, each
	 * factory being given this context so that it can derive its value from the
	 * attributes already available, like the ones set on {@link RunHook#onRunStart} or
	 * overridden by the {@link ExecutionContextPropagation}. Typically used by agents to
	 * set the attributes configured on their builder, right after creating a nested
	 * context, or after the run hooks for a root context.
	 * <p>
	 * Unlike {@link #setAttribute(AttributeKey, Object)}, these factories only provide
	 * defaults: the factory of an attribute overridden by the
	 * {@link ExecutionContextPropagation} of this context is skipped, so that the outer
	 * agent decides what a sub agent gets from the run.
	 * @throws IllegalStateException if a factory returns {@code null}, or if one of the
	 * attributes is already set on this context otherwise, see
	 * {@link #setAttribute(AttributeKey, Object)}
	 */
	void setAttributes(Map<AttributeKey<?>, Function<ExecutionContext, ?>> factories) {
		factories.forEach((key, factory) -> {
			if (this.propagatedAttributeKeys.contains(key)) {
				return;
			}
			Object value = factory.apply(this);
			Assert.state(value != null, () -> "The factory of attribute " + key.name() + " returned null");
			putAttribute(key, value);
		});
	}

	private void putAttribute(AttributeKey<?> key, Object value) {
		Object previous = this.attributes.putIfAbsent(key, key.type().cast(value));
		Assert.state(previous == null,
				() -> "Attribute '%s' is already set on the context at path '%s' of run %s: attributes are immutable once set, and can only be overridden on a nested context"
					.formatted(key.name(), getPath(), this.runId));
	}

	/**
	 * Return the path of this context, made of the names of the nested and child contexts
	 * from the root one, each followed by {@code /}, e.g. {@code outer/research/}, empty
	 * for a root context.
	 */
	public String getPath() {
		if (getParent() == null) {
			return this.name; // ""
		}
		else {
			return getParent().getPath() + this.name + "/";
		}
	}

	/**
	 * Set the state the run resumes from on this root context, to be
	 * {@link #restoreResumeState(Class) restored} by the agent running on it, typically
	 * by a durability feature in {@link RunHook#onRunStart}.
	 * @throws IllegalStateException if this context is not a root context
	 */
	public void setResumeState(ResumeState resumeState) {
		Assert.state(this.parent == null,
				() -> "The resume state can only be set on a root context, not on the context at path '%s'"
					.formatted(getPath()));
		this.resumeState = resumeState;
	}

	/**
	 * Set the value the run is resumed with, only consumed, with
	 * {@link #consumeResumeValue(ParameterizedTypeReference)}, if set on the root
	 * context.
	 */
	void setResumeValue(@Nullable Object resumeValue) {
		this.resumeValue = resumeValue;
	}

	/**
	 * Consume the pending resume state if it is of the given type, typically the one
	 * produced by the kind of agent running on this context, and restore this context
	 * from it: its conversation and storage, and its {@link #getUsage() usage}, if the
	 * state holds it. The child of the state, if any, becomes the pending resume state of
	 * this context, for the step to resume to run a nested graph or agent resuming from
	 * it in turn.
	 * <p>
	 * Nested and child contexts take over the pending resume state of their parent when
	 * created, whatever the kind of agent in between, so that a sub agent can resume
	 * where it left off.
	 * @return the consumed resume state, giving the {@link ResumeState#getName() step} to
	 * resume, or {@code null} if there is no pending resume state of the given type
	 */
	public <S extends ResumeState> @Nullable S restoreResumeState(Class<S> type) {
		if (!type.isInstance(this.resumeState)) {
			return null;
		}
		S state = type.cast(this.resumeState);
		this.resumeState = null;
		restoreFrom(state);
		if (state.hasChild()) {
			this.resumeState = state.getChild();
		}
		return state;
	}

	/**
	 * Return and clear the value the run is resumed with, held by the {@link #getRoot()
	 * root context}, or {@code null} if none or already consumed.
	 */
	public <R> @Nullable R consumeResumeValue(ParameterizedTypeReference<R> resumeType) {
		Object result = this.root.resumeValue;
		this.root.resumeValue = null;
		return (R) result;
	}

	private void restoreFrom(ResumeState state) {
		this.conversation.restoreFrom(getJsonMapper(), state.getSerializedConversation());
		this.storage.restoreFrom(state.getSerializedStorage());
		Usage restoredUsage = state.getUsage();
		if (restoredUsage != null) {
			this.usage.set(restoredUsage);
		}
	}

	@Override
	public String toString() {
		return "%s@%s[p=\"%s\", rs=%s]".formatted(getClass().getSimpleName(), System.identityHashCode(this),
				this.getPath(), this.resumeState);
	}

}
