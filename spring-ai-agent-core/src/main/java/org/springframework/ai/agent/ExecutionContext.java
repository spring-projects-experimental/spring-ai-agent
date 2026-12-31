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

import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Function;

import org.jspecify.annotations.Nullable;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import org.springframework.ai.agent.conversation.Conversation;
import org.springframework.ai.agent.serialization.MessageModule;
import org.springframework.ai.agent.serialization.SerializableStorage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.metadata.DefaultUsage;
import org.springframework.ai.chat.metadata.Usage;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.core.ResolvableType;
import org.springframework.util.Assert;

/**
 * Context for an agent invocation, providing its conversation, storage, attributes, model
 * usage, and {@link ExecutionPipeline execution pipeline}.
 *
 * <p>
 * Contexts form a tree within a run: the {@link #root root context} of the top-level
 * agent, and the contexts nested in it, each with a {@link #getParent() parent}. A nested
 * context is created for one of three purposes:
 * <ul>
 * <li>a subagent, another agent with its own model, tools, instructions and conversation,
 * on a context created with
 * {@link #nested(ExecutionContext, ExecutionPipeline, String, ExecutionContextPropagation)},
 * whose {@link ExecutionContextPropagation} derives its conversation and attributes from
 * its parent,</li>
 * <li>a subgraph, a fragment of the same agent sharing its model, tools, instructions and
 * conversation, on a context created with {@link #nested(String)},</li>
 * <li>a parallel branch, created by {@link ParallelExecution}, like a subgraph but with a
 * conversation derived by an {@link ExecutionContextPropagation}.</li>
 * </ul>
 *
 * <p>
 * Contexts support sequential execution across threads, but not concurrent updates.
 * Parallel work requires separate contexts and explicit merging, see
 * {@link ParallelExecution}.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 * @see AttributeKey
 * @see ResumeState
 * @see ModelExecutionContext
 */
public class ExecutionContext {

	/**
	 * The key under which the current {@link ExecutionContext} is available in the
	 * context map of a {@code ChatClientRequest} (advisors).
	 * @see #from(Map)
	 */
	public static final String KEY = "spring-ai-agent-execution-context";

	private static final JsonMapper JSON_MAPPER = JsonMapper.builder().addModule(new MessageModule()).build();

	private final SerializableStorage storage = new SerializableStorage(JSON_MAPPER);

	private final RunIdentification runId;

	private final ExecutionPipeline pipeline;

	private final Conversation conversation;

	private final boolean modelStreaming;

	private final AtomicReference<Usage> usage = new AtomicReference<>(new DefaultUsage(0, 0));

	private final Map<AttributeKey<?>, Object> attributes = new ConcurrentHashMap<>();

	private final Set<AttributeKey<?>> propagatedAttributeKeys;

	private final @Nullable ExecutionContext parent;

	private final ExecutionContext root;

	private final String path;

	/**
	 * What is left to resume from, held by the root context: the pending state, the path
	 * of the context it is the one of, and the resume value.
	 */
	private @Nullable ResumeState resumeState;

	private String resumePath = "";

	private @Nullable Object resumeValue;

	private @Nullable Object inputValue;

	private @Nullable ParameterizedTypeReference<?> inputType;

	/**
	 * Constructor for root contexts.
	 * @param runId the run identification
	 * @param pipeline the pipeline of the run, typically bound to it, see
	 * {@link ExecutionPipeline#withListeners(java.util.function.Function)}
	 * @param modelStreaming whether the model is asked to stream its responses
	 * @throws IllegalArgumentException if the pipeline has listeners and is not bound to
	 * the run
	 */
	protected ExecutionContext(RunIdentification runId, ExecutionPipeline pipeline, boolean modelStreaming) {
		pipeline.assertPublishable();
		this.runId = runId;
		this.pipeline = pipeline;
		this.conversation = new Conversation(this, List.of());
		this.modelStreaming = modelStreaming;
		this.parent = null;
		this.root = this;
		this.path = "";
		this.propagatedAttributeKeys = Set.of();
	}

	/**
	 * Constructor for the nested contexts of subagents, see
	 * {@link #nested(ExecutionContext, ExecutionPipeline, String, ExecutionContextPropagation)}.
	 * @param parent the parent context
	 * @param pipeline the pipeline of the nested context, bound to the invocation of the
	 * subagent if it has listeners, see
	 * {@link ExecutionPipeline#withListeners(java.util.function.Function)}
	 * @param name the name of the nested context, appended to the parent
	 * {@link #getPath() path}
	 * @param propagation how the nested context is derived from its parent
	 */
	protected ExecutionContext(ExecutionContext parent, ExecutionPipeline pipeline, String name,
			ExecutionContextPropagation propagation) {
		this(parent, pipeline.inheritingFrom(parent.pipeline), propagation.subagentInitialMessages(parent),
				propagation.attributes(parent), name);
	}

	/**
	 * Constructor for the nested contexts of the same agent, subgraphs and parallel
	 * branches, see {@link #nested(String, ExecutionContextPropagation)}.
	 * @param parent the parent context
	 * @param name the name of the nested context, appended to the parent
	 * {@link #getPath() path}
	 * @param propagation how the conversation and attributes of a parallel branch are
	 * derived, or {@code null} for a subgraph, sharing the conversation of its parent
	 */
	protected ExecutionContext(ExecutionContext parent, String name,
			@Nullable ExecutionContextPropagation propagation) {
		this(parent, parent.pipeline, (propagation != null) ? propagation.initialMessages(parent) : null,
				(propagation != null) ? propagation.attributes(parent) : Map.of(), name);
	}

	/**
	 * @param initialMessages the messages the private conversation of a subagent starts
	 * with, or {@code null} for a subgraph, sharing the conversation of its parent
	 */
	private ExecutionContext(ExecutionContext parent, ExecutionPipeline pipeline,
			@Nullable List<? extends Message> initialMessages, Map<AttributeKey<?>, Object> propagatedAttributes,
			String name) {
		pipeline.assertPublishable();
		this.runId = parent.runId;
		this.pipeline = pipeline;
		this.path = parent.path + name + "/";
		this.conversation = (initialMessages != null ? new Conversation(this, initialMessages) : parent.conversation);
		this.modelStreaming = parent.modelStreaming;
		this.parent = parent;
		this.root = parent.root;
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
	 * @param modelStreaming whether the model is asked to stream its responses, see
	 * {@link AgentRun#isModelStreaming()}
	 * @throws IllegalArgumentException if the pipeline has listeners and is not bound to
	 * the run
	 */
	public static ExecutionContext root(RunIdentification runId, ExecutionPipeline pipeline, boolean modelStreaming) {
		return new ExecutionContext(runId, pipeline, modelStreaming);
	}

	/**
	 * Create a context nested in {@code parentContext} for a subagent, another agent run
	 * inside the one of the parent context, with a conversation of its own.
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
	 * Create a context nested in this one for a fragment of the same agent, like a
	 * subgraph, sharing the conversation and the pipeline of this context, and taking
	 * over its pending resume state.
	 * <p>
	 * The nested context is of the same kind as this context, see
	 * {@link #nested(String, ExecutionContextPropagation)}.
	 * @param name the name of the nested context, appended to the {@link #getPath() path}
	 * @see #nested(ExecutionContext, ExecutionPipeline, String,
	 * ExecutionContextPropagation)
	 */
	public ExecutionContext nested(String name) {
		return nested(name, null);
	}

	/**
	 * Create a context nested in this one for a fragment of the same agent, sharing the
	 * pipeline of this context and taking over its pending resume state: a subgraph,
	 * sharing the conversation of this context, or a {@link ParallelExecution} branch,
	 * with a conversation derived by {@code propagation}.
	 * <p>
	 * The nested context is of the same kind as this context, keeping its capabilities,
	 * e.g. the model, tools and instructions of a {@link ModelExecutionContext}:
	 * subclasses override this method accordingly.
	 * @param name the name of the nested context, appended to the {@link #getPath() path}
	 * @param propagation how the conversation and attributes of a parallel branch are
	 * derived, or {@code null} for a subgraph
	 */
	protected ExecutionContext nested(String name, @Nullable ExecutionContextPropagation propagation) {
		return new ExecutionContext(this, name, propagation);
	}

	/**
	 * Return the context available under {@link #KEY} in the given map, typically the
	 * context map of a {@code ChatClientRequest}, or {@code null} if none.
	 */
	public static @Nullable ExecutionContext from(Map<String, ?> map) {
		return (map.get(KEY) instanceof ExecutionContext context ? context : null);
	}

	/**
	 * Return the identification of the run, shared by all the contexts of the run.
	 */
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
	 * Return whether model streaming is requested for this run.
	 */
	public boolean isModelStreaming() {
		return this.modelStreaming;
	}

	/**
	 * Return the conversation of this context, shared with the parent context for a
	 * subgraph, or of its own for a subagent or a parallel branch.
	 */
	public Conversation getConversation() {
		return this.conversation;
	}

	/**
	 * Return the sum of the usages of the model calls made so far on this context and the
	 * contexts nested in it, i.e. the usage of the whole run for a root context. Restored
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

	/**
	 * Report that a step of the turn of the agent of this context completed, reaching a
	 * point the turn can be resumed from, once its conversation and storage are updated:
	 * invoke the {@link TurnHook turn hooks}, then publish a {@link TurnProgressedEvent}.
	 * A resumed run got past the point it resumed from, so what the step left of the
	 * resume state and value is discarded.
	 * @param step the name of the completed step, see {@link TurnProgressedEvent#step()}
	 * @throws RunException wrapping the {@link InteractionRequiredException} thrown by a
	 * hook, which does not interrupt the run
	 */
	public void reportTurnProgress(String step) {
		completeResumption();
		this.pipeline.invokeHooks(TurnHook.class, hook -> {
			try {
				hook.onTurnProgress(step, this);
			}
			catch (InteractionRequiredException ex) {
				throw new RunException(this.runId, ex);
			}
		});
		this.pipeline.publish(new TurnProgressedEvent(this.path, step));
	}

	/**
	 * Complete the turn of the agent of this context, once it returned its output, before
	 * its {@link ExecutionContextPropagation} completes. Does nothing by default.
	 * <p>
	 * Called by {@link AbstractAgent} for the root or nested context of each agent, not
	 * for the ones of its subgraphs and parallel branches, nor when the agent fails or is
	 * interrupted.
	 */
	protected void completeTurn() {
	}

	private static @Nullable Long sum(@Nullable Long tokens, @Nullable Long added) {
		if (tokens == null) {
			return added;
		}
		return (added != null ? tokens + added : tokens);
	}

	/**
	 * Return the checkpointed storage for mutable execution state.
	 * <p>
	 * Each root or nested context has its own storage. Use {@link #getRoot()} for state
	 * shared by the whole run.
	 * @see AttributeKey
	 */
	public SerializableStorage getStorage() {
		return this.storage;
	}

	/**
	 * Return the mapper used to serialize the input, the conversation, the storage and
	 * the outputs of graph nodes to {@link JsonNode JSON nodes}, with the
	 * {@link MessageModule} registered.
	 */
	public JsonMapper getJsonMapper() {
		return JSON_MAPPER;
	}

	/**
	 * Return the parent context, or {@code null} for the root context.
	 */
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
	 * Set an attribute visible to this context and the contexts nested in it.
	 * <p>
	 * A value can only be set once on a given context. The nested context of a subagent
	 * may override inherited values, with its {@link ExecutionContextPropagation}.
	 * Attributes are not checkpointed and must be set again on resume.
	 * @throws IllegalStateException if the attribute is already set on this context, by
	 * the agent builder, a feature or the {@link ExecutionContextPropagation}
	 */
	public <T> void setAttribute(AttributeKey<T> key, T value) {
		Assert.notNull(value, "value must not be null");
		putAttribute(key, value);
	}

	/**
	 * Apply attribute factories in order, skipping propagation overrides.
	 * <p>
	 * Each factory can read attributes already available on this context.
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
	 * Return the path of this context, made of the names of the nested contexts from the
	 * root one, each followed by {@code /}, e.g. {@code outer/research/}, empty for a
	 * root context.
	 */
	public final String getPath() {
		return this.path;
	}

	/**
	 * Get the input this context was started with, the one of the agent or subgraph it
	 * belongs to. It is saved in the {@link ResumeState} of this level, so that the node
	 * running a subgraph or a subagent gets its input back when resuming.
	 * @return the input, or {@code null} if not set, which is the case of the root
	 * context of a run started by a resume call, like
	 * {@link Agent#resumeResult(RunIdentification, Object)}, and of the one of a subagent
	 * {@link Agent#resumeNestedResult(ExecutionContext, String, ExecutionContextPropagation, Object)
	 * resumed} without input
	 */
	public @Nullable Object getInputValue() {
		return this.inputValue;
	}

	/**
	 * Return the JSON representation of the {@link #getInputValue() input} of this
	 * context, a JSON {@code null} if not set.
	 * @see ResumeState#getSerializedInputValue()
	 */
	public JsonNode getSerializedInputValue() {
		if (this.inputValue == null || this.inputType == null) {
			return getJsonMapper().nullNode();
		}
		return this.storage.toSerializedForm(this.inputValue, this.inputType);
	}

	/**
	 * Set the input this context was started with, right after creating it.
	 * @param inputValue the input, or {@code null} if none
	 * @param inputType the input type of the agent or subgraph this context belongs to,
	 * which the input is deserialized with when resuming
	 */
	public <I> void setInputValue(@Nullable I inputValue, ParameterizedTypeReference<I> inputType) {
		Assert.notNull(inputType, "inputType must not be null");
		this.inputValue = inputValue;
		this.inputType = inputType;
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
		this.resumePath = this.path;
	}

	/**
	 * Whether a resume state is pending for this context, set by a feature or restored
	 * with the one of the parent context.
	 */
	boolean hasResumeState() {
		return this.root.resumeState != null && this.path.equals(this.root.resumePath);
	}

	/**
	 * Discard what is left to resume from, so that no later step gets it, unless the
	 * context to resume was not reached yet, when this context is the one of another
	 * agent, like one run by an interceptor, or of a parallel branch.
	 */
	private void completeResumption() {
		boolean reached = (this.root.resumeState == null || this.root.resumePath.startsWith(this.path));
		if (reached && getAttribute(ParallelExecution.BRANCH) == null) {
			this.root.resumeState = null;
			this.root.resumeValue = null;
		}
	}

	/**
	 * Set the value the run is resumed with, held by the root context, to be consumed
	 * with {@link #consumeResumeValue(ParameterizedTypeReference)}.
	 * @throws IllegalStateException if a resume value is already pending
	 */
	void setResumeValue(@Nullable Object resumeValue) {
		Assert.state(this.root.resumeValue == null, "there is already a pending resumeValue");
		this.root.resumeValue = resumeValue;
	}

	/**
	 * Consume a pending state of the given type and restore its conversation, if it holds
	 * one, storage, and usage, if present.
	 * <p>
	 * The {@link ParentResumeState#getChild() child state}, the one of the next nesting
	 * level, becomes the pending state, for the nested context of its
	 * {@link ParentResumeState#getChildName() name}, of a subgraph or of a subagent. This
	 * allows agents to resume at any nesting depth.
	 * @return the consumed resume state, a {@link ParentResumeState} if there is a nested
	 * context to resume in, or {@code null} if there is no pending resume state
	 * @throws IllegalStateException if the pending resume state is not of the given type
	 */
	public <S extends ResumeState> @Nullable S restoreResumeState(Class<S> type) {
		ResumeState pending = this.root.resumeState;
		if (pending == null || !hasResumeState()) {
			return null;
		}
		Assert.state(type.isInstance(pending),
				() -> "The resume state of the context at path '%s' of run %s is a %s, not a %s: %s".formatted(
						getPath(), this.runId, pending.getClass().getSimpleName(), type.getSimpleName(), pending));
		S state = type.cast(pending);
		this.root.resumeState = null;
		restoreFrom(state);
		if (state instanceof ParentResumeState parentState) {
			this.root.resumeState = parentState.getChild();
			this.root.resumePath = this.path + parentState.getChildName() + "/";
		}
		return state;
	}

	/**
	 * Return and clear the value the run is resumed with, held by the {@link #getRoot()
	 * root context}, without converting it.
	 * @throws ClassCastException if the value is not assignable to the resume type
	 */
	public <R> @Nullable R consumeResumeValue(ParameterizedTypeReference<R> resumeType) {
		Object result = this.root.resumeValue;
		this.root.resumeValue = null;
		Class<?> rawType = ResolvableType.forType(resumeType).resolve();
		// Only the raw type can be checked at runtime
		return (R) ((rawType != null) ? rawType.cast(result) : result);
	}

	private void restoreFrom(ResumeState state) {
		List<JsonNode> serializedConversation = state.getSerializedConversation();
		if (serializedConversation != null) {
			this.conversation.restoreFrom(getJsonMapper(), serializedConversation);
		}
		this.storage.restoreFrom(state.getSerializedStorage());
		Usage restoredUsage = state.getUsage();
		if (restoredUsage != null) {
			this.usage.set(restoredUsage);
		}
	}

	@Override
	public String toString() {
		return "%s@%s[p=\"%s\", rs=%s]".formatted(getClass().getSimpleName(), System.identityHashCode(this),
				this.getPath(), hasResumeState() ? this.root.resumeState : null);
	}

}
