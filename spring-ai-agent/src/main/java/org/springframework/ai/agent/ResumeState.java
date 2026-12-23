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

import com.fasterxml.jackson.annotation.JsonCreator;
import com.fasterxml.jackson.annotation.JsonIgnore;
import com.fasterxml.jackson.annotation.JsonProperty;
import com.fasterxml.jackson.annotation.JsonSubTypes;
import com.fasterxml.jackson.annotation.JsonSubTypes.Type;
import com.fasterxml.jackson.annotation.JsonTypeInfo;
import com.fasterxml.jackson.annotation.JsonTypeInfo.Id;
import org.jspecify.annotations.Nullable;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.annotation.JsonDeserialize;
import tools.jackson.databind.node.NullNode;

import org.springframework.ai.chat.metadata.DefaultUsage;
import org.springframework.ai.chat.metadata.Usage;
import org.springframework.util.Assert;

/**
 * A serializable data structure that captures the state of an {@link ExecutionContext} so
 * that {@link Agent#result(Object, RunIdentification) running} can resume from some
 * point.
 * <p>
 * A resume state describes one level of nesting: the conversation, storage and
 * {@link #getUsage() usage} of the context at that level. When the turn was checkpointed
 * while that level ran a subagent or a subgraph, the state of the next nesting level is
 * the {@link #getChild() child}, and the {@link #getName() name} of this level is the one
 * of the nested context of the child, so the chain of names plays the role of the
 * {@link ExecutionContext#getPath() path} of the point to resume from. The innermost
 * level has no name: its conversation and storage are enough for its agent to resume its
 * turn, see {@link TurnHook}, like a graph its last completed node.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 * @see ExecutionContext#restoreResumeState(Class)
 */
@JsonTypeInfo(use = Id.NAME, include = JsonTypeInfo.As.PROPERTY, property = "type")
@JsonSubTypes(@Type(value = ResumeState.class, name = "rs"))
public class ResumeState {

	/**
	 * The resume state of the subagent or subgraph run by this level, if any.
	 */
	@JsonProperty("child")
	protected final @Nullable ResumeState child;

	/**
	 * The non-hierarchical name of the nested context of the {@link #child}, like the
	 * name of the graph node running a subagent or a subgraph, if any.
	 */
	protected final @Nullable String name;

	/**
	 * The serialized {@link ExecutionContext#getConversation() conversation}.
	 */
	private final List<JsonNode> serializedConversation;

	/**
	 * The serialized {@link ExecutionContext#getStorage() storage}.
	 */
	private final Map<String, JsonNode> serializedStorage;

	private final @Nullable Usage usage;

	/**
	 * The serialized {@link ExecutionContext#getInputValue() input} of the context of
	 * this level.
	 */
	private final JsonNode serializedInputValue;

	/**
	 * Create a resume state, see {@link #forLeaf} and {@link #forNonLeaf}.
	 * @param serializedConversation the serialized conversation of the context of this
	 * level
	 * @param serializedStorage the serialized storage of the context of this level
	 * @param child the resume state of the next nesting level, if any
	 * @param name the name of the nested context of the child, if any
	 * @param usage the {@link ExecutionContext#getUsage() usage} of the context of this
	 * level, if any
	 * @param serializedInputValue the serialized value that was input to this level
	 */
	@JsonCreator(mode = JsonCreator.Mode.PROPERTIES)
	public ResumeState(@JsonProperty("serializedConversation") List<JsonNode> serializedConversation,
			@JsonProperty("serializedStorage") Map<String, JsonNode> serializedStorage,
			@JsonProperty("child") @Nullable ResumeState child, @JsonProperty("name") @Nullable String name,
			@JsonProperty("usage") @JsonDeserialize(as = DefaultUsage.class) @Nullable Usage usage,
			@JsonProperty("serializedInputValue") JsonNode serializedInputValue) {
		this.serializedConversation = serializedConversation;
		this.serializedStorage = serializedStorage;
		this.child = child;
		this.name = name;
		this.usage = usage;
		this.serializedInputValue = serializedInputValue;
	}

	/**
	 * Create the resume state of the innermost level, which has no child, with a
	 * {@code null} input.
	 * @param usage the {@link ExecutionContext#getUsage() usage} of the context of this
	 * level
	 */
	public static ResumeState forLeaf(List<JsonNode> serializedConversation, Map<String, JsonNode> serializedStorage,
			@Nullable Usage usage) {
		return forLeaf(serializedConversation, serializedStorage, usage, NullNode.instance);
	}

	/**
	 * Create the resume state of the innermost level, which has no child.
	 * @param usage the {@link ExecutionContext#getUsage() usage} of the context of this
	 * level
	 * @param serializedInputValue the serialized input of the context of this level
	 */
	public static ResumeState forLeaf(List<JsonNode> serializedConversation, Map<String, JsonNode> serializedStorage,
			@Nullable Usage usage, JsonNode serializedInputValue) {
		return new ResumeState(serializedConversation, serializedStorage, null, null, usage, serializedInputValue);
	}

	/**
	 * Create the resume state of a level running a subagent or a subgraph.
	 * @param name the name of the nested context of the child
	 * @param usage the {@link ExecutionContext#getUsage() usage} of the context of this
	 * level
	 * @param serializedInputValue the serialized input of the context of this level
	 */
	public static ResumeState forNonLeaf(String name, List<JsonNode> serializedConversation,
			Map<String, JsonNode> serializedStorage, ResumeState child, @Nullable Usage usage,
			JsonNode serializedInputValue) {
		return new ResumeState(serializedConversation, serializedStorage, child, name, usage, serializedInputValue);
	}

	/**
	 * Return the serialized {@link ExecutionContext#getConversation() conversation} of
	 * the context of this level.
	 */
	public List<JsonNode> getSerializedConversation() {
		return this.serializedConversation;
	}

	/**
	 * Return the serialized {@link ExecutionContext#getStorage() storage} of the context
	 * of this level.
	 */
	public Map<String, JsonNode> getSerializedStorage() {
		return this.serializedStorage;
	}

	/**
	 * Get the resume state of the next nesting level.
	 * @throws IllegalStateException if there is none, see {@link #hasChild()}
	 */
	@JsonIgnore
	public ResumeState getChild() {
		Assert.state(this.child != null, "child must not be null");
		return this.child;
	}

	/**
	 * Return whether there is a resume state for the next nesting level.
	 */
	public boolean hasChild() {
		return this.child != null;
	}

	/**
	 * Return the non-hierarchical name of the nested context of the {@link #getChild()
	 * child}, like the name of the graph node running a subagent or a subgraph, or
	 * {@code null} for the innermost level.
	 */
	public @Nullable String getName() {
		return this.name;
	}

	/**
	 * The {@link ExecutionContext#getUsage() usage} of the context of this level so far,
	 * the one of the run for the root level, or {@code null} for states stored without
	 * it.
	 */
	public @Nullable Usage getUsage() {
		return this.usage;
	}

	/**
	 * The serialized {@link ExecutionContext#getInputValue() input} of the context of
	 * this level, which is the input of the graph node or agent tool of the previous
	 * level that runs it.
	 */
	public JsonNode getSerializedInputValue() {
		return this.serializedInputValue;
	}

}
