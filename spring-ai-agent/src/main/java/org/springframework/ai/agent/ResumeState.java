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

import org.springframework.ai.agent.graph.NodeResumeState;
import org.springframework.ai.chat.metadata.DefaultUsage;
import org.springframework.ai.chat.metadata.Usage;
import org.springframework.util.Assert;

/**
 * A serializable data structure that captures the state of an {@link ExecutionContext} so
 * that {@link Agent#result(Object, RunIdentification) running} can resume from some
 * point.
 * <p>
 * A resume state describes one level of nesting: the {@link #getName() name} of the step
 * to resume from, and the conversation, storage and {@link #getUsage() usage} of the
 * context at that level. When that step runs a subagent or a subgraph, the state of the
 * next nesting level is the {@link #getChild() child}, so the chain of names plays the
 * role of the {@link ExecutionContext#getPath() path} of the point to resume from.
 * Specific agent implementations can extend it to capture more state, like the output of
 * a graph node.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 * @see ExecutionContext#restoreResumeState(Class)
 */
@JsonTypeInfo(use = Id.NAME, include = JsonTypeInfo.As.PROPERTY, property = "type")
@JsonSubTypes({ @Type(value = ResumeState.class, name = "rs"), @Type(value = NodeResumeState.class, name = "graph") })
public class ResumeState {

	/**
	 * The resume state of the subagent or subgraph run by the step, if any.
	 */
	@JsonProperty("child")
	protected final @Nullable ResumeState child;

	/**
	 * The non-hierarchical name of the step of this level to resume from, like a graph
	 * node name. Nesting is captured via {@link #child}.
	 */
	protected final String name;

	/**
	 * The serialized {@link ExecutionContext#getConversation() conversation}.
	 */
	private final List<JsonNode> serializedConversation;

	/**
	 * The serialized {@link ExecutionContext#getStorage() storage}.
	 */
	private final Map<String, JsonNode> serializedStorage;

	private final @Nullable Usage usage;

	@JsonCreator(mode = JsonCreator.Mode.PROPERTIES)
	public ResumeState(@JsonProperty("serializedConversation") List<JsonNode> serializedConversation,
			@JsonProperty("serializedStorage") Map<String, JsonNode> serializedStorage,
			@JsonProperty("child") @Nullable ResumeState child, @JsonProperty("name") String name,
			@JsonProperty("usage") @JsonDeserialize(as = DefaultUsage.class) @Nullable Usage usage) {
		this.serializedConversation = serializedConversation;
		this.serializedStorage = serializedStorage;
		this.child = child;
		this.name = name;
		this.usage = usage;
	}

	/**
	 * Create the resume state of the innermost level, which has no child.
	 * @param usage the {@link ExecutionContext#getUsage() usage} of the context of this
	 * level
	 */
	public static ResumeState forLeaf(String name, List<JsonNode> serializedConversation,
			Map<String, JsonNode> serializedStorage, @Nullable Usage usage) {
		return new ResumeState(serializedConversation, serializedStorage, null, name, usage);
	}

	/**
	 * Create the resume state of a level whose step runs a subagent or a subgraph.
	 * @param usage the {@link ExecutionContext#getUsage() usage} of the context of this
	 * level
	 */
	public static ResumeState forNonLeaf(String name, List<JsonNode> serializedConversation,
			Map<String, JsonNode> serializedStorage, ResumeState child, @Nullable Usage usage) {
		return new ResumeState(serializedConversation, serializedStorage, child, name, usage);
	}

	public List<JsonNode> getSerializedConversation() {
		return this.serializedConversation;
	}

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

	public boolean hasChild() {
		return this.child != null;
	}

	public String getName() {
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

}
