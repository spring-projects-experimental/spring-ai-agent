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

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.BiConsumer;
import java.util.function.Function;

import org.jspecify.annotations.Nullable;

import org.springframework.ai.agent.conversation.Conversation;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.SystemMessage;
import org.springframework.util.Assert;

/**
 * Immutable policy for deriving a subagent's conversation and attribute overrides.
 *
 * <p>
 * Choose {@link #DELEGATED}, {@link #FORKED}, or {@link #ISOLATED}, or use
 * {@link #builder()} for custom messages and attributes. The run identification and
 * pipeline are inherited regardless of the policy.
 *
 * <p>
 * Propagation leaves the parent unchanged until {@link #complete(ExecutionContext)
 * completion}. Inherited attribute values are shared instances. Propagation is applied
 * again on resume, before restoring the saved conversation.
 *
 * <p>
 * For a subgraph sharing its agent's conversation, see
 * {@link org.springframework.ai.agent.graph.builtins.AgentNodes#subgraph(String, org.springframework.ai.graph.Graph)
 * AgentNodes.subgraph}.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
public final class ExecutionContextPropagation {

	/**
	 * Default propagation: copy the parent messages and append the subagent's request and
	 * final answer to the parent on successful completion.
	 * <p>
	 * The request comprises messages added before the first {@link AssistantMessage},
	 * excluding system messages. The answer is the last added assistant message without
	 * tool calls. Intermediate tool exchanges remain private.
	 */
	public static final ExecutionContextPropagation DELEGATED = new ExecutionContextPropagation(
			parent -> parent.getConversation().fork(), ExecutionContextPropagation::appendExchange, Map.of());

	/**
	 * Copy the parent messages and keep subsequent messages private.
	 */
	public static final ExecutionContextPropagation FORKED = new ExecutionContextPropagation(
			parent -> parent.getConversation().fork(), null, Map.of());

	/**
	 * Start with an empty conversation and keep all messages private.
	 */
	public static final ExecutionContextPropagation ISOLATED = new ExecutionContextPropagation(
			parent -> parent.getConversation().isolated(), null, Map.of());

	private final Function<ExecutionContext, Conversation> conversation;

	private final @Nullable BiConsumer<Conversation, Conversation> completion;

	private final Map<AttributeKey<?>, Function<ExecutionContext, ?>> attributes;

	private ExecutionContextPropagation(Function<ExecutionContext, Conversation> conversation,
			@Nullable BiConsumer<Conversation, Conversation> completion,
			Map<AttributeKey<?>, Function<ExecutionContext, ?>> attributes) {
		this.conversation = conversation;
		this.completion = completion;
		this.attributes = Collections.unmodifiableMap(new LinkedHashMap<>(attributes));
	}

	/**
	 * Create a builder of a context propagation deriving the conversation like
	 * {@link #DELEGATED}, and overriding no attribute.
	 */
	public static Builder builder() {
		return new Builder(DELEGATED);
	}

	/**
	 * Create a builder initialized with this policy's conversation and attribute
	 * settings.
	 */
	public Builder mutate() {
		return new Builder(this);
	}

	/**
	 * The conversation of a context nested in {@code parent}.
	 */
	Conversation conversation(ExecutionContext parent) {
		return this.conversation.apply(parent);
	}

	/**
	 * Complete a successful run on the {@code nested} context created with this context
	 * propagation: with {@link #DELEGATED}, its exchange is appended to the conversation
	 * of the parent context. No-op for other context propagations and for a root context.
	 * Already called by {@link AgentLifecycle#nested}, so only to be called by agents
	 * that do not use it.
	 */
	public void complete(ExecutionContext nested) {
		ExecutionContext parent = nested.getParent();
		if (this.completion != null && parent != null) {
			this.completion.accept(nested.getConversation(), parent.getConversation());
		}
	}

	/**
	 * The attributes overridden by a context nested in {@code parent}.
	 */
	Map<AttributeKey<?>, Object> attributes(ExecutionContext parent) {
		Map<AttributeKey<?>, Object> resolved = new LinkedHashMap<>();
		this.attributes.forEach((key, factory) -> {
			Object value = factory.apply(parent);
			Assert.state(value != null,
					() -> "The context propagation factory of attribute " + key.name() + " returned null");
			resolved.put(key, key.type().cast(value));
		});
		return resolved;
	}

	private static void appendExchange(Conversation nested, Conversation parent) {
		List<Message> messages = nested.getMessages();
		// The parent conversation is not updated while the subagent runs
		List<Message> added = messages.subList(Math.min(parent.getMessages().size(), messages.size()), messages.size());
		for (int i = added.size() - 1; i >= 0; i--) {
			if (added.get(i) instanceof AssistantMessage answer && !answer.hasToolCalls()) {
				List<Message> exchange = new ArrayList<>();
				for (Message message : added) {
					if (message instanceof AssistantMessage) {
						break;
					}
					if (!(message instanceof SystemMessage)) {
						exchange.add(message);
					}
				}
				exchange.add(answer);
				parent.appendMessages(exchange);
				return;
			}
		}
	}

	@Override
	public String toString() {
		String conversation = (this == DELEGATED) ? "DELEGATED"
				: (this == FORKED) ? "FORKED" : (this == ISOLATED) ? "ISOLATED" : "custom";
		return "ExecutionContextPropagation[%s, attributes=%s]".formatted(conversation,
				this.attributes.keySet().stream().map(AttributeKey::name).toList());
	}

	/**
	 * Builder for {@link ExecutionContextPropagation}.
	 */
	public static final class Builder {

		private Function<ExecutionContext, Conversation> conversation;

		private @Nullable BiConsumer<Conversation, Conversation> completion;

		private final Map<AttributeKey<?>, Function<ExecutionContext, ?>> attributes;

		private Builder(ExecutionContextPropagation propagation) {
			this.conversation = propagation.conversation;
			this.completion = propagation.completion;
			this.attributes = new LinkedHashMap<>(propagation.attributes);
		}

		/**
		 * Start the conversation of the nested context with the messages returned by
		 * {@code factory}, given the parent context. Its messages are never appended to
		 * the parent conversation.
		 */
		public Builder messages(Function<ExecutionContext, List<? extends Message>> factory) {
			Assert.notNull(factory, "factory must not be null");
			this.conversation = parent -> {
				List<? extends Message> messages = factory.apply(parent);
				Assert.state(messages != null, "The context propagation messages factory returned null");
				return parent.getConversation().seeded(messages);
			};
			this.completion = null;
			return this;
		}

		/**
		 * Override an attribute with the value returned by {@code factory}, given the
		 * parent context. It takes precedence over the same attribute configured on the
		 * builder of the subagent.
		 */
		public <T> Builder attribute(AttributeKey<T> key, Function<ExecutionContext, T> factory) {
			Assert.notNull(key, "key must not be null");
			Assert.notNull(factory, "factory must not be null");
			this.attributes.put(key, factory);
			return this;
		}

		/**
		 * Override an attribute with the given value.
		 */
		public <T> Builder attributeValue(AttributeKey<T> key, T value) {
			Assert.notNull(value, "value must not be null");
			return attribute(key, parent -> value);
		}

		public ExecutionContextPropagation build() {
			return new ExecutionContextPropagation(this.conversation, this.completion, this.attributes);
		}

	}

}
