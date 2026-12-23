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

package org.springframework.ai.agent.conversation;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.locks.ReentrantLock;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ExecutionContextPropagation;
import org.springframework.ai.agent.ExecutionPipeline;
import org.springframework.ai.agent.conversation.ConversationEvent.MessageEvent;
import org.springframework.ai.chat.messages.Message;
import org.springframework.util.Assert;

/**
 * The list of messages exchanged with model(s) during a run, owned by an
 * {@link ExecutionContext} and shared with the {@link ExecutionContext#nested(String)
 * nested} contexts of its subgraphs. A subagent, like a
 * {@link org.springframework.ai.agent.ParallelExecution parallel} branch, always has a
 * conversation of its own, derived from the parent one according to an
 * {@link ExecutionContextPropagation}.
 * <p>
 * Each {@link #appendMessages(ExecutionContext, List) appended} message is published as a
 * {@link MessageEvent}, with the path of the context appending it, in the order the
 * messages are appended. Updates of the main conversation of a run, the one of its root
 * context, also go through the {@link ConversationInterceptor}s of the run, while the
 * private conversations of subagents and parallel branches are not intercepted.
 * <p>
 * Updates are serialized, so that concurrent appends are never lost, while reads never
 * block.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
public class Conversation {

	private final ReentrantLock lock = new ReentrantLock();

	private final ExecutionContext context;

	private volatile List<Message> messages;

	/**
	 * Create the conversation owned by the given context, typically by the context
	 * itself: the main conversation of the run for a root context, a private one for the
	 * context of a subagent or of a parallel branch.
	 * @param context the context owning the conversation
	 * @param initialMessages the messages the conversation starts with
	 */
	public Conversation(ExecutionContext context, List<? extends Message> initialMessages) {
		this.context = context;
		this.messages = List.copyOf(initialMessages);
	}

	/**
	 * Append the given messages, as a single update, keeping the messages returned by the
	 * {@link ConversationInterceptor}s of the main conversation, which may change them,
	 * then publish a {@link MessageEvent} for each of the given messages, through the
	 * pipeline of the context owning this conversation and with the path of the given
	 * context.
	 * @param appendingContext the context appending the messages, the one owning this
	 * conversation or one of its subgraphs
	 * @param messages the messages to append
	 * @throws IllegalArgumentException if this is not the conversation of the given
	 * context
	 * @throws IllegalStateException if invoked by an interceptor of this conversation
	 */
	public void appendMessages(ExecutionContext appendingContext, List<? extends Message> messages) {
		Assert.isTrue(appendingContext.getConversation() == this,
				() -> "This is not the conversation of the context at path '%s' of run %s"
					.formatted(appendingContext.getPath(), appendingContext.getRunId()));
		List<Message> appended = List.copyOf(messages);
		boolean mainConversation = (this.context.getParent() == null);
		ExecutionPipeline pipeline = this.context.getPipeline();
		lock();
		try {
			List<Message> oldMessages = this.messages;
			List<Message> newMessages = new ArrayList<>(oldMessages.size() + appended.size());
			newMessages.addAll(oldMessages);
			newMessages.addAll(appended);
			List<Message> result = (mainConversation
					? pipeline.intercept(ConversationInterceptor.class, (old, updated, runId) -> updated)
						.proceed(oldMessages, newMessages, this.context.getRunId())
					: newMessages);
			Assert.state(result != null, "The interceptors of the conversation returned no messages");
			this.messages = List.copyOf(result);
			// Still holding the lock, so that events are published in the append order
			for (Message message : appended) {
				pipeline.publish(new MessageEvent(appendingContext.getPath(), message, mainConversation));
			}
		}
		finally {
			this.lock.unlock();
		}
	}

	/**
	 * Return the context owning this conversation.
	 */
	public ExecutionContext getContext() {
		return this.context;
	}

	/**
	 * Return an immutable snapshot of the messages of this conversation.
	 */
	public List<Message> getMessages() {
		return this.messages;
	}

	/**
	 * Replace the messages of this conversation, bypassing interception and publishing no
	 * event. Typically used by features restoring a conversation at the start of a run.
	 * @throws IllegalStateException if invoked by an interceptor of this conversation
	 */
	public void reset(List<Message> messages) {
		List<Message> copy = List.copyOf(messages);
		// no interception!
		lock();
		try {
			this.messages = copy;
		}
		finally {
			this.lock.unlock();
		}
	}

	/**
	 * The messages of this conversation, in serializable form.
	 */
	public List<JsonNode> toSerializedForm(JsonMapper jsonMapper) {
		return this.messages.stream().<JsonNode>map(jsonMapper::valueToTree).toList();
	}

	/**
	 * Replace the messages of this conversation with the given serialized form, bypassing
	 * interception and publishing no event, like {@link #reset(List)}.
	 */
	public void restoreFrom(JsonMapper jsonMapper, List<JsonNode> serializedForm) {
		reset(serializedForm.stream().map(node -> jsonMapper.treeToValue(node, Message.class)).toList());
	}

	/**
	 * Acquire the update lock, failing if invoked by an interceptor of this conversation.
	 */
	private void lock() {
		Assert.state(!this.lock.isHeldByCurrentThread(),
				() -> "The conversation of run %s can not be updated by one of its interceptors"
					.formatted(this.context.getRunId()));
		this.lock.lock();
	}

}
