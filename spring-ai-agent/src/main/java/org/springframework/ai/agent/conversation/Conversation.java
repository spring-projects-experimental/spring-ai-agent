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
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.chat.messages.Message;
import org.springframework.util.Assert;

/**
 * The list of messages exchanged with model(s) during a run, shared by the parts of an
 * agent: its {@link ExecutionContext} and the {@link ExecutionContext#nested(String)
 * nested} contexts of its subgraphs. A subagent always has a conversation of its own,
 * derived from the parent one according to an {@link ExecutionContextPropagation}.
 * <p>
 * Updates of the main conversation of a run go through the
 * {@link ConversationInterceptor}s of the run. The {@link #fork() forked},
 * {@link #isolated() isolated} and {@link #seeded(List) seeded} conversations of
 * subagents are private and not intercepted.
 * <p>
 * Updates are serialized, so that concurrent appends are never lost, while reads never
 * block.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
public class Conversation {

	private final ExecutionPipeline pipeline;

	private final RunIdentification runIdentification;

	private final ReentrantLock lock = new ReentrantLock();

	private volatile List<Message> messages;

	/**
	 * Create the main conversation of a run, whose updates are intercepted by the
	 * {@link ConversationInterceptor}s of the given pipeline.
	 */
	public Conversation(ExecutionPipeline pipeline, RunIdentification runIdentification) {
		this(pipeline, runIdentification, List.of());
	}

	private Conversation(ExecutionPipeline pipeline, RunIdentification runIdentification, List<Message> messages) {
		this.pipeline = pipeline;
		this.runIdentification = runIdentification;
		this.messages = messages;
	}

	/**
	 * A non-intercepted copy of this conversation, whose further updates stay local.
	 */
	public Conversation fork() {
		return new Conversation(ExecutionPipeline.NONE, this.runIdentification, getMessages());
	}

	/**
	 * A new, empty and non-intercepted conversation for the same run.
	 */
	public Conversation isolated() {
		return new Conversation(ExecutionPipeline.NONE, this.runIdentification, List.of());
	}

	/**
	 * A new non-intercepted conversation for the same run, started with the given
	 * messages.
	 */
	public Conversation seeded(List<? extends Message> messages) {
		return new Conversation(ExecutionPipeline.NONE, this.runIdentification, List.copyOf(messages));
	}

	/**
	 * Append the given messages, as a single update, keeping the messages returned by the
	 * {@link ConversationInterceptor}s, which may change them.
	 * @throws IllegalStateException if invoked by an interceptor of this conversation
	 */
	public void appendMessages(List<? extends Message> messages) {
		lock();
		try {
			List<Message> oldMessages = this.messages;
			List<Message> newMessages = new ArrayList<>(oldMessages.size() + messages.size());
			newMessages.addAll(oldMessages);
			newMessages.addAll(messages);
			List<Message> result = this.pipeline
				.intercept(ConversationInterceptor.class, (old, updated, runId) -> updated)
				.proceed(oldMessages, newMessages, this.runIdentification);
			Assert.state(result != null, "The interceptors of the conversation returned no messages");
			this.messages = List.copyOf(result);
		}
		finally {
			this.lock.unlock();
		}
	}

	/**
	 * Return an immutable snapshot of the messages of this conversation.
	 */
	public List<Message> getMessages() {
		return this.messages;
	}

	/**
	 * Replace the messages of this conversation, bypassing interception. Typically used
	 * by features restoring a conversation at the start of a run.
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
	 * Acquire the update lock, failing if invoked by an interceptor of this conversation.
	 */
	private void lock() {
		Assert.state(!this.lock.isHeldByCurrentThread(),
				() -> "The conversation of run %s can not be updated by one of its interceptors"
					.formatted(this.runIdentification));
		this.lock.lock();
	}

	/**
	 * The messages of this conversation, in serializable form.
	 */
	public List<JsonNode> toSerializedForm(JsonMapper jsonMapper) {
		return this.messages.stream().<JsonNode>map(jsonMapper::valueToTree).toList();
	}

	/**
	 * Replace the messages of this conversation with the given serialized form, bypassing
	 * interception like {@link #reset(List)}.
	 */
	public void restoreFrom(JsonMapper jsonMapper, List<JsonNode> serializedForm) {
		reset(serializedForm.stream().map(node -> jsonMapper.treeToValue(node, Message.class)).toList());
	}

}
