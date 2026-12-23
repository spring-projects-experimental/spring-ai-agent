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
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.IntStream;

import org.jspecify.annotations.Nullable;
import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.AgentListener;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ExecutionContextPropagation;
import org.springframework.ai.agent.ExecutionPipeline;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.TestContexts;
import org.springframework.ai.agent.conversation.ConversationEvent.MessageEvent;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.UserMessage;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;
import static org.assertj.core.api.Assertions.assertThatIllegalArgumentException;
import static org.assertj.core.api.Assertions.assertThatIllegalStateException;
import static org.assertj.core.api.Assertions.tuple;

/**
 * @author Sebastien Deleuze
 */
class ConversationTests {

	private static final RunIdentification RUN_ID = new RunIdentification("s-1", "r-1");

	@Test
	void messagesAreAnImmutableSnapshot() {
		ExecutionContext context = TestContexts.root(RUN_ID);
		Conversation conversation = context.getConversation();
		conversation.appendMessages(context, List.of(new UserMessage("one")));
		List<Message> snapshot = conversation.getMessages();

		conversation.appendMessages(context, List.of(new UserMessage("two")));

		assertThat(snapshot).extracting(Message::getText).containsExactly("one");
		assertThat(conversation.getMessages()).extracting(Message::getText).containsExactly("one", "two");
		assertThatExceptionOfType(UnsupportedOperationException.class)
			.isThrownBy(() -> snapshot.add(new UserMessage("three")));
	}

	@Test
	void updateIsInterceptedOnce() {
		List<List<Message>> updates = new ArrayList<>();
		ExecutionContext context = ExecutionContext.root(RUN_ID, pipeline((jp, oldMessages, newMessages, runId) -> {
			updates.add(newMessages);
			return jp.proceed(oldMessages, newMessages, runId);
		}));
		Conversation conversation = context.getConversation();

		conversation.appendMessages(context, List.of(new UserMessage("one"), new UserMessage("two")));

		assertThat(updates).hasSize(1);
		assertThat(updates.get(0)).extracting(Message::getText).containsExactly("one", "two");
	}

	@Test
	void interceptorCanProceedSeveralTimes() {
		ExecutionContext context = ExecutionContext.root(RUN_ID, pipeline((jp, oldMessages, newMessages, runId) -> {
			jp.proceed(oldMessages, newMessages, runId);
			return jp.proceed(oldMessages, List.of(new UserMessage("compacted")), runId);
		}));
		Conversation conversation = context.getConversation();

		conversation.appendMessages(context, List.of(new UserMessage("one")));

		assertThat(conversation.getMessages()).extracting(Message::getText).containsExactly("compacted");
	}

	@Test
	void interceptorCanChangeTheResultAfterProceeding() {
		ExecutionContext context = ExecutionContext.root(RUN_ID, pipeline((jp, oldMessages, newMessages, runId) -> {
			List<Message> result = jp.proceed(oldMessages, newMessages, runId);
			return result.subList(result.size() - 1, result.size());
		}));
		Conversation conversation = context.getConversation();

		conversation.appendMessages(context, List.of(new UserMessage("one"), new UserMessage("two")));

		assertThat(conversation.getMessages()).extracting(Message::getText).containsExactly("two");
	}

	@Test
	void interceptorCanChangeTheNewMessagesInPlace() {
		ExecutionContext context = ExecutionContext.root(RUN_ID, pipeline((jp, oldMessages, newMessages, runId) -> {
			newMessages.removeIf(message -> "secret".equals(message.getText()));
			return jp.proceed(oldMessages, newMessages, runId);
		}));
		Conversation conversation = context.getConversation();

		conversation.appendMessages(context, List.of(new UserMessage("one"), new UserMessage("secret")));

		assertThat(conversation.getMessages()).extracting(Message::getText).containsExactly("one");
		assertThatExceptionOfType(UnsupportedOperationException.class)
			.isThrownBy(() -> conversation.getMessages().add(new UserMessage("two")));
	}

	@Test
	void concurrentUpdatesAreSerialized() throws Exception {
		AtomicInteger inProgress = new AtomicInteger();
		AtomicInteger overlaps = new AtomicInteger();
		ExecutionContext context = ExecutionContext.root(RUN_ID, pipeline((jp, oldMessages, newMessages, runId) -> {
			if (inProgress.incrementAndGet() > 1) {
				overlaps.incrementAndGet();
			}
			try {
				return jp.proceed(oldMessages, newMessages, runId);
			}
			finally {
				inProgress.decrementAndGet();
			}
		}));
		Conversation conversation = context.getConversation();
		int threads = 16;
		int perThread = 100;
		ExecutorService executor = Executors.newFixedThreadPool(threads);
		try {
			CountDownLatch start = new CountDownLatch(1);
			List<Future<?>> futures = new ArrayList<>();
			for (int t = 0; t < threads; t++) {
				int thread = t;
				futures.add(executor.submit(() -> {
					start.await();
					for (int i = 0; i < perThread; i++) {
						conversation.appendMessages(context, List.of(new UserMessage(thread + "-" + i)));
					}
					return null;
				}));
			}
			start.countDown();
			for (Future<?> future : futures) {
				future.get(10, TimeUnit.SECONDS);
			}
		}
		finally {
			executor.shutdownNow();
		}

		assertThat(overlaps).hasValue(0);
		assertThat(conversation.getMessages()).hasSize(threads * perThread);
		assertThat(conversation.getMessages()).extracting(Message::getText)
			.filteredOn(text -> text.startsWith("3-"))
			.containsExactlyElementsOf(IntStream.range(0, perThread).mapToObj(i -> "3-" + i).toList());
	}

	@Test
	void updateFromAnInterceptorFails() {
		List<ExecutionContext> holder = new ArrayList<>();
		ExecutionContext context = ExecutionContext.root(RUN_ID, pipeline((jp, oldMessages, newMessages, runId) -> {
			holder.get(0).getConversation().appendMessages(holder.get(0), List.of(new UserMessage("nested")));
			return jp.proceed(oldMessages, newMessages, runId);
		}));
		Conversation conversation = context.getConversation();
		holder.add(context);

		assertThatIllegalStateException()
			.isThrownBy(() -> conversation.appendMessages(context, List.of(new UserMessage("one"))))
			.withMessage("The conversation of run %s can not be updated by one of its interceptors", RUN_ID);
		assertThat(conversation.getMessages()).isEmpty();
	}

	@Test
	void appendPublishesOneEventPerAppendedMessage() {
		List<MessageEvent> events = new ArrayList<>();
		pipeline(null, events).withListeners(pipeline -> {
			ExecutionContext context = ExecutionContext.root(RUN_ID, pipeline);
			Conversation conversation = context.getConversation();
			conversation.appendMessages(context, List.of(new UserMessage("one"), new UserMessage("two")));
			ExecutionContext subgraph = context.nested("sub");
			subgraph.getConversation().appendMessages(subgraph, List.of(new UserMessage("three")));
			return null;
		});

		assertThat(events)
			.extracting(MessageEvent::path, event -> event.message().getText(), MessageEvent::mainConversation)
			.containsExactly(tuple("", "one", true), tuple("", "two", true), tuple("sub/", "three", true));
	}

	@Test
	void subgraphSharesMessagesAndInterception() {
		AtomicInteger interceptions = new AtomicInteger();
		ExecutionContext context = ExecutionContext.root(RUN_ID, pipeline((jp, oldMessages, newMessages, runId) -> {
			interceptions.incrementAndGet();
			return jp.proceed(oldMessages, newMessages, runId);
		}));
		Conversation conversation = context.getConversation();
		ExecutionContext subgraph = context.nested("sub");

		assertThat(subgraph.getConversation()).isSameAs(conversation);
		assertThat(conversation.getContext()).isSameAs(context);
		conversation.appendMessages(subgraph, List.of(new UserMessage("one")));
		conversation.appendMessages(context, List.of(new UserMessage("two")));

		assertThat(interceptions).hasValue(2);
		assertThat(conversation.getMessages()).extracting(Message::getText).containsExactly("one", "two");
	}

	@Test
	void subAgentConversationIsPrivateAndPublishedButNotIntercepted() {
		AtomicInteger interceptions = new AtomicInteger();
		List<MessageEvent> events = new ArrayList<>();
		ConversationInterceptor interceptor = (jp, oldMessages, newMessages, runId) -> {
			interceptions.incrementAndGet();
			return jp.proceed(oldMessages, newMessages, runId);
		};
		pipeline(interceptor, events).withListeners(pipeline -> {
			ExecutionContext context = ExecutionContext.root(RUN_ID, pipeline);
			Conversation conversation = context.getConversation();
			conversation.appendMessages(context, List.of(new UserMessage("one")));
			ExecutionContext subAgentContext = TestContexts.nested(context, "sub", ExecutionContextPropagation.FORKED);
			Conversation subAgent = subAgentContext.getConversation();

			subAgent.appendMessages(subAgentContext, List.of(new UserMessage("two")));

			assertThat(subAgent.getMessages()).extracting(Message::getText).containsExactly("one", "two");
			assertThat(conversation.getMessages()).extracting(Message::getText).containsExactly("one");
			return null;
		});

		assertThat(interceptions).hasValue(1);
		assertThat(events)
			.extracting(MessageEvent::path, event -> event.message().getText(), MessageEvent::mainConversation)
			.containsExactly(tuple("", "one", true), tuple("sub/", "two", false));
	}

	@Test
	void publishedMessagesAreTheAppendedOnesWhenCompacted() {
		List<MessageEvent> events = new ArrayList<>();
		ConversationInterceptor compaction = (jp, oldMessages, newMessages, runId) -> jp.proceed(oldMessages,
				List.of(new UserMessage("summary")), runId);
		pipeline(compaction, events).withListeners(pipeline -> {
			ExecutionContext context = ExecutionContext.root(RUN_ID, pipeline);
			Conversation conversation = context.getConversation();
			conversation.appendMessages(context, List.of(new UserMessage("one"), new UserMessage("two")));
			assertThat(conversation.getMessages()).extracting(Message::getText).containsExactly("summary");
			return null;
		});

		assertThat(events).extracting(event -> event.message().getText()).containsExactly("one", "two");
	}

	@Test
	void resetPublishesNoEvent() {
		List<MessageEvent> events = new ArrayList<>();
		pipeline(null, events).withListeners(pipeline -> {
			ExecutionContext.root(RUN_ID, pipeline).getConversation().reset(List.of(new UserMessage("one")));
			return null;
		});

		assertThat(events).isEmpty();
	}

	@Test
	void appendWithAnotherContextFails() {
		ExecutionContext context = TestContexts.root(RUN_ID);
		ExecutionContext subAgentContext = TestContexts.nested(context, "sub", ExecutionContextPropagation.FORKED);

		assertThatIllegalArgumentException()
			.isThrownBy(
					() -> context.getConversation().appendMessages(subAgentContext, List.of(new UserMessage("one"))))
			.withMessage("This is not the conversation of the context at path 'sub/' of run %s", RUN_ID);
		assertThat(context.getConversation().getMessages()).isEmpty();
	}

	private static ExecutionPipeline pipeline(ConversationInterceptor interceptor) {
		return ExecutionPipeline.builder().installInterceptor(interceptor).build();
	}

	private static ExecutionPipeline pipeline(@Nullable ConversationInterceptor interceptor,
			List<MessageEvent> events) {
		ExecutionPipeline.Builder builder = ExecutionPipeline.builder()
			.installListener(AgentListener.of(MessageEvent.class, events::add));
		if (interceptor != null) {
			builder.installInterceptor(interceptor);
		}
		return builder.build();
	}

}
