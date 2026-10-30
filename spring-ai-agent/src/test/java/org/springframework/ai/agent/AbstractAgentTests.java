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
import java.util.List;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;

import io.spring.streamsource.Source;
import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.AgentLifecycleEvent.AgentCompletedEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentInterruptedEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentStartedEvent;
import org.springframework.ai.agent.RunEvent.RunCompletedEvent;
import org.springframework.ai.agent.RunEvent.RunInterruptedEvent;
import org.springframework.ai.agent.RunEvent.RunStartedEvent;
import org.springframework.ai.agent.conversation.ConversationEvent.MessageEvent;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.core.ParameterizedTypeReference;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;
import static org.assertj.core.api.Assertions.assertThatIllegalStateException;

/**
 * Tests for {@link AbstractAgent} and {@link AbstractAgentBuilder}.
 *
 * @author Sebastien Deleuze
 */
class AbstractAgentTests {

	static final AttributeKey<String> TENANT = AttributeKey.of("tenant", String.class);

	static final ParameterizedTypeReference<String> STRING = ParameterizedTypeReference.forType(String.class);

	@Test
	void nameAndDescription() {
		EchoAgent agent = EchoAgent.builder().name("echo").description("Echoes its input").build();

		assertThat(agent.getName()).isEqualTo("echo");
		assertThat(agent.getDescription()).isEqualTo("Echoes its input");
		assertThat(agent.getInputType()).isEqualTo(STRING);
		assertThat(agent.getOutputType()).isEqualTo(STRING);
	}

	@Test
	void agentWithoutBuilder() throws Exception {
		Agent<String, Integer> agent = new AbstractAgent<>("length", null, STRING,
				ParameterizedTypeReference.forType(Integer.class), Map.of(), ExecutionPipeline.NONE) {

			@Override
			protected Integer execute(String input, ExecutionContext context) {
				return input.length();
			}

		};

		assertThat(agent.getName()).isEqualTo("length");
		assertThat(agent.getDescription()).isNull();
		assertThat(agent.result("hello").output()).isEqualTo(5);
		try (AgentRun<String, Integer> run = agent.run("hello")) {
			assertThat(run.output()).isEqualTo(5);
		}
		ExecutionContext parent = ExecutionContext.root(RunIdentification.random(), ExecutionPipeline.NONE);
		assertThat(agent.nestedResult("hello", parent, "length").output()).isEqualTo(5);
	}

	@Test
	void result() {
		EchoAgent agent = EchoAgent.builder().attribute(TENANT, context -> "acme").build();

		AgentRunResult<String> result = agent.result("hello", RunIdentification.random());

		assertThat(result.output()).isEqualTo("acme: hello");
		assertThat(result.messages()).map(Message::getText).containsExactly("hello", "acme: hello");
	}

	@Test
	void runHooksAndListeners() {
		List<String> calls = new CopyOnWriteArrayList<>();
		List<AgentEvent> events = new CopyOnWriteArrayList<>();
		EchoAgent agent = EchoAgent.builder().hook(new RunHook() {

			@Override
			public void onRunStart(ExecutionContext context) {
				calls.add("onRunStart");
			}

			@Override
			public void onRunCompletion(Object output, ExecutionContext context) {
				calls.add("onRunCompletion " + output);
			}

		}).listener(AgentListener.of(AgentEvent.class, events::add)).build();

		assertThat(agent.result("hello").output()).isEqualTo("hello");
		assertThat(calls).containsExactly("onRunStart", "onRunCompletion hello");
		assertThat(events).map(AbstractAgentTests::describe)
			.containsExactly("RunStarted", "AgentStarted", "Message USER", "Message ASSISTANT", "AgentCompleted hello",
					"RunCompleted hello");
	}

	@Test
	void run() throws Exception {
		EchoAgent agent = EchoAgent.builder().build();

		List<AgentEvent> events;
		try (AgentRun<String, String> run = agent.run("hello", RunIdentification.random(), true)) {
			events = drain(run.events());
		}

		assertThat(events).map(AbstractAgentTests::describe)
			.containsExactly("RunStarted", "AgentStarted", "Message USER", "Message ASSISTANT streaming",
					"AgentCompleted hello", "RunCompleted hello");
	}

	@Test
	void nestedResult() {
		EchoAgent agent = EchoAgent.builder().attribute(TENANT, context -> "acme").build();
		ExecutionContext parent = ExecutionContext.root(RunIdentification.random(), ExecutionPipeline.NONE);

		AgentRunResult<String> result = agent.nestedResult("hello", parent, "echo",
				ExecutionContextPropagation.DELEGATED);

		assertThat(result.runId()).isEqualTo(parent.getRunId());
		assertThat(result.output()).isEqualTo("acme: hello");
		assertThat(result.messages()).map(Message::getText).containsExactly("hello", "acme: hello");
		assertThat(parent.getConversation().getMessages()).map(Message::getText)
			.containsExactly("hello", "acme: hello");
		assertThat(parent.getAttribute(TENANT)).isNull();
	}

	@Test
	void nestedResultMessagesDependOnPropagation() {
		EchoAgent agent = EchoAgent.builder().build();
		ExecutionContext parent = ExecutionContext.root(RunIdentification.random(), ExecutionPipeline.NONE);
		parent.getConversation().appendMessages(List.of(new UserMessage("earlier")));

		AgentRunResult<String> forked = agent.nestedResult("hello", parent, "forked",
				ExecutionContextPropagation.FORKED);
		AgentRunResult<String> isolated = agent.nestedResult("hello", parent, "isolated",
				ExecutionContextPropagation.ISOLATED);

		assertThat(forked.messages()).map(Message::getText).containsExactly("earlier", "hello", "hello");
		assertThat(isolated.messages()).map(Message::getText).containsExactly("hello", "hello");
		assertThat(parent.getConversation().getMessages()).map(Message::getText).containsExactly("earlier");
	}

	@Test
	void nestedResultPublishesAgentLifecycleEvents() {
		List<AgentEvent> events = new CopyOnWriteArrayList<>();
		EchoAgent agent = EchoAgent.builder().listener(AgentListener.of(AgentEvent.class, events::add)).build();
		ExecutionContext parent = ExecutionContext.root(RunIdentification.random(), ExecutionPipeline.NONE);

		agent.nestedResult("hello", parent, "echo");

		assertThat(events).map(AbstractAgentTests::describe)
			.containsExactly("AgentStarted echo/", "Message USER", "Message ASSISTANT", "AgentCompleted echo/ hello");
	}

	@Test
	void resumeResult() {
		EchoAgent agent = EchoAgent.builder().askConfirmation().enable(new InMemoryResumeFeature()).build();
		RunIdentification runId = RunIdentification.random();

		assertThatExceptionOfType(InteractionRequiredException.class).isThrownBy(() -> agent.result("hello", runId))
			.satisfies(ex -> assertThat(ex.getPayload()).isEqualTo("Confirm?"));
		assertThat(agent.resumeResult(runId, "yes").output()).isEqualTo("hello (yes)");
	}

	@Test
	void resumeResultWithoutResumeHookFails() {
		EchoAgent agent = EchoAgent.builder().askConfirmation().build();
		RunIdentification runId = RunIdentification.random();

		assertThatExceptionOfType(InteractionRequiredException.class).isThrownBy(() -> agent.result("hello", runId));
		assertThatIllegalStateException().isThrownBy(() -> agent.resumeResult(runId, "yes"))
			.withMessageContaining("CheckpointerFeature");
	}

	@Test
	void resumeResultOfAnUnknownRunFails() {
		EchoAgent agent = EchoAgent.builder().askConfirmation().enable(new InMemoryResumeFeature()).build();

		assertThatIllegalStateException().isThrownBy(() -> agent.resumeResult(RunIdentification.random(), "yes"))
			.withMessageContaining("no interruption to resume");
	}

	@Test
	void resumeResultOfACompletedRunFails() {
		EchoAgent agent = EchoAgent.builder().askConfirmation().enable(new InMemoryResumeFeature()).build();
		RunIdentification runId = RunIdentification.random();

		assertThatExceptionOfType(InteractionRequiredException.class).isThrownBy(() -> agent.result("hello", runId));
		assertThat(agent.resumeResult(runId, "yes").output()).isEqualTo("hello (yes)");
		assertThatIllegalStateException().isThrownBy(() -> agent.resumeResult(runId, "yes"))
			.withMessageContaining("no interruption to resume");
	}

	@Test
	void resumeRunWithoutResumeHookFails() throws Exception {
		EchoAgent agent = EchoAgent.builder().askConfirmation().build();

		try (AgentRun<String, String> run = agent.run("hello", RunIdentification.random(), false)) {
			drain(run.events());
			assertThatIllegalStateException().isThrownBy(() -> run.resume("yes"))
				.withMessageContaining("CheckpointerFeature");
		}
	}

	@Test
	void resumeRun() throws Exception {
		EchoAgent agent = EchoAgent.builder().askConfirmation().enable(new InMemoryResumeFeature()).build();

		List<AgentEvent> events = new ArrayList<>();
		try (AgentRun<String, String> run = agent.run("hello", RunIdentification.random(), false)) {
			drainInto(run.events(), events);
			try (AgentRun<String, String> resumed = run.resume("yes")) {
				drainInto(resumed.events(), events);
			}
		}

		assertThat(events).map(AbstractAgentTests::describe)
			.containsExactly("RunStarted", "AgentStarted", "Message USER", "AgentInterrupted", "RunInterrupted",
					"RunStarted", "AgentStarted", "Message USER", "Message ASSISTANT", "AgentCompleted hello (yes)",
					"RunCompleted hello (yes)");
	}

	@Test
	void builderCopyIsIndependent() {
		EchoAgent.Builder base = EchoAgent.builder().name("base").attribute(TENANT, context -> "acme");
		EchoAgent.Builder copy = new EchoAgent.Builder(base).name("copy")
			.attribute(TENANT, context -> "other")
			.listener(AgentListener.of(AgentEvent.class, event -> {
			}));

		assertThat(base.build().result("hello").output()).isEqualTo("acme: hello");
		assertThat(copy.build().result("hello").output()).isEqualTo("other: hello");
		assertThat(base.getName()).isEqualTo("base");
		assertThat(base.buildPipeline()).isSameAs(ExecutionPipeline.NONE);
	}

	private static <T> List<T> drain(Source<T> source) throws Exception {
		List<T> items = new ArrayList<>();
		drainInto(source, items);
		return items;
	}

	private static <T> void drainInto(Source<T> source, List<T> items) throws Exception {
		try (source) {
			while (source.receiveNext()) {
				items.add(source.next());
			}
		}
	}

	private static String describe(AgentEvent event) {
		if (event instanceof RunStartedEvent) {
			return "RunStarted";
		}
		if (event instanceof RunCompletedEvent e) {
			return "RunCompleted " + e.output();
		}
		if (event instanceof RunInterruptedEvent) {
			return "RunInterrupted";
		}
		if (event instanceof AgentStartedEvent e) {
			return "AgentStarted" + (e.isNested() ? " " + e.path() : "");
		}
		if (event instanceof AgentCompletedEvent e) {
			return "AgentCompleted " + (e.isNested() ? e.path() + " " : "") + e.output();
		}
		if (event instanceof AgentInterruptedEvent) {
			return "AgentInterrupted";
		}
		if (event instanceof MessageEvent e) {
			return "Message " + e.message().getMessageType()
					+ (e.message().getMetadata().containsKey("streaming") ? " streaming" : "");
		}
		return event.getClass().getSimpleName();
	}

	/**
	 * A minimal agent answering with its input, prefixed with the {@link #TENANT} if any,
	 * optionally asking for a confirmation first.
	 */
	static final class EchoAgent extends AbstractAgent<String, String> {

		private final boolean askConfirmation;

		private EchoAgent(Builder builder) {
			super(builder, STRING, STRING);
			this.askConfirmation = builder.askConfirmation;
		}

		static Builder builder() {
			return new Builder();
		}

		@Override
		protected String execute(String input, ExecutionContext context) {
			UserMessage request = new UserMessage(input);
			context.getConversation().appendMessages(List.of(request));
			context.getPipeline().publish(new MessageEvent(context.getPath(), request));
			String answer = input;
			if (this.askConfirmation) {
				String confirmation = context.consumeResumeValue(STRING);
				if (confirmation == null) {
					throw new InteractionRequiredException("Confirm?", context.getRunId(), context.getPath());
				}
				answer += " (" + confirmation + ")";
			}
			String tenant = context.getAttribute(TENANT);
			if (tenant != null) {
				answer = tenant + ": " + answer;
			}
			AssistantMessage reply = AssistantMessage.builder()
				.content(answer)
				.properties(context.isStreaming() ? Map.of("streaming", true) : Map.of())
				.build();
			context.getConversation().appendMessages(List.of(reply));
			context.getPipeline().publish(new MessageEvent(context.getPath(), reply));
			return answer;
		}

		static final class Builder extends AbstractAgentBuilder<Builder> {

			private boolean askConfirmation;

			Builder() {
			}

			Builder(Builder other) {
				super(other);
				this.askConfirmation = other.askConfirmation;
			}

			Builder askConfirmation() {
				this.askConfirmation = true;
				return this;
			}

			EchoAgent build() {
				return new EchoAgent(this);
			}

		}

	}

}
