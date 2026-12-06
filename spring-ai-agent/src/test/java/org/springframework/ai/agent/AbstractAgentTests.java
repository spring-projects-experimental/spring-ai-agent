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
import java.util.concurrent.atomic.AtomicBoolean;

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
				ParameterizedTypeReference.forType(Integer.class), Map.of(), TestContexts.EMPTY_PIPELINE) {

			@Override
			protected Integer execute(String input, ExecutionContext context) {
				return input.length();
			}

		};

		assertThat(agent.getName()).isEqualTo("length");
		assertThat(agent.getDescription()).isNull();
		assertThat(agent.result("hello").output()).isEqualTo(5);
		try (AgentRun<Integer> run = agent.run("hello")) {
			assertThat(run.output()).isEqualTo(5);
		}
		ExecutionContext parent = TestContexts.root();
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
		try (AgentRun<String> run = agent.run("hello", RunIdentification.random(), true)) {
			events = drain(run.events());
		}

		assertThat(events).map(AbstractAgentTests::describe)
			.containsExactly("RunStarted", "AgentStarted", "Message USER", "Message ASSISTANT streaming",
					"AgentCompleted hello", "RunCompleted hello");
	}

	@Test
	void nestedResult() {
		EchoAgent agent = EchoAgent.builder().attribute(TENANT, context -> "acme").build();
		ExecutionContext parent = TestContexts.root();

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
		ExecutionContext parent = TestContexts.root();
		parent.getConversation().appendMessages(parent, List.of(new UserMessage("earlier")));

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
		ExecutionContext parent = TestContexts.root();

		agent.nestedResult("hello", parent, "echo");

		assertThat(events).map(AbstractAgentTests::describe)
			.containsExactly("AgentStarted echo/", "Message USER", "Message ASSISTANT", "AgentCompleted echo/ hello");
	}

	@Test
	void resumeNestedResultWithoutResumeStateFails() {
		Agent<String, String> agent = confirmingAgent(new ArrayList<>());

		assertThatIllegalStateException()
			.isThrownBy(() -> agent.resumeNestedResult(TestContexts.root(), "confirm", "yes"))
			.withMessageContaining("has no resume state to resume 'confirm' from");
	}

	@Test
	void resumeResultWithoutResumabilityFails() {
		EchoAgent agent = EchoAgent.builder().askConfirmation().build();
		RunIdentification runId = RunIdentification.random();

		assertThatExceptionOfType(InteractionRequiredException.class).isThrownBy(() -> agent.result("hello", runId));
		assertThatIllegalStateException().isThrownBy(() -> agent.resumeResult(runId, "yes"))
			.withMessageContaining("resumability");
	}

	@Test
	void resumeRunTwice() throws Exception {
		List<String> calls = new CopyOnWriteArrayList<>();
		AtomicBoolean interrupted = new AtomicBoolean();
		ExecutionPipeline pipeline = ExecutionPipeline.builder().installHook(new RunHook() {

			@Override
			public void onRunStart(ExecutionContext context) {
				if (interrupted.getAndSet(false)) {
					context.setResumeState(ResumeState.forLeaf("step", List.of(), Map.of(), null));
				}
			}

			@Override
			public void onRunInterruption(InteractionRequiredException interruption, ExecutionContext context) {
				interrupted.set(true);
			}

		}).resumable().build();
		Agent<String, String> agent = new AbstractAgent<>("confirm", null, STRING, STRING, Map.of(), pipeline) {

			@Override
			protected String execute(String input, ExecutionContext context) {
				calls.add("execute " + input + " " + context.isModelStreaming());
				throw new InteractionRequiredException("Confirm?", context.getRunId(), context.getPath());
			}

			@Override
			protected String resume(ExecutionContext context) {
				String value = context.consumeResumeValue(STRING);
				calls.add("resume " + value + " " + context.isModelStreaming());
				if (calls.size() < 3) {
					throw new InteractionRequiredException("Confirm again?", context.getRunId(), context.getPath());
				}
				return value;
			}

		};

		try (AgentRun<String> run = agent.run("hello", RunIdentification.random(), true)) {
			drain(run.events());
			try (AgentRun<String> first = agent.resumeRun(run.getRunId(), "yes")) {
				drain(first.events());
				try (AgentRun<String> second = agent.resumeRun(run.getRunId(), "sure")) {
					assertThat(second.output()).isEqualTo("sure");
					assertThat(second.getRunId()).isEqualTo(run.getRunId());
					assertThat(second.isModelStreaming()).isTrue();
				}
			}
		}
		assertThat(calls).containsExactly("execute hello true", "resume yes true", "resume sure true");
	}

	@Test
	void resumeRunWithoutResumabilityFails() {
		EchoAgent agent = EchoAgent.builder().askConfirmation().build();

		assertThatIllegalStateException().isThrownBy(() -> agent.resumeRun(RunIdentification.random(), "yes"))
			.withMessageContaining("resumability");
	}

	@Test
	void resumeRunWithoutPriorRun() throws Exception {
		List<String> calls = new CopyOnWriteArrayList<>();
		ExecutionPipeline pipeline = ExecutionPipeline.builder().installHook(new RunHook() {

			@Override
			public void onRunStart(ExecutionContext context) {
				context.setResumeState(ResumeState.forLeaf("step", List.of(), Map.of(), null));
			}

		}).resumable().build();
		Agent<String, String> agent = new AbstractAgent<>("confirm", null, STRING, STRING, Map.of(), pipeline) {

			@Override
			protected String execute(String input, ExecutionContext context) {
				throw new IllegalStateException("Not expected");
			}

			@Override
			protected String resume(ExecutionContext context) {
				String value = context.consumeResumeValue(STRING);
				calls.add("resume " + value + " " + context.isModelStreaming());
				if (calls.size() < 2) {
					throw new InteractionRequiredException("Confirm again?", context.getRunId(), context.getPath());
				}
				return value;
			}

		};
		RunIdentification runId = RunIdentification.random();

		try (AgentRun<String> run = agent.resumeRun(runId, "yes")) {
			List<AgentEvent> events = drain(run.events());
			assertThat(events).last().isInstanceOf(RunInterruptedEvent.class);
			assertThat(run.getRunId()).isEqualTo(runId);
			assertThat(run.isModelStreaming()).isTrue();
			try (AgentRun<String> resumed = agent.resumeRun(runId, "sure")) {
				assertThat(resumed.output()).isEqualTo("sure");
				assertThat(resumed.getRunId()).isEqualTo(runId);
				assertThat(resumed.isModelStreaming()).isTrue();
			}
		}
		try (AgentRun<String> run = agent.resumeRun(runId, "ok", false)) {
			assertThat(run.output()).isEqualTo("ok");
			assertThat(run.isModelStreaming()).isFalse();
		}
		assertThat(calls).containsExactly("resume yes true", "resume sure true", "resume ok false");
	}

	@Test
	void resumeResultOfAnAgentThatCannotResumeFails() {
		EchoAgent agent = EchoAgent.builder().askConfirmation().enable(new Feature() {

			@Override
			public void install(ExecutionPipeline.Builder pipeline) {
				pipeline.installHook(new RunHook() {

					@Override
					public void onRunStart(ExecutionContext context) {
						context.setResumeState(ResumeState.forLeaf("step", List.of(), Map.of(), null));
					}

				});
				pipeline.resumable();
			}

		}).build();

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.resumeResult(RunIdentification.random(), "yes"))
			.havingCause()
			.isInstanceOf(IllegalStateException.class)
			.withMessageContaining("cannot resume");
	}

	@Test
	void runHooksKnowWhetherRunIsResumption() {
		List<Boolean> resumptionFlags = new CopyOnWriteArrayList<>();
		EchoAgent agent = EchoAgent.builder().enable(new Feature() {

			@Override
			public void install(ExecutionPipeline.Builder pipeline) {
				pipeline.installHook(new RunHook() {

					@Override
					public void onRunStart(ExecutionContext context) {
						// Known before the resume state and the resume value are set
						resumptionFlags.add(context.isResumption());
					}

				});
				pipeline.resumable();
			}

		}).build();

		agent.result("hello", RunIdentification.random());
		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.resumeResult(RunIdentification.random(), "yes"))
			.havingCause()
			.withMessageContaining("nothing to resume");

		assertThat(resumptionFlags).containsExactly(false, true);
	}

	@Test
	void resumeResultWithNothingToResumeFails() {
		List<AgentEvent> events = new CopyOnWriteArrayList<>();
		EchoAgent agent = EchoAgent.builder().askConfirmation().enable(new Feature() {

			@Override
			public void install(ExecutionPipeline.Builder pipeline) {
				pipeline.installListener(AgentListener.of(AgentEvent.class, events::add));
				pipeline.resumable();
			}

		}).build();

		assertThatExceptionOfType(RunException.class)
			.isThrownBy(() -> agent.resumeResult(RunIdentification.random(), "yes"))
			.havingCause()
			.isInstanceOf(IllegalStateException.class)
			.withMessageContaining("nothing to resume");
		assertThat(events).map(AbstractAgentTests::describe).containsExactly("RunFailedEvent");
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
		// No listener, so publishable without being bound to a run
		base.buildPipeline().assertPublishable();
	}

	private static <T> List<T> drain(Source<T> source) throws Exception {
		List<T> items = new ArrayList<>();
		drainInto(source, items);
		return items;
	}

	/**
	 * An agent whose execution asks for a confirmation, that it appends to its reply when
	 * resumed.
	 */
	private static Agent<String, String> confirmingAgent(List<AgentEvent> events) {
		ExecutionPipeline pipeline = ExecutionPipeline.builder()
			.installListener(AgentListener.of(AgentEvent.class, events::add))
			.build();
		return new AbstractAgent<>("confirm", null, STRING, STRING, Map.of(), pipeline) {

			@Override
			protected String execute(String input, ExecutionContext context) {
				throw new IllegalStateException("Not expected");
			}

			@Override
			protected String resume(ExecutionContext context) {
				assertThat(context.restoreResumeState(ResumeState.class)).isNotNull();
				String reply = "hello (" + context.consumeResumeValue(STRING) + ")";
				context.getConversation().appendMessages(context, List.of(new AssistantMessage(reply)));
				return reply;
			}

		};
	}

	/**
	 * A root context whose agent resumes from the step running the subagent of the given
	 * name, interrupted after its conversation started.
	 */
	private static ExecutionContext parentResumingFrom(String name) {
		ExecutionContext interrupted = TestContexts.root();
		interrupted.getConversation().appendMessages(interrupted, List.of(new UserMessage("hello")));
		ResumeState subagentState = ResumeState.forLeaf("step",
				interrupted.getConversation().toSerializedForm(interrupted.getJsonMapper()), Map.of(), null);
		ExecutionContext parent = TestContexts.root();
		parent.setResumeState(ResumeState.forNonLeaf(name, List.of(), Map.of(), subagentState, null,
				parent.getJsonMapper().nullNode()));
		assertThat(parent.restoreResumeState(ResumeState.class)).isNotNull();
		return parent;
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
			return "AgentStarted" + (e.path().isEmpty() ? "" : " " + e.path());
		}
		if (event instanceof AgentCompletedEvent e) {
			return "AgentCompleted " + (e.path().isEmpty() ? "" : e.path() + " ") + e.output();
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
			context.getConversation().appendMessages(context, List.of(request));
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
				.properties(context.isModelStreaming() ? Map.of("streaming", true) : Map.of())
				.build();
			context.getConversation().appendMessages(context, List.of(reply));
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
