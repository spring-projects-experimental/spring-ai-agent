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

import java.io.UncheckedIOException;
import java.net.SocketTimeoutException;
import java.util.List;
import java.util.concurrent.CancellationException;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.function.Function;

import io.spring.streamsource.Sink;
import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.AgentLifecycleEvent.AgentCompletedEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentStartedEvent;
import org.springframework.ai.agent.RunEvent.RunCompletedEvent;
import org.springframework.ai.agent.RunEvent.RunStartedEvent;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.catchThrowable;

/**
 * Tests for {@link AgentLifecycle} and the {@link AgentLifecycleHook agent lifecycle
 * hooks} and {@link AgentLifecycleEvent events} of subagents.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class AgentLifecycleTests {

	private final List<String> log = new CopyOnWriteArrayList<>();

	@Test
	void hooksOfTheParentAgentsAreInvokedBeforeTheOnesOfTheNestedAgent() {
		Agent<String, String> inner = GraphAgent.builder(graph(echo("work"))).hook(new RecordingHook("inner")).build();
		Agent<String, String> outer = GraphAgent.builder(graph(AgentNodes.subAgent("inner", inner)))
			.hook(new RecordingHook("outer"))
			.build();

		assertThat(outer.result("Hi").output()).isEqualTo("Hi");
		assertThat(this.log).containsExactly("outer:onAgentStart@", "outer:onAgentStart@inner/",
				"inner:onAgentStart@inner/", "outer:onAgentCompletion:Hi@inner/", "inner:onAgentCompletion:Hi@inner/",
				"outer:onAgentCompletion:Hi@");
	}

	@Test
	void nestedAgentPublishesItsLifecycleEventsWithItsPathButNoRunEvents() {
		List<AgentEvent> outerEvents = new CopyOnWriteArrayList<>();
		List<AgentEvent> innerEvents = new CopyOnWriteArrayList<>();
		Agent<String, String> inner = GraphAgent.builder(graph(echo("work")))
			.listener(AgentListener.of(AgentEvent.class, innerEvents::add))
			.build();
		Agent<String, String> outer = GraphAgent.builder(graph(AgentNodes.subAgent("inner", inner)))
			.listener(AgentListener.of(AgentEvent.class, outerEvents::add))
			.build();

		assertThat(outer.result("Hi").output()).isEqualTo("Hi");
		assertThat(outerEvents).filteredOn(event -> event instanceof RunEvent || event instanceof AgentLifecycleEvent)
			.map(AgentLifecycleTests::describe)
			.containsExactly("RunStartedEvent@", "AgentStartedEvent@", "AgentStartedEvent@inner/",
					"AgentCompletedEvent@inner/", "AgentCompletedEvent@", "RunCompletedEvent@");
		assertThat(innerEvents).filteredOn(event -> event instanceof RunEvent || event instanceof AgentLifecycleEvent)
			.map(AgentLifecycleTests::describe)
			.containsExactly("AgentStartedEvent@inner/", "AgentCompletedEvent@inner/");
		assertThat(innerEvents).filteredOn(AgentLifecycleEvent.class::isInstance)
			.allSatisfy(event -> assertThat(((AgentLifecycleEvent) event).path()).isNotEmpty())
			.contains(new AgentStartedEvent("inner/", "Hi"), new AgentCompletedEvent("inner/", "Hi"));
		assertThat(outerEvents).filteredOn(AgentStartedEvent.class::isInstance)
			.first()
			.satisfies(event -> assertThat(((AgentStartedEvent) event).path()).isEmpty());
		assertThat(outerEvents).first().isInstanceOf(RunStartedEvent.class);
		assertThat(outerEvents).last().isInstanceOf(RunCompletedEvent.class);
	}

	@Test
	void hookCanOnlyHandleSubAgents() {
		Agent<String, String> inner = GraphAgent.builder(graph(echo("work"))).build();
		Graph<String, String> part = graph(AgentNodes.subAgent("inner", inner));
		AgentLifecycleHook subAgentsOnly = new AgentLifecycleHook() {

			@Override
			public void onAgentStart(ExecutionContext context) {
				if (context.getParent() != null) {
					AgentLifecycleTests.this.log.add("subagent:" + context.getPath());
				}
			}

		};
		Agent<String, String> outer = GraphAgent.builder(graph(AgentNodes.subgraph("part", part)))
			.hook(subAgentsOnly)
			.build();

		assertThat(outer.result("Hi").output()).isEqualTo("Hi");
		// The subgraph is part of the outer agent, not a subagent
		assertThat(this.log).containsExactly("subagent:part/inner/");
	}

	@Test
	void onlyTheContextsOfSubAgentsHaveTheirOwnConversation() {
		ExecutionContext root = TestContexts.root();
		ExecutionContext subgraph = root.nested("part");
		ExecutionContext subAgent = TestContexts.nested(subgraph, "inner", ExecutionContextPropagation.DELEGATED);
		ExecutionContext subAgentSubgraph = subAgent.nested("part");

		subgraph.getConversation().appendMessages(subgraph, List.of(new UserMessage("outer")));
		subAgentSubgraph.getConversation().appendMessages(subAgentSubgraph, List.of(new UserMessage("inner")));

		assertThat(root.getParent()).isNull();
		assertThat(subgraph.getParent()).isSameAs(root);
		assertThat(root.getConversation().getMessages()).extracting(Message::getText).containsExactly("outer");
		assertThat(subAgent.getParent()).isSameAs(subgraph);
		assertThat(subAgent.getConversation().getMessages()).extracting(Message::getText).containsExactly("inner");
		assertThat(subAgentSubgraph.getParent()).isSameAs(subAgent);
		assertThat(subAgentSubgraph.getPath()).isEqualTo("part/inner/part/");
	}

	@Test
	void nestedInvocationOrder() {
		ExecutionContext root = root();

		String output = AgentLifecycle
			.nested(pipeline(new RecordingHook("inner")), ExecutionContextPropagation.FORKED, pipeline -> {
				this.log.add("create");
				return ExecutionContext.nested(root, pipeline, "inner", ExecutionContextPropagation.FORKED);
			}, "Hi", context -> {
				this.log.add("body");
				return "done";
			})
			.output();

		assertThat(output).isEqualTo("done");
		assertThat(this.log).containsExactly("create", "outer:onAgentStart@inner/", "inner:onAgentStart@inner/",
				"AgentStartedEvent@inner/", "body", "outer:onAgentCompletion:done@inner/",
				"inner:onAgentCompletion:done@inner/", "AgentCompletedEvent@inner/");
	}

	@Test
	void propagationIsCompletedBeforeTheCompletionHooks() {
		ExecutionContext root = root();
		AgentLifecycleHook hook = new AgentLifecycleHook() {

			@Override
			public void onAgentCompletion(Object output, ExecutionContext context) {
				AgentLifecycleTests.this.log.add("parent messages: " + root.getConversation().getMessages().size());
			}

		};

		nested(root, hook, ExecutionContextPropagation.DELEGATED, context -> {
			context.getConversation()
				.appendMessages(context,
						List.of(new UserMessage("Hi"), AssistantMessage.builder().content("Hello").build()));
			return "Hello";
		});

		assertThat(this.log).contains("parent messages: 2");
	}

	@Test
	void factoryMustCreateTheContextOfASubAgent() {
		ExecutionContext root = root();

		Throwable thrown = catchThrowable(() -> AgentLifecycle.nested(TestContexts.EMPTY_PIPELINE,
				ExecutionContextPropagation.FORKED, pipeline -> root.nested("part"), "Hi", context -> "done"));

		assertThat(thrown).isInstanceOf(IllegalStateException.class);
		assertThat(this.log).isEmpty();
	}

	@Test
	void runHooksOfASubAgentAreRejected() {
		RunHook runHook = new RunHook() {
		};
		List<String> created = new CopyOnWriteArrayList<>();

		Throwable thrown = catchThrowable(
				() -> AgentLifecycle.nested(pipeline(runHook), ExecutionContextPropagation.FORKED, pipeline -> {
					created.add("context");
					return ExecutionContext.nested(root(), pipeline, "inner", ExecutionContextPropagation.FORKED);
				}, "Hi", context -> "done"));

		assertThat(thrown).isInstanceOf(IllegalStateException.class).hasMessageContaining("Run hooks are only invoked");
		assertThat(created).isEmpty();
		assertThat(this.log).isEmpty();
	}

	@Test
	void failureOfTheFactoryPropagatesWithoutHooksNorEvents() {
		IllegalStateException failure = new IllegalStateException("factory");

		Throwable thrown = catchThrowable(() -> AgentLifecycle.nested(pipeline(new RecordingHook("inner")),
				ExecutionContextPropagation.FORKED, pipeline -> {
					throw failure;
				}, "Hi", context -> "done"));

		assertThat(thrown).isSameAs(failure);
		assertThat(this.log).isEmpty();
	}

	@Test
	void failureOfANestedAgentIsRethrownUnchanged() {
		IllegalStateException failure = new IllegalStateException("body");

		Throwable thrown = catchThrowable(() -> nested(context -> {
			throw failure;
		}));

		assertThat(thrown).isSameAs(failure);
		assertThat(this.log).containsExactly("outer:onAgentStart@inner/", "inner:onAgentStart@inner/",
				"AgentStartedEvent@inner/", "outer:onAgentFailure@inner/", "inner:onAgentFailure@inner/",
				"AgentFailedEvent@inner/");
	}

	@Test
	void failuresOfFailureHooksAreSuppressed() {
		IllegalStateException failure = new IllegalStateException("body");
		RecordingHook failing = new RecordingHook("failing") {

			@Override
			public void onAgentFailure(RuntimeException error, ExecutionContext context) {
				super.onAgentFailure(error, context);
				throw new IllegalStateException("onAgentFailure");
			}

		};

		Throwable thrown = catchThrowable(() -> nested(root(), failing, ExecutionContextPropagation.FORKED, context -> {
			throw failure;
		}));

		assertThat(thrown).isSameAs(failure);
		assertThat(thrown.getSuppressed()).singleElement().satisfies(ex -> assertThat(ex).hasMessage("onAgentFailure"));
		assertThat(this.log).endsWith("outer:onAgentFailure@inner/", "failing:onAgentFailure@inner/",
				"AgentFailedEvent@inner/");
	}

	@Test
	void onlyTheHooksThatStartedAreFailed() {
		RecordingHook failing = new RecordingHook("failing") {

			@Override
			public void onAgentStart(ExecutionContext context) {
				super.onAgentStart(context);
				throw new IllegalStateException("onAgentStart");
			}

		};

		Throwable thrown = catchThrowable(() -> AgentLifecycle.nested(pipeline(failing, new RecordingHook("inner")),
				ExecutionContextPropagation.FORKED,
				pipeline -> ExecutionContext.nested(root(), pipeline, "inner", ExecutionContextPropagation.FORKED),
				"Hi", context -> "done"));

		assertThat(thrown).hasMessage("onAgentStart");
		assertThat(this.log).containsExactly("outer:onAgentStart@inner/", "failing:onAgentStart@inner/",
				"outer:onAgentFailure@inner/", "AgentFailedEvent@inner/");
	}

	@Test
	void hooksAfterAFailingCompletionHookAreFailed() {
		RecordingHook failing = new RecordingHook("failing") {

			@Override
			public void onAgentCompletion(Object output, ExecutionContext context) {
				super.onAgentCompletion(output, context);
				throw new IllegalStateException("onAgentCompletion");
			}

		};

		Throwable thrown = catchThrowable(() -> AgentLifecycle.nested(pipeline(failing, new RecordingHook("inner")),
				ExecutionContextPropagation.FORKED,
				pipeline -> ExecutionContext.nested(root(), pipeline, "inner", ExecutionContextPropagation.FORKED),
				"Hi", context -> "done"));

		assertThat(thrown).hasMessage("onAgentCompletion");
		// Each started hook gets exactly one terminal callback
		assertThat(this.log).containsExactly("outer:onAgentStart@inner/", "failing:onAgentStart@inner/",
				"inner:onAgentStart@inner/", "AgentStartedEvent@inner/", "outer:onAgentCompletion:done@inner/",
				"failing:onAgentCompletion:done@inner/", "inner:onAgentFailure@inner/", "AgentFailedEvent@inner/");
	}

	@Test
	void interruptionOfANestedAgentIsRethrownUnchanged() {
		ExecutionContext root = root();
		InteractionRequiredException interruption = new InteractionRequiredException("question", root.getRunId(),
				"inner/approve");

		Throwable thrown = catchThrowable(() -> nested(root, context -> {
			throw interruption;
		}));

		assertThat(thrown).isSameAs(interruption);
		assertThat(this.log).containsExactly("outer:onAgentStart@inner/", "inner:onAgentStart@inner/",
				"AgentStartedEvent@inner/", "outer:onAgentInterruption@inner/", "inner:onAgentInterruption@inner/",
				"AgentInterruptedEvent@inner/");
	}

	@Test
	void hooksAfterAFailingInterruptionHookAreFailed() {
		ExecutionContext root = root();
		InteractionRequiredException interruption = new InteractionRequiredException("question", root.getRunId(),
				"inner/approve");
		RecordingHook failing = new RecordingHook("failing") {

			@Override
			public void onAgentInterruption(InteractionRequiredException interruption, ExecutionContext context) {
				super.onAgentInterruption(interruption, context);
				throw new IllegalStateException("onAgentInterruption");
			}

		};

		Throwable thrown = catchThrowable(() -> AgentLifecycle.nested(pipeline(failing, new RecordingHook("inner")),
				ExecutionContextPropagation.FORKED,
				pipeline -> ExecutionContext.nested(root, pipeline, "inner", ExecutionContextPropagation.FORKED), "Hi",
				context -> {
					throw interruption;
				}));

		assertThat(thrown).hasMessage("onAgentInterruption");
		assertThat(thrown.getSuppressed()).containsExactly(interruption);
		assertThat(this.log).containsExactly("outer:onAgentStart@inner/", "failing:onAgentStart@inner/",
				"inner:onAgentStart@inner/", "AgentStartedEvent@inner/", "outer:onAgentInterruption@inner/",
				"failing:onAgentInterruption@inner/", "inner:onAgentFailure@inner/", "AgentFailedEvent@inner/");
	}

	@Test
	void interruptionThrownByAHookIsAFailure() {
		RecordingHook interrupting = new RecordingHook("interrupting") {

			@Override
			public void onAgentStart(ExecutionContext context) {
				throw new InteractionRequiredException("question", context.getRunId(), context.getPath());
			}

		};

		Throwable thrown = catchThrowable(
				() -> nested(root(), interrupting, ExecutionContextPropagation.FORKED, context -> "done"));

		assertThat(thrown).isInstanceOf(RunException.class).hasCauseInstanceOf(InteractionRequiredException.class);
		assertThat(this.log).containsExactly("outer:onAgentStart@inner/", "outer:onAgentFailure@inner/",
				"AgentFailedEvent@inner/");
	}

	@Test
	void cancellationOfANestedAgentPublishesNoFailedEvent() {
		CancellationException cancellation = new RunCancellationException(new InterruptedException());

		Throwable thrown = catchThrowable(() -> nested(context -> {
			throw cancellation;
		}));

		assertThat(thrown).isSameAs(cancellation);
		assertThat(this.log).containsExactly("outer:onAgentStart@inner/", "inner:onAgentStart@inner/",
				"AgentStartedEvent@inner/", "outer:onAgentFailure@inner/", "inner:onAgentFailure@inner/");
	}

	@Test
	void timeoutOfANestedAgentPublishesAFailedEvent() {
		UncheckedIOException timeout = new UncheckedIOException(new SocketTimeoutException("Read timed out"));

		Throwable thrown = catchThrowable(() -> nested(context -> {
			throw timeout;
		}));

		assertThat(thrown).isSameAs(timeout);
		assertThat(this.log).containsExactly("outer:onAgentStart@inner/", "inner:onAgentStart@inner/",
				"AgentStartedEvent@inner/", "outer:onAgentFailure@inner/", "inner:onAgentFailure@inner/",
				"AgentFailedEvent@inner/");
	}

	@Test
	void cancellationExceptionThrownByANestedAgentPublishesAFailedEvent() {
		CancellationException cancellation = new CancellationException("future cancelled");

		Throwable thrown = catchThrowable(() -> nested(context -> {
			throw cancellation;
		}));

		assertThat(thrown).isSameAs(cancellation);
		assertThat(this.log).containsExactly("outer:onAgentStart@inner/", "inner:onAgentStart@inner/",
				"AgentStartedEvent@inner/", "outer:onAgentFailure@inner/", "inner:onAgentFailure@inner/",
				"AgentFailedEvent@inner/");
	}

	@Test
	void errorsPropagateWithoutHooksNorEvents() {
		Throwable thrown = catchThrowable(() -> nested(context -> {
			throw new StackOverflowError();
		}));

		assertThat(thrown).isInstanceOf(StackOverflowError.class);
		assertThat(this.log).containsExactly("outer:onAgentStart@inner/", "inner:onAgentStart@inner/",
				"AgentStartedEvent@inner/");
	}

	private String nested(Function<ExecutionContext, String> body) {
		return nested(root(), body);
	}

	private String nested(ExecutionContext root, Function<ExecutionContext, String> body) {
		return nested(root, new RecordingHook("inner"), ExecutionContextPropagation.FORKED, body);
	}

	/**
	 * Invoke an agent named {@code inner} nested in {@code root}, with the given hook.
	 */
	private static String nested(ExecutionContext root, AgentHook hook, ExecutionContextPropagation propagation,
			Function<ExecutionContext, String> body) {
		return AgentLifecycle
			.nested(pipeline(hook), propagation,
					pipeline -> ExecutionContext.nested(root, pipeline, "inner", propagation), "Hi", body)
			.output();
	}

	/**
	 * A root context bound to a run, whose pipeline has an {@code outer} recording hook,
	 * and whose stream records the agent lifecycle events inline.
	 */
	private ExecutionContext root() {
		ExecutionPipeline pipeline = pipeline(new RecordingHook("outer"));
		return ExecutionContext.root(RunIdentification.random(), pipeline.forRun(new Sink<>() {

			@Override
			public void send(AgentEvent event) {
				if (event instanceof AgentLifecycleEvent) {
					AgentLifecycleTests.this.log.add(describe(event));
				}
			}

			@Override
			public void complete() {
			}

			@Override
			public void completeExceptionally(Throwable failure) {
			}

		}));
	}

	private static ExecutionPipeline pipeline(AgentHook... hooks) {
		ExecutionPipeline.Builder builder = ExecutionPipeline.builder();
		for (AgentHook hook : hooks) {
			builder.installHook(hook);
		}
		return builder.build();
	}

	private static Graph<String, String> graph(Node<String, String> node) {
		return Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, node).edge(node, g.end));
	}

	private static Node<String, String> echo(String name) {
		return AgentNodes.builder(name).inputType(String.class).outputType(String.class).action(value -> value).build();
	}

	private static String describe(AgentEvent event) {
		return event.getClass().getSimpleName() + "@" + event.path();
	}

	/**
	 * A hook recording its invocations.
	 */
	private class RecordingHook implements AgentLifecycleHook {

		private final String name;

		RecordingHook(String name) {
			this.name = name;
		}

		@Override
		public void onAgentStart(ExecutionContext context) {
			AgentLifecycleTests.this.log.add(this.name + ":onAgentStart@" + context.getPath());
		}

		@Override
		public void onAgentCompletion(Object output, ExecutionContext context) {
			AgentLifecycleTests.this.log.add(this.name + ":onAgentCompletion:" + output + "@" + context.getPath());
		}

		@Override
		public void onAgentFailure(RuntimeException error, ExecutionContext context) {
			AgentLifecycleTests.this.log.add(this.name + ":onAgentFailure@" + context.getPath());
		}

		@Override
		public void onAgentInterruption(InteractionRequiredException interruption, ExecutionContext context) {
			AgentLifecycleTests.this.log.add(this.name + ":onAgentInterruption@" + context.getPath());
		}

	}

}
