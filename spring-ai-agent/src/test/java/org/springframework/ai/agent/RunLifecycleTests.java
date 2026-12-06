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
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CancellationException;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.function.Predicate;

import io.spring.streamsource.Sink;
import org.jspecify.annotations.Nullable;
import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.RunEvent.RunCompletedEvent;
import org.springframework.ai.agent.RunEvent.RunFailedEvent;
import org.springframework.ai.agent.RunEvent.RunStartedEvent;
import org.springframework.ai.agent.chatclient.TurnHook;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;
import static org.assertj.core.api.Assertions.catchThrowable;

/**
 * Tests for {@link RunLifecycle} and the {@link RunHook run}, {@link AgentLifecycleHook
 * agent lifecycle} and {@link org.springframework.ai.agent.chatclient.TurnHook turn}
 * hooks.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class RunLifecycleTests {

	private final List<String> log = new CopyOnWriteArrayList<>();

	@Test
	void hooksAreInvokedInOrderAroundTheEvents() {
		RecordingContext context = context(pipeline(new RecordingHook("a"), new RecordingHook("b")));

		AgentRunResult<String> result = RunLifecycle.execute(context, "input", ctx -> this.log.add("initialize"),
				ctx -> {
					this.log.add("body");
					return "done";
				});

		assertThat(result.output()).isEqualTo("done");
		assertThat(result.runId()).isEqualTo(context.getRunId());
		assertThat(this.log).containsExactly("a:onRunStart", "b:onRunStart", "initialize", "RunStartedEvent",
				"a:onAgentStart", "b:onAgentStart", "AgentStartedEvent", "body", "a:onAgentCompletion:done",
				"b:onAgentCompletion:done", "AgentCompletedEvent", "a:onRunCompletion:done", "b:onRunCompletion:done",
				"RunCompletedEvent");
	}

	@Test
	void failureOfTheInitialization() {
		RecordingContext context = context(pipeline(new RecordingHook("a")));
		IllegalStateException failure = new IllegalStateException("initialize");

		Throwable thrown = catchThrowable(() -> RunLifecycle.execute(context, "input", ctx -> {
			throw failure;
		}, ctx -> "done"));

		assertThat(thrown).isInstanceOf(RunException.class).hasCause(failure);
		assertThat(this.log).containsExactly("a:onRunStart", "a:onRunFailure", "RunFailedEvent");
		assertThat(context.failed()).isSameAs(thrown);
	}

	@Test
	void failureOfARunHookBeforeTheRun() {
		RecordingHook failing = new RecordingHook("b") {

			@Override
			public void onRunStart(ExecutionContext context) {
				super.onRunStart(context);
				throw new IllegalStateException("onRunStart");
			}

		};
		RecordingContext context = context(pipeline(new RecordingHook("a"), failing, new RecordingHook("c")));

		Throwable thrown = catchThrowable(() -> RunLifecycle.execute(context, "input", ctx -> {
		}, ctx -> body()));

		assertThat(thrown).isInstanceOf(RunException.class).cause().hasMessage("onRunStart");
		// Only the hooks whose onRunStart returned normally get a terminal callback
		assertThat(this.log).containsExactly("a:onRunStart", "b:onRunStart", "a:onRunFailure", "RunFailedEvent");
	}

	@Test
	void failureWhilePublishingTheStartOfTheRun() {
		RecordingContext context = context(pipeline(new RecordingHook("a")));
		context.failOn(event -> event instanceof RunStartedEvent);

		Throwable thrown = catchThrowable(() -> RunLifecycle.execute(context, "input", ctx -> {
		}, ctx -> body()));

		assertThat(thrown).isInstanceOf(RunException.class).cause().hasMessage("RunStartedEvent");
		assertThat(this.log).containsExactly("a:onRunStart", "RunStartedEvent", "a:onRunFailure", "RunFailedEvent");
	}

	@Test
	void failureOfTheBodyIsThrownAsIsIfARunExceptionOfTheRun() {
		RecordingContext context = context(pipeline(new RecordingHook("a")));
		RunException failure = new RunException(context.getRunId());

		Throwable thrown = catchThrowable(() -> RunLifecycle.execute(context, "input", ctx -> {
		}, ctx -> {
			throw failure;
		}));

		assertThat(thrown).isSameAs(failure);
		assertThat(this.log).containsExactly("a:onRunStart", "RunStartedEvent", "a:onAgentStart", "AgentStartedEvent",
				"a:onAgentFailure", "AgentFailedEvent", "a:onRunFailure", "RunFailedEvent");
		assertThat(context.failed()).isSameAs(failure);
	}

	@Test
	void failureOfTheBodyIsWrappedIfARunExceptionOfAnotherRun() {
		RecordingContext context = context(pipeline(new RecordingHook("a")));
		RunException failure = new RunException(RunIdentification.random());

		Throwable thrown = catchThrowable(() -> RunLifecycle.execute(context, "input", ctx -> {
		}, ctx -> {
			throw failure;
		}));

		assertThat(thrown).isInstanceOf(RunException.class).hasCause(failure);
		assertThat(((RunException) thrown).getRunId()).isEqualTo(context.getRunId());
		assertThat(context.failed()).isSameAs(thrown);
	}

	@Test
	void failureOfARunHookAfterTheRun() {
		RecordingHook failing = new RecordingHook("a") {

			@Override
			public void onRunCompletion(Object output, ExecutionContext context) {
				super.onRunCompletion(output, context);
				throw new IllegalStateException("onRunCompletion");
			}

		};
		RecordingContext context = context(pipeline(failing, new RecordingHook("b")));

		Throwable thrown = catchThrowable(() -> RunLifecycle.execute(context, "input", ctx -> {
		}, ctx -> "done"));

		assertThat(thrown).isInstanceOf(RunException.class).cause().hasMessage("onRunCompletion");
		// The failing hook had its terminal callback, the next one gets the failure
		assertThat(this.log).containsExactly("a:onRunStart", "b:onRunStart", "RunStartedEvent", "a:onAgentStart",
				"b:onAgentStart", "AgentStartedEvent", "a:onAgentCompletion:done", "b:onAgentCompletion:done",
				"AgentCompletedEvent", "a:onRunCompletion:done", "b:onRunFailure", "RunFailedEvent");
	}

	@Test
	void failuresOfFailureHooksAreSuppressedAndNotRecursive() {
		RecordingHook failing = new RecordingHook("a") {

			@Override
			public void onRunFailure(RunException error, ExecutionContext context) {
				super.onRunFailure(error, context);
				throw new IllegalStateException("onRunFailure");
			}

		};
		RecordingContext context = context(pipeline(failing, new RecordingHook("b")));

		Throwable thrown = catchThrowable(() -> RunLifecycle.execute(context, "input", ctx -> {
		}, ctx -> body()));

		assertThat(thrown).isInstanceOf(RunException.class).cause().hasMessage("body");
		assertThat(thrown.getSuppressed()).singleElement().satisfies(ex -> assertThat(ex).hasMessage("onRunFailure"));
		assertThat(this.log).containsExactly("a:onRunStart", "b:onRunStart", "RunStartedEvent", "a:onAgentStart",
				"b:onAgentStart", "AgentStartedEvent", "a:onAgentFailure", "b:onAgentFailure", "AgentFailedEvent",
				"a:onRunFailure", "b:onRunFailure", "RunFailedEvent");
	}

	@Test
	void interruption() {
		RecordingContext context = context(pipeline(new RecordingHook("a")));
		InteractionRequiredException interruption = new InteractionRequiredException("question", context.getRunId(),
				"node");

		Throwable thrown = catchThrowable(() -> RunLifecycle.execute(context, "input", ctx -> {
		}, ctx -> {
			throw interruption;
		}));

		assertThat(thrown).isSameAs(interruption);
		assertThat(this.log).containsExactly("a:onRunStart", "RunStartedEvent", "a:onAgentStart", "AgentStartedEvent",
				"a:onAgentInterruption", "AgentInterruptedEvent", "a:onRunInterruption", "RunInterruptedEvent");
	}

	@Test
	void failureOfARunHookOnInterruption() {
		RecordingHook failing = new RecordingHook("a") {

			@Override
			public void onRunInterruption(InteractionRequiredException interruption, ExecutionContext context) {
				super.onRunInterruption(interruption, context);
				throw new IllegalStateException("onRunInterruption");
			}

		};
		RecordingContext context = context(pipeline(failing, new RecordingHook("b")));
		InteractionRequiredException interruption = new InteractionRequiredException("question", context.getRunId(),
				"node");

		Throwable thrown = catchThrowable(() -> RunLifecycle.execute(context, "input", ctx -> {
		}, ctx -> {
			throw interruption;
		}));

		assertThat(thrown).isInstanceOf(RunException.class).cause().hasMessage("onRunInterruption");
		assertThat(thrown.getSuppressed()).containsExactly(interruption);
		assertThat(this.log).containsExactly("a:onRunStart", "b:onRunStart", "RunStartedEvent", "a:onAgentStart",
				"b:onAgentStart", "AgentStartedEvent", "a:onAgentInterruption", "b:onAgentInterruption",
				"AgentInterruptedEvent", "a:onRunInterruption", "b:onRunFailure", "RunFailedEvent");
		assertThat(context.failed()).isSameAs(thrown);
	}

	@Test
	void interruptionThrownByARunHookIsAFailure() {
		RecordingContext context = context(pipeline(new RecordingHook("a") {

			@Override
			public void onRunStart(ExecutionContext context) {
				throw new InteractionRequiredException("question", context.getRunId(), "");
			}

		}));

		Throwable thrown = catchThrowable(() -> RunLifecycle.execute(context, "input", ctx -> {
		}, ctx -> body()));

		assertThat(thrown).isInstanceOf(RunException.class).hasCauseInstanceOf(InteractionRequiredException.class);
		assertThat(this.log).containsExactly("RunFailedEvent");
	}

	@Test
	void cancellationPublishesNoFailedEvent() {
		RecordingContext context = context(pipeline(new RecordingHook("a")));

		Throwable thrown = catchThrowable(() -> RunLifecycle.execute(context, "input", ctx -> {
		}, ctx -> {
			throw new RunCancellationException(new InterruptedException());
		}));

		assertThat(thrown).isInstanceOf(RunException.class).hasCauseInstanceOf(CancellationException.class);
		assertThat(this.log).containsExactly("a:onRunStart", "RunStartedEvent", "a:onAgentStart", "AgentStartedEvent",
				"a:onAgentFailure", "a:onRunFailure");
	}

	@Test
	void cancellationCallsCancellationCallbackInPlaceOfFailureOne() {
		RecordingContext context = context(pipeline(new RecordingHook("a") {
			@Override
			public void onRunCancellation(RunException error, ExecutionContext context) {
				RunLifecycleTests.this.log.add("a:onRunCancellation");
			}
		}, new RecordingHook("b")));

		Throwable thrown = catchThrowable(() -> RunLifecycle.execute(context, "input", ctx -> {
		}, ctx -> {
			throw new RunCancellationException(new InterruptedException());
		}));

		assertThat(thrown).isInstanceOf(RunException.class).hasCauseInstanceOf(CancellationException.class);
		// A hook that does not tell the two apart gets the failure callback
		assertThat(this.log).filteredOn(entry -> entry.contains(":onRun"))
			.containsExactly("a:onRunStart", "b:onRunStart", "a:onRunCancellation", "b:onRunFailure");
	}

	@Test
	void failureDoesNotCallCancellationCallback() {
		RecordingContext context = context(pipeline(new RecordingHook("a") {
			@Override
			public void onRunCancellation(RunException error, ExecutionContext context) {
				RunLifecycleTests.this.log.add("a:onRunCancellation");
			}
		}));

		catchThrowable(() -> RunLifecycle.execute(context, "input", ctx -> {
		}, ctx -> {
			throw new IllegalStateException("failed");
		}));

		assertThat(this.log).filteredOn(entry -> entry.contains(":onRun"))
			.containsExactly("a:onRunStart", "a:onRunFailure");
	}

	@Test
	void runCancelledWhileItsFailureHooksRunPublishesNoFailedEvent() {
		RecordingContext context = context(pipeline(new RecordingHook("a") {
			@Override
			public void onRunFailure(RunException error, ExecutionContext context) {
				super.onRunFailure(error, context);
				// What AgentRun#cancel() does to the thread of the agent
				Thread.currentThread().interrupt();
			}
		}));

		Throwable thrown;
		try {
			thrown = catchThrowable(() -> RunLifecycle.execute(context, "input", ctx -> {
			}, ctx -> {
				throw new IllegalStateException("failed");
			}));
		}
		finally {
			Thread.interrupted();
		}

		assertThat(thrown).isInstanceOf(RunException.class).hasCauseInstanceOf(IllegalStateException.class);
		assertThat(this.log).doesNotContain("RunFailedEvent");
	}

	@Test
	void timeoutPublishesAFailedEvent() {
		RecordingContext context = context(pipeline(new RecordingHook("a")));

		Throwable thrown = catchThrowable(() -> RunLifecycle.execute(context, "input", ctx -> {
		}, ctx -> {
			throw new UncheckedIOException(new SocketTimeoutException("Read timed out"));
		}));

		assertThat(thrown).isInstanceOf(RunException.class).hasRootCauseInstanceOf(SocketTimeoutException.class);
		assertThat(this.log).containsExactly("a:onRunStart", "RunStartedEvent", "a:onAgentStart", "AgentStartedEvent",
				"a:onAgentFailure", "AgentFailedEvent", "a:onRunFailure", "RunFailedEvent");
	}

	@Test
	void cancellationExceptionThrownByTheAgentPublishesAFailedEvent() {
		RecordingContext context = context(pipeline(new RecordingHook("a")));

		Throwable thrown = catchThrowable(() -> RunLifecycle.execute(context, "input", ctx -> {
		}, ctx -> {
			throw new CancellationException("future cancelled");
		}));

		assertThat(thrown).isInstanceOf(RunException.class).hasCauseInstanceOf(CancellationException.class);
		assertThat(this.log).containsExactly("a:onRunStart", "RunStartedEvent", "a:onAgentStart", "AgentStartedEvent",
				"a:onAgentFailure", "AgentFailedEvent", "a:onRunFailure", "RunFailedEvent");
	}

	@Test
	void failureWhilePublishingTheTerminalEventIsNotFollowedByAnotherOne() {
		RecordingContext context = context(pipeline(new RecordingHook("a")));
		context.failOn(event -> event instanceof RunCompletedEvent);

		Throwable thrown = catchThrowable(() -> RunLifecycle.execute(context, "input", ctx -> {
		}, ctx -> "done"));

		assertThat(thrown).isInstanceOf(CancellationException.class);
		assertThat(this.log).containsExactly("a:onRunStart", "RunStartedEvent", "a:onAgentStart", "AgentStartedEvent",
				"a:onAgentCompletion:done", "AgentCompletedEvent", "a:onRunCompletion:done", "RunCompletedEvent");
	}

	@Test
	void errorsPropagateWithoutHooksNorEvents() {
		RecordingContext context = context(pipeline(new RecordingHook("a")));

		assertThatExceptionOfType(StackOverflowError.class)
			.isThrownBy(() -> RunLifecycle.execute(context, "input", ctx -> {
			}, ctx -> {
				throw new StackOverflowError();
			}));
		assertThat(this.log).containsExactly("a:onRunStart", "RunStartedEvent", "a:onAgentStart", "AgentStartedEvent");
	}

	@Test
	void failureOfAnAgentLifecycleHookFailsTheAgentThenTheRun() {
		RecordingHook failing = new RecordingHook("b") {

			@Override
			public void onAgentStart(ExecutionContext context) {
				super.onAgentStart(context);
				throw new IllegalStateException("onAgentStart");
			}

		};
		RecordingContext context = context(pipeline(new RecordingHook("a"), failing));

		Throwable thrown = catchThrowable(() -> RunLifecycle.execute(context, "input", ctx -> {
		}, ctx -> body()));

		assertThat(thrown).isInstanceOf(RunException.class).cause().hasMessage("onAgentStart");
		assertThat(this.log).containsExactly("a:onRunStart", "b:onRunStart", "RunStartedEvent", "a:onAgentStart",
				"b:onAgentStart", "a:onAgentFailure", "AgentFailedEvent", "a:onRunFailure", "b:onRunFailure",
				"RunFailedEvent");
	}

	@Test
	void interruptionThrownByAnAgentLifecycleHookIsAFailure() {
		RecordingContext context = context(pipeline(new RecordingHook("a") {

			@Override
			public void onAgentCompletion(Object output, ExecutionContext context) {
				throw new InteractionRequiredException("question", context.getRunId(), "");
			}

		}));

		Throwable thrown = catchThrowable(() -> RunLifecycle.execute(context, "input", ctx -> {
		}, ctx -> "done"));

		assertThat(thrown).isInstanceOf(RunException.class).hasCauseInstanceOf(InteractionRequiredException.class);
		// The failing hook had its terminal callback
		assertThat(this.log).containsExactly("a:onRunStart", "RunStartedEvent", "a:onAgentStart", "AgentStartedEvent",
				"AgentFailedEvent", "a:onRunFailure", "RunFailedEvent");
	}

	@Test
	void turnHooksOfTheParentAreInvokedFirst() {
		RecordingContext root = context(pipeline(new RecordingHook("parent")));
		RecordingContext nested = new RecordingContext(root, pipeline(new RecordingHook("nested")));

		nested.getPipeline().invokeHooks(TurnHook.class, hook -> hook.onTurnProgress("turn", nested));

		assertThat(this.log).containsExactly("parent:onTurnProgress:turn@inner/", "nested:onTurnProgress:turn@inner/");
	}

	@Test
	void failingTurnHookStopsTheRemainingHooks() {
		RecordingContext context = context(pipeline(new RecordingHook("a"), (TurnHook) (step, ctx) -> {
			throw new IllegalStateException("turn hook");
		}, new RecordingHook("b")));

		assertThatExceptionOfType(IllegalStateException.class).isThrownBy(
				() -> context.getPipeline().invokeHooks(TurnHook.class, hook -> hook.onTurnProgress("turn", context)))
			.withMessage("turn hook");
		assertThat(this.log).containsExactly("a:onTurnProgress:turn@");
	}

	@Test
	void subAgentWithRunHooksFailsTheRun() {
		Node<String, String> work = AgentNodes.builder("work")
			.inputType(String.class)
			.outputType(String.class)
			.action(value -> value)
			.build();
		Agent<String, String> inner = GraphAgent.builder(graph(work)).hook(new RecordingHook("inner")).build();
		Agent<String, String> outer = GraphAgent.builder(graph(AgentNodes.subAgent("inner", inner)))
			.hook(new RecordingHook("outer"))
			.build();

		Throwable thrown = catchThrowable(() -> outer.result("Hi"));

		assertThat(thrown).isInstanceOf(RunException.class)
			.cause()
			.isInstanceOf(IllegalStateException.class)
			.hasMessageContaining("Run hooks");
		// The subagent is rejected before its context is created, so no hook is invoked
		// for it
		assertThat(this.log).containsExactly("outer:onRunStart", "outer:onAgentStart", "outer:onAgentFailure",
				"outer:onRunFailure");
	}

	@Test
	void runWithoutInputIsMarkedAsResumptionBeforeRunHooksStart() {
		List<Boolean> resumptionFlags = new ArrayList<>();
		RunHook hook = new RunHook() {

			@Override
			public void onRunStart(ExecutionContext context) {
				resumptionFlags.add(context.isResumption());
			}

		};

		RunLifecycle.execute(context(pipeline(hook)), "input", ctx -> {
		}, ctx -> "done");
		Throwable thrown = catchThrowable(() -> RunLifecycle.execute(context(pipeline(hook)), null, ctx -> {
			throw new IllegalStateException("nothing to resume");
		}, ctx -> "done"));

		assertThat(thrown).isInstanceOf(RunException.class).hasRootCauseMessage("nothing to resume");
		assertThat(resumptionFlags).containsExactly(false, true);
	}

	@Test
	void hookImplementingSeveralInterfacesIsInstalledOnce() {
		RecordingHook hook = new RecordingHook("a");
		ExecutionPipeline pipeline = pipeline(hook);

		List<Object> invoked = new ArrayList<>();
		pipeline.invokeHooks(RunHook.class, invoked::add);
		pipeline.invokeHooks(TurnHook.class, invoked::add);
		pipeline.mutate().build().invokeHooks(RunHook.class, invoked::add);

		assertThat(invoked).containsExactly(hook, hook, hook);
	}

	private static String nested(ExecutionContext context) {
		return (context.getParent() != null ? "@" + context.getPath() : "");
	}

	private static String body() {
		throw new IllegalStateException("body");
	}

	private static ExecutionPipeline pipeline(AgentHook... hooks) {
		ExecutionPipeline.Builder builder = ExecutionPipeline.builder();
		for (AgentHook hook : hooks) {
			builder.installHook(hook);
		}
		return builder.build();
	}

	private RecordingContext context(ExecutionPipeline pipeline) {
		return new RecordingContext(pipeline, this.log);
	}

	private static Graph<String, String> graph(Node<String, String> node) {
		return Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, node).edge(node, g.end));
	}

	/**
	 * A context recording the events published with its pipeline, optionally failing on
	 * some of them, as if the run was cancelled.
	 */
	private static final class RecordingContext extends ExecutionContext {

		private final RecordingSink sink;

		RecordingContext(ExecutionPipeline pipeline, List<String> log) {
			this(pipeline, new RecordingSink(log));
		}

		private RecordingContext(ExecutionPipeline pipeline, RecordingSink sink) {
			super(RunIdentification.random(), pipeline.forRun(sink), false);
			this.sink = sink;
		}

		/**
		 * A nested context, whose events are recorded by the sink of its parent.
		 */
		RecordingContext(RecordingContext parent, ExecutionPipeline pipeline) {
			super(parent, pipeline, "inner", ExecutionContextPropagation.FORKED);
			this.sink = parent.sink;
		}

		void failOn(Predicate<AgentEvent> failOn) {
			this.sink.failOn = failOn;
		}

		@Nullable RunException failed() {
			return this.sink.failed;
		}

	}

	/**
	 * A stream sink recording the events it receives, optionally failing on some of them.
	 */
	private static final class RecordingSink implements Sink<AgentEvent> {

		private final List<String> log;

		private Predicate<AgentEvent> failOn = event -> false;

		private @Nullable RunException failed;

		RecordingSink(List<String> log) {
			this.log = log;
		}

		@Override
		public void send(AgentEvent event) {
			this.log.add(event.getClass().getSimpleName());
			if (event instanceof RunFailedEvent runFailed) {
				this.failed = runFailed.error();
			}
			if (this.failOn.test(event)) {
				if (event instanceof RunStartedEvent) {
					throw new IllegalStateException(event.getClass().getSimpleName());
				}
				throw new RunCancellationException(new InterruptedException());
			}
		}

		@Override
		public void complete() {
		}

		@Override
		public void completeExceptionally(Throwable failure) {
		}

	}

	/**
	 * A hook recording its invocations.
	 */
	private class RecordingHook implements RunHook, AgentLifecycleHook, TurnHook {

		private final String name;

		RecordingHook(String name) {
			this.name = name;
		}

		@Override
		public void onRunStart(ExecutionContext context) {
			RunLifecycleTests.this.log.add(this.name + ":onRunStart");
		}

		@Override
		public void onRunCompletion(Object output, ExecutionContext context) {
			RunLifecycleTests.this.log.add(this.name + ":onRunCompletion:" + output);
		}

		@Override
		public void onRunFailure(RunException error, ExecutionContext context) {
			RunLifecycleTests.this.log.add(this.name + ":onRunFailure");
		}

		@Override
		public void onRunInterruption(InteractionRequiredException interruption, ExecutionContext context) {
			RunLifecycleTests.this.log.add(this.name + ":onRunInterruption");
		}

		@Override
		public void onAgentStart(ExecutionContext context) {
			RunLifecycleTests.this.log.add(this.name + ":onAgentStart" + nested(context));
		}

		@Override
		public void onAgentCompletion(Object output, ExecutionContext context) {
			RunLifecycleTests.this.log.add(this.name + ":onAgentCompletion:" + output + nested(context));
		}

		@Override
		public void onAgentFailure(RuntimeException error, ExecutionContext context) {
			RunLifecycleTests.this.log.add(this.name + ":onAgentFailure" + nested(context));
		}

		@Override
		public void onAgentInterruption(InteractionRequiredException interruption, ExecutionContext context) {
			RunLifecycleTests.this.log.add(this.name + ":onAgentInterruption" + nested(context));
		}

		@Override
		public void onTurnProgress(String step, ExecutionContext context) {
			RunLifecycleTests.this.log.add(this.name + ":onTurnProgress:" + step + "@" + context.getPath());
		}

	}

}
