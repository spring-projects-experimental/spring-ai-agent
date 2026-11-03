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

import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Function;

import io.spring.streamsource.Source;
import io.spring.streamsource.task.ActiveSource;
import io.spring.streamsource.task.Producer;
import org.jspecify.annotations.Nullable;

import org.springframework.ai.agent.RunEvent.RunCompletedEvent;
import org.springframework.ai.agent.RunEvent.RunInterruptedEvent;
import org.springframework.ai.agent.conversation.ConversationEvent.MessageEvent;
import org.springframework.ai.chat.messages.Message;
import org.springframework.util.Assert;

/**
 * Handle for an agent invocation, exposing an event stream and a final result.
 *
 * <p>
 * {@link #events()}, {@link #messages()}, {@link #output()}, and {@link #result()} are
 * mutually exclusive views: the first call claims the run, and subsequent calls fail with
 * {@link IllegalStateException}. Events are not replayed.
 *
 * <p>
 * The agent runs on a producer thread and pauses when the consumer falls behind. Use
 * try-with-resources when consuming a stream to ensure that the run is {@link #close()
 * closed}: <pre class="code">
 * try (AgentRun&lt;String, String&gt; run = agent.run("Weather in Paris?")) {
 *     Source&lt;Message&gt; messages = run.messages();
 *     while (messages.receiveNext()) {
 *         handle(messages.next());
 *     }
 * }
 * </pre>
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 * @param <I> the agent input type
 * @param <O> the agent output type
 * @see Agent#run(Object, RunIdentification, boolean)
 * @see RunEvent.RunCompletedEvent#result()
 */
public final class AgentRun<I, O> implements AutoCloseable {

	private final Function<Object, AgentRun<I, O>> resumer;

	private final RunIdentification runId;

	private final I input;

	private final boolean streaming;

	private final Source<AgentEvent> events;

	private @Nullable String consumer;

	private volatile @Nullable InteractionRequiredException interruption;

	private volatile @Nullable Outcome outcome;

	private AgentRun(Function<Object, AgentRun<I, O>> resumer, RunIdentification runId, I input, boolean streaming,
			Function<AgentRun<I, O>, Source<AgentEvent>> events) {
		this.resumer = resumer;
		this.runId = runId;
		this.input = input;
		this.streaming = streaming;
		this.events = events.apply(this);
	}

	/**
	 * Start a run that executes the given body on a producer thread.
	 * <p>
	 * The body must use the supplied pipeline to publish events, including the terminal
	 * run event. The stream completes normally on return or
	 * {@link InteractionRequiredException}, and exceptionally on other failures.
	 * @param resumer starts the new run that {@link #resume(Object) resumes} this one,
	 * given the value to resume with
	 * @param runId the run identification
	 * @param input the agent input
	 * @param streaming whether the model is asked to stream its responses, given to
	 * {@code body}
	 * @param pipeline the pipeline of the agent
	 * @param body the execution of the agent, publishing its events with the given
	 * pipeline bound to the run
	 * @see Body
	 * @see AgentListener
	 */
	public static <I, O> AgentRun<I, O> start(Function<Object, AgentRun<I, O>> resumer, RunIdentification runId,
			I input, boolean streaming, ExecutionPipeline pipeline, Body<O> body) {
		return new AgentRun<>(resumer, runId, input, streaming,
				run -> startProducer(run.producer(pipeline, streaming, body)));
	}

	private Producer<AgentEvent> producer(ExecutionPipeline pipeline, boolean streaming, Body<O> body) {
		return streamSink -> {
			ExecutionPipeline runPipeline = pipeline.forRun(streamSink);
			Throwable failure = null;
			// Recorded before the stream completes, which publishes it to the consumer
			try {
				this.outcome = new Completed<>(body.execute(runPipeline, streaming));
			}
			catch (InteractionRequiredException ex) {
				// Already published as a RunInterruptedEvent
				this.interruption = ex;
				this.outcome = new Failed(ex);
			}
			catch (Throwable ex) {
				failure = ex;
				if (ex instanceof RunException runException) {
					this.outcome = new Failed(runException);
				}
			}
			runPipeline.endRun(failure);
		};
	}

	private static Source<AgentEvent> startProducer(Producer<AgentEvent> producer) {
		ActiveSource<AgentEvent> source;
		try {
			source = ActiveSource.fromProducer(producer);
		}
		catch (IllegalStateException ex) {
			// No virtual threads before Java 21
			source = ActiveSource.fromProducer(producer, PlatformThreads.EXECUTOR);
		}
		return source.start();
	}

	/**
	 * Whether the given exception, or the interrupt status of the current thread, tells
	 * that the run was cancelled, typically because the consumer closed it.
	 * <p>
	 * Only an {@link InterruptedException} or the {@link RunCancellationException} of the
	 * publisher are cancellations: an {@link java.io.InterruptedIOException} like a
	 * {@link java.net.SocketTimeoutException}, or a
	 * {@link java.util.concurrent.CancellationException} thrown by the code of the run,
	 * is a failure unless the thread is interrupted.
	 */
	static boolean isCancellation(Throwable ex) {
		if (Thread.currentThread().isInterrupted()) {
			return true;
		}
		for (Throwable cause = ex; cause != null; cause = cause.getCause()) {
			if (cause instanceof InterruptedException || cause instanceof RunCancellationException) {
				return true;
			}
		}
		return false;
	}

	/**
	 * Return the identification of this run.
	 */
	public RunIdentification getRunId() {
		return this.runId;
	}

	/**
	 * Return the input this run was started with, retained from the original run when
	 * {@link #resume(Object) resumed}.
	 */
	public I getInput() {
		return this.input;
	}

	/**
	 * Return whether model response streaming was requested.
	 * @see Agent#run(Object, RunIdentification, boolean)
	 */
	public boolean isStreaming() {
		return this.streaming;
	}

	/**
	 * Return the event stream and claim the run.
	 * <p>
	 * {@link RunCompletedEvent} and {@link RunInterruptedEvent} end the stream normally.
	 * A {@link RunEvent.RunFailedEvent} is followed by the original failure, after
	 * preceding events have been consumed.
	 * @see #resume(Object)
	 */
	public Source<AgentEvent> events() {
		return claim("events");
	}

	/**
	 * Return the complete messages published as {@link MessageEvent}s and claim the run.
	 * <p>
	 * Failures and {@link InteractionRequiredException interruptions} are thrown after
	 * preceding messages have been consumed.
	 * @see #events()
	 */
	public Source<Message> messages() {
		return new MessageSource(claim("messages"), this::outcomeFailure);
	}

	/**
	 * Wait for completion and return the agent output.
	 * <p>
	 * Shortcut for {@code result().output()}, with the same consumption and failure
	 * semantics.
	 * @throws InterruptedException if interrupted while waiting
	 * @see #result()
	 */
	public O output() throws InterruptedException {
		return awaitResult("output").output();
	}

	/**
	 * Claim the run, wait for completion, and return the agent result.
	 * <p>
	 * Close the run on success or failure. The result and exceptions are those of the
	 * agent invocation, including the original interruption payload.
	 * @throws InterruptedException if interrupted while waiting
	 * @throws RunException if the agent failed
	 * @throws InteractionRequiredException if the agent requires a human interaction
	 * @throws IllegalStateException if the run is already claimed or ends without a
	 * result
	 */
	public AgentRunResult<O> result() throws InterruptedException {
		return awaitResult("result");
	}

	@SuppressWarnings("unchecked")
	private AgentRunResult<O> awaitResult(String view) throws InterruptedException {
		Source<AgentEvent> source = claim(view);
		try (this) {
			try {
				while (source.receiveNext()) {
					source.next();
				}
			}
			catch (RuntimeException ex) {
				throw originalFailure(ex);
			}
			catch (IOException ex) {
				throw originalFailure(new UncheckedIOException(ex));
			}
			Outcome outcome = this.outcome;
			if (outcome instanceof Failed failed) {
				throw failed.failure();
			}
			if (outcome instanceof Completed<?> completed) {
				return (AgentRunResult<O>) completed.result();
			}
			throw new IllegalStateException("Run " + this.runId + " ended before producing a result");
		}
	}

	/**
	 * The exception the agent threw, once the stream ended or failed with it, or else
	 * {@code null}.
	 */
	private @Nullable RuntimeException outcomeFailure() {
		return (this.outcome instanceof Failed failed ? failed.failure() : null);
	}

	/**
	 * The exception the agent threw, if the stream failed because of it, or else the
	 * failure of the stream.
	 */
	private RuntimeException originalFailure(RuntimeException ex) {
		RuntimeException failure = outcomeFailure();
		return (failure != null ? failure : ex);
	}

	/**
	 * Resume this run, once it ended with a {@link RunInterruptedEvent}, as a new run
	 * with the same identification and input, streamed like this one, from the step that
	 * interrupted it, see {@link Agent#resumeResult(RunIdentification, Object)}.
	 * @param value the value expected to resume, as described by the
	 * {@link RunInterruptedEvent#payload() payload} of the interruption
	 * @return the new run
	 * @throws IllegalStateException if this run did not end with an interruption, or did
	 * not end yet, or if the agent has no feature making runs
	 * {@link ExecutionPipeline.Builder#resumable() resumable}
	 */
	public <R> AgentRun<I, O> resume(R value) {
		Assert.state(this.interruption != null,
				() -> "Run " + this.runId + " did not end with an interruption (yet), so it cannot be resumed");
		return this.resumer.apply(value);
	}

	/**
	 * Close the run, interrupting the agent if it is still running.
	 * <p>
	 * Wait for the producer to finish and discard unread events.
	 */
	@Override
	public void close() {
		this.events.close();
	}

	private synchronized Source<AgentEvent> claim(String view) {
		if (this.consumer != null) {
			throw new IllegalStateException("Run " + this.runId + " is already consumed as '" + this.consumer
					+ "', so it cannot also be consumed as '" + view + "': a run has a single consumer");
		}
		this.consumer = view;
		return this.events;
	}

	/**
	 * Callback for executing an agent in a {@link #start started} run.
	 *
	 * @param <O> the agent output type
	 */
	@FunctionalInterface
	public interface Body<O> {

		/**
		 * Execute the agent on a root context created with the given pipeline and
		 * streaming flag, see
		 * {@link ExecutionContext#root(RunIdentification, ExecutionPipeline, boolean)}.
		 * @param pipeline the pipeline of the agent, bound to the run
		 * @param streaming whether the model is asked to stream its responses, as given
		 * to {@link #start}
		 * @return the result of the run, typically returned by
		 * {@link RunLifecycle#execute(ExecutionContext, Object, java.util.function.Consumer, Function)}
		 */
		AgentRunResult<O> execute(ExecutionPipeline pipeline, boolean streaming);

	}

	/**
	 * What the agent returned or threw, recorded by the producer.
	 */
	private sealed interface Outcome permits Completed, Failed {

	}

	/**
	 * The outcome of an agent that completed.
	 *
	 * @param result the result of the run
	 */
	private record Completed<O>(AgentRunResult<O> result) implements Outcome {
	}

	/**
	 * The outcome of an agent that failed or was interrupted.
	 *
	 * @param failure the exception the agent threw
	 */
	private record Failed(RuntimeException failure) implements Outcome {
	}

	/**
	 * The fallback executor of the producers, before Java 21.
	 */
	static final class PlatformThreads {

		private static final AtomicInteger COUNTER = new AtomicInteger();

		static final ExecutorService EXECUTOR = Executors.newCachedThreadPool(runnable -> {
			Thread thread = new Thread(runnable, "agent-run-" + COUNTER.incrementAndGet());
			thread.setDaemon(true);
			return thread;
		});

	}

}
