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
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Function;

import io.spring.streamsource.Source;
import io.spring.streamsource.task.Producer;
import io.spring.streamsource.task.SourceTask;
import org.jspecify.annotations.Nullable;

import org.springframework.ai.agent.RunEvent.RunCompletedEvent;
import org.springframework.ai.agent.RunEvent.RunInterruptedEvent;
import org.springframework.ai.agent.conversation.ConversationEvent.MessageEvent;
import org.springframework.ai.chat.messages.Message;

/**
 * Handle for an asynchronous agent run, exposing its event stream, message stream, output
 * or result.
 *
 * <p>
 * {@link #events()}, {@link #messages()}, {@link #output()}, and {@link #result()} are
 * mutually exclusive views: the first call claims the run, and subsequent calls fail with
 * {@link IllegalStateException}. Events are not replayed.
 *
 * <p>
 * The agent runs on a producer thread and pauses when the consumer falls behind.
 * Consuming a view blocks the consumer thread until the next element or the end of the
 * run, so prefer a virtual thread. Use try-with-resources to ensure that the run is
 * {@link #close() closed}: <pre class="code">
 * try (AgentRun&lt;String&gt; run = agent.run("Weather in Paris?")) {
 *     Source&lt;Message&gt; messages = run.messages();
 *     while (messages.receiveNext()) {
 *         handle(messages.next());
 *     }
 * }
 * </pre>
 * <p>
 * Call {@link #cancel()} to cancel the run explicitly.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 * @param <O> the agent output type
 * @see Agent#run(Object, RunIdentification, boolean)
 * @see RunEvent.RunCompletedEvent#result()
 */
public final class AgentRun<O> implements AutoCloseable {

	private final RunIdentification runId;

	private final boolean modelStreaming;

	private final Source<AgentEvent> events;

	private @Nullable String consumer;

	private volatile @Nullable Outcome outcome;

	// The thread running the agent, guarded by this, so that cancel() interrupts it only
	// while it runs
	private @Nullable Thread producerThread;

	// Whether the run was cancelled, possibly before the agent started, guarded by this
	private boolean cancelled;

	private AgentRun(RunIdentification runId, boolean modelStreaming,
			Function<AgentRun<O>, Source<AgentEvent>> events) {
		this.runId = runId;
		this.modelStreaming = modelStreaming;
		this.events = events.apply(this);
	}

	/**
	 * Start a run that executes the given body on a producer thread.
	 * <p>
	 * The body must use the supplied pipeline to publish events, including the terminal
	 * run event. The stream completes normally on return or
	 * {@link InteractionRequiredException}, and exceptionally on other failures.
	 * @param runId the run identification
	 * @param modelStreaming whether the model is asked to stream its responses, given to
	 * {@code body}
	 * @param pipeline the pipeline of the agent
	 * @param body the execution of the agent, publishing its events with the given
	 * pipeline bound to the run
	 * @return the started run
	 * @see Body
	 * @see AgentListener
	 */
	public static <O> AgentRun<O> start(RunIdentification runId, boolean modelStreaming, ExecutionPipeline pipeline,
			Body<O> body) {
		return new AgentRun<>(runId, modelStreaming,
				run -> startProducer(run.producer(pipeline, modelStreaming, body)));
	}

	private Producer<AgentEvent> producer(ExecutionPipeline pipeline, boolean modelStreaming, Body<O> body) {
		return streamSink -> {
			synchronized (this) {
				this.producerThread = Thread.currentThread();
				if (this.cancelled) {
					// Cancelled before starting: the agent stops at its first publication
					this.producerThread.interrupt();
				}
			}
			try {
				ExecutionPipeline runPipeline = pipeline.forRun(streamSink);
				Throwable failure = null;
				// Recorded before the completion of the stream reaches the consumer
				try {
					this.outcome = new Completed<>(body.execute(runPipeline, modelStreaming));
				}
				catch (InteractionRequiredException ex) {
					// Already published as a RunInterruptedEvent
					this.outcome = new Failed(ex);
				}
				catch (Throwable ex) {
					failure = ex;
					if (ex instanceof RunException runException) {
						this.outcome = new Failed(runException);
					}
				}
				runPipeline.endRun(failure);
			}
			finally {
				synchronized (this) {
					this.producerThread = null;
				}
			}
		};
	}

	private static Source<AgentEvent> startProducer(Producer<AgentEvent> producer) {
		SourceTask<AgentEvent> source;
		try {
			source = SourceTask.fromProducer(producer);
		}
		catch (IllegalStateException ex) {
			// No virtual threads before Java 21
			source = SourceTask.fromProducer(producer, PlatformThreads.EXECUTOR);
		}
		return source.start();
	}

	/**
	 * Whether the given exception, or the interrupt status of the current thread, tells
	 * that the run was {@link #cancel() cancelled} or {@link #close() closed}.
	 * <p>
	 * Only an {@link InterruptedException} or a {@link RunCancellationException}, thrown
	 * by the {@link RunPublisher} or a {@link ParallelExecution}, are cancellations: an
	 * {@link java.io.InterruptedIOException} like a
	 * {@link java.net.SocketTimeoutException}, or a
	 * {@link java.util.concurrent.CancellationException} thrown by the code of the run,
	 * is a failure unless the thread is interrupted.
	 */
	static boolean isCancellation(Throwable ex) {
		if (Thread.currentThread().isInterrupted()) {
			return true;
		}
		Set<Throwable> seen = Collections.newSetFromMap(new IdentityHashMap<>());
		for (Throwable cause = ex; cause != null && seen.add(cause); cause = cause.getCause()) {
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
	 * Return whether model streaming was requested.
	 * @see Agent#run(Object, RunIdentification, boolean)
	 */
	public boolean isModelStreaming() {
		return this.modelStreaming;
	}

	/**
	 * Return the event stream and claim the run.
	 * <p>
	 * {@link RunCompletedEvent} and {@link RunInterruptedEvent} end the stream normally.
	 * A {@link RunEvent.RunFailedEvent} is followed by the original failure, after
	 * preceding events have been consumed. An interrupted run is resumed, as a new run,
	 * with {@link Agent#resumeRun(RunIdentification, Object, boolean)}.
	 * <p>
	 * The failure is thrown so that a consumer filtering events does not mistake a
	 * failure for a success, and because some failures, like errors or failures while
	 * publishing the terminal event, have no {@link RunEvent.RunFailedEvent}. A consumer
	 * therefore handles failures where they are thrown, while the
	 * {@link RunEvent.RunFailedEvent} places the failure among the events, mainly for
	 * listeners.
	 */
	public Source<AgentEvent> events() {
		return claim("events");
	}

	/**
	 * Return the complete messages appended to the main conversation of the run, by its
	 * agent, its subgraphs, or a {@link ExecutionContextPropagation#DELEGATED delegated}
	 * subagent completing, and claim the run. The messages of the private conversations
	 * of subagents are only published as {@link MessageEvent}s of the {@link #events()
	 * event stream}.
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
	 * Request the cancellation of the run: interrupt the agent if it is still running, or
	 * as soon as it starts, without waiting for it to stop. Cancellation is cooperative,
	 * so an agent ignoring interrupts keeps running until it returns on its own. The
	 * stream of the run then ends with the cancellation, after the events published
	 * before, which releases a consumer blocked on another thread.
	 * <p>
	 * Can be called from any thread, several times, and does not claim the run.
	 * @see #close()
	 */
	public synchronized void cancel() {
		this.cancelled = true;
		if (this.producerThread != null) {
			this.producerThread.interrupt();
		}
	}

	/**
	 * Release the run at the end of try-with-resources: {@link #cancel() cancel} it, wait
	 * for the agent to stop, and discard unread events, so the stream must not be
	 * consumed afterwards. Unlike {@code cancel()}, to be called by the consumer, as the
	 * stream must not be closed while a receive is in progress on another thread.
	 * <p>
	 * If the calling thread is interrupted, return without waiting for the agent to stop,
	 * with the interrupt status set.
	 */
	@Override
	public void close() {
		cancel();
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
		 * Execute the agent on a root context created with the given pipeline and model
		 * streaming flag, see
		 * {@link ExecutionContext#root(RunIdentification, ExecutionPipeline, boolean)}.
		 * @param pipeline the pipeline of the agent, bound to the run
		 * @param modelStreaming whether the model is asked to stream its responses, as
		 * given to {@link #start}
		 * @return the result of the run, typically returned by
		 * {@link RunLifecycle#execute(ExecutionContext, Object, java.util.function.Consumer, Function)}
		 */
		AgentRunResult<O> execute(ExecutionPipeline pipeline, boolean modelStreaming);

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
