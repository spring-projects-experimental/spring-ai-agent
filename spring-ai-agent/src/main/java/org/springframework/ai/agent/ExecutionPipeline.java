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

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;
import java.util.concurrent.CancellationException;
import java.util.function.BiConsumer;
import java.util.function.Consumer;
import java.util.function.Function;
import java.util.function.Supplier;
import java.util.function.UnaryOperator;

import io.spring.streamsource.Sink;
import org.jspecify.annotations.Nullable;

import org.springframework.ai.agent.RunEvent.RunCompletedEvent;
import org.springframework.ai.agent.RunEvent.RunFailedEvent;
import org.springframework.ai.agent.RunEvent.RunInterruptedEvent;
import org.springframework.util.Assert;

/**
 * Registry of hooks, listeners, and interceptors installed by agent {@link Feature
 * features}.
 *
 * <p>
 * Build once per agent and bind to each invocation with {@link #withListeners(Function)}
 * or {@link AgentRun#start}. A subagent inherits its parent's pipeline, while a subgraph
 * reuses its agent's pipeline.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 * @see AgentHook
 * @see AgentListener
 * @see AgentInterceptor
 */
public final class ExecutionPipeline {

	private final @Nullable ExecutionPipeline parent;

	private final List<AgentHook> hooks;

	private final List<AgentListener<?>> listeners;

	private final List<AgentInterceptor<?>> interceptors;

	private final boolean resumable;

	private final @Nullable RunPublisher publisher;

	private ExecutionPipeline(@Nullable ExecutionPipeline parent, List<AgentHook> hooks,
			List<AgentListener<?>> listeners, List<AgentInterceptor<?>> interceptors, boolean resumable) {
		this(parent, hooks, listeners, interceptors, resumable, null);
	}

	private ExecutionPipeline(@Nullable ExecutionPipeline parent, List<AgentHook> hooks,
			List<AgentListener<?>> listeners, List<AgentInterceptor<?>> interceptors, boolean resumable,
			@Nullable RunPublisher publisher) {
		this.parent = parent;
		this.hooks = hooks;
		this.listeners = listeners;
		this.interceptors = interceptors;
		this.resumable = resumable;
		this.publisher = publisher;
	}

	/**
	 * Return a new pipeline that contains the hooks, listeners and interceptors of this
	 * pipeline, but also honors the ones of the provided parent.
	 */
	ExecutionPipeline inheritingFrom(ExecutionPipeline parent) {
		return new ExecutionPipeline(parent, this.hooks, this.listeners, this.interceptors, this.resumable,
				this.publisher);
	}

	/**
	 * Create a pipeline builder.
	 */
	public static Builder builder() {
		return new Builder();
	}

	/**
	 * Create a builder initialized with this pipeline.
	 */
	public Builder mutate() {
		Builder builder = new Builder();
		builder.hooks.addAll(this.hooks);
		builder.listeners.addAll(this.listeners);
		builder.interceptors.addAll(this.interceptors);
		builder.resumable = this.resumable;
		return builder;
	}

	/**
	 * Wrap the target with registered interceptors of the given type.
	 * <p>
	 * Interceptors are applied in registration order, with the last outermost. Parent
	 * interceptors wrap this pipeline's interceptors.
	 * @param type the interceptor interface
	 * @param target the actual operation to decorate
	 * @return the target operation wrapped by all applicable interceptors
	 */
	public <I extends AgentInterceptor<J>, J> J intercept(Class<I> type, J target) {
		J chain = target;
		for (AgentInterceptor<?> candidate : this.interceptors) {
			if (type.isInstance(candidate)) {
				chain = type.cast(candidate).wrap(chain);
			}
		}

		if (this.parent != null) {
			return this.parent.intercept(type, chain);
		}
		else {
			return chain;
		}
	}

	/**
	 * Invoke the hooks of the given type, the ones of the parent pipeline first, then the
	 * ones of this pipeline, each in the order it was installed. An exception thrown by
	 * the invocation propagates to the caller, without the remaining hooks being invoked.
	 * @param type the hook interface
	 * @param invocation the invocation of each hook
	 */
	public <H extends AgentHook> void invokeHooks(Class<H> type, Consumer<H> invocation) {
		hooks(type).forEach(invocation);
	}

	/**
	 * Execute the body surrounded by the hooks of the given type, with try/catch/finally
	 * semantics: start callbacks before the body, then, on each hook that started,
	 * exactly one of the end, interrupt or fail callbacks of the given
	 * {@link LifecycleHooks}.
	 * <p>
	 * An {@link InteractionRequiredException} thrown by the body is an interruption,
	 * propagated unchanged, so the body must not throw it for anything else, like the
	 * initialization of the operation. One thrown by a start callback is a failure.
	 * @param lifecycle what to invoke on each hook of its type, and when
	 * @param body the operation, returning its output
	 * @return the output of the body
	 * @throws InteractionRequiredException if the body was interrupted
	 */
	<H extends AgentHook, O> O withLifecycleHooks(LifecycleHooks<H, O> lifecycle, Supplier<O> body) {
		Deque<H> started = new ArrayDeque<>();
		O output;
		try {
			for (H hook : hooks(lifecycle.type())) {
				lifecycle.start().accept(hook);
				started.add(hook);
			}
		}
		catch (RuntimeException ex) {
			throw fail(started, lifecycle, lifecycle.errorMapper().apply(ex));
		}
		try {
			output = body.get();
		}
		catch (InteractionRequiredException interruption) {
			throw interrupt(started, lifecycle, interruption);
		}
		catch (RuntimeException ex) {
			throw fail(started, lifecycle, lifecycle.errorMapper().apply(ex));
		}
		try {
			while (!started.isEmpty()) {
				lifecycle.end().accept(output, started.poll());
			}
		}
		catch (RuntimeException ex) {
			throw fail(started, lifecycle, lifecycle.errorMapper().apply(ex));
		}
		return output;
	}

	private static <H extends AgentHook, O> RuntimeException interrupt(Deque<H> started, LifecycleHooks<H, O> lifecycle,
			InteractionRequiredException interruption) {
		try {
			while (!started.isEmpty()) {
				lifecycle.interrupt().accept(interruption, started.poll());
			}
		}
		catch (RuntimeException ex) {
			RuntimeException error = lifecycle.errorMapper().apply(ex);
			if (error != interruption) {
				error.addSuppressed(interruption);
			}
			return fail(started, lifecycle, error);
		}
		return interruption;
	}

	/**
	 * Invoke the fail callback on the hooks that are still started, adding the exceptions
	 * they throw as suppressed to the error, which is returned.
	 */
	private static <H extends AgentHook, O> RuntimeException fail(Deque<H> started, LifecycleHooks<H, O> lifecycle,
			RuntimeException error) {
		while (!started.isEmpty()) {
			try {
				lifecycle.fail().accept(error, started.poll());
			}
			catch (RuntimeException ex) {
				if (ex != error) {
					error.addSuppressed(ex);
				}
			}
		}
		return error;
	}

	/**
	 * Whether this pipeline, or its parent, has a hook of the given type.
	 * @param type the hook interface
	 */
	boolean hasHooks(Class<? extends AgentHook> type) {
		return !hooks(type).isEmpty();
	}

	/**
	 * Return the hooks of the given type, the ones of the parent pipeline first, then the
	 * ones of this pipeline, each in the order it was installed.
	 * @param type the hook interface
	 */
	private <H extends AgentHook> List<H> hooks(Class<H> type) {
		List<H> result = (this.parent != null ? this.parent.hooks(type) : new ArrayList<>());
		for (AgentHook hook : this.hooks) {
			if (type.isInstance(hook)) {
				result.add(type.cast(hook));
			}
		}
		return result;
	}

	/**
	 * Assert that the given run can be resumed, which requires an installed feature, like
	 * {@code CheckpointFeature}, to have called {@link Builder#resumable()}.
	 * @param runId the identification of the run to resume
	 * @throws IllegalStateException if no installed feature supports resuming runs
	 */
	void assertResumable(RunIdentification runId) {
		Assert.state(this.resumable,
				() -> "Resuming run " + runId + " requires a feature supporting resumability, like CheckpointFeature");
	}

	/**
	 * Execute the body on the caller's thread with a pipeline bound to its listeners.
	 * <p>
	 * Wait for listeners to finish before returning or propagating a failure.
	 * @param body the execution of the agent, given the pipeline bound to its run
	 * @return the output of the body
	 * @see AgentListener
	 * @see AgentRun#start
	 */
	public <O> O withListeners(Function<ExecutionPipeline, O> body) {
		if (this.listeners.isEmpty()) {
			return body.apply(this);
		}
		ExecutionPipeline runPipeline = forRun(null);
		O output;
		try {
			output = body.apply(runPipeline);
		}
		catch (Throwable ex) {
			runPipeline.endRun(ex);
			throw ex;
		}
		runPipeline.endRun(null);
		return output;
	}

	/**
	 * This pipeline for a run, bound to a new {@link RunPublisher publisher} of its
	 * events, to the listeners of this pipeline and to the stream of the run, if any,
	 * until {@link #endRun(Throwable) ended}.
	 * @param streamSink the sink of the event stream of an asynchronous run, or
	 * {@code null} for a synchronous run
	 */
	ExecutionPipeline forRun(@Nullable Sink<AgentEvent> streamSink) {
		RunPublisher publisher = RunPublisher.start(this.listeners, streamSink);
		return new ExecutionPipeline(this.parent, this.hooks, this.listeners, this.interceptors, this.resumable,
				publisher);
	}

	/**
	 * End the run this pipeline is {@link #forRun(Sink) bound} to, if any: wait for the
	 * listeners to be done with its events, then complete the stream of the run, if any.
	 * @param failure the failure of the run, or {@code null} if it did not fail
	 */
	void endRun(@Nullable Throwable failure) {
		if (this.publisher != null) {
			this.publisher.end(failure);
		}
	}

	/**
	 * Assert that this pipeline can publish the events of a run, which is not the case if
	 * it has listeners and is not bound to a run.
	 * @throws IllegalArgumentException if there are listeners, since they would never be
	 * notified
	 */
	void assertPublishable() {
		Assert.isTrue(this.listeners.isEmpty() || this.publisher != null,
				() -> "Listeners " + this.listeners + " require the pipeline to be bound to an agent run, see "
						+ "ExecutionPipeline#withListeners and AgentRun#start");
	}

	/**
	 * Publish an event to the parent pipeline first, then to the listeners of this
	 * pipeline, notified asynchronously, and to the consumer of the stream of the run, if
	 * any, blocking while a queue is full. The last event of a run,
	 * {@link RunCompletedEvent}, {@link RunFailedEvent} or {@link RunInterruptedEvent},
	 * reaches the consumer once the listeners are done with the whole run.
	 * @param event the event, whose {@link AgentEvent#path() path} is typically the
	 * {@link ExecutionContext#getPath() path} of the context publishing it
	 * @throws CancellationException if the thread is interrupted, typically because the
	 * run was {@link AgentRun#cancel() cancelled}, the interrupt flag being set again
	 */
	public void publish(AgentEvent event) {

		if (this.parent != null) {
			this.parent.publish(event);
		}

		if (this.publisher != null) {
			this.publisher.publish(event);
		}
	}

	/**
	 * A set of hooks of one type, meant to cover try/catch/finally lifecycle semantics
	 * around an operation: a start callback, followed by exactly one terminal callback,
	 * either end, interrupt or fail, on each hook that was started.
	 * <p>
	 * Hooks are invoked with the ones of the parent pipeline first, then the ones of the
	 * pipeline, each in the order it was installed. An exception thrown by the start
	 * callback of a hook prevents the next ones from starting. An exception thrown by an
	 * end or interrupt callback prevents the next ones from being invoked. In both cases,
	 * the hooks that started and have not had a terminal callback yet are failed, and the
	 * exception propagates. Exceptions thrown by fail callbacks are added as suppressed
	 * to the error being propagated, so that every started hook is notified exactly once.
	 *
	 * @param <H> the hook interface
	 * @param <O> the output of the operation
	 * @param type the hook interface, selecting the hooks of the pipeline to invoke
	 * @param start invoked on each hook before the operation
	 * @param end invoked on each started hook with the output of a completed operation
	 * @param interrupt invoked on each started hook when the operation is interrupted by
	 * an {@link InteractionRequiredException}, which is then propagated unchanged
	 * @param fail invoked on each started hook with the error of a failed operation
	 * @param errorMapper maps any failure of the operation or of a callback before it is
	 * given to the fail callbacks and propagated
	 */
	record LifecycleHooks<H extends AgentHook, O>(Class<H> type, Consumer<H> start, BiConsumer<O, H> end,
			BiConsumer<InteractionRequiredException, H> interrupt, BiConsumer<RuntimeException, H> fail,
			UnaryOperator<RuntimeException> errorMapper) {

		/**
		 * Create a builder.
		 * @param type the hook interface, selecting the hooks of the pipeline to invoke
		 */
		static <H extends AgentHook, O> Builder<H, O> builder(Class<H> type) {
			return new Builder<>(type);
		}

		/**
		 * Builder for {@link LifecycleHooks}, whose callbacks are all required but the
		 * error mapper.
		 */
		static final class Builder<H extends AgentHook, O> {

			private final Class<H> type;

			private @Nullable Consumer<H> start;

			private @Nullable BiConsumer<O, H> end;

			private @Nullable BiConsumer<InteractionRequiredException, H> interrupt;

			private @Nullable BiConsumer<RuntimeException, H> fail;

			private UnaryOperator<RuntimeException> errorMapper = UnaryOperator.identity();

			private Builder(Class<H> type) {
				this.type = type;
			}

			/**
			 * Set the callback invoked on each hook, in order, before the operation.
			 * @param start the callback, whose exception stops the next hooks from
			 * starting
			 */
			Builder<H, O> onStart(Consumer<H> start) {
				this.start = start;
				return this;
			}

			/**
			 * Set the callback invoked on each started hook once the operation completed.
			 * @param end the callback, given the output of the operation and the hook,
			 * whose exception stops the next hooks from ending and fails them
			 */
			Builder<H, O> onEnd(BiConsumer<O, H> end) {
				this.end = end;
				return this;
			}

			/**
			 * Set the callback invoked on each started hook when the operation required
			 * an interaction, instead of the end callback. The interruption is not a
			 * failure: it is propagated unchanged, unless this callback throws.
			 * @param interrupt the callback, given the interruption and the hook, with
			 * the same exception semantics as the end callback
			 */
			Builder<H, O> onInterrupt(BiConsumer<InteractionRequiredException, H> interrupt) {
				this.interrupt = interrupt;
				return this;
			}

			/**
			 * Set the callback invoked on each started hook that has not had a terminal
			 * callback yet when the operation or another callback failed.
			 * @param fail the callback, given the mapped error and the hook, whose
			 * exceptions are added as suppressed to that error rather than propagated
			 */
			Builder<H, O> onFail(BiConsumer<RuntimeException, H> fail) {
				this.fail = fail;
				return this;
			}

			/**
			 * Set how a failure is transformed before being given to the fail callbacks
			 * and propagated, for example to wrap it with the identity of the run.
			 * Defaults to the identity. Not applied to an interruption.
			 * @param errorMapper the mapping, which should return its argument if it is
			 * already suitable
			 */
			Builder<H, O> mapError(UnaryOperator<RuntimeException> errorMapper) {
				this.errorMapper = errorMapper;
				return this;
			}

			/**
			 * Create the hooks.
			 * @throws IllegalArgumentException if a callback other than the error mapper
			 * is missing
			 */
			LifecycleHooks<H, O> build() {
				Assert.notNull(this.start, "onStart must be set");
				Assert.notNull(this.end, "onEnd must be set");
				Assert.notNull(this.interrupt, "onInterrupt must be set");
				Assert.notNull(this.fail, "onFail must be set");
				return new LifecycleHooks<>(this.type, this.start, this.end, this.interrupt, this.fail,
						this.errorMapper);
			}

		}

	}

	/**
	 * Builder for {@link ExecutionPipeline}, given to {@link Feature#install(Builder)}.
	 */
	public static final class Builder {

		private final List<AgentHook> hooks = new ArrayList<>();

		private final List<AgentListener<?>> listeners = new ArrayList<>();

		private final List<AgentInterceptor<?>> interceptors = new ArrayList<>();

		private boolean resumable;

		private Builder() {
		}

		/**
		 * Make interrupted runs resumable, with
		 * {@link Agent#resumeResult(RunIdentification, Object)} or
		 * {@link Agent#resumeRun(RunIdentification, Object, boolean)}. To be called by a
		 * feature, like {@code CheckpointFeature}, that persists a {@link ResumeState} at
		 * the step that interrupted the run, and restores it with
		 * {@link ExecutionContext#setResumeState} in {@link RunHook#onRunStart}.
		 */
		public Builder resumable() {
			this.resumable = true;
			return this;
		}

		/**
		 * Install a hook for each hook interface it implements.
		 * @see AgentHook
		 */
		public Builder installHook(AgentHook hook) {
			Assert.notNull(hook, "hook must not be null");
			this.hooks.add(hook);
			return this;
		}

		/**
		 * Install a listener for its declared event type.
		 * @see AgentListener
		 */
		public Builder installListener(AgentListener<?> listener) {
			Assert.notNull(listener, "listener must not be null");
			Assert.notNull(listener.eventType(), () -> "Listener " + listener + " has no event type");
			this.listeners.add(listener);
			return this;
		}

		/**
		 * Install an interceptor.
		 * @see AgentInterceptor
		 */
		public Builder installInterceptor(AgentInterceptor<?> interceptor) {
			Assert.notNull(interceptor, "interceptor must not be null");
			this.interceptors.add(interceptor);
			return this;
		}

		/**
		 * Create an independent copy of this builder.
		 */
		Builder copy() {
			Builder builder = new Builder();
			builder.hooks.addAll(this.hooks);
			builder.listeners.addAll(this.listeners);
			builder.interceptors.addAll(this.interceptors);
			builder.resumable = this.resumable;
			return builder;
		}

		/**
		 * Build the pipeline.
		 */
		public ExecutionPipeline build() {
			return new ExecutionPipeline(null, List.copyOf(this.hooks), List.copyOf(this.listeners),
					List.copyOf(this.interceptors), this.resumable);
		}

	}

}
