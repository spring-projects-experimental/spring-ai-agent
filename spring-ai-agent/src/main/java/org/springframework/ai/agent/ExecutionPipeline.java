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
import java.util.concurrent.CancellationException;
import java.util.function.Consumer;
import java.util.function.Function;

import io.spring.streamsource.Sink;
import org.jspecify.annotations.Nullable;

import org.springframework.ai.agent.RunEvent.RunCompletedEvent;
import org.springframework.ai.agent.RunEvent.RunFailedEvent;
import org.springframework.ai.agent.RunEvent.RunInterruptedEvent;
import org.springframework.util.Assert;

/**
 * The pipeline of a run: the hooks, listeners and interceptors installed by the
 * {@link Feature features} enabled on an agent, in the order they were installed, built
 * once per agent with a {@link #builder() builder}.
 * <ul>
 * <li>{@link AgentHook Hooks} are {@link #invokeHooks(Class, Consumer) invoked} inline at
 * the execution boundaries of the run, by {@link RunLifecycle}, {@link AgentLifecycle}
 * and the agents.</li>
 * <li>{@link AgentListener Listeners} are notified of the events
 * {@link #publish(AgentEvent) published} during the run, always asynchronously.</li>
 * <li>{@link AgentInterceptor Interceptors} {@link #intercept(Class, Object) wrap} the
 * operations of the run, always inline.</li>
 * </ul>
 * <p>
 * Each run of the agent binds the pipeline to the publication of its events with
 * {@link #withListeners(Function)} or
 * {@link AgentRun#start(Function, RunIdentification, Object, boolean, ExecutionPipeline, AgentRun.Body)},
 * which also sends them to the consumer of the stream of the run, if {@link AgentRun
 * streamed}. Sub agents bind their own listeners for the duration of their invocation,
 * and the pipeline of their context inherits the one of the parent context, while
 * subgraphs reuse the pipeline of their agent. Outer features thus observe the inner
 * execution, and sub agents and subgraphs publish into the stream of the outer run.
 * <p>
 * The hooks of a sub agent are invoked after the ones of the outer agents, except its
 * {@link RunHook run hooks}, which are not invoked since a sub agent has no run of its
 * own.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
public final class ExecutionPipeline {

	/**
	 * No hooks, no listeners and no interceptors.
	 */
	public static final ExecutionPipeline NONE = new ExecutionPipeline(null, List.of(), List.of(), List.of());

	private final @Nullable ExecutionPipeline parent;

	private final List<AgentHook> hooks;

	private final List<AgentListener<?>> listeners;

	private final List<AgentInterceptor<?>> interceptors;

	private final @Nullable RunPublisher publisher;

	private ExecutionPipeline(@Nullable ExecutionPipeline parent, List<AgentHook> hooks,
			List<AgentListener<?>> listeners, List<AgentInterceptor<?>> interceptors) {
		this(parent, hooks, listeners, interceptors, null);
	}

	private ExecutionPipeline(@Nullable ExecutionPipeline parent, List<AgentHook> hooks,
			List<AgentListener<?>> listeners, List<AgentInterceptor<?>> interceptors,
			@Nullable RunPublisher publisher) {
		this.parent = parent;
		this.hooks = hooks;
		this.listeners = listeners;
		this.interceptors = interceptors;
		this.publisher = publisher;
	}

	/**
	 * Return a new pipeline that contains the hooks, listeners and interceptors of this
	 * pipeline, but also honors the ones of the provided parent.
	 */
	ExecutionPipeline inheritingFrom(ExecutionPipeline parent) {
		return new ExecutionPipeline(parent, this.hooks, this.listeners, this.interceptors, this.publisher);
	}

	/**
	 * A builder of a pipeline, given the features in the order they are added.
	 */
	public static Builder builder() {
		return new Builder();
	}

	/**
	 * A builder initialized with the hooks, listeners and interceptors of this pipeline.
	 */
	public Builder mutate() {
		Builder builder = new Builder();
		builder.hooks.addAll(this.hooks);
		builder.listeners.addAll(this.listeners);
		builder.interceptors.addAll(this.interceptors);
		return builder;
	}

	/**
	 * Return an interception chain around {@code target}, using all registered
	 * interceptors applicable (of type {@code I}). The first interceptor in the list is
	 * the innermost (closer to the actual target), while the last becomes the outermost,
	 * the interceptors of the parent pipeline wrapping the ones of this pipeline.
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
	 * Return the hooks of the given type, the ones of the parent pipeline first, then the
	 * ones of this pipeline, each in the order it was installed.
	 * @param type the hook interface
	 */
	<H extends AgentHook> List<H> hooks(Class<H> type) {
		List<H> result = (this.parent != null ? this.parent.hooks(type) : new ArrayList<>());
		for (AgentHook hook : this.hooks) {
			if (type.isInstance(hook)) {
				result.add(type.cast(hook));
			}
		}
		return result;
	}

	/**
	 * Whether there are no hooks, no listeners and no interceptors.
	 */
	boolean isEmpty() {
		return this.hooks.isEmpty() && this.listeners.isEmpty() && this.interceptors.isEmpty();
	}

	/**
	 * Execute the blocking {@link Agent#result(Object) invocation} (or
	 * {@link Agent#resumeResult resumption}) of an agent, or the invocation of a nested
	 * agent, with this pipeline bound to the publication of its events, like
	 * {@link AgentRun#start(Function, RunIdentification, Object, boolean, ExecutionPipeline, AgentRun.Body)}
	 * does for a streamed run, but without stream.
	 * <p>
	 * The body runs on the caller's thread, while the listeners are each notified on
	 * their own thread, in order. They are done when this method returns or throws, after
	 * having seen the events published before a failure.
	 * @param body the execution of the agent, given the pipeline bound to its run
	 * @return the output of the body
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
	 * @param streamSink the sink of the stream of the run, or {@code null} if not
	 * streamed
	 */
	ExecutionPipeline forRun(@Nullable Sink<AgentEvent> streamSink) {
		RunPublisher publisher = RunPublisher.start(this.listeners, streamSink);
		return new ExecutionPipeline(this.parent, this.hooks, this.listeners, this.interceptors, publisher);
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
	 * consumer {@link AgentRun#close() closed} the run, the interrupt flag being set
	 * again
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
	 * Builder for {@link ExecutionPipeline}, given to {@link Feature#install(Builder)}.
	 */
	public static final class Builder {

		private final List<AgentHook> hooks = new ArrayList<>();

		private final List<AgentListener<?>> listeners = new ArrayList<>();

		private final List<AgentInterceptor<?>> interceptors = new ArrayList<>();

		private Builder() {
		}

		/**
		 * Add a feature, which installs its hooks, listeners and interceptors.
		 */
		public Builder add(Feature feature) {
			Assert.notNull(feature, "feature must not be null");
			feature.install(this);
			return this;
		}

		/**
		 * Install a hook, invoked inline, at the boundaries of the hook interfaces it
		 * implements, like {@link RunHook} or
		 * {@link org.springframework.ai.agent.chatclient.TurnHook TurnHook}, in the order
		 * hooks are installed. A hook implementing several of them is installed once.
		 */
		public Builder installHook(AgentHook hook) {
			Assert.notNull(hook, "hook must not be null");
			this.hooks.add(hook);
			return this;
		}

		/**
		 * Install a listener, notified of the events of its
		 * {@link AgentListener#eventType() type}, always asynchronously.
		 */
		public Builder installListener(AgentListener<?> listener) {
			Assert.notNull(listener, "listener must not be null");
			Assert.notNull(listener.eventType(), () -> "Listener " + listener + " has no event type");
			this.listeners.add(listener);
			return this;
		}

		/**
		 * Install an interceptor, always running inline.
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
			return builder;
		}

		public ExecutionPipeline build() {
			return (this.hooks.isEmpty() && this.listeners.isEmpty() && this.interceptors.isEmpty() ? NONE
					: new ExecutionPipeline(null, List.copyOf(this.hooks), List.copyOf(this.listeners),
							List.copyOf(this.interceptors)));
		}

	}

}
