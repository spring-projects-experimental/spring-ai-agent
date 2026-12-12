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

import java.lang.reflect.Method;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Function;

import org.apache.commons.logging.Log;
import org.apache.commons.logging.LogFactory;
import org.jspecify.annotations.Nullable;

import org.springframework.ai.agent.SelectionPolicy.BranchState;
import org.springframework.ai.agent.SelectionPolicy.Selection;
import org.springframework.util.Assert;

/**
 * Engine running {@link Branch branches} concurrently, each on its own thread and nested
 * context, until a {@link SelectionPolicy} selects some of them, typically for the
 * {@link org.springframework.ai.agent.graph.builtins.AgentNodes#parallel(String, java.util.List, SelectionPolicy)
 * parallel nodes}.
 *
 * <p>
 * Branch contexts are named {@code name[branch]}, have the {@link #BRANCH} attribute, and
 * get a conversation derived by a forked or isolated propagation, never merged back.
 * Branches run on virtual threads on Java 21+, without the {@link ThreadLocal}s of the
 * caller.
 *
 * <p>
 * Once the policy decided, the other branches are cancelled by interrupting their
 * threads, and every started branch ends before the execution returns or throws, so that
 * no branch publishes events afterwards. A branch throwing an
 * {@link InteractionRequiredException} ends the execution at once, the exception being
 * thrown as is. Interrupting the caller, for example by {@link AgentRun#cancel()
 * cancelling} the run, cancels the branches and throws a
 * {@link java.util.concurrent.CancellationException}.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 */
public final class ParallelExecution {

	/**
	 * Attribute set on the context of each branch, so visible to the contexts nested in
	 * it: durability features save no state there, since parallel executions are executed
	 * again as a whole on resume.
	 */
	public static final AttributeKey<Boolean> BRANCH = AttributeKey.of("spring-ai-parallel-branch", Boolean.class);

	private ParallelExecution() {
	}

	/**
	 * Run the given branches concurrently until the policy selects some of them, cancel
	 * the other ones, and return one output per branch, in declaration order,
	 * {@code null} for the branches not selected, once every started branch ended.
	 * @param context the parent of the branch contexts
	 * @param name the name of the execution, prefixing the names of the branch contexts
	 * @param branches the branches, with unique names
	 * @param policy selects the branches, and decides when to stop waiting for the other
	 * ones
	 * @param propagation derives the branch conversations, not delegating
	 * @return the outputs of the branches, in declaration order, {@code null} for the
	 * branches not selected
	 * @throws IllegalArgumentException if the branch names are not unique, or the
	 * propagation is delegating
	 * @throws IllegalStateException if a resume state is pending on {@code context}, if
	 * the policy cannot be satisfied, or misbehaves
	 */
	public static <T> List<@Nullable T> execute(ExecutionContext context, String name,
			List<? extends Branch<? extends T>> branches, SelectionPolicy<T> policy,
			ExecutionContextPropagation propagation) {
		return new Execution<T>(context, name, branches, policy, propagation).run();
	}

	private static RuntimeException rethrow(Throwable failure) {
		if (failure instanceof RuntimeException runtimeException) {
			throw runtimeException;
		}
		if (failure instanceof Error error) {
			throw error;
		}
		throw new IllegalStateException(failure);
	}

	/**
	 * A branch of a parallel execution.
	 *
	 * @param name the name of the branch, unique among the branches of the parallel
	 * execution
	 * @param body executes the branch on its context and thread, returning its output
	 * @param <T> the output type of the branch
	 */
	public record Branch<T>(String name, Function<ExecutionContext, ? extends T> body) {
	}

	/**
	 * A parallel execution, whose branch states and policy are managed by the caller.
	 */
	private static final class Execution<T> {

		private final String name;

		private final SelectionPolicy<T> policy;

		private final @Nullable Duration timeout;

		private final List<Runnable> tasks;

		private final List<BranchState<T>> states;

		/**
		 * The read-only view of {@link #states} given to the policy.
		 */
		private final List<BranchState<T>> statesView;

		private final BlockingQueue<Completion<T>> completions = new LinkedBlockingQueue<>();

		private int completed;

		private @Nullable Long deadline;

		Execution(ExecutionContext context, String name, List<? extends Branch<? extends T>> branches,
				SelectionPolicy<T> policy, ExecutionContextPropagation propagation) {
			Assert.isTrue(!propagation.updatesParentOnCompletion(), () -> "Parallel execution '" + name
					+ "' cannot use " + propagation + ", use FORKED or ISOLATED: branches join through their outputs");
			// The first nested context would take it over
			Assert.state(!context.hasResumeState(),
					() -> "Parallel execution '" + name + "' cannot resume from the state pending at path '"
							+ context.getPath() + "': parallel executions are executed again as a whole");
			this.name = name;
			this.policy = policy;
			this.timeout = policy.getTimeout();
			// On the calling thread, before any branch starts
			List<Runnable> tasks = new ArrayList<>(branches.size());
			List<BranchState<T>> states = new ArrayList<>(branches.size());
			Set<String> names = new HashSet<>();
			for (Branch<? extends T> branch : branches) {
				Assert.isTrue(names.add(branch.name()),
						() -> "Parallel execution '" + name + "' has several branches named '" + branch.name() + "'");
				ExecutionContext branchContext = context.nested(name + "[" + branch.name() + "]", propagation);
				branchContext.setAttribute(BRANCH, true);
				int index = tasks.size();
				tasks.add(() -> runBranch(index, branch, branchContext));
				states.add(BranchState.pending(branch.name()));
			}
			this.tasks = tasks;
			this.states = states;
			this.statesView = Collections.unmodifiableList(states);
		}

		/**
		 * Start the branches, skipped if decided before they run, wait for all of them to
		 * end, and return the outcome.
		 * @throws RunCancellationException if the calling thread was interrupted, the
		 * interrupt flag being set again
		 */
		List<@Nullable T> run() {
			try {
				if (Thread.interrupted()) {
					throw new InterruptedException();
				}
				this.deadline = (this.timeout != null) ? System.nanoTime() + TimeUnit.NANOSECONDS.convert(this.timeout)
						: null;
				List<@Nullable T> outputs = select(isTimedOut());
				if (outputs != null) {
					return outputs;
				}
				ExecutorService executor = AgentThreads.createExecutor("agent-parallel-");
				try {
					for (Runnable task : this.tasks) {
						executor.execute(task);
					}
					while (true) {
						Completion<T> completion = nextCompletion();
						if (completion != null) {
							this.states.set(completion.index(),
									new BranchState<>(this.states.get(completion.index()).name(), this.completed++,
											completion.output(), completion.failure()));
							if (completion.failure() instanceof InteractionRequiredException interaction) {
								throw interaction;
							}
						}
						outputs = select(completion == null);
						if (outputs != null) {
							return outputs;
						}
					}
				}
				finally {
					stop(executor);
				}
			}
			catch (InterruptedException ex) {
				Thread.currentThread().interrupt();
				throw new RunCancellationException(ex);
			}
		}

		/**
		 * Cancel the branches and wait for their actual termination, even if the caller
		 * is interrupted while waiting, so no branch publishes events afterwards.
		 */
		private void stop(ExecutorService executor) throws InterruptedException {
			executor.shutdownNow();
			InterruptedException interruption = null;
			while (!executor.isTerminated()) {
				try {
					executor.awaitTermination(Long.MAX_VALUE, TimeUnit.NANOSECONDS);
				}
				catch (InterruptedException ex) {
					interruption = ex;
				}
			}
			if (interruption != null) {
				throw interruption;
			}
			if (Thread.interrupted()) {
				throw new InterruptedException();
			}
		}

		/**
		 * Return the next completion, or null once the deadline elapsed.
		 */
		private @Nullable Completion<T> nextCompletion() throws InterruptedException {
			if (this.deadline == null) {
				return this.completions.take();
			}
			Completion<T> completion = this.completions.poll(this.deadline - System.nanoTime(), TimeUnit.NANOSECONDS);
			if (completion == null) {
				// Include a completion recorded before the deadline, being enqueued
				synchronized (this.completions) {
					completion = this.completions.poll();
				}
			}
			return completion;
		}

		private boolean isTimedOut() {
			return this.deadline != null && System.nanoTime() - this.deadline >= 0;
		}

		private void runBranch(int index, Branch<? extends T> branch, ExecutionContext context) {
			if (Thread.currentThread().isInterrupted() || isTimedOut()) {
				return;
			}
			T output = null;
			Throwable failure = null;
			try {
				output = branch.body().apply(context);
			}
			catch (Throwable ex) {
				failure = ex;
			}
			// Completions recorded after the deadline are ignored
			synchronized (this.completions) {
				if (!isTimedOut()) {
					this.completions.add(new Completion<>(index, output, failure));
				}
			}
		}

		/**
		 * Consult the policy, returning null while it is waiting, which it cannot do once
		 * its timeout elapsed.
		 */
		private @Nullable List<@Nullable T> select(boolean timedOut) {
			Selection selection = this.policy.select(this.statesView, timedOut);
			if (selection instanceof Selection.Selected selected) {
				return outputs(selected.indices());
			}
			if (selection instanceof Selection.Unsatisfiable unsatisfiable) {
				throw unsatisfied(unsatisfiable.reason(), timedOut);
			}
			if (selection instanceof Selection.Failed failed) {
				throw rethrow(failed.failure());
			}
			if (timedOut) {
				throw unsatisfied("%d of the %d branches completed".formatted(this.completed, this.states.size()),
						true);
			}
			Assert.state(this.completed < this.states.size(), () -> "The selection policy of parallel execution '"
					+ this.name + "' keeps waiting although every branch completed");
			return null;
		}

		/**
		 * Return one output per branch, in declaration order, {@code null} for the
		 * branches not at the given indices.
		 */
		private List<@Nullable T> outputs(List<Integer> indices) {
			List<@Nullable T> outputs = new ArrayList<>(Collections.<@Nullable T>nCopies(this.states.size(), null));
			for (int index : indices) {
				Assert.state(index >= 0 && index < this.states.size() && this.states.get(index).succeeded(),
						() -> "The selection policy of parallel execution '" + this.name + "' selected branch " + index
								+ ", which did not succeed");
				outputs.set(index, this.states.get(index).output());
			}
			return Collections.<@Nullable T>unmodifiableList(outputs);
		}

		/**
		 * Return the exception thrown when the policy cannot be satisfied, caused by the
		 * failures of the branches, in completion order.
		 */
		private IllegalStateException unsatisfied(String reason, boolean timedOut) {
			List<Throwable> failures = this.states.stream()
				.filter(BranchState::failed)
				.sorted(Comparator.comparingInt(BranchState::completionOrder))
				.map(BranchState::failure)
				.toList();
			Throwable cause = (failures.isEmpty() ? null : failures.get(0));
			IllegalStateException ex = new IllegalStateException("Parallel execution '" + this.name
					+ "' cannot be satisfied" + (timedOut ? " within " + this.timeout : "") + ": " + reason, cause);
			for (Throwable failure : failures) {
				if (failure != cause) {
					ex.addSuppressed(failure);
				}
			}
			return ex;
		}

	}

	private record Completion<T>(int index, @Nullable T output, @Nullable Throwable failure) {
	}

	/**
	 * Executors for {@link ParallelExecution} branches: a virtual thread per task on Java
	 * 21+, or else cached daemon platform threads, so that a task never waits for another
	 * one.
	 */
	private static final class AgentThreads {

		private static final Log logger = LogFactory.getLog(AgentThreads.class);

		private static final AtomicInteger COUNTER = new AtomicInteger();

		/**
		 * {@code Executors.newVirtualThreadPerTaskExecutor()}, or {@code null} before
		 * Java 21.
		 */
		private static final @Nullable Method NEW_VIRTUAL_THREAD_EXECUTOR = newVirtualThreadExecutorMethod();

		private AgentThreads() {
		}

		/**
		 * Create an executor, naming its platform threads, if any, with the given prefix.
		 */
		static ExecutorService createExecutor(String threadNamePrefix) {
			if (NEW_VIRTUAL_THREAD_EXECUTOR != null) {
				try {
					return (ExecutorService) NEW_VIRTUAL_THREAD_EXECUTOR.invoke(null);
				}
				catch (ReflectiveOperationException ex) {
					throw new IllegalStateException("Cannot create a virtual thread executor", ex);
				}
			}
			return Executors.newCachedThreadPool(runnable -> {
				Thread thread = new Thread(runnable, threadNamePrefix + COUNTER.incrementAndGet());
				thread.setDaemon(true);
				return thread;
			});
		}

		private static @Nullable Method newVirtualThreadExecutorMethod() {
			try {
				return Executors.class.getMethod("newVirtualThreadPerTaskExecutor");
			}
			catch (NoSuchMethodException ex) {
				logger.debug("Virtual threads not available, falling back to platform threads", ex);
				return null;
			}
		}

	}

}
