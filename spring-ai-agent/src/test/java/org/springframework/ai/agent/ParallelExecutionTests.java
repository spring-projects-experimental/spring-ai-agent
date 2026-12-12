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

import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CancellationException;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Function;

import io.spring.streamsource.BlockingQueueExchange;
import org.jspecify.annotations.Nullable;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import org.springframework.ai.agent.ParallelExecution.Branch;
import org.springframework.ai.agent.SelectionPolicy.Selection;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;
import static org.assertj.core.api.Assertions.assertThatIllegalArgumentException;
import static org.assertj.core.api.Assertions.assertThatIllegalStateException;

/**
 * Tests for {@link ParallelExecution}.
 *
 * @author Sebastien Deleuze
 */
@Timeout(10)
class ParallelExecutionTests {

	private final ExecutionContext context = ExecutionContext.root(RunIdentification.random(),
			TestContexts.EMPTY_PIPELINE);

	/**
	 * The branches that were interrupted, by name.
	 */
	private final Set<String> interrupted = ConcurrentHashMap.newKeySet();

	/**
	 * The branches that ended, by name.
	 */
	private final Set<String> ended = ConcurrentHashMap.newKeySet();

	@Test
	void branchesOverlapAndReturnInDeclarationOrder() {
		CountDownLatch barrier = new CountDownLatch(3);
		List<Branch<String>> branches = List.of(barrierBranch("a", barrier), barrierBranch("b", barrier),
				barrierBranch("c", barrier));

		List<String> outputs = ParallelExecution.execute(this.context, "letters", branches, SelectionPolicy.all(),
				ExecutionContextPropagation.FORKED);

		assertThat(outputs).containsExactly("a", "b", "c");
	}

	@Test
	void outputsAreInDeclarationOrderRegardlessOfCompletionOrder() {
		CountDownLatch lastDone = new CountDownLatch(1);
		List<Branch<String>> branches = List.of(new Branch<>("first", ctx -> {
			await(lastDone);
			return "first";
		}), new Branch<>("last", ctx -> {
			lastDone.countDown();
			return "last";
		}));

		assertThat(ParallelExecution.execute(this.context, "order", branches, SelectionPolicy.all(),
				ExecutionContextPropagation.FORKED))
			.containsExactly("first", "last");
	}

	@Test
	void noBranchesGiveAnEmptyList() {
		assertThat(ParallelExecution.<String>execute(this.context, "none", List.of(), SelectionPolicy.all(),
				ExecutionContextPropagation.FORKED))
			.isEmpty();
	}

	@Test
	void branchesAreValidated() {
		Branch<String> branch = new Branch<>("a", ctx -> "a");

		assertThatIllegalArgumentException()
			.isThrownBy(() -> ParallelExecution.execute(this.context, "duplicates", List.of(branch, branch),
					SelectionPolicy.all(), ExecutionContextPropagation.FORKED))
			.withMessageContaining("several branches named 'a'");
	}

	@Test
	void branchesRunOnNestedContexts() {
		List<@Nullable Boolean> withinBranch = new CopyOnWriteArrayList<>();
		ExecutionContext parent = this.context.nested("outer");
		Function<ExecutionContext, String> body = ctx -> {
			withinBranch.add(ctx.getAttribute(ParallelExecution.BRANCH));
			// Within a subgraph and a subagent of the branch
			withinBranch.add(ctx.nested("part").getAttribute(ParallelExecution.BRANCH));
			withinBranch.add(ExecutionContext
				.nested(ctx, TestContexts.EMPTY_PIPELINE, "sub", ExecutionContextPropagation.ISOLATED)
				.getAttribute(ParallelExecution.BRANCH));
			return ctx.getPath();
		};

		List<String> outputs = ParallelExecution.execute(parent, "reviews",
				List.of(new Branch<>("security", body), new Branch<>("style", body)), SelectionPolicy.all(),
				ExecutionContextPropagation.FORKED);

		assertThat(outputs).containsExactly("outer/reviews[security]/", "outer/reviews[style]/");
		assertThat(withinBranch).hasSize(6).containsOnly(true);
		assertThat(parent.getAttribute(ParallelExecution.BRANCH)).isNull();
	}

	@Test
	void delegatedPropagationIsRejected() {
		Branch<String> branch = new Branch<>("a", ctx -> "a");

		assertThatIllegalArgumentException()
			.isThrownBy(() -> ParallelExecution.execute(this.context, "delegated", List.of(branch),
					SelectionPolicy.all(), ExecutionContextPropagation.DELEGATED))
			.withMessageContaining("use FORKED or ISOLATED");
		assertThatIllegalArgumentException()
			.isThrownBy(
					() -> ParallelExecution
						.execute(this.context, "delegated", List.of(branch), SelectionPolicy.first(),
								ExecutionContextPropagation.builder().build())
						.get(0))
			.withMessageContaining("use FORKED or ISOLATED");
	}

	@Test
	void pendingResumeStateIsNotTakenOverByABranch() {
		this.context.setResumeState(ResumeState.forLeaf("node", List.of(), Map.of(), null));
		Branch<String> branch = new Branch<>("a", ctx -> "a");

		assertThatIllegalStateException()
			.isThrownBy(() -> ParallelExecution.execute(this.context, "reviews", List.of(branch), SelectionPolicy.all(),
					ExecutionContextPropagation.FORKED))
			.withMessageContaining("Parallel execution 'reviews' cannot resume");
		assertThat(this.context.hasResumeState()).isTrue();
	}

	@Test
	void firstFailureCancelsTheOtherBranchesAndIsThrownOnceTheyEnded() {
		CountDownLatch started = new CountDownLatch(2);
		IllegalStateException failure = new IllegalStateException("real failure");
		List<Branch<String>> branches = List.of(blockingBranch("slow1", started), new Branch<>("failing", ctx -> {
			await(started);
			throw failure;
		}), blockingBranch("slow2", started));

		assertThatIllegalStateException()
			.isThrownBy(() -> ParallelExecution.execute(this.context, "failFast", branches, SelectionPolicy.all(),
					ExecutionContextPropagation.FORKED))
			.isSameAs(failure)
			// The failures of the cancelled branches are not suppressed
			.satisfies(ex -> assertThat(ex.getSuppressed()).isEmpty());
		assertThat(this.interrupted).containsExactlyInAnyOrder("slow1", "slow2");
		assertThat(this.ended).containsExactlyInAnyOrder("slow1", "slow2");
		assertThat(Thread.currentThread().isInterrupted()).isFalse();
	}

	@Test
	void interactionRequiredIsThrownAsIs() {
		CountDownLatch started = new CountDownLatch(1);
		InteractionRequiredException interruption = new InteractionRequiredException("approve?",
				this.context.getRunId(), "approval");
		List<Branch<String>> branches = List.of(blockingBranch("slow", started), new Branch<>("approval", ctx -> {
			await(started);
			throw interruption;
		}));

		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> ParallelExecution.execute(this.context, "withApproval", branches, SelectionPolicy.all(),
					ExecutionContextPropagation.FORKED))
			.isSameAs(interruption);
		assertThat(this.interrupted).containsExactly("slow");
	}

	@Test
	void firstReturnsTheWinnerOnceTheLosersEnded() {
		CountDownLatch started = new CountDownLatch(2);
		List<Branch<String>> branches = List.of(blockingBranch("slow1", started), blockingBranch("slow2", started),
				new Branch<>("fast", ctx -> {
					await(started);
					return "fast";
				}));

		List<String> outputs = ParallelExecution.execute(this.context, "race", branches, SelectionPolicy.first(),
				ExecutionContextPropagation.FORKED);

		assertThat(outputs).containsExactly(null, null, "fast");
		assertThat(this.interrupted).containsExactlyInAnyOrder("slow1", "slow2");
		assertThat(this.ended).containsExactlyInAnyOrder("slow1", "slow2");
	}

	@Test
	void firstIgnoresFailuresWhileABranchCanStillWin() {
		CountDownLatch failed = new CountDownLatch(1);
		List<Branch<String>> branches = List.of(new Branch<>("failing", ctx -> {
			failed.countDown();
			throw new IllegalStateException("failure");
		}), new Branch<>("winner", ctx -> {
			await(failed);
			return "winner";
		}));

		assertThat(ParallelExecution.execute(this.context, "race", branches, SelectionPolicy.first(),
				ExecutionContextPropagation.FORKED))
			.containsExactly(null, "winner");
	}

	@Test
	void firstThrowsOnceAllFailedCausedByTheirFailuresInCompletionOrder() {
		IllegalStateException first = new IllegalStateException("first");
		IllegalStateException second = new IllegalStateException("second");
		CountDownLatch secondFailed = new CountDownLatch(1);
		SelectionPolicy<String> firstPolicy = SelectionPolicy.first();
		// Records the failure of the second branch before the first one fails
		SelectionPolicy<String> policy = (states, timedOut) -> {
			if (states.get(1).completed()) {
				secondFailed.countDown();
			}
			return firstPolicy.select(states, timedOut);
		};
		List<Branch<String>> branches = List.of(new Branch<>("a", ctx -> {
			await(secondFailed);
			throw first;
		}), new Branch<>("b", ctx -> {
			throw second;
		}));

		assertThatIllegalStateException()
			.isThrownBy(() -> ParallelExecution.execute(this.context, "race", branches, policy,
					ExecutionContextPropagation.FORKED))
			.withMessage("Parallel execution 'race' cannot be satisfied: 0 of the 2 branches succeeded, 1 required")
			.withCause(second)
			.satisfies(ex -> assertThat(ex.getSuppressed()).containsExactly(first));
	}

	@Test
	void firstWithoutBranchesCannotBeSatisfied() {
		assertThatIllegalStateException()
			.isThrownBy(() -> ParallelExecution.<String>execute(this.context, "none", List.of(),
					SelectionPolicy.first(), ExecutionContextPropagation.FORKED))
			.withMessage("Parallel execution 'none' cannot be satisfied: 0 of the 0 branches succeeded, 1 required")
			.withNoCause();
	}

	@Test
	void selectedBranchesAreReturnedInDeclarationOrderAndTheOtherOnesCancelled() {
		CountDownLatch started = new CountDownLatch(1);
		CountDownLatch thirdDone = new CountDownLatch(1);
		List<Branch<String>> branches = List.of(blockingBranch("slow", started), new Branch<>("second", ctx -> {
			await(thirdDone);
			return "second";
		}), new Branch<>("third", ctx -> {
			await(started);
			thirdDone.countDown();
			return "third";
		}));

		assertThat(ParallelExecution.execute(this.context, "firstTwo", branches, SelectionPolicy.first(2),
				ExecutionContextPropagation.FORKED))
			.containsExactly(null, "second", "third");
		assertThat(this.interrupted).containsExactly("slow");
		assertThat(this.ended).containsExactly("slow");
	}

	@Test
	void unsatisfiablePolicyWithoutFailuresThrowsWithoutCause() {
		List<Branch<String>> branches = List.of(new Branch<>("a", ctx -> "a"), new Branch<>("b", ctx -> "b"));

		assertThatIllegalStateException()
			.isThrownBy(() -> ParallelExecution.execute(this.context, "valid", branches,
					SelectionPolicy.firstMatching(output -> output.equals("c")), ExecutionContextPropagation.FORKED))
			.withMessage("Parallel execution 'valid' cannot be satisfied: "
					+ "0 of the 2 branches succeeded with a matching output, 1 required")
			.withNoCause();
	}

	@Test
	void timeoutExceedingNanosecondRangeStillAllowsBranchesToComplete() {
		List<Branch<String>> branches = List.of(new Branch<>("a", ctx -> "done"));

		assertThat(ParallelExecution.execute(this.context, "longTimeout", branches,
				SelectionPolicy.succeededWithin(Duration.ofMillis(Long.MAX_VALUE)), ExecutionContextPropagation.FORKED))
			.containsExactly("done");
	}

	@Test
	void zeroTimeoutDoesNotStartBranchesOrAcceptTheirOutputs() {
		List<String> started = new CopyOnWriteArrayList<>();
		List<Branch<String>> branches = new ArrayList<>();
		for (int i = 0; i < 1000; i++) {
			String name = "branch" + i;
			branches.add(new Branch<>(name, ctx -> {
				started.add(name);
				return name;
			}));
		}

		assertThatIllegalStateException()
			.isThrownBy(() -> ParallelExecution.execute(this.context, "expired", branches,
					SelectionPolicy.succeededWithin(Duration.ZERO), ExecutionContextPropagation.FORKED))
			.withMessage(
					"Parallel execution 'expired' cannot be satisfied within PT0S: 0 of the 1000 branches succeeded, 1 required");
		assertThat(started).isEmpty();
	}

	@Test
	void timeoutDoesNotSelectAnOutputReturnedDuringCancellation() {
		List<String> returned = new CopyOnWriteArrayList<>();
		Branch<String> late = new Branch<>("late", ctx -> {
			try {
				Thread.sleep(60_000);
			}
			catch (InterruptedException ex) {
				Thread.currentThread().interrupt();
			}
			returned.add("late");
			return "late";
		});

		assertThatIllegalStateException()
			.isThrownBy(() -> ParallelExecution.execute(this.context, "expired", List.of(late),
					SelectionPolicy.succeededWithin(Duration.ofMillis(200)), ExecutionContextPropagation.FORKED))
			.withMessageContaining("cannot be satisfied within PT0.2S: 0 of the 1 branches succeeded");
		assertThat(returned).containsExactly("late");
	}

	@Test
	void timeoutRejectsALateCompletionQueuedWhileThePolicyWasRunning() {
		CountDownLatch releaseLate = new CountDownLatch(1);
		CountDownLatch lateReturned = new CountDownLatch(1);
		AtomicReference<Thread> lateThread = new AtomicReference<>();
		SelectionPolicy<String> atLeastOne = SelectionPolicy.atLeast(1);
		SelectionPolicy<String> policy = (states, timedOut) -> {
			if (states.get(0).succeeded() && !timedOut) {
				// Let the deadline expire before the second branch can return.
				sleep(1000);
				releaseLate.countDown();
				awaitBranchReturned(lateThread, lateReturned);
			}
			return atLeastOne.select(states, timedOut);
		};
		List<Branch<String>> branches = List.of(new Branch<>("fast", ctx -> "fast"), new Branch<>("late", ctx -> {
			lateThread.set(Thread.currentThread());
			await(releaseLate);
			lateReturned.countDown();
			return "late";
		}));

		assertThat(ParallelExecution.execute(this.context, "queued", branches,
				policy.withTimeout(Duration.ofSeconds(1)), ExecutionContextPropagation.FORKED))
			.containsExactly("fast", null);
	}

	@Test
	void queuedCompletionsBeforeTheDeadlineAreSelectedEvenWhenProcessedLater() {
		CountDownLatch releaseSecond = new CountDownLatch(1);
		CountDownLatch secondReturned = new CountDownLatch(1);
		AtomicReference<Thread> secondThread = new AtomicReference<>();
		SelectionPolicy<String> atLeastOne = SelectionPolicy.atLeast(1);
		SelectionPolicy<String> policy = (states, timedOut) -> {
			if (states.get(0).succeeded() && !states.get(1).completed()) {
				releaseSecond.countDown();
				awaitBranchReturned(secondThread, secondReturned);
				// The second completion is queued before the deadline, processed after
				// it.
				sleep(1000);
			}
			return atLeastOne.select(states, timedOut);
		};
		List<Branch<String>> branches = List.of(new Branch<>("first", ctx -> "first"), new Branch<>("second", ctx -> {
			secondThread.set(Thread.currentThread());
			await(releaseSecond);
			secondReturned.countDown();
			return "second";
		}));

		assertThat(ParallelExecution.execute(this.context, "queued", branches,
				policy.withTimeout(Duration.ofSeconds(1)), ExecutionContextPropagation.FORKED))
			.containsExactly("first", "second");
	}

	@Test
	void timeoutSelectsTheBranchesThatSucceededInTimeOnceTheOtherOnesEnded() {
		CountDownLatch started = new CountDownLatch(1);
		List<Branch<String>> branches = List.of(new Branch<>("fast", ctx -> "fast"), blockingBranch("slow", started));

		assertThat(ParallelExecution.execute(this.context, "bestEffort", branches,
				SelectionPolicy.succeededWithin(Duration.ofMillis(200)), ExecutionContextPropagation.FORKED))
			.containsExactly("fast", null);
		assertThat(this.interrupted).containsExactly("slow");
		assertThat(this.ended).containsExactly("slow");
	}

	@Test
	void customPolicyIsConsultedBeforeTheBranchesStartThenOnEachCompletion() {
		List<String> consultations = new ArrayList<>();
		Thread caller = Thread.currentThread();
		CountDownLatch firstCompleted = new CountDownLatch(1);
		SelectionPolicy<String> policy = (states, timedOut) -> {
			assertThat(Thread.currentThread()).isSameAs(caller);
			consultations.add(String.join(",", states.stream().map(s -> s.name() + s.completionOrder()).toList()));
			if (states.get(0).completed()) {
				firstCompleted.countDown();
			}
			return (states.get(1).succeeded() ? Selection.of(1) : Selection.waiting());
		};
		CountDownLatch started = new CountDownLatch(1);
		List<Branch<String>> branches = List.of(new Branch<>("a", ctx -> "a"), new Branch<>("b", ctx -> {
			await(firstCompleted);
			// Otherwise skipped rather than cancelled
			await(started);
			return "b";
		}), blockingBranch("c", started));

		assertThat(
				ParallelExecution.execute(this.context, "custom", branches, policy, ExecutionContextPropagation.FORKED))
			.containsExactly(null, "b", null);
		assertThat(consultations).containsExactly("a-1,b-1,c-1", "a0,b-1,c-1", "a0,b1,c-1");
		assertThat(this.interrupted).containsExactly("c");
	}

	@Test
	void policyFailureIsThrownAsIs() {
		IllegalStateException failure = new IllegalStateException("policy failure");
		SelectionPolicy<String> policy = (states, timedOut) -> {
			if (states.get(0).completed()) {
				throw failure;
			}
			return Selection.waiting();
		};

		assertThatIllegalStateException()
			.isThrownBy(() -> ParallelExecution.execute(this.context, "custom", List.of(new Branch<>("a", ctx -> "a")),
					policy, ExecutionContextPropagation.FORKED))
			.isSameAs(failure);
	}

	@Test
	void policyKeepingWaitingOnceEveryBranchCompletedFails() {
		SelectionPolicy<String> policy = (states, timedOut) -> Selection.waiting();

		assertThatIllegalStateException()
			.isThrownBy(() -> ParallelExecution.execute(this.context, "custom", List.of(new Branch<>("a", ctx -> "a")),
					policy, ExecutionContextPropagation.FORKED))
			.withMessageContaining("of parallel execution 'custom' keeps waiting although every branch completed");
	}

	@Test
	void policyKeepingWaitingOnceItsTimeoutElapsedCannotBeSatisfied() {
		CountDownLatch started = new CountDownLatch(1);
		List<Branch<String>> branches = List.of(new Branch<>("fast", ctx -> "fast"), blockingBranch("slow", started));

		assertThatIllegalStateException().isThrownBy(() -> ParallelExecution.execute(this.context, "reviews", branches,
				SelectionPolicy.<String>all().withTimeout(Duration.ofMillis(50)), ExecutionContextPropagation.FORKED))
			.withMessage(
					"Parallel execution 'reviews' cannot be satisfied within PT0.05S: 1 of the 2 branches completed")
			.withNoCause();
		assertThat(this.interrupted).containsExactly("slow");
	}

	@Test
	void policySelectingABranchThatDidNotSucceedFails() {
		SelectionPolicy<String> policy = (states,
				timedOut) -> (states.get(0).completed() ? Selection.of(0) : Selection.waiting());
		List<Branch<String>> branches = List.of(new Branch<>("failing", ctx -> {
			throw new IllegalStateException("failure");
		}));

		assertThatIllegalStateException()
			.isThrownBy(() -> ParallelExecution.execute(this.context, "custom", branches, policy,
					ExecutionContextPropagation.FORKED))
			.withMessageContaining("of parallel execution 'custom' selected branch 0, which did not succeed");
	}

	@Test
	void firstThrowsAnInteractionRequiredAtOnce() {
		CountDownLatch started = new CountDownLatch(1);
		InteractionRequiredException interruption = new InteractionRequiredException("approve?",
				this.context.getRunId(), "approval");
		List<Branch<String>> branches = List.of(blockingBranch("slow", started), new Branch<>("approval", ctx -> {
			await(started);
			throw interruption;
		}));

		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> ParallelExecution
				.execute(this.context, "race", branches, SelectionPolicy.first(), ExecutionContextPropagation.FORKED)
				.get(0))
			.isSameAs(interruption);
		assertThat(this.interrupted).containsExactly("slow");
	}

	@Test
	void interruptingTheCallingThreadCancelsTheBranches() throws Exception {
		CountDownLatch started = new CountDownLatch(2);
		AtomicReference<Throwable> thrown = new AtomicReference<>();
		AtomicReference<Boolean> interruptFlag = new AtomicReference<>();
		Thread caller = new Thread(() -> {
			try {
				ParallelExecution.execute(this.context, "closed",
						List.of(blockingBranch("a", started), blockingBranch("b", started)), SelectionPolicy.all(),
						ExecutionContextPropagation.FORKED);
			}
			catch (Throwable ex) {
				thrown.set(ex);
			}
			interruptFlag.set(Thread.currentThread().isInterrupted());
		});
		caller.start();
		assertThat(started.await(5, TimeUnit.SECONDS)).isTrue();

		caller.interrupt();
		caller.join();

		assertThat(thrown.get()).isInstanceOf(CancellationException.class);
		assertThat(AgentRun.isCancellation(thrown.get())).isTrue();
		assertThat(interruptFlag.get()).isTrue();
		assertThat(this.interrupted).containsExactlyInAnyOrder("a", "b");
		assertThat(this.ended).containsExactlyInAnyOrder("a", "b");
	}

	@Test
	void interruptionWhileDrainingStillWaitsForBranchCleanup() throws Exception {
		CountDownLatch started = new CountDownLatch(1);
		CountDownLatch cleaning = new CountDownLatch(1);
		CountDownLatch releaseCleanup = new CountDownLatch(1);
		AtomicReference<Throwable> failure = new AtomicReference<>();
		AtomicReference<Boolean> interruptFlag = new AtomicReference<>();
		Branch<String> slow = new Branch<>("slow", ctx -> {
			started.countDown();
			try {
				Thread.sleep(60_000);
			}
			catch (InterruptedException ex) {
				cleaning.countDown();
				assertThat(await(releaseCleanup)).isTrue();
			}
			this.ended.add("slow");
			return "slow";
		});
		Branch<String> fast = new Branch<>("fast", ctx -> {
			await(started);
			return "fast";
		});
		Thread caller = new Thread(() -> {
			try {
				ParallelExecution.execute(this.context, "cleanup", List.of(slow, fast), SelectionPolicy.first(),
						ExecutionContextPropagation.FORKED);
			}
			catch (Throwable ex) {
				failure.set(ex);
			}
			interruptFlag.set(Thread.currentThread().isInterrupted());
		});
		caller.start();
		try {
			assertThat(cleaning.await(5, TimeUnit.SECONDS)).isTrue();
			caller.interrupt();
			assertThat(caller.isAlive()).isTrue();
		}
		finally {
			releaseCleanup.countDown();
			caller.join();
		}

		assertThat(failure.get()).isInstanceOf(CancellationException.class);
		assertThat(interruptFlag.get()).isTrue();
		assertThat(this.ended).containsExactly("slow");
	}

	@Test
	void cancellingANestedBranchBlockedPublishingLeavesTheStreamOpen() throws Exception {
		// The stream of a run, whose consumer is slower than its producer
		BlockingQueueExchange<AgentEvent> stream = new BlockingQueueExchange<>(1);
		ExecutionContext root = ExecutionContext.root(RunIdentification.random(),
				TestContexts.EMPTY_PIPELINE.forRun(stream));
		root.getPipeline().publish(new TestEvent("first"));
		AtomicReference<Thread> senderThread = new AtomicReference<>();
		CountDownLatch watcherStarted = new CountDownLatch(1);
		CountDownLatch watcherCancelled = new CountDownLatch(1);
		AtomicReference<RuntimeException> publishFailure = new AtomicReference<>();
		Branch<String> sender = new Branch<>("sender", ctx -> {
			senderThread.set(Thread.currentThread());
			try {
				// Blocks until cancelled, since the consumer is not reading
				ctx.getPipeline().publish(new TestEvent("cancelled"));
			}
			catch (RuntimeException ex) {
				publishFailure.set(ex);
				throw ex;
			}
			return "sender";
		});
		// Cancelled right after the sender, by the inner parallel execution
		Branch<String> watcher = new Branch<>("watcher", ctx -> {
			watcherStarted.countDown();
			try {
				Thread.sleep(60_000);
			}
			catch (InterruptedException ex) {
				watcherCancelled.countDown();
				Thread.currentThread().interrupt();
			}
			return "watcher";
		});
		Branch<String> failing = new Branch<>("failing", ctx -> {
			awaitBlocked(senderThread);
			// Otherwise skipped rather than cancelled
			await(watcherStarted);
			throw new IllegalStateException("boom");
		});
		Branch<String> inner = new Branch<>("inner", ctx -> String.join(",", ParallelExecution.execute(ctx, "inner",
				List.of(sender, watcher), SelectionPolicy.all(), ExecutionContextPropagation.FORKED)));
		List<Branch<String>> branches = List.of(inner, failing);
		AtomicReference<Throwable> failure = new AtomicReference<>();
		Thread producer = new Thread(() -> {
			try {
				ParallelExecution.execute(root, "fan", branches, SelectionPolicy.all(),
						ExecutionContextPropagation.FORKED);
			}
			catch (Throwable ex) {
				failure.set(ex);
			}
			// The run goes on
			root.getPipeline().publish(new TestEvent("after"));
			stream.complete();
		});
		producer.start();
		// Once the watcher is cancelled, so is the sender, while blocked publishing
		assertThat(watcherCancelled.await(5, TimeUnit.SECONDS)).isTrue();
		while (publishFailure.get() == null) {
			Thread.onSpinWait();
		}

		List<AgentEvent> received = new ArrayList<>();
		while (stream.receiveNext()) {
			received.add(stream.next());
		}
		producer.join();

		// Not completed exceptionally by the interrupted send
		assertThat(received).containsExactly(new TestEvent("first"), new TestEvent("after"));
		assertThat(failure.get()).isInstanceOf(IllegalStateException.class).hasMessage("boom");
		assertThat(publishFailure.get()).isInstanceOf(CancellationException.class);
	}

	private Branch<String> barrierBranch(String name, CountDownLatch barrier) {
		return new Branch<>(name, ctx -> {
			barrier.countDown();
			// Fails unless all the branches run at once
			assertThat(await(barrier)).as("branches running at once").isTrue();
			return name;
		});
	}

	/**
	 * A branch blocking until interrupted, recording its interruption and end.
	 */
	private Branch<String> blockingBranch(String name, CountDownLatch started) {
		return new Branch<>(name, ctx -> {
			try {
				started.countDown();
				Thread.sleep(60_000);
				return name;
			}
			catch (InterruptedException ex) {
				this.interrupted.add(name);
				Thread.currentThread().interrupt();
				// Like a cancelled model call
				throw new IllegalStateException("noise of cancelled branch " + name, ex);
			}
			finally {
				this.ended.add(name);
			}
		});
	}

	private static boolean await(CountDownLatch latch) {
		try {
			return latch.await(5, TimeUnit.SECONDS);
		}
		catch (InterruptedException ex) {
			Thread.currentThread().interrupt();
			throw new IllegalStateException(ex);
		}
	}

	private static void sleep(long millis) {
		try {
			Thread.sleep(millis);
		}
		catch (InterruptedException ex) {
			Thread.currentThread().interrupt();
			throw new IllegalStateException(ex);
		}
	}

	/**
	 * Wait until the given thread is blocked, typically on a full queue.
	 */
	private static void awaitBlocked(AtomicReference<Thread> thread) {
		long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
		while (thread.get() == null || thread.get().getState() != Thread.State.WAITING) {
			if (System.nanoTime() > deadline) {
				throw new IllegalStateException("Timeout: the thread is not blocked");
			}
			Thread.onSpinWait();
		}
	}

	/**
	 * Wait until a virtual thread has terminated or a platform worker has returned to its
	 * executor's idle wait, after publishing its completion.
	 */
	private static void awaitBranchReturned(AtomicReference<Thread> thread, CountDownLatch returned) {
		assertThat(await(returned)).as("branch body returned").isTrue();
		long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
		while (thread.get() == null || (thread.get().getState() != Thread.State.TERMINATED
				&& thread.get().getState() != Thread.State.TIMED_WAITING)) {
			if (System.nanoTime() > deadline) {
				throw new IllegalStateException("Timeout: the branch has not returned");
			}
			Thread.onSpinWait();
		}
	}

	private record TestEvent(String path) implements AgentEvent {
	}

}
