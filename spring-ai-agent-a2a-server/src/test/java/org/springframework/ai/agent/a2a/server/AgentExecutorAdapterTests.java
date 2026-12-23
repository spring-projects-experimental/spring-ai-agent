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

package org.springframework.ai.agent.a2a.server;

import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Queue;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.BiConsumer;
import java.util.function.BiFunction;

import org.a2aproject.sdk.client.Client;
import org.a2aproject.sdk.client.ClientEvent;
import org.a2aproject.sdk.client.TaskEvent;
import org.a2aproject.sdk.client.TaskUpdateEvent;
import org.a2aproject.sdk.client.config.ClientConfig;
import org.a2aproject.sdk.server.agentexecution.RequestContext;
import org.a2aproject.sdk.server.events.InMemoryQueueManager;
import org.a2aproject.sdk.server.events.MainEventBus;
import org.a2aproject.sdk.server.events.MainEventBusProcessor;
import org.a2aproject.sdk.server.requesthandlers.DefaultRequestHandler;
import org.a2aproject.sdk.server.tasks.AgentEmitter;
import org.a2aproject.sdk.server.tasks.InMemoryPushNotificationConfigStore;
import org.a2aproject.sdk.server.tasks.InMemoryTaskStore;
import org.a2aproject.sdk.server.tasks.PushNotificationSender;
import org.a2aproject.sdk.spec.A2AClientException;
import org.a2aproject.sdk.spec.AgentCapabilities;
import org.a2aproject.sdk.spec.AgentCard;
import org.a2aproject.sdk.spec.AgentInterface;
import org.a2aproject.sdk.spec.Artifact;
import org.a2aproject.sdk.spec.CancelTaskParams;
import org.a2aproject.sdk.spec.DataPart;
import org.a2aproject.sdk.spec.InternalError;
import org.a2aproject.sdk.spec.Message;
import org.a2aproject.sdk.spec.Message.Role;
import org.a2aproject.sdk.spec.MessageSendConfiguration;
import org.a2aproject.sdk.spec.MessageSendParams;
import org.a2aproject.sdk.spec.Part;
import org.a2aproject.sdk.spec.TaskNotCancelableError;
import org.a2aproject.sdk.spec.TaskQueryParams;
import org.a2aproject.sdk.spec.TaskState;
import org.a2aproject.sdk.spec.TextPart;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.AbstractAgent;
import org.springframework.ai.agent.AbstractAgentBuilder;
import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.ResumeState;
import org.springframework.ai.agent.TurnHook;
import org.springframework.ai.agent.a2a.test.client.ExpectingClient;
import org.springframework.ai.agent.a2a.test.transport.InProcessClientTransport;
import org.springframework.ai.agent.a2a.test.transport.InProcessClientTransportConfig;
import org.springframework.ai.agent.a2a.test.transport.InProcessClientTransportProvider;
import org.springframework.ai.agent.checkpoint.CheckpointFeature;
import org.springframework.ai.agent.serialization.SerializableStorage.Key;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.util.Assert;
import org.springframework.util.ReflectionUtils;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatIllegalArgumentException;

/**
 * @author Eric Bottard
 * @author Ilayaperumal Gopinathan
 */

class AgentExecutorAdapterTests {

	private static ExecutorService executor;

	private AgentExecutorAdapter agentExecutor;

	@BeforeAll
	static void startExecutor() {
		executor = Executors.newCachedThreadPool();
	}

	@AfterAll
	static void stopExecutor() {
		executor.shutdownNow();
	}

	/**
	 * Test setup method that takes an {@link Agent} we want to expose via A2A, and
	 * <ul>
	 * <li>sets up A2A infrastructure</li>
	 * <li>wraps the agent as an {@link AgentExecutorAdapter}</li>
	 * <li>creates a card describing that server executor</li>
	 * <li>creates an A2A client that connects to this executor server (using in-process
	 * transport)</li>
	 * <li>returns that client object.</li>
	 * </ul>
	 */
	private Client clientTalkingTo(Agent<List<Part<?>>, List<Artifact>> agent, boolean clientStreaming)
			throws Exception {
		AgentCard card = AgentCard.builder()
			.name("test-agent")
			.description("Agent under test")
			.version("1.0")
			.capabilities(AgentCapabilities.builder().streaming(true).build())
			.defaultInputModes(List.of("text"))
			.defaultOutputModes(List.of("text"))
			.skills(List.of())
			.supportedInterfaces(
					List.of(new AgentInterface(InProcessClientTransportProvider.PROTOCOL, "inprocess://test")))
			.build();

		this.agentExecutor = AgentExecutorAdapter.builder(agent).build();

		InMemoryTaskStore taskStore = new InMemoryTaskStore();
		MainEventBus eventBus = new MainEventBus();
		InMemoryQueueManager queueManager = new InMemoryQueueManager(taskStore, eventBus);
		// Push notifications are not under test: a no-op sender is enough
		MainEventBusProcessor eventBusProcessor = new MainEventBusProcessor(eventBus, taskStore,
				PushNotificationSender.NOOP, queueManager);
		eventBusProcessor.start();
		DefaultRequestHandler handler = DefaultRequestHandler.builder()
			.agentExecutor(this.agentExecutor)
			.taskStore(taskStore)
			.queueManager(queueManager)
			.pushConfigStore(new InMemoryPushNotificationConfigStore())
			.mainEventBusProcessor(eventBusProcessor)
			.executor(executor)
			.eventConsumerExecutor(executor)
			.authorizationRequired(false)
			.pushNotificationsEnabled(false)
			.build();
		// To prevent timeouts in the non-streaming, non-trivial cases. The value cannot
		// be
		// configured outside of a CDI environment
		Field field = ReflectionUtils.findField(DefaultRequestHandler.class, "consumptionCompletionTimeoutSeconds");
		ReflectionUtils.makeAccessible(field);
		ReflectionUtils.setField(field, handler, 10);

		return Client.builder(card)
			.clientConfig(new ClientConfig.Builder().setStreaming(clientStreaming).build())
			.withTransport(InProcessClientTransport.class, new InProcessClientTransportConfig(handler))
			.build();
	}

	/**
	 * Cancel the task and wait until it is canceled. The result of the cancellation is
	 * not checked: the SDK distributes events asynchronously and returns the first event
	 * a cancellation receives, which may be a working status emitted before it.
	 */
	private static void cancelAndAwaitCanceled(Client client, String taskId) throws Exception {
		try {
			client.cancelTask(CancelTaskParams.builder().id(taskId).build(), null);
		}
		catch (A2AClientException ex) {
			if (!(ex.getCause() instanceof TaskNotCancelableError)) {
				throw ex;
			}
		}
		long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(10);
		TaskState state = client.getTask(new TaskQueryParams(taskId), null).status().state();
		while (state != TaskState.TASK_STATE_CANCELED && System.nanoTime() < deadline) {
			Thread.sleep(10);
			state = client.getTask(new TaskQueryParams(taskId), null).status().state();
		}
		assertThat(state).isEqualTo(TaskState.TASK_STATE_CANCELED);
	}

	@Test
	void builderRequiresADelegate() {
		assertThatIllegalArgumentException().isThrownBy(() -> AgentExecutorAdapter.builder(null))
			.withMessageContaining("delegate");
	}

	@SuppressWarnings("unchecked")
	private static Agent<List<Part<?>>, List<Artifact>> anyAgent() {
		return (Agent<List<Part<?>>, List<Artifact>>) java.lang.reflect.Proxy.newProxyInstance(
				Agent.class.getClassLoader(), new Class<?>[] { Agent.class }, (proxy, method, args) -> null);
	}

	@Test
	void builderRequiresAnEventsTranslator() {
		assertThatIllegalArgumentException()
			.isThrownBy(() -> AgentExecutorAdapter.builder(anyAgent()).eventsTranslator(null))
			.withMessageContaining("eventsTranslator");
	}

	@Test
	void interruptingTheExecutorThread() throws Exception {
		CountDownLatch started = new CountDownLatch(1);
		CountDownLatch interrupted = new CountDownLatch(1);
		Agent<List<Part<?>>, List<Artifact>> blockingAgent = CustomAgentBuilder.builder((parts, ctx) -> {
			started.countDown();
			try {
				Thread.sleep(60_000);
			}
			catch (InterruptedException e) {
				interrupted.countDown();
				throw new RuntimeException(e);
			}
			return List.of();
		}).build();
		AgentExecutorAdapter adapter = AgentExecutorAdapter.builder(blockingAgent).build();
		Message message = Message.builder().role(Role.ROLE_USER).parts(new TextPart("hello")).build();
		RequestContext context = new RequestContext.Builder()
			.setParams(MessageSendParams.builder().message(message).build())
			.setTaskId("taskId")
			.setContextId("contextId")
			.build();
		InMemoryQueueManager queueManager = new InMemoryQueueManager(new InMemoryTaskStore(), new MainEventBus());
		AgentEmitter emitter = new AgentEmitter(context, queueManager.createOrTap("taskId"));
		AtomicReference<Throwable> thrown = new AtomicReference<>();
		AtomicBoolean interruptFlag = new AtomicBoolean();

		Thread thread = new Thread(() -> {
			try {
				adapter.execute(context, emitter);
			}
			catch (Throwable ex) {
				thrown.set(ex);
				interruptFlag.set(Thread.currentThread().isInterrupted());
			}
		});
		thread.start();
		assertThat(started.await(10, TimeUnit.SECONDS)).isTrue();
		thread.interrupt();
		thread.join(10_000);

		assertThat(thread.isAlive()).isFalse();
		assertThat(thrown.get()).isInstanceOf(InternalError.class).hasMessageContaining("taskId");
		assertThat(interruptFlag).isTrue();
		assertThat(interrupted.await(10, TimeUnit.SECONDS)).describedAs("agent was interrupted").isTrue();
	}

	@Nested
	class NonStreamingClient {

		@Test
		void agentReturningNormally() throws Exception {
			Agent<List<Part<?>>, List<Artifact>> agent = CustomAgentBuilder
				.builder((parts, ctx) -> List
					.of(Artifact.builder().name("foobar").artifactId("aId").parts(new TextPart("result")).build()))
				.build();

			try (var expectingClient = new ExpectingClient(clientTalkingTo(agent, false))) {
				expectingClient.expectToReceiveTaskEvent(e -> {
					Artifact artifact = Artifact.builder()
						.name("foobar")
						.artifactId("aId")
						.parts(new TextPart("result"))
						.build();
					assertThat(e.getTask().artifacts()).contains(artifact);
				}).whenWeSend("hello");
			}

		}

		@Test
		void agentThrowing() throws Exception {
			Agent<List<Part<?>>, List<Artifact>> agent = CustomAgentBuilder.builder((parts, ctx) -> {
				throw new RuntimeException("kaboom");
			}).build();

			try (var expectingClient = new ExpectingClient(clientTalkingTo(agent, false))) {
				expectingClient
					.expectToReceiveTaskEvent(
							e -> assertThat(e.getTask().status().state()).isEqualTo(TaskState.TASK_STATE_FAILED))
					.whenWeSend("hello");
			}

		}

		@Test
		void agentTriggeringInterruption() throws Exception {
			Agent<List<Part<?>>, List<Artifact>> agent = CustomAgentBuilder.builder((parts, ctx) -> {
				throw new InteractionRequiredException(List.of(new TextPart("What's your age again?")), ctx.getRunId(),
						"");
			}).build();

			try (var expectingClient = new ExpectingClient(clientTalkingTo(agent, false))) {
				expectingClient.expectToReceiveTaskEvent(e -> {
					assertThat(e.getTask().status().state().isInterrupted()).isTrue();
					assertThat(e.getTask().status().message().parts())
						.containsExactly(new TextPart("What's your age again?"));
				}).whenWeSend("hello");
			}

		}

		@Test
		void cancellingARunningAgent() throws Exception {
			int runs = 50;
			CountDownLatch started = new CountDownLatch(runs);
			CountDownLatch interrupted = new CountDownLatch(runs);

			/** An agent that runs until it gets interrupted. */
			Agent<List<Part<?>>, List<Artifact>> blockingAgent = CustomAgentBuilder.builder((parts, ctx) -> {
				started.countDown();
				try {
					Thread.sleep(60_000);
				}
				catch (InterruptedException e) {
					interrupted.countDown();
					throw new RuntimeException(e);
				}
				return List.of();
			}).build();

			Client client = clientTalkingTo(blockingAgent, false);
			Queue<Throwable> failures = new ConcurrentLinkedQueue<>();
			List<Thread> threads = new ArrayList<>();

			for (int i = 0; i < runs; i++) {
				Thread t = new Thread(() -> {
					try {
						AtomicReference<String> taskId = new AtomicReference<>();
						Message message = Message.builder().role(Role.ROLE_USER).parts(new TextPart("hello")).build();
						MessageSendParams msp = MessageSendParams.builder()
							.message(message)
							.configuration(MessageSendConfiguration.builder().returnImmediately(true).build())
							.build();
						client.sendMessage(msp, List.of(new BiConsumer<ClientEvent, AgentCard>() {
							@Override
							public void accept(ClientEvent clientEvent, AgentCard agentCard) {
								if (clientEvent instanceof TaskEvent te) {
									taskId.set(te.getTask().id());
								}
								else if (clientEvent instanceof TaskUpdateEvent tue) {
									taskId.set(tue.getTask().id());
								}
							}
						}), null, null);
						assertThat(started.await(10, TimeUnit.SECONDS)).isTrue();
						cancelAndAwaitCanceled(client, taskId.get());

						assertThat(interrupted.await(10, TimeUnit.SECONDS)).describedAs("agent was interrupted")
							.isTrue();
					}
					catch (Throwable ex) {
						failures.add(ex);
					}
				});
				threads.add(t);
				t.start();
			}
			for (Thread t : threads) {
				t.join(30_000);
			}
			assertThat(failures).isEmpty();
		}

	}

	@Nested
	class StreamingClient {

		@Test
		void agentReturningNormally() throws Exception {
			Agent<List<Part<?>>, List<Artifact>> agent = CustomAgentBuilder
				.builder((parts, ctx) -> List
					.of(Artifact.builder().name("foobar").artifactId("aId").parts(new TextPart("result")).build()))
				.build();

			try (var expectingClient = new ExpectingClient(clientTalkingTo(agent, true))) {
				expectingClient
					.expectToEventuallyReceiveTaskStatusUpdateEvent(
							(e, su) -> assertThat(su.status().state()).isEqualTo(TaskState.TASK_STATE_SUBMITTED))
					// transition to working
					.expectToEventuallyReceiveTaskStatusUpdateEvent(
							(e, su) -> assertThat(su.status().state()).isEqualTo(TaskState.TASK_STATE_WORKING))
					.expectToEventuallyReceiveTaskArtifactUpdateEvent((e, au) -> {
						// then with artifact
						assertThat(e.getTask().status().state()).isEqualTo(TaskState.TASK_STATE_WORKING);
						assertThat(e.getTask().artifacts()).contains(Artifact.builder()
							.name("foobar")
							.artifactId("aId")
							.parts(new TextPart("result"))
							.build());
					})
					.expectToEventuallyReceiveTaskStatusUpdateEvent((e, su) -> {
						// then complete
						assertThat(e.getTask().status().state()).isEqualTo(TaskState.TASK_STATE_COMPLETED);
						assertThat(e.getTask().artifacts()).contains(Artifact.builder()
							.name("foobar")
							.artifactId("aId")
							.parts(new TextPart("result"))
							.build());
					})
					.whenWeSend("hello");
			}

		}

		@Test
		void agentThrowing() throws Exception {
			Agent<List<Part<?>>, List<Artifact>> agent = CustomAgentBuilder.builder((parts, ctx) -> {
				throw new RuntimeException("kaboom");
			}).build();

			try (var expectingClient = new ExpectingClient(clientTalkingTo(agent, true))) {
				expectingClient
					.expectToEventuallyReceiveTaskStatusUpdateEvent(
							(e, su) -> assertThat(su.status().state()).isEqualTo(TaskState.TASK_STATE_SUBMITTED))
					// transition to working
					.expectToEventuallyReceiveTaskStatusUpdateEvent(
							(e, su) -> assertThat(su.status().state()).isEqualTo(TaskState.TASK_STATE_WORKING))
					// then complete
					.expectToEventuallyReceiveTaskStatusUpdateEvent(
							(e, su) -> assertThat(e.getTask().status().state()).isEqualTo(TaskState.TASK_STATE_FAILED))
					.whenWeSend("hello");
			}

		}

		@Test
		void agentTriggeringInterruption() throws Exception {
			Key<Integer> foobar = Key.of("foobar", Integer.class);
			Agent<List<Part<?>>, List<Artifact>> agent = CustomAgentBuilder.builder((parts, ctx) -> {
				// Some stuff could happen first
				ctx.getStorage().set(foobar, 33);
				// This triggers a checkpoint generation
				ctx.getPipeline().invokeHooks(TurnHook.class, hook -> hook.onTurnProgress("question", ctx));
				throw new InteractionRequiredException(List.of(new TextPart("What's your age again?")), ctx.getRunId(),
						"");
			}).resumeBehavior((answer, ctx) -> {
				Assert.isTrue(ctx.getStorage().get(foobar).equals(33), "expected storage to have been restored");
				int age = Integer.valueOf(((TextPart) answer.get(0)).text());
				return List.of(Artifact.builder()
					.artifactId("a-123")
					.name("happy %d!".formatted(age))
					.parts(List.of(new TextPart("Happy birthday!")))
					.build());
			}).enable(new CheckpointFeature()).build();

			Client client = clientTalkingTo(agent, true);
			String taskId = null;
			try (var expectingClient = new ExpectingClient(client)) {
				expectingClient
					.expectToEventuallyReceiveTaskStatusUpdateEvent(
							(e, su) -> assertThat(su.status().state()).isEqualTo(TaskState.TASK_STATE_SUBMITTED))
					// transition to working
					.expectToEventuallyReceiveTaskStatusUpdateEvent(
							(e, su) -> assertThat(su.status().state()).isEqualTo(TaskState.TASK_STATE_WORKING))
					.expectToEventuallyReceiveTaskStatusUpdateEvent((e, su) -> {
						// transition to input required
						assertThat(su.status().state()).isEqualTo(TaskState.TASK_STATE_INPUT_REQUIRED);
						assertThat(su.status().message().parts())
							.containsExactly(new TextPart("What's your age again?"));
					})
					.whenWeSend("hello");
				taskId = expectingClient.getTaskId();

			}

			var answer = "48";
			try (var expectingClient = new ExpectingClient(client, taskId)) {
				// expectedArtifact: equal to what we set up in the agent behavior (as in
				// equals()), but not same object ref!
				Artifact expectedArtifact = Artifact.builder()
					.artifactId("a-123")
					.name("happy %s!".formatted(answer))
					.parts(List.of(new TextPart("Happy birthday!")))
					.build();
				expectingClient
					// the stream begins with the task updated with the answer
					.expectToReceiveTaskEvent(e -> {
						assertThat(e.getTask().status().state()).isEqualTo(TaskState.TASK_STATE_INPUT_REQUIRED);
						assertThat(e.getTask().history()).last()
							.satisfies(m -> assertThat(m.parts()).containsExactly(new TextPart(answer)));
					})
					// transition to working
					.expectToReceiveTaskStatusUpdateEvent(
							(e, su) -> assertThat(su.status().state()).isEqualTo(TaskState.TASK_STATE_WORKING))
					.expectToReceiveTaskArtifactUpdateEvent((e, au) -> {
						// then with artifact
						assertThat(e.getTask().status().state()).isEqualTo(TaskState.TASK_STATE_WORKING);
						assertThat(e.getTask().artifacts()).contains(expectedArtifact);
					})
					.expectToReceiveTaskStatusUpdateEvent((e, su) -> {
						// then complete
						assertThat(e.getTask().status().state()).isEqualTo(TaskState.TASK_STATE_COMPLETED);
						assertThat(e.getTask().artifacts()).contains(expectedArtifact);
					})
					.whenWeSend(answer);
			}

		}

		@Test
		void convertingAgentTriggeringInterruption() throws Exception {
			Agent<List<Part<?>>, List<Artifact>> agent = ConvertingAgent.builder(ConvertingAgentTests.birthdayAgent())
				.enable(new CheckpointFeature())
				.build();

			Client client = clientTalkingTo(agent, true);
			String taskId;
			try (var expectingClient = new ExpectingClient(client)) {
				expectingClient.expectToEventuallyReceiveTaskStatusUpdateEvent((e, su) -> {
					assertThat(su.status().state()).isEqualTo(TaskState.TASK_STATE_INPUT_REQUIRED);
					assertThat(su.status().message().parts()).containsExactly(new TextPart("How old is Ann turning?"));
				}).whenWeSend(List.of(new DataPart(Map.of("name", "Ann", "age", 41))));
				taskId = expectingClient.getTaskId();
			}

			try (var expectingClient = new ExpectingClient(client, taskId)) {
				expectingClient.expectToEventuallyReceiveTaskStatusUpdateEvent((e, su) -> {
					assertThat(su.status().state()).isEqualTo(TaskState.TASK_STATE_COMPLETED);
					assertThat(e.getTask().artifacts()).singleElement()
						.satisfies(a -> assertThat(a.parts())
							.containsExactly(new DataPart(Map.of("name", "Ann", "age", 42))));
				}).whenWeSend(List.of(new DataPart(42)));
			}
		}

		@Test
		void cancellingARunningAgent() throws Exception {
			int runs = 50;
			CountDownLatch started = new CountDownLatch(runs);
			CountDownLatch interrupted = new CountDownLatch(runs);

			/** An agent that runs until it gets interrupted. */
			Agent<List<Part<?>>, List<Artifact>> blockingAgent = CustomAgentBuilder.builder((parts, ctx) -> {
				started.countDown();
				try {
					Thread.sleep(60_000);
				}
				catch (InterruptedException e) {
					interrupted.countDown();
					throw new RuntimeException(e);
				}
				return List.of();
			}).build();

			Client client = clientTalkingTo(blockingAgent, true);
			Queue<Throwable> failures = new ConcurrentLinkedQueue<>();
			List<Thread> threads = new ArrayList<>();

			for (int i = 0; i < runs; i++) {
				Thread t = new Thread(() -> {
					try {
						AtomicReference<String> taskId = new AtomicReference<>();
						// Streaming events are received asynchronously
						CountDownLatch taskIdReceived = new CountDownLatch(1);
						client.sendMessage(Message.builder().role(Role.ROLE_USER).parts(new TextPart("hello")).build(),
								List.of(new BiConsumer<ClientEvent, AgentCard>() {
									@Override
									public void accept(ClientEvent clientEvent, AgentCard agentCard) {
										if (clientEvent instanceof TaskEvent te) {
											taskId.set(te.getTask().id());
											taskIdReceived.countDown();
										}
										else if (clientEvent instanceof TaskUpdateEvent tue) {
											taskId.set(tue.getTask().id());
											taskIdReceived.countDown();
										}
									}
								}), null, null);
						assertThat(started.await(10, TimeUnit.SECONDS)).isTrue();
						assertThat(taskIdReceived.await(10, TimeUnit.SECONDS)).isTrue();

						cancelAndAwaitCanceled(client, taskId.get());

						assertThat(interrupted.await(10, TimeUnit.SECONDS)).describedAs("agent was interrupted")
							.isTrue();
					}
					catch (Throwable ex) {
						failures.add(ex);
					}
				});
				threads.add(t);
				t.start();
			}
			for (Thread t : threads) {
				t.join(30_000);
			}
			assertThat(failures).isEmpty();
		}

	}

	/**
	 * Builds {@code Agent<List<Part<?>>, List<Artifact>>} whose {@code execute()} and
	 * {@code resume()} behavior can easily be provided via a lambda. Resume correctly
	 * {@link ExecutionContext#consumeResumeValue(ParameterizedTypeReference) consumes}
	 * the answer.
	 */
	private static class CustomAgentBuilder extends AbstractAgentBuilder<CustomAgentBuilder> {

		private BiFunction<List<Part<?>>, ExecutionContext, List<Artifact>> behavior;

		private BiFunction<List<Part<?>>, ExecutionContext, List<Artifact>> resumeBehavior;

		static CustomAgentBuilder builder(BiFunction<List<Part<?>>, ExecutionContext, List<Artifact>> behavior) {
			CustomAgentBuilder builder = new CustomAgentBuilder();
			builder.behavior = behavior;
			return builder;
		}

		CustomAgentBuilder resumeBehavior(BiFunction<List<Part<?>>, ExecutionContext, List<Artifact>> behavior) {
			this.resumeBehavior = behavior;
			return this;
		}

		Agent<List<Part<?>>, List<Artifact>> build() {
			return new AbstractAgent<List<Part<?>>, List<Artifact>>(this,
					new ParameterizedTypeReference<List<Part<?>>>() {
					}, new ParameterizedTypeReference<List<Artifact>>() {
					}) {
				@Override
				protected List<Artifact> execute(List<Part<?>> input, ExecutionContext context) {
					return CustomAgentBuilder.this.behavior.apply(input, context);
				}

				@Override
				protected List<Artifact> resume(ExecutionContext context) {
					context.restoreResumeState(ResumeState.class);
					var answer = context.consumeResumeValue(new ParameterizedTypeReference<List<Part<?>>>() {
					});
					return CustomAgentBuilder.this.resumeBehavior.apply(answer, context);
				}
			};
		}

	}

}
