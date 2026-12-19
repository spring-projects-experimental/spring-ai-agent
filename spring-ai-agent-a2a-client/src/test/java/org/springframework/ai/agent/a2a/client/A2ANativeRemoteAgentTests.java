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

package org.springframework.ai.agent.a2a.client;

import java.lang.reflect.Field;
import java.lang.reflect.Proxy;
import java.time.Duration;
import java.util.Base64;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Flow;
import java.util.concurrent.TimeUnit;
import java.util.function.Consumer;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import org.a2aproject.sdk.client.transport.spi.interceptors.ClientCallContext;
import org.a2aproject.sdk.server.agentexecution.AgentExecutor;
import org.a2aproject.sdk.server.agentexecution.RequestContext;
import org.a2aproject.sdk.server.events.InMemoryQueueManager;
import org.a2aproject.sdk.server.events.MainEventBus;
import org.a2aproject.sdk.server.events.MainEventBusProcessor;
import org.a2aproject.sdk.server.requesthandlers.DefaultRequestHandler;
import org.a2aproject.sdk.server.requesthandlers.RequestHandler;
import org.a2aproject.sdk.server.tasks.AgentEmitter;
import org.a2aproject.sdk.server.tasks.InMemoryPushNotificationConfigStore;
import org.a2aproject.sdk.server.tasks.InMemoryTaskStore;
import org.a2aproject.sdk.server.tasks.PushNotificationSender;
import org.a2aproject.sdk.spec.A2AError;
import org.a2aproject.sdk.spec.AgentCapabilities;
import org.a2aproject.sdk.spec.AgentCard;
import org.a2aproject.sdk.spec.AgentInterface;
import org.a2aproject.sdk.spec.Artifact;
import org.a2aproject.sdk.spec.FilePart;
import org.a2aproject.sdk.spec.FileWithBytes;
import org.a2aproject.sdk.spec.FileWithUri;
import org.a2aproject.sdk.spec.GetExtendedAgentCardParams;
import org.a2aproject.sdk.spec.InternalError;
import org.a2aproject.sdk.spec.Message;
import org.a2aproject.sdk.spec.Message.Role;
import org.a2aproject.sdk.spec.Part;
import org.a2aproject.sdk.spec.StreamingEventKind;
import org.a2aproject.sdk.spec.TaskState;
import org.a2aproject.sdk.spec.TextPart;
import org.a2aproject.sdk.spec.UnsupportedOperationError;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import org.springframework.ai.agent.AgentRun;
import org.springframework.ai.agent.AgentRunResult;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.RunEvent.RunCompletedEvent;
import org.springframework.ai.agent.RunEvent.RunFailedEvent;
import org.springframework.ai.agent.RunException;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.a2a.client.A2AClientEvent.A2ATaskEvent;
import org.springframework.ai.agent.a2a.client.A2AClientEvent.A2ATaskUpdateEvent;
import org.springframework.ai.agent.a2a.test.transport.InProcessClientTransport;
import org.springframework.ai.agent.a2a.test.transport.InProcessClientTransportConfig;
import org.springframework.ai.agent.a2a.test.transport.InProcessClientTransportProvider;
import org.springframework.ai.agent.checkpoint.CheckpointFeature;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.chat.messages.part.MediaPart;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.util.MimeTypeUtils;
import org.springframework.util.ReflectionUtils;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.junit.jupiter.api.Assertions.assertTimeoutPreemptively;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Exercises {@link A2ANativeRemoteAgent} against an in-process A2A server. The server
 * side is a real {@link AgentExecutor} exhibiting various
 */
class A2ANativeRemoteAgentTests {

	private static ExecutorService executor;

	@BeforeAll
	static void startExecutor() {
		executor = Executors.newCachedThreadPool();
	}

	@AfterAll
	static void stopExecutor() {
		executor.shutdownNow();
	}

	private static AgentCard.Builder cardBuilder(boolean streaming) {
		return AgentCard.builder()
			.name("test-agent")
			.description("Agent under test")
			.version("1.0")
			.capabilities(AgentCapabilities.builder().streaming(streaming).build())
			.defaultInputModes(List.of("text"))
			.defaultOutputModes(List.of("text"))
			.skills(List.of())
			.supportedInterfaces(
					List.of(new AgentInterface(InProcessClientTransportProvider.PROTOCOL, "inprocess://test")));
	}

	private A2ANativeRemoteAgent agentFor(AgentExecutor agentExecutor, boolean serverSupportsStreaming)
			throws Exception {
		return agentFor(agentExecutor, serverSupportsStreaming, builder -> {
		});
	}

	private A2ANativeRemoteAgent agentFor(AgentExecutor agentExecutor, boolean serverSupportsStreaming,
			Consumer<A2ANativeRemoteAgentBuilder> customizer) throws Exception {
		AgentCard card = cardBuilder(serverSupportsStreaming).build();
		InMemoryTaskStore taskStore = new InMemoryTaskStore();
		MainEventBus eventBus = new MainEventBus();
		InMemoryQueueManager queueManager = new InMemoryQueueManager(taskStore, eventBus);
		// Push notifications are not under test: a no-op sender is enough.
		MainEventBusProcessor eventBusProcessor = new MainEventBusProcessor(eventBus, taskStore,
				PushNotificationSender.NOOP, queueManager);
		eventBusProcessor.start();

		DefaultRequestHandler handler = DefaultRequestHandler.builder()
			.agentExecutor(agentExecutor)
			.taskStore(taskStore)
			.queueManager(queueManager)
			.pushConfigStore(new InMemoryPushNotificationConfigStore())
			.mainEventBusProcessor(eventBusProcessor)
			.executor(executor)
			.eventConsumerExecutor(executor)
			.authorizationRequired(false)
			.pushNotificationsEnabled(false)
			.build();

		// To prevent timeouts in the non-streaming, non-trivial cases.
		// value not configurable out of CDI env...
		Field f = ReflectionUtils.findField(DefaultRequestHandler.class, "consumptionCompletionTimeoutSeconds");
		ReflectionUtils.makeAccessible(f);
		ReflectionUtils.setField(f, handler, 10);

		A2ANativeRemoteAgentBuilder builder = A2ANativeRemoteAgent.builder(card)
			.configureClient(
					cb -> cb.withTransport(InProcessClientTransport.class, new InProcessClientTransportConfig(handler)))
			.enable(new CheckpointFeature());
		customizer.accept(builder);
		return builder.build();
	}

	@Test
	void inProcessTransportReturnsExtendedAgentCard() throws Exception {
		AgentCard card = cardBuilder(true).build();
		// The handler is never invoked for the extended card.
		RequestHandler handler = (RequestHandler) Proxy.newProxyInstance(getClass().getClassLoader(),
				new Class<?>[] { RequestHandler.class }, (proxy, method, args) -> {
					throw new AssertionError("Unexpected call to " + method);
				});
		InProcessClientTransport transport = new InProcessClientTransportProvider()
			.create(new InProcessClientTransportConfig(handler), card, card.supportedInterfaces().get(0));

		assertThat(transport.getExtendedAgentCard(new GetExtendedAgentCardParams(""), null)).isSameAs(card);
	}

	static Stream<Arguments> streamingModes() {
		return Stream.of(false, true)
			.flatMap(server -> Stream.of(false, true).map(client -> Arguments.of(server, client)));
	}

	@ParameterizedTest(name = "serverStreaming={0}, clientStreaming={1}")
	@MethodSource("streamingModes")
	void simpleMessageReply(boolean serverStreaming, boolean clientStreaming) throws Exception {
		AgentExecutor echo = (context, emitter) -> emitter.sendMessage("Simple Reply");
		A2ANativeRemoteAgent agent = agentFor(echo, serverStreaming);

		AgentRunResult<List<Artifact>> result = agent
			.run(List.of(new TextPart("hello")), RunIdentification.random(), clientStreaming)
			.result();

		AgentRunResultAssert.assertThat(result)
			.hasOutputSatisfying(artifacts -> assertThat(artifacts).isEmpty())
			.hasMessagesSatisfying(msgs -> {
				assertThat(msgs.get(0).getMessageType()).isEqualTo(MessageType.USER);
				assertThat(msgs.get(0).getText()).isEqualTo("hello");
				assertThat(msgs.get(1).getMessageType()).isEqualTo(MessageType.ASSISTANT);
				assertThat(msgs.get(1).getText()).isEqualTo("Simple Reply");
			});
	}

	@ParameterizedTest(name = "serverStreaming={0}, clientStreaming={1}")
	@MethodSource("streamingModes")
	void messageReplyAsArtifact(boolean serverStreaming, boolean clientStreaming) throws Exception {
		AgentExecutor executor = (context,
				emitter) -> emitter.sendMessage(Message.builder()
					.role(Role.ROLE_AGENT)
					.messageId("reply-1")
					.parts(new TextPart("first"), new TextPart("second"))
					.metadata(Map.of("source", "test"))
					.build());
		A2ANativeRemoteAgent agent = agentFor(executor, serverStreaming,
				builder -> builder.messageReplyAsArtifact(true));

		AgentRunResult<List<Artifact>> result = agent
			.run(List.of(new TextPart("hello")), RunIdentification.random(), clientStreaming)
			.result();

		AgentRunResultAssert.assertThat(result)
			.hasOutputSatisfying(artifacts -> assertThat(artifacts).singleElement().satisfies(artifact -> {
				assertThat(artifact.artifactId()).isEqualTo("reply-1");
				assertThat(artifact.parts()).isEqualTo(List.of(new TextPart("first"), new TextPart("second")));
				assertThat(artifact.metadata()).containsEntry("source", "test");
			}));
	}

	@ParameterizedTest(name = "serverStreaming={0}, clientStreaming={1}")
	@MethodSource("streamingModes")
	void taskStatusMessageAsArtifact(boolean serverStreaming, boolean clientStreaming) throws Exception {
		AgentExecutor executor = (context,
				emitter) -> emitter.complete(Message.builder()
					.role(Role.ROLE_AGENT)
					.messageId("reply-1")
					.parts(new TextPart("Job's done!"))
					.metadata(Map.of("source", "test"))
					.build());
		A2ANativeRemoteAgent agent = agentFor(executor, serverStreaming,
				builder -> builder.messageReplyAsArtifact(true));

		AgentRunResult<List<Artifact>> result = agent
			.run(List.of(new TextPart("hello")), RunIdentification.random(), clientStreaming)
			.result();

		AgentRunResultAssert.assertThat(result)
			.hasOutputSatisfying(artifacts -> assertThat(artifacts).singleElement().satisfies(artifact -> {
				assertThat(artifact.artifactId()).isEqualTo("reply-1");
				assertThat(artifact.parts()).isEqualTo(List.of(new TextPart("Job's done!")));
				assertThat(artifact.metadata()).containsEntry("source", "test");
			}));
	}

	@ParameterizedTest(name = "serverStreaming={0}, clientStreaming={1}")
	@MethodSource("streamingModes")
	void taskArtifactsWinOverStatusMessage(boolean serverStreaming, boolean clientStreaming) throws Exception {
		AgentExecutor executor = (context, emitter) -> {
			emitter.addArtifact(List.<Part<?>>of(new TextPart("the artifact")));
			emitter.complete(emitter.newAgentMessage(List.<Part<?>>of(new TextPart("Job's done!")), null));
		};
		A2ANativeRemoteAgent agent = agentFor(executor, serverStreaming,
				builder -> builder.messageReplyAsArtifact(true));

		AgentRunResult<List<Artifact>> result = agent
			.run(List.of(new TextPart("hello")), RunIdentification.random(), clientStreaming)
			.result();

		AgentRunResultAssert.assertThat(result)
			.hasOutputSatisfying(artifacts -> assertThat(artifacts).singleElement()
				.satisfies(artifact -> assertThat(artifact.parts()).isEqualTo(List.of(new TextPart("the artifact")))));
	}

	@ParameterizedTest(name = "serverStreaming={0}, clientStreaming={1}")
	@MethodSource("streamingModes")
	void completeTaskImmediatelyWithMessage(boolean serverStreaming, boolean clientStreaming) throws Exception {
		AgentExecutor echo = (context, emitter) -> emitter
			.complete(emitter.newAgentMessage(List.<Part<?>>of(new TextPart("Job's done!")), null));
		A2ANativeRemoteAgent agent = agentFor(echo, serverStreaming);

		AgentRunResult<List<Artifact>> result = agent
			.run(List.of(new TextPart("hello")), RunIdentification.random(), clientStreaming)
			.result();

		assertThat(result.output()).hasSize(0);
		AgentRunResultAssert.assertThat(result).hasMessagesSatisfying(msgs -> {
			assertThat(msgs.get(0).getMessageType()).isEqualTo(MessageType.USER);
			assertThat(msgs.get(0).getText()).isEqualTo("hello");
			assertThat(msgs.get(1).getMessageType()).isEqualTo(MessageType.ASSISTANT);
			assertThat(msgs.get(1).getText()).isEqualTo("Job's done!");
		});
	}

	@ParameterizedTest(name = "serverStreaming={0}, clientStreaming={1}")
	@MethodSource("streamingModes")
	void completeTaskImmediatelyWithoutMessage(boolean serverStreaming, boolean clientStreaming) throws Exception {
		AgentExecutor executor = (context, emitter) -> emitter.complete();
		A2ANativeRemoteAgent agent = agentFor(executor, serverStreaming);

		AgentRunResult<List<Artifact>> result = agent
			.run(List.of(new TextPart("hello")), RunIdentification.random(), clientStreaming)
			.result();

		assertThat(result.output()).isEmpty();
		AgentRunResultAssert.assertThat(result).hasMessageTypes(MessageType.USER).hasMessageTexts("hello");
	}

	@ParameterizedTest(name = "serverStreaming={0}, clientStreaming={1}")
	@MethodSource("streamingModes")
	void artifactOnlyReplyWithoutMessage(boolean serverStreaming, boolean clientStreaming) throws Exception {
		AgentExecutor executor = (context, emitter) -> {
			// Initialize task if this is a new conversation
			if (context.getTask() == null) {
				emitter.submit();
			}
			emitter.startWork();
			// Return result as artifact
			emitter.addArtifact(List.of(new TextPart("the artifact")));
			emitter.complete();
		};
		A2ANativeRemoteAgent agent = agentFor(executor, serverStreaming);

		AgentRunResult<List<Artifact>> result = agent
			.run(List.of(new TextPart("hello")), RunIdentification.random(), clientStreaming)
			.result();

		assertThat(result.output()).hasSize(1);
		assertThat(((TextPart) result.output().get(0).parts().get(0)).text()).isEqualTo("the artifact");
		AgentRunResultAssert.assertThat(result).hasMessageTypes(MessageType.USER).hasMessageTexts("hello");
	}

	@ParameterizedTest(name = "serverStreaming={0}, clientStreaming={1}")
	@MethodSource("streamingModes")
	void failTaskReply(boolean serverStreaming, boolean clientStreaming) throws Exception {
		AgentExecutor failing = (context, emitter) -> emitter
			.fail(emitter.newAgentMessage(List.<Part<?>>of(new TextPart("Something went wrong")), null));
		A2ANativeRemoteAgent agent = agentFor(failing, serverStreaming);

		assertThatThrownBy(
				() -> agent.run(List.of(new TextPart("hello")), RunIdentification.random(), clientStreaming).result())
			.isInstanceOf(RunException.class)
			.hasStackTraceContaining("Something went wrong");
	}

	@Disabled("TODO")
	@ParameterizedTest(name = "serverStreaming={0}, clientStreaming={1}")
	@MethodSource("streamingModes")
	void failTaskReplyA2AError(boolean serverStreaming, boolean clientStreaming) throws Exception {
		AgentExecutor failing = (context, emitter) -> emitter.fail(new UnsupportedOperationError());
		A2ANativeRemoteAgent agent = agentFor(failing, serverStreaming);

		assertThatThrownBy(
				() -> agent.run(List.of(new TextPart("hello")), RunIdentification.random(), clientStreaming).result())
			.isInstanceOf(RunException.class)
			.hasStackTraceContaining("This operation is not supported");
	}

	@ParameterizedTest(name = "serverStreaming={0}, clientStreaming={1}")
	@MethodSource("streamingModes")
	void rejectTaskReply(boolean serverStreaming, boolean clientStreaming) throws Exception {
		AgentExecutor failing = (context, emitter) -> emitter
			.reject(emitter.newAgentMessage(List.<Part<?>>of(new TextPart("No can do")), null));
		A2ANativeRemoteAgent agent = agentFor(failing, serverStreaming);

		assertThatThrownBy(
				() -> agent.run(List.of(new TextPart("hello")), RunIdentification.random(), clientStreaming).result())
			.isInstanceOf(RunException.class)
			.hasStackTraceContaining("No can do");
	}

	@ParameterizedTest(name = "serverStreaming={0}, clientStreaming={1}")
	@MethodSource("streamingModes")
	void requiresInputReply(boolean serverStreaming, boolean clientStreaming) throws Exception {
		AgentExecutor asking = (context, emitter) -> {
			if (context.getTask() == null) {
				emitter.submit();
				emitter.startWork();
				emitter
					.requiresInput(emitter.newAgentMessage(List.<Part<?>>of(new TextPart("What is your name?")), null));
			}
			else {
				var name = context.getUserInput();
				emitter.addArtifact(List.of(new TextPart("Hello " + name)));
				emitter.complete();
			}
		};
		A2ANativeRemoteAgent agent = agentFor(asking, serverStreaming);

		RunIdentification runId = RunIdentification.random();

		assertThatThrownBy(() -> agent.run(List.of(new TextPart("hello")), runId, clientStreaming).result())
			.isInstanceOfSatisfying(InteractionRequiredException.class, ex -> {
				assertThat(ex.getRunId()).isEqualTo(runId);
				assertThat(ex.getPayload()).isEqualTo("What is your name?");
			});

		// Resume with answer
		var result = agent.resumeResult(runId, List.of(new TextPart("Robert")));
		assertThat(textOf(result.output().get(0))).isEqualTo("Hello Robert");
	}

	@ParameterizedTest(name = "serverStreaming={0}, clientStreaming={1}")
	@MethodSource("streamingModes")
	void chunkedArtifacts(boolean serverStreaming, boolean clientStreaming) throws Exception {
		AgentExecutor executor = (context, emitter) -> {
			if (context.getTask() == null) {
				emitter.submit();
			}
			emitter.startWork();
			// Two logical artifacts, whose chunks are interleaved
			emitter.addArtifact(List.of(new TextPart("Hello, ")), "greeting", "greeting", null, false, false);
			emitter.addArtifact(List.of(new TextPart("Bye, ")), "farewell", "farewell", null, false, false);
			emitter.addArtifact(List.of(new TextPart("chunked ")), "greeting", "greeting", null, true, false);
			emitter.addArtifact(List.of(new TextPart("cruel ")), "farewell", "farewell", null, true, false);
			emitter.addArtifact(List.of(new TextPart("world")), "greeting", "greeting", null, true, true);
			emitter.addArtifact(List.of(new TextPart("world")), "farewell", "farewell", null, true, true);
			emitter.complete();
		};
		A2ANativeRemoteAgent agent = agentFor(executor, serverStreaming);

		AgentRunResult<List<Artifact>> result = agent
			.run(List.of(new TextPart("hello")), RunIdentification.random(), clientStreaming)
			.result();

		// Each artifact has the concatenation of its own chunks only
		assertThat(result.output()).hasSize(2);
		assertThat(result.output())
			.allSatisfy(artifact -> assertThat(artifact.parts()).allMatch(TextPart.class::isInstance));
		assertThat(result.output()).extracting(Artifact::artifactId).containsExactlyInAnyOrder("greeting", "farewell");
		assertThat(textOf(artifactById(result.output(), "greeting"))).isEqualTo("Hello, chunked world");
		assertThat(textOf(artifactById(result.output(), "farewell"))).isEqualTo("Bye, cruel world");
		AgentRunResultAssert.assertThat(result).hasMessageTypes(MessageType.USER).hasMessageTexts("hello");
	}

	private static Artifact artifactById(List<Artifact> artifacts, String id) {
		return artifacts.stream().filter(a -> a.artifactId().equals(id)).findFirst().orElseThrow();
	}

	private static String textOf(Artifact artifact) {
		return artifact.parts().stream().map(part -> ((TextPart) part).text()).collect(Collectors.joining());
	}

	@Test
	void failedStreamFailsTheRunWithoutWaitingForTheTimeout() {
		// A server whose stream fails before any event, as with an HTTP or JSON-RPC error
		RequestHandler failingStream = (RequestHandler) Proxy.newProxyInstance(getClass().getClassLoader(),
				new Class<?>[] { RequestHandler.class }, (proxy, method, args) -> {
					if (!method.getName().equals("onMessageSendStream")) {
						throw new AssertionError("Unexpected call to " + method);
					}
					return (Flow.Publisher<StreamingEventKind>) subscriber -> {
						subscriber.onSubscribe(new Flow.Subscription() {
							@Override
							public void request(long n) {
							}

							@Override
							public void cancel() {
							}
						});
						executor.execute(() -> subscriber.onError(new InternalError("Stream broken")));
					};
				});
		List<Throwable> reportedToClientHandler = new CopyOnWriteArrayList<>();
		A2ANativeRemoteAgent agent = A2ANativeRemoteAgent.builder(cardBuilder(true).build())
			.configureClient(cb -> cb
				.withTransport(InProcessClientTransport.class, new InProcessClientTransportConfig(failingStream))
				.streamingErrorHandler(reportedToClientHandler::add))
			.timeout(Duration.ofMinutes(5))
			.build();

		assertTimeoutPreemptively(Duration.ofSeconds(10),
				() -> assertThatThrownBy(
						() -> agent.run(List.of(new TextPart("hello")), RunIdentification.random(), true).result())
					.isInstanceOf(RunException.class)
					.hasStackTraceContaining("Stream broken"));
		// A handler set on the client is still told
		assertThat(reportedToClientHandler).singleElement()
			.satisfies(error -> assertThat(error).hasStackTraceContaining("Stream broken"));
	}

	@Test
	void inputAndOutputTypes() throws Exception {
		A2ANativeRemoteAgent agent = agentFor((context, emitter) -> emitter.complete(), false);

		assertThat(agent.getInputType()).isEqualTo(new ParameterizedTypeReference<List<Part<?>>>() {
		});
		assertThat(agent.getOutputType()).isEqualTo(new ParameterizedTypeReference<List<Artifact>>() {
		});
	}

	@ParameterizedTest(name = "serverStreaming={0}, clientStreaming={1}")
	@MethodSource("streamingModes")
	void failTaskWithoutMessage(boolean serverStreaming, boolean clientStreaming) throws Exception {
		AgentExecutor failing = (context, emitter) -> emitter.fail();
		A2ANativeRemoteAgent agent = agentFor(failing, serverStreaming);

		assertThatThrownBy(
				() -> agent.run(List.of(new TextPart("hello")), RunIdentification.random(), clientStreaming).result())
			.isInstanceOf(RunException.class);
	}

	@ParameterizedTest(name = "serverStreaming={0}, clientStreaming={1}")
	@MethodSource("streamingModes")
	void rejectTaskWithoutMessage(boolean serverStreaming, boolean clientStreaming) throws Exception {
		AgentExecutor rejecting = (context, emitter) -> emitter.reject();
		A2ANativeRemoteAgent agent = agentFor(rejecting, serverStreaming);

		assertThatThrownBy(
				() -> agent.run(List.of(new TextPart("hello")), RunIdentification.random(), clientStreaming).result())
			.isInstanceOf(RunException.class);
	}

	@Test
	void nameAndDescription() throws Exception {
		A2ANativeRemoteAgent agent = agentFor((context, emitter) -> emitter.complete(), false);

		// Both come from the agent card advertised by the server (see cardBuilder())
		assertThat(agent.getName()).isEqualTo("test-agent");
		assertThat(agent.getDescription()).isEqualTo("Agent under test");
	}

	@ParameterizedTest(name = "serverStreaming={0}, clientStreaming={1}")
	@MethodSource("streamingModes")
	void statusMessagesAreRecordedInConversation(boolean serverStreaming, boolean clientStreaming) throws Exception {
		AgentExecutor executor = (context, emitter) -> {
			emitter.submit(emitter.newAgentMessage(List.<Part<?>>of(new TextPart("Queued")), null));
			emitter.startWork(emitter.newAgentMessage(List.<Part<?>>of(new TextPart("Thinking")), null));
			emitter.updateStatus(TaskState.TASK_STATE_WORKING,
					emitter.newAgentMessage(List.<Part<?>>of(new TextPart("Still thinking")), null));
			emitter.complete(emitter.newAgentMessage(List.<Part<?>>of(new TextPart("Done")), null));
		};
		A2ANativeRemoteAgent agent = agentFor(executor, serverStreaming);

		AgentRunResult<List<Artifact>> result = agent
			.run(List.of(new TextPart("hello")), RunIdentification.random(), clientStreaming)
			.result();

		// Streaming only happens if both sides agree on it. Then, intermediate status
		// messages show up, in order and without duplicates. Otherwise, the client only
		// ever sees the final task, hence its final message.
		boolean streamed = serverStreaming && clientStreaming;
		if (streamed) {
			AgentRunResultAssert.assertThat(result)
				.hasMessageTypes(MessageType.USER, MessageType.ASSISTANT, MessageType.ASSISTANT, MessageType.ASSISTANT,
						MessageType.ASSISTANT)
				.hasMessageTexts("hello", "Queued", "Thinking", "Still thinking", "Done");
		}
		else {
			AgentRunResultAssert.assertThat(result)
				.hasMessageTypes(MessageType.USER, MessageType.ASSISTANT)
				.hasMessageTexts("hello", "Done");
		}
	}

	@ParameterizedTest(name = "serverStreaming={0}, clientStreaming={1}")
	@MethodSource("streamingModes")
	void severalMessageRepliesOnlyFirstIsDelivered(boolean serverStreaming, boolean clientStreaming) throws Exception {
		AgentExecutor executor = (context, emitter) -> {
			emitter.sendMessage("First reply");
			emitter.sendMessage("Second reply");
		};
		A2ANativeRemoteAgent agent = agentFor(executor, serverStreaming);

		AgentRunResult<List<Artifact>> result = agent
			.run(List.of(new TextPart("hello")), RunIdentification.random(), clientStreaming)
			.result();

		// Per the A2A spec, a Message is the complete response: the server closes the
		// stream after the first one, so the second is never delivered.
		AgentRunResultAssert.assertThat(result)
			.hasMessageTypes(MessageType.USER, MessageType.ASSISTANT)
			.hasMessageTexts("hello", "First reply");
	}

	@ParameterizedTest(name = "serverStreaming={0}, clientStreaming={1}")
	@MethodSource("streamingModes")
	void agentStreamingCancelsSource(boolean serverStreaming, boolean clientStreaming) throws Exception {
		CountDownLatch taskCreated = new CountDownLatch(1);
		CountDownLatch taskCancelled = new CountDownLatch(1);

		AgentExecutor executor = new AgentExecutor() {
			@Override
			public void execute(RequestContext context, AgentEmitter emitter) throws A2AError {
				emitter.submit();
				taskCreated.countDown();
			}

			@Override
			public void cancel(RequestContext context, AgentEmitter emitter) throws A2AError {
				emitter.cancel();
				taskCancelled.countDown();
			}
		};

		A2ANativeRemoteAgent agent = agentFor(executor, serverStreaming);

		try (AgentRun<List<Artifact>> run = agent.run(List.of(new TextPart("hello")), RunIdentification.random())) {
			assertThat(taskCreated.await(5, TimeUnit.SECONDS)).isTrue();
			var events = run.events();
			while (events.receiveNext()) {
				var e = events.next();
				// Wait for the emitter.submit() server=>client message to reach back to
				// the agent
				if (e instanceof A2ATaskEvent taskEvent) {
					if (taskEvent.source().getTask().status().state() == TaskState.TASK_STATE_SUBMITTED) {
						break;
					}
				}
				else if (e instanceof A2ATaskUpdateEvent taskUpdateEvent) {
					if (taskUpdateEvent.source().getTask().status().state() == TaskState.TASK_STATE_SUBMITTED) {
						break;
					}
				}
				else if (e instanceof RunCompletedEvent | e instanceof RunFailedEvent) {
					fail("agent completed/failed when it should not");
				}
			}
			run.cancel();
			assertThat(taskCancelled.await(5, TimeUnit.SECONDS)).isTrue();
		}

	}

	@ParameterizedTest(name = "serverStreaming={0}, clientStreaming={1}")
	@MethodSource("streamingModes")
	void cancelTaskSendsTheCallContext(boolean serverStreaming, boolean clientStreaming) throws Exception {
		CountDownLatch taskCreated = new CountDownLatch(1);
		CountDownLatch taskCancelled = new CountDownLatch(1);
		Map<String, Object> sentHeaders = new ConcurrentHashMap<>();
		Map<String, Object> cancelHeaders = new ConcurrentHashMap<>();

		AgentExecutor executor = new AgentExecutor() {
			@Override
			public void execute(RequestContext context, AgentEmitter emitter) throws A2AError {
				sentHeaders.putAll(headers(context));
				emitter.submit();
				taskCreated.countDown();
			}

			@Override
			public void cancel(RequestContext context, AgentEmitter emitter) throws A2AError {
				cancelHeaders.putAll(headers(context));
				emitter.cancel();
				taskCancelled.countDown();
			}
		};

		A2ANativeRemoteAgent agent = agentFor(executor, serverStreaming, builder -> builder
			.callContext(context -> new ClientCallContext(Map.of(), Map.of("Authorization", "Bearer token"))));

		try (AgentRun<List<Artifact>> run = agent.run(List.of(new TextPart("hello")), RunIdentification.random(),
				clientStreaming)) {
			assertThat(taskCreated.await(5, TimeUnit.SECONDS)).isTrue();
			var events = run.events();
			while (events.receiveNext()) {
				var e = events.next();
				if (e instanceof A2ATaskEvent taskEvent
						&& taskEvent.source().getTask().status().state() == TaskState.TASK_STATE_SUBMITTED) {
					break;
				}
				if (e instanceof A2ATaskUpdateEvent taskUpdateEvent
						&& taskUpdateEvent.source().getTask().status().state() == TaskState.TASK_STATE_SUBMITTED) {
					break;
				}
				if (e instanceof RunCompletedEvent || e instanceof RunFailedEvent) {
					fail("agent completed/failed when it should not");
				}
			}
			run.cancel();
			assertThat(taskCancelled.await(5, TimeUnit.SECONDS)).isTrue();
		}

		assertThat(sentHeaders).containsEntry("Authorization", "Bearer token");
		assertThat(cancelHeaders).containsEntry("Authorization", "Bearer token");
	}

	@SuppressWarnings("unchecked")
	private static Map<String, Object> headers(RequestContext context) {
		Object headers = (context.getCallContext() != null)
				? context.getCallContext().getState().get(InProcessClientTransport.HEADERS_KEY) : null;
		return (headers != null) ? (Map<String, Object>) headers : Map.of();
	}

	@ParameterizedTest(name = "serverStreaming={0}, clientStreaming={1}")
	@MethodSource("streamingModes")
	void filePartReplyBecomesMediaPart(boolean serverStreaming, boolean clientStreaming) throws Exception {
		byte[] png = { 1, 2, 3 };
		AgentExecutor executor = (context, emitter) -> emitter
			.complete(emitter.newAgentMessage(List.<Part<?>>of(new TextPart("Here it is"),
					new FilePart(new FileWithBytes("image/png", "sheep.png", png))), null));
		A2ANativeRemoteAgent agent = agentFor(executor, serverStreaming);

		AgentRunResult<List<Artifact>> result = agent
			.run(List.of(new TextPart("Draw me a sheep")), RunIdentification.random(), clientStreaming)
			.result();

		AgentRunResultAssert.assertThat(result).hasMessagesSatisfying(msgs -> {
			assertThat(msgs.get(1).getMessageType()).isEqualTo(MessageType.ASSISTANT);
			assertThat(msgs.get(1).getText()).isEqualTo("Here it is");
			assertThat(((AssistantMessage) msgs.get(1)).getParts()).hasSize(2);
			assertThat(((AssistantMessage) msgs.get(1)).getParts().get(1)).isInstanceOfSatisfying(MediaPart.class,
					mediaPart -> {
						assertThat(mediaPart.media().getMimeType()).isEqualTo(MimeTypeUtils.IMAGE_PNG);
						assertThat(mediaPart.media().getName()).isEqualTo("sheep.png");
						assertThat(mediaPart.media().getDataAsByteArray()).isEqualTo(png);
						assertThat(mediaPart.attributes()).isEmpty();
					});
		});
	}

	@Test
	void filePartWithUriBecomesMediaPart() {
		Message message = Message.builder()
			.role(Role.ROLE_AGENT)
			.parts(new FilePart(new FileWithUri("application/pdf", "report.pdf", "https://example.com/report.pdf")))
			.build();

		var converted = (AssistantMessage) A2ANativeRemoteAgent.toSpringAIMessage(message);

		assertThat(converted.getParts()).hasSize(1);
		assertThat(converted.getParts().get(0)).isInstanceOfSatisfying(MediaPart.class, mediaPart -> {
			assertThat(mediaPart.media().getMimeType()).isEqualTo(MimeTypeUtils.parseMimeType("application/pdf"));
			assertThat(mediaPart.media().getName()).isEqualTo("report.pdf");
			assertThat(mediaPart.media().getData()).isEqualTo("https://example.com/report.pdf");
		});
	}

	@Test
	void filePartMetadataBecomesAttributes() {
		String base64 = Base64.getEncoder().encodeToString(new byte[] { 1, 2, 3 });
		Message message = Message.builder()
			.role(Role.ROLE_AGENT)
			.parts(new FilePart(new FileWithBytes("image/png", "sheep.png", base64),
					Map.of("source", "camera", "width", 640)))
			.build();

		var converted = (AssistantMessage) A2ANativeRemoteAgent.toSpringAIMessage(message);

		assertThat(converted.getParts().get(0)).isInstanceOfSatisfying(MediaPart.class, mediaPart -> {
			assertThat(mediaPart.media().getDataAsByteArray()).isEqualTo(new byte[] { 1, 2, 3 });
			assertThat(mediaPart.attributes()).containsExactly(Map.entry("source", "camera"));
		});
	}

}
