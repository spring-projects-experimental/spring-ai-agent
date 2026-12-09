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
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import org.a2aproject.sdk.server.agentexecution.AgentExecutor;
import org.a2aproject.sdk.server.events.InMemoryQueueManager;
import org.a2aproject.sdk.server.events.MainEventBus;
import org.a2aproject.sdk.server.events.MainEventBusProcessor;
import org.a2aproject.sdk.server.requesthandlers.DefaultRequestHandler;
import org.a2aproject.sdk.server.tasks.InMemoryPushNotificationConfigStore;
import org.a2aproject.sdk.server.tasks.InMemoryTaskStore;
import org.a2aproject.sdk.spec.AgentCapabilities;
import org.a2aproject.sdk.spec.AgentCard;
import org.a2aproject.sdk.spec.AgentInterface;
import org.a2aproject.sdk.spec.Message;
import org.a2aproject.sdk.spec.Message.Role;
import org.a2aproject.sdk.spec.TextPart;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.AgentRunResult;
import org.springframework.ai.agent.ExecutionContextPropagation;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.a2a.test.transport.InProcessClientTransport;
import org.springframework.ai.agent.a2a.test.transport.InProcessClientTransportConfig;
import org.springframework.ai.agent.a2a.test.transport.InProcessClientTransportProvider;
import org.springframework.ai.agent.checkpoint.CheckpointFeature;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.graph.Graph;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.util.ReflectionUtils;

import static org.assertj.core.api.Assertions.assertThat;

public class A2ARemoteAgentTests {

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

	private <I, O> Agent<I, List<O>> agentForListOutput(AgentExecutor agentExecutor, boolean serverSupportsStreaming,
			ParameterizedTypeReference<I> inputType, ParameterizedTypeReference<O> outputElementType) throws Exception {
		CardAndHandler cardAndHandler = buildRequestHandler(agentExecutor, serverSupportsStreaming);

		return A2ARemoteAgent.builder(cardAndHandler.card())
			.inputType(inputType)
			.outputElementType(outputElementType)
			.configureClient(cb -> cb.withTransport(InProcessClientTransport.class,
					new InProcessClientTransportConfig(cardAndHandler.handler())))
			.build();

	}

	private <I, O> Agent<I, O> agentForOutput(AgentExecutor agentExecutor, boolean serverSupportsStreaming,
			ParameterizedTypeReference<I> inputType, ParameterizedTypeReference<O> outputType) throws Exception {
		CardAndHandler cardAndHandler = buildRequestHandler(agentExecutor, serverSupportsStreaming);

		return A2ARemoteAgent.builder(cardAndHandler.card())
			.inputType(inputType)
			.outputType(outputType)
			.configureClient(cb -> cb.withTransport(InProcessClientTransport.class,
					new InProcessClientTransportConfig(cardAndHandler.handler())))
			.build();

	}

	private static CardAndHandler buildRequestHandler(AgentExecutor agentExecutor, boolean serverSupportsStreaming) {
		AgentCard card = cardBuilder(serverSupportsStreaming).build();
		InMemoryTaskStore taskStore = new InMemoryTaskStore();
		MainEventBus eventBus = new MainEventBus();
		InMemoryQueueManager queueManager = new InMemoryQueueManager(taskStore, eventBus);
		// Push notifications are not under test: a no-op sender is enough.
		MainEventBusProcessor eventBusProcessor = new MainEventBusProcessor(eventBus, taskStore, (event, task) -> {
		}, queueManager);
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
		return new CardAndHandler(card, handler);
	}

	@Test
	void trivial() throws Exception {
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

		Agent<String, List<String>> agent = agentForListOutput(executor, false,
				ParameterizedTypeReference.forType(String.class), ParameterizedTypeReference.forType(String.class));

		AgentRunResult<List<String>> result = agent.run("hello", RunIdentification.random(), true).result();

		assertThat(result.output()).hasSize(1);
		assertThat(result.output().get(0)).isEqualTo("the artifact");

	}

	@Test
	void supportSimpleMessageResults() throws Exception {
		AgentExecutor executor = (context, emitter) -> emitter
			.complete(Message.builder().role(Role.ROLE_AGENT).parts(List.of(new TextPart("Some text"))).build());

		CardAndHandler cardAndHandler = buildRequestHandler(executor, false);

		Agent<String, String> agent = A2ARemoteAgent.builder(cardAndHandler.card())
			.inputType(new ParameterizedTypeReference<String>() {
			})
			.outputConverter(new ParameterizedTypeReference<String>() {
			}, A2ARemoteAgentBuilder.promoteLastMessageToArtifactThen(A2ARemoteAgentBuilder::defaultOutputConverter))
			.configureClient(cb -> cb.withTransport(InProcessClientTransport.class,
					new InProcessClientTransportConfig(cardAndHandler.handler())))
			.build();

		AgentRunResult<String> result = agent.run("hello", RunIdentification.random(), true).result();
		assertThat(result.output()).isEqualTo("Some text");

	}

	@Test
	void agentCanBeEmbedded() throws Exception {
		AgentExecutor executor = (context, emitter) -> {
			if (context.getTask() == null) {
				emitter
					.submit(Message.builder().role(Role.ROLE_AGENT).parts(new TextPart("message from server")).build());
			}
			emitter.startWork(
					Message.builder().role(Role.ROLE_AGENT).parts(new TextPart("another message from server")).build());
			// Return result as artifact
			emitter.addArtifact(List.of(new TextPart("artifact1")));
			emitter.addArtifact(List.of(new TextPart("artifact2")));
			emitter.addArtifact(List.of(new TextPart("artifact3")));
			emitter.addArtifact(List.of(new TextPart("artifact4")));
			emitter.addArtifact(List.of(new TextPart("artifact5")));
			emitter.complete(Message.builder()
				.role(Role.ROLE_AGENT)
				.parts(new TextPart("yet another message from server"))
				.build());
		};

		Agent<String, List<String>> agent = agentForListOutput(executor, true,
				ParameterizedTypeReference.forType(String.class), ParameterizedTypeReference.forType(String.class));

		Graph<String, String> biggerGraph = Graph.sequence()
			.inputType(String.class)
			.then(AgentNodes.subAgent("a2a", agent, ExecutionContextPropagation.DELEGATED))
			.transform(list -> String.join(",", list))
			.outputType(String.class)
			.build();

		// Durability is configured on the top-level agent, not on the embedded one
		Agent<String, String> biggerAgent = GraphAgent.builder(biggerGraph).enable(new CheckpointFeature()).build();

		try (var run = biggerAgent.run("hello", RunIdentification.random(), true)) {
			AgentRunResult<String> result = run.result();
			AgentRunResultAssert.assertThat(result)
				.hasMessageTypes(MessageType.USER, MessageType.ASSISTANT)
				.hasMessageTexts("hello", "yet another message from server");
			AgentRunResultAssert.assertThat(result).hasOutput("artifact1,artifact2,artifact3,artifact4,artifact5");

		}

	}

	private record CardAndHandler(AgentCard card, DefaultRequestHandler handler) {
	}

}
