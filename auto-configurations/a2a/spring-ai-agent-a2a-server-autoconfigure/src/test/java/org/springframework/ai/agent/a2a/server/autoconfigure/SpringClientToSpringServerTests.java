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

package org.springframework.ai.agent.a2a.server.autoconfigure;

import java.io.IOException;
import java.net.URI;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import io.grpc.ManagedChannel;
import io.grpc.ManagedChannelBuilder;
import io.grpc.Server;
import io.grpc.ServerBuilder;
import org.a2aproject.sdk.A2A;
import org.a2aproject.sdk.client.transport.grpc.GrpcTransport;
import org.a2aproject.sdk.client.transport.grpc.GrpcTransportConfigBuilder;
import org.a2aproject.sdk.client.transport.rest.RestTransport;
import org.a2aproject.sdk.client.transport.rest.RestTransportConfigBuilder;
import org.a2aproject.sdk.spec.AgentCapabilities;
import org.a2aproject.sdk.spec.AgentCard;
import org.a2aproject.sdk.spec.AgentInterface;
import org.a2aproject.sdk.spec.TransportProtocol;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import org.springframework.ai.agent.AbstractAgent;
import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ExecutionPipeline;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.a2a.client.A2ARemoteAgent;
import org.springframework.ai.agent.a2a.server.grpc.A2AGrpcService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.SpringBootConfiguration;
import org.springframework.boot.autoconfigure.EnableAutoConfiguration;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.context.SpringBootTest.WebEnvironment;
import org.springframework.boot.test.web.server.LocalServerPort;
import org.springframework.context.annotation.Bean;
import org.springframework.core.ParameterizedTypeReference;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * Tests a Spring AI Agent A2A client calling an agent served by the A2A server
 * auto-configuration, over each transport.
 *
 * @author Ilayaperumal Gopinathan
 */
@SpringBootTest(classes = SpringClientToSpringServerTests.A2AServerApplication.class,
		webEnvironment = WebEnvironment.RANDOM_PORT)
class SpringClientToSpringServerTests {

	/**
	 * The card of the served agent. The auto-configuration routes the HTTP transports on
	 * the path of their URL, and does not use the gRPC URL, so the card can be declared
	 * before the servers get their random ports.
	 */
	private static final AgentCard CARD = AgentCard.builder()
		.name("hello")
		.description("Agent under test")
		.version("1.0")
		.capabilities(AgentCapabilities.builder().streaming(true).build())
		.defaultInputModes(List.of("text"))
		.defaultOutputModes(List.of("text"))
		.skills(List.of())
		.supportedInterfaces(
				List.of(new AgentInterface(TransportProtocol.JSONRPC.asString(), "http://localhost/a2a/jsonrpc"),
						new AgentInterface(TransportProtocol.HTTP_JSON.asString(), "http://localhost/a2a/rest"),
						new AgentInterface(TransportProtocol.GRPC.asString(), "localhost:0")))
		.build();

	private final List<ManagedChannel> channels = new ArrayList<>();

	@LocalServerPort
	private int port;

	@Autowired
	private Server grpcServer;

	@AfterEach
	void shutdownChannels() {
		this.channels.forEach(ManagedChannel::shutdownNow);
	}

	@Test
	void theAutoConfigurationServesTheCardAsDeclared() throws Exception {
		AgentCard served = A2A.getAgentCard("http://localhost:" + this.port);

		assertThat(served.name()).isEqualTo(CARD.name());
		assertThat(served.supportedInterfaces()).isEqualTo(CARD.supportedInterfaces());
	}

	@ParameterizedTest(name = "{0}")
	@EnumSource(TransportProtocol.class)
	void clientGetsTheAnswerOfTheRemoteAgent(TransportProtocol transport) throws Exception {
		String answer = client(transport).run("world", RunIdentification.random(), true).result().output();

		assertThat(answer).isEqualTo("Hello, world");
	}

	private Agent<String, String> client(TransportProtocol transport) throws Exception {
		// The card lists every transport, and the client always has JSON-RPC: keep only
		// the interface under test, pointed at the port its server got
		AgentCard card = A2A.getAgentCard("http://localhost:" + this.port);
		List<AgentInterface> underTest = card.supportedInterfaces()
			.stream()
			.filter(i -> i.protocolBinding().equals(transport.asString()))
			.map(i -> new AgentInterface(i.protocolBinding(), actualUrl(transport, i.url())))
			.toList();
		return A2ARemoteAgent.builder(AgentCard.builder(card).supportedInterfaces(underTest).build())
			.inputType(String.class)
			.outputType(String.class)
			.configureClient(cb -> {
				switch (transport) {
					case JSONRPC -> {
						// The default transport
					}
					case HTTP_JSON -> cb.withTransport(RestTransport.class, new RestTransportConfigBuilder());
					case GRPC ->
						cb.withTransport(GrpcTransport.class, new GrpcTransportConfigBuilder().channelFactory(url -> {
							ManagedChannel channel = ManagedChannelBuilder.forTarget(url).usePlaintext().build();
							this.channels.add(channel);
							return channel;
						}));
				}
			})
			.build();
	}

	private String actualUrl(TransportProtocol transport, String declaredUrl) {
		if (transport == TransportProtocol.GRPC) {
			return "localhost:" + this.grpcServer.getPort();
		}
		return "http://localhost:" + this.port + URI.create(declaredUrl).getPath();
	}

	private static Agent<String, String> helloAgent() {
		return new AbstractAgent<>("hello", "hello", new ParameterizedTypeReference<String>() {
		}, new ParameterizedTypeReference<String>() {
		}, Map.of(), ExecutionPipeline.builder().build()) {
			@Override
			protected String execute(String input, ExecutionContext context) {
				return "Hello, " + input;
			}
		};
	}

	/**
	 * Application exposing an agent with the A2A server auto-configuration.
	 */
	@SpringBootConfiguration
	@EnableAutoConfiguration
	static class A2AServerApplication {

		@Bean(destroyMethod = "shutdownNow")
		ExecutorService a2aThreads() {
			return Executors.newCachedThreadPool();
		}

		@Bean
		AdvertisedAgent helloAdvertisedAgent(ExecutorService a2aThreads) {
			return AdvertisedAgent.of(CARD, helloAgent(), a2aThreads);
		}

		/**
		 * Binding the auto-configured gRPC services is the job of the application.
		 */
		@Bean(destroyMethod = "shutdownNow")
		Server a2aGrpcServer(List<A2AGrpcService> services) throws IOException {
			ServerBuilder<?> builder = ServerBuilder.forPort(0);
			services.forEach(builder::addService);
			return builder.build().start();
		}

	}

}
