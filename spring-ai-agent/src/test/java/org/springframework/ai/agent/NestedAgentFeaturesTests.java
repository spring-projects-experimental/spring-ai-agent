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
import java.util.concurrent.CopyOnWriteArrayList;

import io.spring.streamsource.Source;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import org.springframework.ai.agent.chatclient.ChatClientAgent;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.graph.NodeInterceptor;
import org.springframework.ai.agent.graph.builtins.AgentGraphs;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.agent.model.ModelEvent.ModelFrameEvent;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.model.frame.ChatModelFrame.TextDelta;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;
import static org.assertj.core.api.Assertions.assertThatIllegalArgumentException;

/**
 * Streaming and listeners of agents nested in a workflow.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class NestedAgentFeaturesTests {

	@ParameterizedTest
	@CsvSource({ "chat, true", "chat, false", "model, true", "model, false", "fragment, true", "fragment, false" })
	void nestedModelInheritsStreaming(String kind, boolean streaming) throws Exception {
		ScriptedChatModel model = new ScriptedChatModel().reply("Hello there");
		Agent<String, String> outer;
		if (kind.equals("fragment")) {
			outer = ModelGraphAgent.builder(graph(AgentNodes.subgraph("inner", AgentGraphs.toolCallLoop())), model)
				.build();
		}
		else {
			Agent<String, String> inner = kind.equals("chat") ? ChatClientAgent.of(ChatClient.create(model))
					: ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), model).build();
			outer = GraphAgent.builder(graph(AgentNodes.agent("inner", inner))).build();
		}
		List<String> deltas = new ArrayList<>();
		try (AgentRun<String, String> run = outer.run("Hi", RunIdentification.random(), streaming)) {
			Source<AgentEvent> events = run.events();
			while (events.receiveNext()) {
				if (events.next() instanceof ModelFrameEvent event && event.frame() instanceof TextDelta delta) {
					deltas.add(delta.text());
				}
			}
		}
		assertThat(deltas).containsExactlyElementsOf(streaming ? List.of("Hello", " there") : List.of());
	}

	@ParameterizedTest
	@CsvSource({ "chat, false, false", "chat, true, false", "model, false, false", "model, true, false",
			"graph, false, false", "graph, true, false", "chat, false, true", "chat, true, true", "model, false, true",
			"model, true, true", "graph, false, true", "graph, true, true" })
	void nestedListenersFinishBeforeReturning(String kind, boolean streamed, boolean failure) throws Exception {
		List<AgentEvent> observed = new CopyOnWriteArrayList<>();
		List<AgentEvent> parentObserved = new CopyOnWriteArrayList<>();
		List<AgentEvent> observedOnReturn = new CopyOnWriteArrayList<>();
		List<Thread> agentThreads = new CopyOnWriteArrayList<>();
		List<Thread> listenerThreads = new CopyOnWriteArrayList<>();
		Feature recording = pipeline -> pipeline.installListener(AgentListener.of(AgentEvent.class, event -> {
			observed.add(event);
			listenerThreads.add(Thread.currentThread());
		}));
		Agent<String, String> inner = nestedAgent(kind, failure, recording);
		Agent<String, String> outer = GraphAgent.builder(graph(AgentNodes.agent("inner", inner)))
			.listener(AgentListener.of(AgentEvent.class, parentObserved::add))
			.interceptor((NodeInterceptor) (jp, node, input, context) -> {
				agentThreads.add(Thread.currentThread());
				if (!node.getName().equals("inner")) {
					// A node of the nested agent
					return jp.proceed(node, input, context);
				}
				try {
					return jp.proceed(node, input, context);
				}
				finally {
					// The nested agent returned or threw
					observedOnReturn.addAll(observed);
				}
			})
			.build();
		if (failure) {
			assertThatExceptionOfType(RunException.class).isThrownBy(() -> invoke(outer, streamed))
				.havingCause()
				.withMessage("nested failure");
		}
		else {
			assertThat(invoke(outer, streamed)).isEqualTo("Hi");
		}
		assertThat(observed).isNotEmpty().containsExactlyElementsOf(observedOnReturn);
		assertThat(observed).allSatisfy(event -> assertThat(event.path()).startsWith("inner/"));
		assertThat(listenerThreads).doesNotContainAnyElementsOf(agentThreads);
		assertThat(parentObserved).filteredOn(event -> event.path().startsWith("inner/"))
			.containsExactlyElementsOf(observed);
	}

	@Test
	void nestedContextRejectsUnboundListeners() {
		ExecutionContext parent = ExecutionContext.root(RunIdentification.random(), ExecutionPipeline.NONE);
		ExecutionPipeline pipeline = ExecutionPipeline.builder()
			.installListener(AgentListener.of(AgentEvent.class, event -> {
			}))
			.build();
		assertThatIllegalArgumentException()
			.isThrownBy(() -> ExecutionContext.nested(parent, pipeline, "inner", ExecutionContextPropagation.DELEGATED))
			.withMessageContaining("Listeners");
	}

	private static Agent<String, String> nestedAgent(String kind, boolean failure, Feature feature) {
		ScriptedChatModel model = failure ? new ScriptedChatModel().failure("nested failure")
				: new ScriptedChatModel().reply("Hi");
		return switch (kind) {
			case "chat" -> ChatClientAgent.builder(ChatClient.create(model)).enable(feature).build();
			case "model" -> ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), model).enable(feature).build();
			case "graph" -> GraphAgent.builder(
					graph(AgentNodes.builder("work").inputType(String.class).outputType(String.class).action(value -> {
						if (failure) {
							throw new IllegalStateException("nested failure");
						}
						return value;
					}).build()))
				.enable(feature)
				.build();
			default -> throw new IllegalArgumentException(kind);
		};
	}

	private static String invoke(Agent<String, String> agent, boolean streamed) throws Exception {
		if (streamed) {
			try (AgentRun<String, String> run = agent.run("Hi")) {
				return run.output();
			}
		}
		return agent.result("Hi").output();
	}

	private static Graph<String, String> graph(Node<String, String> node) {
		return Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, node).edge(node, g.end));
	}

}
