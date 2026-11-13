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
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.graph.NodeEvent.NodeStartedEvent;
import org.springframework.ai.agent.graph.NodeListener;
import org.springframework.ai.agent.graph.builtins.AgentGraphs;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.agent.serialization.SerializableStorage;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.AssistantMessage.ToolCall;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.chat.messages.SystemMessage;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.chat.messages.ToolResponseMessage.ToolResponse;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.metadata.DefaultUsage;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatIllegalStateException;

/**
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class ExecutionContextPropagationTests {

	static final AttributeKey<String> TENANT = AttributeKey.of("tenant", String.class);

	static final SerializableStorage.Key<String> GREETING = SerializableStorage.Key.of("greeting", String.class);

	static Stream<Arguments> contextPropagationWithNestedAgent() {
		return Stream.of(Arguments.of(ExecutionContextPropagation.DELEGATED, "a", "a|b|answer"),
				Arguments.of(ExecutionContextPropagation.FORKED, "a", "a"),
				Arguments.of(ExecutionContextPropagation.ISOLATED, "", "a"),
				// A private conversation seeded from the parent one
				Arguments.of(ExecutionContextPropagation.builder()
					.messages(parent -> List
						.of(new SystemMessage("seed from " + texts(parent.getConversation().getMessages()))))
					.build(), "seed from [a]", "a"));
	}

	@ParameterizedTest
	@MethodSource
	void contextPropagationWithNestedAgent(ExecutionContextPropagation propagation, String seenByInner,
			String seenByOuterAfter) {
		List<String> innerView = new ArrayList<>();
		Node<String, String> innerNode = AgentNodes.builder("inner-node")
			.inputType(String.class)
			.outputType(String.class)
			.action((s, ctx) -> {
				innerView.addAll(texts(ctx.getConversation().getMessages()));
				ctx.getConversation().appendMessages(List.of(new UserMessage("b"), new AssistantMessage("answer")));
				return s;
			})
			.build();
		Graph<String, String> innerGraph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, innerNode).edge(innerNode, g.end));
		Agent<String, String> innerAgent = GraphAgent.builder(innerGraph).build();

		Node<String, String> first = AgentNodes.builder("first")
			.inputType(String.class)
			.outputType(String.class)
			.action((s, ctx) -> {
				ctx.getConversation().appendMessages(List.of(new UserMessage("a")));
				return s;
			})
			.build();
		Node<String, String> last = AgentNodes.builder("last")
			.inputType(String.class)
			.outputType(String.class)
			.action((s, ctx) -> String.join("|", texts(ctx.getConversation().getMessages())))
			.build();
		Graph<String, String> outerGraph = Graph.builder().inputType(String.class).outputType(String.class).build(g -> {
			Node<String, String> inner = AgentNodes.subAgent("inner", innerAgent, propagation);
			g.edge(g.start, first).edge(first, inner).edge(inner, last).edge(last, g.end);
		});

		String outerAfter = GraphAgent.builder(outerGraph).build().result("input").output();

		assertThat(String.join("|", innerView)).isEqualTo(seenByInner);
		assertThat(outerAfter).isEqualTo(seenByOuterAfter);
	}

	static Stream<ExecutionContextPropagation> nestedAgentGetsTheRunAndAttributesButNotTheStorage() {
		return Stream.of(ExecutionContextPropagation.DELEGATED, ExecutionContextPropagation.FORKED,
				ExecutionContextPropagation.ISOLATED);
	}

	@ParameterizedTest
	@MethodSource
	void nestedAgentGetsTheRunAndAttributesButNotTheStorage(ExecutionContextPropagation propagation) {
		List<String> observed = new ArrayList<>();
		Agent<String, String> inner = GraphAgent.builder(boundaryGraph(observed)).build();

		runAcrossTheBoundary(AgentNodes.subAgent("inner", inner, propagation));

		assertThat(observed).containsExactly("path=inner/ runId=r-1 tenant=acme greeting=null");
	}

	@Test
	void subgraphSharesTheConversationButNotTheStorage() {
		List<String> observed = new ArrayList<>();

		String outerAfter = runAcrossTheBoundary(AgentNodes.subgraph("inner", boundaryGraph(observed)));

		assertThat(observed).containsExactly("path=inner/ runId=r-1 tenant=acme greeting=null");
		assertThat(outerAfter).isEqualTo("a|b");
	}

	@Test
	void subgraphUsesModelAndToolsOfItsAgent() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny, no umbrella");
		WeatherTools weatherTools = new WeatherTools();

		List<String> nodePaths = new CopyOnWriteArrayList<>();
		Graph<String, String> graph = Graph.builder().inputType(String.class).outputType(String.class).build(g -> {
			var research = AgentNodes.subgraph("research", AgentGraphs.toolCallLoop());
			g.edge(g.start, research).edge(research, g.end);
		});
		Agent<String, String> agent = ModelGraphAgent.builder(graph, chatModel)
			.tools(weatherTools)
			.listener(new NodeListener() {

				@Override
				public void onNodeStarted(NodeStartedEvent event) {
					nodePaths.add(event.path() + event.node());
				}

			})
			.build();

		assertThat(agent.result("Umbrella in Paris?").output()).isEqualTo("Sunny, no umbrella");
		assertThat(weatherTools.invocations).hasValue(1);
		assertThat(nodePaths).containsExactly("research", "research/nodeSendInput", "research/nodeExecuteTool",
				"research/nodeSendToolResult");
	}

	@Test
	void graphRequiringModelIsRejectedWithoutModel() {
		Graph<String, String> graph = Graph.builder().inputType(String.class).outputType(String.class).build(g -> {
			var research = AgentNodes.subgraph("research", AgentGraphs.toolCallLoop());
			g.edge(g.start, research).edge(research, g.end);
		});

		assertThatIllegalStateException().isThrownBy(() -> GraphAgent.builder(graph).build())
			.withMessageContaining("[research] require a context that ExecutionContext does not provide");
		assertThatIllegalStateException().isThrownBy(() -> GraphAgent.builder(AgentGraphs.toolCallLoop()).build())
			.withMessageContaining("ModelGraphAgent.builder(graph, chatModel)");
	}

	@Test
	void nestedGraphAgentUsesItsOwnModelAndSeesOuterMessages() {
		ScriptedChatModel outerModel = new ScriptedChatModel().reply("outer answer");
		ScriptedChatModel innerModel = new ScriptedChatModel().reply("inner answer");
		Agent<String, String> inner = ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), innerModel).build();

		Graph<String, String> graph = Graph.builder().inputType(String.class).outputType(String.class).build(g -> {
			var first = AgentNodes.callModel("first");
			var innerNode = AgentNodes.subAgent("inner", inner);
			g.transformingEdge(g.start, first, s -> s)
				.transformingEdge(first, innerNode, am -> "review: " + am.getText())
				.edge(innerNode, g.end);
		});
		Agent<String, String> agent = ModelGraphAgent.builder(graph, outerModel).build();

		assertThat(agent.result("question").output()).isEqualTo("inner answer");
		assertThat(outerModel.getPrompts()).hasSize(1);
		assertThat(texts(innerModel.lastPrompt().getInstructions())).containsExactly("question", "outer answer",
				"review: outer answer");
	}

	static Stream<Arguments> nestedAgentSendsItsOwnInstructions() {
		return Stream.of(
				Arguments.of(ExecutionContextPropagation.DELEGATED,
						"You are a researcher|question|outer answer|outer answer"),
				Arguments.of(ExecutionContextPropagation.ISOLATED, "You are a researcher|outer answer"));
	}

	@ParameterizedTest
	@MethodSource
	void nestedAgentSendsItsOwnInstructions(ExecutionContextPropagation propagation, String seenByInnerModel) {
		ScriptedChatModel outerModel = new ScriptedChatModel().reply("outer answer");
		ScriptedChatModel innerModel = new ScriptedChatModel().reply("inner answer");
		Agent<String, String> inner = ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), innerModel)
			.instructions("You are a researcher")
			.build();
		List<Message> outerMessages = new ArrayList<>();
		Node<String, String> check = AgentNodes.builder("check")
			.inputType(String.class)
			.outputType(String.class)
			.action((s, ctx) -> {
				outerMessages.addAll(ctx.getConversation().getMessages());
				return s;
			})
			.build();
		Graph<String, String> graph = Graph.builder().inputType(String.class).outputType(String.class).build(g -> {
			var first = AgentNodes.callModel("first");
			var innerNode = AgentNodes.subAgent("inner", inner, propagation);
			g.edge(g.start, first)
				.transformingEdge(first, innerNode, am -> am.getText())
				.edge(innerNode, check)
				.edge(check, g.end);
		});
		Agent<String, String> agent = ModelGraphAgent.builder(graph, outerModel)
			.instructions("You are an orchestrator")
			.build();

		assertThat(agent.result("question").output()).isEqualTo("inner answer");
		// Each agent sends its own instructions, whatever the conversation it shares
		assertThat(texts(outerModel.lastPrompt().getInstructions())).containsExactly("You are an orchestrator",
				"question");
		assertThat(String.join("|", texts(innerModel.lastPrompt().getInstructions()))).isEqualTo(seenByInnerModel);
		assertThat(innerModel.lastPrompt().getInstructions().get(0).getMessageType()).isEqualTo(MessageType.SYSTEM);
		// ... and instructions are not stored in the conversation
		assertThat(outerMessages).extracting(Message::getMessageType).doesNotContain(MessageType.SYSTEM);
	}

	@Test
	void delegatedConversationGetsTheRequestAndFinalAnswerOfTheNestedRun() {
		ExecutionContext root = ExecutionContext.root(RunIdentification.random(), ExecutionPipeline.NONE);
		root.getConversation().appendMessages(List.of(new UserMessage("context")));
		ExecutionContext nested = ExecutionContext.nested(root, ExecutionPipeline.NONE, "nested",
				ExecutionContextPropagation.DELEGATED);
		nested.getConversation()
			.appendMessages(List.of(new SystemMessage("nested instructions"), new UserMessage("question"),
					AssistantMessage.builder()
						.content("")
						.toolCalls(List.of(new ToolCall("1", "function", "weather", "{}")))
						.build(),
					ToolResponseMessage.builder().responses(List.of(new ToolResponse("1", "weather", "sunny"))).build(),
					new AssistantMessage("answer")));

		ExecutionContextPropagation.DELEGATED.complete(nested);

		// Neither the system messages nor the tool exchanges of the nested run reach the
		// parent
		assertThat(texts(root.getConversation().getMessages())).containsExactly("context", "question", "answer");
	}

	@Test
	void streamingIsSharedByTheContextsOfTheRun() {
		ExecutionContext root = ExecutionContext.root(RunIdentification.random(), ExecutionPipeline.NONE, true);
		ExecutionContext nested = ExecutionContext.nested(root, ExecutionPipeline.NONE, "nested",
				ExecutionContextPropagation.ISOLATED);

		assertThat(nested.isStreaming()).isTrue();
		assertThat(nested.nested("part").isStreaming()).isTrue();
		assertThat(ExecutionContext.root(RunIdentification.random(), ExecutionPipeline.NONE).isStreaming()).isFalse();
	}

	@Test
	void usageIsAddedToTheContextAndItsParents() {
		ExecutionContext root = ExecutionContext.root(RunIdentification.random(), ExecutionPipeline.NONE);
		ExecutionContext nested = ExecutionContext.nested(root, ExecutionPipeline.NONE, "nested",
				ExecutionContextPropagation.ISOLATED);
		ExecutionContext subgraph = nested.nested("part");
		ExecutionContext sibling = ExecutionContext.nested(root, ExecutionPipeline.NONE, "sibling",
				ExecutionContextPropagation.ISOLATED);

		root.addToUsage(new DefaultUsage(1, 1));
		nested.addToUsage(new DefaultUsage(10, 10));
		subgraph.addToUsage(new DefaultUsage(100, 100));
		sibling.addToUsage(new DefaultUsage(1000, 1000));

		assertThat(root.getUsage()).isEqualTo(new DefaultUsage(1111, 1111));
		assertThat(nested.getUsage()).isEqualTo(new DefaultUsage(110, 110));
		assertThat(subgraph.getUsage()).isEqualTo(new DefaultUsage(100, 100));
		assertThat(sibling.getUsage()).isEqualTo(new DefaultUsage(1000, 1000));
	}

	/**
	 * Run {@code stash -> inner -> last}: {@code stash} writes the storage of the outer
	 * context and appends {@code a}, {@code last} returns the outer conversation.
	 */
	private static String runAcrossTheBoundary(Node<String, String> inner) {
		Node<String, String> stash = AgentNodes.builder("stash")
			.inputType(String.class)
			.outputType(String.class)
			.action((s, ctx) -> {
				ctx.getStorage().set(GREETING, "hello from the outer context");
				ctx.getConversation().appendMessages(List.of(new UserMessage("a")));
				return s;
			})
			.build();
		Node<String, String> last = AgentNodes.builder("last")
			.inputType(String.class)
			.outputType(String.class)
			.action((s, ctx) -> String.join("|", texts(ctx.getConversation().getMessages())))
			.build();
		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, stash).edge(stash, inner).edge(inner, last).edge(last, g.end));
		return GraphAgent.builder(graph)
			.attribute(TENANT, ctx -> "acme")
			.build()
			.result("input", new RunIdentification("s-1", "r-1"))
			.output();
	}

	/**
	 * A graph reporting what its context was started with, then appending {@code b}.
	 */
	private static Graph<String, String> boundaryGraph(List<String> observed) {
		Node<String, String> observe = AgentNodes.builder("observe")
			.inputType(String.class)
			.outputType(String.class)
			.action((s, ctx) -> {
				observed.add("path=%s runId=%s tenant=%s greeting=%s".formatted(ctx.getPath(), ctx.getRunId().runId(),
						ctx.getAttribute(TENANT), ctx.getStorage().getOrNull(GREETING)));
				ctx.getConversation().appendMessages(List.of(new UserMessage("b")));
				return s;
			})
			.build();
		return Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, observe).edge(observe, g.end));
	}

	private static List<String> texts(List<Message> messages) {
		return messages.stream().map(Message::getText).toList();
	}

}
