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

package org.springframework.ai.agent.integration;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;

import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.ExecutionContextPropagation;
import org.springframework.ai.agent.ExecutionPipeline;
import org.springframework.ai.agent.Feature;
import org.springframework.ai.agent.ScriptedChatModel;
import org.springframework.ai.agent.WeatherTools;
import org.springframework.ai.agent.chatclient.ChatClientAgent;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.graph.NodeEvent.NodeStartedEvent;
import org.springframework.ai.agent.graph.NodeListener;
import org.springframework.ai.agent.graph.builtins.AgentGraphs;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.agent.model.ModelEvent.ModelCallStartedEvent;
import org.springframework.ai.agent.model.ModelListener;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallStartedEvent;
import org.springframework.ai.agent.tools.ToolListener;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * Composing agents with {@link AgentNodes#subAgent}: having a model is a property of an
 * agent, not of the graph hosting it, so a workflow without model can run agents with
 * their own model and tools as its steps.
 * <ul>
 * <li><b>Research then review.</b> An orchestrator without model runs a graph based
 * research agent, then a ChatClient based reviewer agent, each one with its own model.
 * With the default {@link ExecutionContextPropagation#DELEGATED delegated} propagation,
 * each agent starts from a copy of the conversation of the orchestrator, which only gets
 * their request and final answer. The features of the orchestrator observe the steps and
 * model calls of both.</li>
 * <li><b>An agent as one step of a deterministic workflow.</b> A tool call loop agent
 * runs between two plain Java nodes, with an {@link ExecutionContextPropagation#ISOLATED
 * isolated} conversation, so the workflow only sees its typed answer, while the features
 * of the workflow observe its model and tool calls. The features of the subagent apply on
 * top of them for the span of its invocation, except their run hooks.</li>
 * </ul>
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class MultiAgentCompositionTests {

	@Test
	void researchThenReview() {
		ScriptedChatModel researchModel = new ScriptedChatModel()
			.replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		WeatherTools weatherTools = new WeatherTools();
		Agent<String, String> researcher = ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), researchModel)
			.tools(weatherTools)
			.build();
		ScriptedChatModel reviewModel = new ScriptedChatModel().reply("Approved: no umbrella needed");
		ChatClient reviewClient = ChatClient.builder(reviewModel).defaultSystem("You review answers").build();
		Agent<String, String> reviewer = ChatClientAgent.of(reviewClient);

		Graph<String, String> graph = Graph.builder().inputType(String.class).outputType(String.class).build(g -> {
			var research = AgentNodes.subAgent("research", researcher);
			var review = AgentNodes.subAgent("review", reviewer); // sees the research
																	// answer
			g.edge(g.start, research).edge(research, review).edge(review, g.end);
		});
		List<String> nodePaths = new CopyOnWriteArrayList<>();
		List<String> modelCallPaths = new CopyOnWriteArrayList<>();
		// The orchestrator has no model: model calls only happen inside the subagents
		Agent<String, String> agent = GraphAgent.builder(graph).listener(new NodeListener() {

			@Override
			public void onNodeStarted(NodeStartedEvent event) {
				nodePaths.add(event.path() + event.node());
			}

		}).listener(new ModelListener() {

			@Override
			public void onModelCallStarted(ModelCallStartedEvent event) {
				modelCallPaths.add(event.path());
			}

		}).build();

		assertThat(agent.result("Weather in Paris?").output()).isEqualTo("Approved: no umbrella needed");
		assertThat(weatherTools.invocations).hasValue(1);
		// The features of the orchestrator observed the nodes of the research graph
		assertThat(nodePaths).containsExactly("research", "research/nodeSendInput", "research/nodeExecuteTool",
				"research/nodeSendToolResult", "review");
		// 2 model calls for research, 1 for review
		assertThat(modelCallPaths).containsExactly("research/", "research/", "review/");
		// The reviewer saw its instructions, the request and answer of the researcher,
		// then its own input, but not the tool exchanges of the researcher
		assertThat(reviewModel.lastPrompt().getInstructions()).extracting(Message::getMessageType)
			.containsExactly(MessageType.SYSTEM, MessageType.USER, MessageType.ASSISTANT, MessageType.USER);
		assertThat(reviewModel.lastPrompt().getInstructions()).extracting(Message::getText)
			.startsWith("You review answers", "Weather in Paris?", "Sunny in Paris");
	}

	@Test
	void agentAsOneStepOfAWorkflow() {
		ScriptedChatModel chatModel = new ScriptedChatModel()
			.replyWithToolCall("getWeather", "{\"city\":\"Paris, France\"}")
			.reply("No umbrella needed, it's sunny in Paris");
		WeatherTools weatherTools = new WeatherTools();
		List<String> assistantEvents = new CopyOnWriteArrayList<>();
		Agent<String, String> assistant = ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), chatModel)
			.tools(weatherTools)
			.enable(new EventRecorder(assistantEvents))
			.build();

		// A deterministic workflow around the agent: buildQuestion -> assistant ->
		// decorate
		Node<String, String> buildQuestion = AgentNodes.builder("buildQuestion")
			.inputType(String.class)
			.outputType(String.class)
			.action(city -> "Should I take an umbrella to go outside in " + city + "?")
			.build();
		Node<String, String> ask = AgentNodes.subAgent("assistant", assistant, ExecutionContextPropagation.ISOLATED);
		List<Message> workflowConversation = new ArrayList<>();
		Node<String, String> decorate = AgentNodes.builder("decorate")
			.inputType(String.class)
			.outputType(String.class)
			.action((answer, ctx) -> {
				workflowConversation.addAll(ctx.getConversation().getMessages());
				return "Assistant says: " + answer;
			})
			.build();
		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, buildQuestion)
				.edge(buildQuestion, ask)
				.edge(ask, decorate)
				.edge(decorate, g.end));
		List<String> workflowEvents = new CopyOnWriteArrayList<>();
		Agent<String, String> workflow = GraphAgent.builder(graph).enable(new EventRecorder(workflowEvents)).build();

		assertThat(workflow.result("Paris, France").output())
			.isEqualTo("Assistant says: No umbrella needed, it's sunny in Paris");
		assertThat(weatherTools.invocations).hasValue(1);
		// The features of the workflow observe its steps, and the model and tool calls of
		// the subagent, by their path
		assertThat(workflowEvents).containsExactly("node buildQuestion", "node assistant", "model assistant/",
				"tool assistant/getWeather", "model assistant/", "node decorate");
		// The features of the subagent are active for the span of the subagent
		// run
		assertThat(assistantEvents).containsExactly("model assistant/", "tool assistant/getWeather",
				"model assistant/");
		// The exchanges of the subagent stayed in its own conversation
		assertThat(workflowConversation).isEmpty();
	}

	/**
	 * Record the steps of the agent, without the internal steps of the subagents, and all
	 * the model and tool calls.
	 */
	private record EventRecorder(List<String> events) implements Feature {

		@Override
		public void install(ExecutionPipeline.Builder pipeline) {
			pipeline.installListener(new NodeListener() {

				@Override
				public void onNodeStarted(NodeStartedEvent event) {
					if (event.path().isEmpty()) {
						EventRecorder.this.events.add("node " + event.node());
					}
				}

			});
			pipeline.installListener(new ModelListener() {

				@Override
				public void onModelCallStarted(ModelCallStartedEvent event) {
					EventRecorder.this.events.add("model " + event.path());
				}

			});
			pipeline.installListener(new ToolListener() {

				@Override
				public void onToolCallStarted(ToolCallStartedEvent event) {
					EventRecorder.this.events.add("tool " + event.path() + event.name());
				}

			});
		}

	}

}
