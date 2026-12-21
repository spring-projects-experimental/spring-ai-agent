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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;

import io.spring.streamsource.Source;
import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.AgentEvent;
import org.springframework.ai.agent.AgentListener;
import org.springframework.ai.agent.AgentRun;
import org.springframework.ai.agent.RunEvent;
import org.springframework.ai.agent.RunEvent.RunCompletedEvent;
import org.springframework.ai.agent.RunEvent.RunInterruptedEvent;
import org.springframework.ai.agent.RunEvent.RunStartedEvent;
import org.springframework.ai.agent.chatclient.ChatClientAgent;
import org.springframework.ai.agent.conversation.ConversationEvent.MessageEvent;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.agent.graph.builtins.ToolCallLoop;
import org.springframework.ai.agent.model.ModelEvent.ModelFrameEvent;
import org.springframework.ai.agent.test.ScriptedChatModel;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallCompletedEvent;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallStartedEvent;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.chat.model.frame.ChatModelFrame.TextComplete;
import org.springframework.ai.chat.model.frame.ChatModelFrame.TextDelta;
import org.springframework.ai.chat.model.frame.ChatModelFrame.ToolCallComplete;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;
import org.springframework.core.ParameterizedTypeReference;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.entry;

/**
 * Asynchronous runs: {@link Agent#run(Object) running} an agent returns an
 * {@link AgentRun} while the agent executes on a thread of its own. The consumer reads
 * the {@link AgentRun#events() event stream} of the run, or only the
 * {@link AgentRun#messages() message stream} of the conversation, and closes the run when
 * done, which cancels the agent if it is still running.
 * <ul>
 * <li><b>Frames.</b> With model streaming, the default of asynchronous runs, the model is
 * asked to stream its responses, published as {@link ModelFrameEvent frames}, for a graph
 * based agent and for each model round of the tool loop of a
 * {@link ChatClientAgent}.</li>
 * <li><b>Messages.</b> The whole messages appended to the conversation, without the other
 * events.</li>
 * <li><b>Custom events</b> published by a node, like its progress, reach the listeners of
 * their type and the event stream.</li>
 * <li><b>Multi-agent runs.</b> Subagents publish their events into the event stream of
 * the outer agent, under their own path, which tells which agent is talking.</li>
 * </ul>
 * An asynchronous run requiring a human interaction ends with a
 * {@link RunInterruptedEvent}, see {@link HumanInTheLoopTests}.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class AsynchronousRunTests {

	@Test
	void modelStreamingPublishesOneEventPerFrame() throws Exception {
		Agent<String, String> agent = ModelGraphAgent
			.builder(ToolCallLoop.create(), new ScriptedChatModel().reply("Sunny in Paris"))
			.build();

		List<String> deltas = new ArrayList<>();
		String answer = null;
		try (AgentRun<String> run = agent.run("Weather in Paris?")) {
			Source<AgentEvent> events = run.events();
			while (events.receiveNext()) {
				AgentEvent event = events.next();
				if (event instanceof ModelFrameEvent frame && frame.frame() instanceof TextDelta delta) {
					deltas.add(delta.text());
				}
				else if (event instanceof RunCompletedEvent completed) {
					answer = (String) completed.output();
				}
			}
		}

		assertThat(deltas).containsExactly("Sunny", " in", " Paris");
		assertThat(answer).isEqualTo("Sunny in Paris");
	}

	@Test
	void messagesSelectsMessageEvents() throws Exception {
		Agent<String, String> agent = ModelGraphAgent
			.builder(ToolCallLoop.create(), new ScriptedChatModel().reply("Sunny in Paris"))
			.build();

		List<String> conversation = new ArrayList<>();
		try (AgentRun<String> run = agent.run("Weather in Paris?")) {
			Source<Message> messages = run.messages();
			while (messages.receiveNext()) {
				Message message = messages.next();
				conversation.add(message.getMessageType() + ": " + message.getText());
			}
		}

		assertThat(conversation).containsExactly("USER: Weather in Paris?", "ASSISTANT: Sunny in Paris");
	}

	@Test
	void customEventsReachTheListenersAndTheEventStream() throws Exception {
		// A node reporting its progress while it indexes the documents
		Node<List<String>, Integer> index = AgentNodes.builder("index")
			.inputType(new ParameterizedTypeReference<List<String>>() {
			})
			.outputType(Integer.class)
			.action((documents, ctx) -> {
				for (int i = 1; i <= documents.size(); i++) {
					ctx.getPipeline().publish(new ProgressEvent(ctx.getPath(), 100 * i / documents.size()));
				}
				return documents.size();
			})
			.build();
		Graph<List<String>, Integer> graph = Graph.builder().inputType(new ParameterizedTypeReference<List<String>>() {
		}).outputType(Integer.class).build(g -> g.edge(g.start, index).edge(index, g.end));
		List<String> listened = new CopyOnWriteArrayList<>();
		Agent<List<String>, Integer> agent = GraphAgent.builder(graph)
			.listener(AgentListener.of(ProgressEvent.class, event -> listened.add(event.percent() + "%")))
			.build();

		List<AgentEvent> received = new ArrayList<>();
		try (AgentRun<Integer> run = agent.run(List.of("guide.md", "faq.md"))) {
			Source<AgentEvent> events = run.events();
			while (events.receiveNext()) {
				received.add(events.next());
			}
		}

		assertThat(received).filteredOn(ProgressEvent.class::isInstance)
			.containsExactly(new ProgressEvent("", 50), new ProgressEvent("", 100));
		assertThat(listened).containsExactly("50%", "100%");
	}

	@Test
	void eventStreamOfAMultiAgentRun() throws Exception {
		Agent<String, String> researcher = ModelGraphAgent
			.builder(ToolCallLoop.create(), new ScriptedChatModel().reply("Sunny in Paris"))
			.build();
		Agent<String, String> reviewer = ChatClientAgent
			.of(ChatClient.create(new ScriptedChatModel().reply("Approved: no umbrella needed")));
		Graph<String, String> graph = Graph.builder().inputType(String.class).outputType(String.class).build(g -> {
			var research = AgentNodes.subAgent("research", researcher);
			var review = AgentNodes.subAgent("review", reviewer);
			g.edge(g.start, research).edge(research, review).edge(review, g.end);
		});
		Agent<String, String> agent = GraphAgent.builder(graph).build();

		// What each agent says, delta by delta, keyed by the path of its context
		Map<String, String> answers = new LinkedHashMap<>();
		List<AgentEvent> runEvents = new ArrayList<>();
		try (AgentRun<String> run = agent.run("Weather in Paris?")) {
			Source<AgentEvent> events = run.events();
			while (events.receiveNext()) {
				AgentEvent event = events.next();
				if (event instanceof ModelFrameEvent frame && frame.frame() instanceof TextDelta delta) {
					answers.merge(frame.path(), delta.text(), String::concat);
				}
				else if (event instanceof RunEvent) {
					runEvents.add(event);
				}
			}
		}

		assertThat(answers).containsExactly(entry("research/", "Sunny in Paris"),
				entry("review/", "Approved: no umbrella needed"));
		// Only the top-level agent publishes the lifecycle events of the run
		assertThat(runEvents).hasExactlyElementsOfTypes(RunStartedEvent.class, RunCompletedEvent.class)
			.allSatisfy(event -> assertThat(event.path()).isEmpty());
	}

	@Test
	void chatClientAgentToolLoopStreamsEachModelRound() throws Exception {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		WeatherTools weatherTools = new WeatherTools();
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(weatherTools).build();
		Agent<String, String> agent = ChatClientAgent.of(chatClient);

		List<AgentEvent> events = new ArrayList<>();
		try (AgentRun<String> run = agent.run("Weather in Paris?")) {
			Source<AgentEvent> source = run.events();
			while (source.receiveNext()) {
				events.add(source.next());
			}
		}

		// The tool call of the first round, then the answer
		assertThat(events).filteredOn(ModelFrameEvent.class::isInstance)
			.map(event -> ((ModelFrameEvent) event).frame())
			.map(frame -> (frame instanceof TextDelta delta) ? delta.text()
					: (frame instanceof TextComplete complete) ? "TextComplete " + complete.text()
							: "ToolCallComplete " + ((ToolCallComplete) frame).toolCall().name())
			.containsExactly("ToolCallComplete getWeather", "Sunny", " in", " Paris", "TextComplete Sunny in Paris");
		// The tools of the client are executed by its own tool loop, between the rounds
		assertThat(events).filteredOn(ToolCallStartedEvent.class::isInstance)
			.usingRecursiveFieldByFieldElementComparatorIgnoringFields("id")
			.containsExactly(new ToolCallStartedEvent("", "**irrelevant**", "getWeather", "{\"city\":\"Paris\"}"));
		assertThat(events).filteredOn(ToolCallCompletedEvent.class::isInstance)
			.usingRecursiveFieldByFieldElementComparatorIgnoringFields("id")
			.containsExactly(new ToolCallCompletedEvent("", "**irrelevant**", "getWeather", "{\"city\":\"Paris\"}",
					"\"It's sunny in Paris\""));
		assertThat(weatherTools.invocations).hasValue(1);
		assertThat(events).filteredOn(MessageEvent.class::isInstance)
			.map(event -> ((MessageEvent) event).message().getMessageType())
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL, MessageType.ASSISTANT);
		assertThat(events).last()
			.isInstanceOfSatisfying(RunCompletedEvent.class,
					completed -> assertThat(completed.output()).isEqualTo("Sunny in Paris"));
	}

	/**
	 * A custom event.
	 */
	private record ProgressEvent(String path, int percent) implements AgentEvent {
	}

}
