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

package org.springframework.ai.agent.graph.builtins;

import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;

import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.ExecutionPipeline;
import org.springframework.ai.agent.Feature;
import org.springframework.ai.agent.ScriptedChatModel;
import org.springframework.ai.agent.WeatherTools;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.model.ModelEvent.ModelCallStartedEvent;
import org.springframework.ai.agent.model.ModelListener;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallStartedEvent;
import org.springframework.ai.agent.tools.ToolListener;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.converter.BeanOutputConverter;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;
import org.springframework.ai.tool.function.FunctionToolCallback;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 */
class AgentGraphsTests {

	@Test
	void toolCallLoop() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("No umbrella needed");
		WeatherTools weatherTools = new WeatherTools();

		List<String> events = new CopyOnWriteArrayList<>();
		Feature recorder = new Recorder(events);
		Agent<String, String> agent = ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), chatModel)
			.tools(weatherTools)
			.instructions("You are a weather assistant")
			.enable(recorder)
			.build();

		assertThat(agent.result("Should I take an umbrella in Paris?").output()).isEqualTo("No umbrella needed");
		assertThat(weatherTools.invocations).hasValue(1);
		assertThat(events).containsExactly("llm", "tool:getWeather", "llm");

		// The graph owns the tool loop: the model sees the system message and the tool
		// result the graph sent
		var lastPrompt = chatModel.lastPrompt();
		assertThat(lastPrompt.getInstructions()).extracting(m -> m.getMessageType())
			.containsExactly(MessageType.SYSTEM, MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL);
		assertThat(((ToolResponseMessage) lastPrompt.getInstructions().get(3)).getResponses().get(0).responseData())
			.contains("sunny in Paris");
	}

	@Test
	void toolCallLoopSendsToolResultUnchanged() {
		ScriptedChatModel chatModel = new ScriptedChatModel()
			.replyWithToolCall("getTemperature", "{\"city\":\"Paris\"}")
			.reply("20 degrees");
		var temperatureTool = FunctionToolCallback
			.builder("getTemperature", (City city) -> new Temperature(city.city(), 20))
			.description("Get the temperature of a city")
			.inputType(City.class)
			.build();
		Agent<String, String> agent = ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), chatModel)
			.toolCallbacks(temperatureTool)
			.build();

		assertThat(agent.result("Temperature in Paris?").output()).isEqualTo("20 degrees");

		// The result of the tool, already serialized as JSON, is not encoded again
		var toolResponseMessage = (ToolResponseMessage) chatModel.lastPrompt().getInstructions().get(2);
		assertThat(toolResponseMessage.getResponses().get(0).responseData())
			.isEqualTo("{\"city\":\"Paris\",\"celsius\":20}");
	}

	@Test
	void structuredToolCallLoopAsNode() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("{\"city\":\"Paris\",\"sunny\":true}");
		Node<String, Forecast> forecast = AgentNodes.subgraph("forecast", AgentGraphs.toolCallLoop(Forecast.class));
		Node<Forecast, String> summary = Node.builder("summary")
			.inputType(Forecast.class)
			.outputType(String.class)
			.action(f -> f.city() + (f.sunny() ? " is sunny" : " is not sunny"))
			.build();
		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, forecast).edge(forecast, summary).edge(summary, g.end));
		Agent<String, String> agent = ModelGraphAgent.builder(graph, chatModel)
			.tools(new WeatherTools())
			.instructions("You are a weather assistant")
			.build();

		assertThat(agent.result("Forecast for Paris?").output()).isEqualTo("Paris is sunny");
		// The loop asks for the output of the subgraph, not the one of the agent
		String format = new BeanOutputConverter<>(Forecast.class).getFormat();
		assertThat(chatModel.getPrompts()).hasSize(2)
			.allSatisfy(prompt -> assertThat(prompt.getSystemMessage().getText())
				.isEqualTo("You are a weather assistant\n\n" + format));
	}

	@Test
	void callModelDoesNotAskForTheAgentOutput() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Hello");
		Node<String, AssistantMessage> request = AgentNodes.callModel("request");
		Node<AssistantMessage, Integer> length = Node.builder("length")
			.inputType(AssistantMessage.class)
			.outputType(Integer.class)
			.action(am -> (am.getText() != null ? am.getText().length() : 0))
			.build();
		Graph<String, Integer> graph = Graph.builder()
			.inputType(String.class)
			.outputType(Integer.class)
			.build(g -> g.edge(g.start, request).edge(request, length).edge(length, g.end));
		Agent<String, Integer> agent = ModelGraphAgent.builder(graph, chatModel)
			.instructions("You are a greeter")
			.build();

		assertThat(agent.result("Greet me").output()).isEqualTo(5);
		assertThat(chatModel.lastPrompt().getSystemMessage().getText()).isEqualTo("You are a greeter");
	}

	record Forecast(String city, boolean sunny) {
	}

	record City(String city) {
	}

	record Temperature(String city, int celsius) {
	}

	/**
	 * Records the model calls and the tool calls.
	 */
	private record Recorder(List<String> events) implements Feature {

		@Override
		public void install(ExecutionPipeline.Builder pipeline) {
			pipeline.installListener(new ModelListener() {

				@Override
				public void onModelCallStarted(ModelCallStartedEvent event) {
					Recorder.this.events.add("llm");
				}

			});
			pipeline.installListener(new ToolListener() {

				@Override
				public void onToolCallStarted(ToolCallStartedEvent event) {
					Recorder.this.events.add("tool:" + event.name());
				}

			});
		}

	}

}
