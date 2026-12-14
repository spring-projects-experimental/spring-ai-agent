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
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.ExecutionPipeline;
import org.springframework.ai.agent.Feature;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.WeatherTools;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.model.ModelEvent.ModelCallStartedEvent;
import org.springframework.ai.agent.model.ModelListener;
import org.springframework.ai.agent.test.ScriptedChatModel;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallFailedEvent;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallStartedEvent;
import org.springframework.ai.agent.tools.ToolListener;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.converter.BeanOutputConverter;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;
import org.springframework.ai.support.ToolCallbacks;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.annotation.Tool;
import org.springframework.ai.tool.function.FunctionToolCallback;
import org.springframework.core.ParameterizedTypeReference;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;

/**
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 */
class ToolCallLoopTests {

	@Test
	void toolCallLoop() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("No umbrella needed");
		WeatherTools weatherTools = new WeatherTools();

		List<String> events = new CopyOnWriteArrayList<>();
		Feature recorder = new Recorder(events);
		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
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
		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.toolCallbacks(temperatureTool)
			.build();

		assertThat(agent.result("Temperature in Paris?").output()).isEqualTo("20 degrees");

		// The result of the tool, already serialized as JSON, is not encoded again
		var toolResponseMessage = (ToolResponseMessage) chatModel.lastPrompt().getInstructions().get(2);
		assertThat(toolResponseMessage.getResponses().get(0).responseData())
			.isEqualTo("{\"city\":\"Paris\",\"celsius\":20}");
	}

	@Test
	void toolCallLoopSendsToolFailureToTheModel() {
		ScriptedChatModel chatModel = new ScriptedChatModel()
			.replyWithToolCall("getTemperature", "{\"city\":\"Atlantis\"}")
			.reply("Atlantis is unknown");
		var temperatureTool = FunctionToolCallback.<City, Temperature>builder("getTemperature", city -> {
			throw new IllegalArgumentException("Unknown city: " + city.city());
		}).description("Get the temperature of a city").inputType(City.class).build();
		List<String> events = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.toolCallbacks(temperatureTool)
			.enable(new Recorder(events))
			.build();

		assertThat(agent.result("Temperature in Atlantis?").output()).isEqualTo("Atlantis is unknown");
		assertThat(events).containsExactly("llm", "tool:getTemperature", "tool-failed:getTemperature", "llm");
		var toolResponseMessage = (ToolResponseMessage) chatModel.lastPrompt().getInstructions().get(2);
		assertThat(toolResponseMessage.getResponses().get(0).responseData()).contains("Unknown city: Atlantis");
	}

	@ParameterizedTest
	@ValueSource(strings = { "method", "function" })
	void toolCallLoopIsInterruptedByATool(String kind) {
		ScriptedChatModel chatModel = new ScriptedChatModel()
			.replyWithToolCall("getTemperature", "{\"city\":\"Paris\"}")
			.reply("20 degrees");
		InteractionRequiredException interruption = new InteractionRequiredException("Celsius or Fahrenheit?",
				RunIdentification.random(), "");
		// Both kinds of tools wrap what they throw in a ToolExecutionException
		ToolCallback[] tools = (kind.equals("method") ? ToolCallbacks.from(new InterruptingTools(interruption))
				: new ToolCallback[] { FunctionToolCallback.<City, Temperature>builder("getTemperature", city -> {
					throw interruption;
				}).description("Get the temperature of a city").inputType(City.class).build() });
		List<String> events = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.toolCallbacks(tools)
			.enable(new Recorder(events))
			.build();

		assertThatExceptionOfType(InteractionRequiredException.class)
			.isThrownBy(() -> agent.result("Temperature in Paris?"))
			.isSameAs(interruption);
		// The interruption is not sent to the model as the result of the tool call
		assertThat(events).containsExactly("llm", "tool:getTemperature", "tool-failed:getTemperature");
	}

	@Test
	void structuredToolCallLoopAsNode() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("{\"city\":\"Paris\",\"sunny\":true}");
		Node<String, Forecast> forecast = AgentNodes.subgraph("forecast", ToolCallLoop.create(Forecast.class));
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

	@Test
	void toolCallLoopWithStringOutputTypeAnswersWithText() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Sunny in Paris");
		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(String.class), chatModel)
			.instructions("You are a weather assistant")
			.build();

		assertThat(agent.result("Weather in Paris?").output()).isEqualTo("Sunny in Paris");
		assertThat(chatModel.lastPrompt().getSystemMessage().getText()).isEqualTo("You are a weather assistant");
	}

	@Test
	void nodeNames() {
		Graph<String, String> graph = ToolCallLoop.builder().build();

		assertThat(graph.requireNode(ToolCallLoop.SEND_INPUT)).isNotNull();
		assertThat(graph.requireNode(ToolCallLoop.EXECUTE_TOOL)).isNotNull();
		assertThat(graph.requireNode(ToolCallLoop.SEND_TOOL_RESULT)).isNotNull();
	}

	@Test
	void inputSentAsJson() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("{\"city\":\"Paris\",\"sunny\":true}");
		WeatherTools weatherTools = new WeatherTools();
		Agent<Trip, Forecast> agent = ModelGraphAgent
			.builder(ToolCallLoop.builder().inputType(Trip.class).outputType(Forecast.class).build(), chatModel)
			.tools(weatherTools)
			.instructions("Forecast the weather of the trip")
			.build();

		assertThat(agent.result(new Trip("Paris", 3)).output()).isEqualTo(new Forecast("Paris", true));
		assertThat(weatherTools.invocations).hasValue(1);
		assertThat(chatModel.getPrompts()).hasSize(2);
		assertThat(chatModel.getPrompts().get(0).getUserMessage().getText())
			.isEqualTo("{\"city\":\"Paris\",\"days\":3}");
		String format = new BeanOutputConverter<>(Forecast.class).getFormat();
		assertThat(chatModel.lastPrompt().getSystemMessage().getText())
			.isEqualTo("Forecast the weather of the trip\n\n" + format);
	}

	@Test
	void inputWithInputMapper() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("{\"city\":\"Paris\",\"sunny\":true}");
		Agent<Trip, Forecast> agent = ModelGraphAgent
			.builder(ToolCallLoop.builder()
				.inputType(Trip.class, trip -> "Weather in " + trip.city() + " for " + trip.days() + " days?")
				.outputType(Forecast.class)
				.build(), chatModel)
			.tools(new WeatherTools())
			.build();

		assertThat(agent.result(new Trip("Paris", 3)).output()).isEqualTo(new Forecast("Paris", true));
		assertThat(chatModel.getPrompts().get(0).getUserMessage().getText()).isEqualTo("Weather in Paris for 3 days?");
	}

	@Test
	void genericTypes() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("[{\"city\":\"Paris\",\"sunny\":true}]");
		Graph<List<Trip>, List<Forecast>> graph = ToolCallLoop.builder()
			.inputType(new ParameterizedTypeReference<List<Trip>>() {
			})
			.outputType(new ParameterizedTypeReference<List<Forecast>>() {
			})
			.build();
		Agent<List<Trip>, List<Forecast>> agent = ModelGraphAgent.builder(graph, chatModel).build();

		assertThat(agent.result(List.of(new Trip("Paris", 3))).output()).containsExactly(new Forecast("Paris", true));
		assertThat(chatModel.lastPrompt().getUserMessage().getText()).isEqualTo("[{\"city\":\"Paris\",\"days\":3}]");
	}

	@Test
	void inputAnsweringWithText() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		Agent<Trip, String> agent = ModelGraphAgent
			.builder(ToolCallLoop.builder().inputType(Trip.class).build(), chatModel)
			.tools(new WeatherTools())
			.instructions("You are a weather assistant")
			.build();

		assertThat(agent.result(new Trip("Paris", 3)).output()).isEqualTo("Sunny in Paris");
		// No format instructions for a text answer
		assertThat(chatModel.getPrompts()).hasSize(2)
			.allSatisfy(
					prompt -> assertThat(prompt.getSystemMessage().getText()).isEqualTo("You are a weather assistant"));
	}

	record Forecast(String city, boolean sunny) {
	}

	record Trip(String city, int days) {
	}

	record City(String city) {
	}

	record Temperature(String city, int celsius) {
	}

	/**
	 * A {@code @Tool} method interrupting the run.
	 */
	static class InterruptingTools {

		private final InteractionRequiredException interruption;

		InterruptingTools(InteractionRequiredException interruption) {
			this.interruption = interruption;
		}

		@Tool(description = "Get the temperature of a city")
		public Temperature getTemperature(String city) {
			throw this.interruption;
		}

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

				@Override
				public void onToolCallFailed(ToolCallFailedEvent event) {
					Recorder.this.events.add("tool-failed:" + event.name());
				}

			});
		}

	}

}
