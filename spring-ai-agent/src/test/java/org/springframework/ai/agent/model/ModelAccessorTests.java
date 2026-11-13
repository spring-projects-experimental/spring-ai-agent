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

package org.springframework.ai.agent.model;

import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;

import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.AgentRun;
import org.springframework.ai.agent.AttributeKey;
import org.springframework.ai.agent.ExecutionContextPropagation;
import org.springframework.ai.agent.RunException;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.ScriptedChatModel;
import org.springframework.ai.agent.WeatherTools;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.graph.builtins.AgentGraphs;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.graph.Graph;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;

/**
 * A custom {@link ModelAccessor}, choosing the model of each call.
 *
 * @author Sebastien Deleuze
 */
class ModelAccessorTests {

	private static final AttributeKey<String> TIER = AttributeKey.of("tier", String.class);

	@Test
	void accessorSwitchesModelsPerCallFromTheAttributesOfTheContext() {
		ScriptedChatModel fast = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		ScriptedChatModel smart = new ScriptedChatModel().reply("A bright and sunny day in Paris");
		List<String> paths = new CopyOnWriteArrayList<>();
		ModelAccessor accessor = (prompt, context) -> {
			paths.add(context.getPath());
			return ("premium".equals(context.getAttribute(TIER)) ? smart : fast).call(prompt);
		};
		WeatherTools weatherTools = new WeatherTools();
		Agent<String, String> writer = ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), accessor)
			.tools(weatherTools)
			.build();
		ExecutionContextPropagation premium = ExecutionContextPropagation.builder()
			.attributeValue(TIER, "premium")
			.build();
		Agent<String, String> agent = GraphAgent
			.builder(Graph.sequence(AgentNodes.subAgent("draft", writer))
				.then(AgentNodes.subAgent("polish", writer, premium))
				.build())
			.build();

		assertThat(agent.result("Weather in Paris?").output()).isEqualTo("A bright and sunny day in Paris");
		assertThat(paths).containsExactly("draft/", "draft/", "polish/");
		assertThat(fast.getPrompts()).hasSize(2);
		assertThat(smart.getPrompts()).hasSize(1);
		// The tools of the agent are sent with the calls of a custom accessor too
		assertThat(weatherTools.invocations).hasValue(1);
	}

	@Test
	void accessorWithoutStreamingCanOnlyRunWithoutStreaming() throws Exception {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Sunny in Paris");
		ModelAccessor accessor = (prompt, context) -> chatModel.call(prompt);
		Agent<String, String> agent = ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), accessor).build();

		try (AgentRun<String, String> run = agent.run("Weather in Paris?")) {
			assertThatExceptionOfType(RunException.class).isThrownBy(run::output)
				.havingRootCause()
				.isInstanceOf(UnsupportedOperationException.class)
				.withMessageContaining("does not support streaming");
		}
		assertThat(chatModel.getPrompts()).isEmpty();
		try (AgentRun<String, String> run = agent.run("Weather in Paris?", RunIdentification.random(), false)) {
			assertThat(run.output()).isEqualTo("Sunny in Paris");
		}
	}

}
