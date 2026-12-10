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

package org.springframework.ai.agent.tools;

import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;

import org.junit.jupiter.api.Test;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import org.springframework.ai.agent.AgentEvent;
import org.springframework.ai.agent.AgentLifecycleEvent;
import org.springframework.ai.agent.AgentListener;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.RunEvent;
import org.springframework.ai.agent.TestContexts;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.chat.model.ToolContext;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.execution.ToolExecutionException;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;

/**
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class AgentToolsTests {

	private static final String INPUT = "{\"text\":\"hello\",\"language\":\"French\"}";

	private final List<String> events = new CopyOnWriteArrayList<>();

	@Test
	void agentAsToolOutsideOfAnAgent() {
		ToolCallback translatorTool = translatorTool();

		// Without the context of a calling agent, the translator runs as a top-level
		// agent, in a run of its own
		assertThat(translatorTool.call(INPUT)).isEqualTo("\"[French] HELLO\"");
		assertThat(this.events).containsExactly("RunStartedEvent@", "AgentStartedEvent@", "AgentCompletedEvent@",
				"RunCompletedEvent@");
	}

	@Test
	void agentAsToolInsideOfAnAgentIsANestedInvocation() {
		ToolCallback translatorTool = translatorTool();
		ExecutionContext context = TestContexts.root();

		assertThat(translatorTool.call(INPUT, new ToolContext(Map.of(ExecutionContext.KEY, context))))
			.isEqualTo("\"[French] HELLO\"");
		assertThat(this.events).containsExactly("AgentStartedEvent@translator/", "AgentCompletedEvent@translator/");
	}

	@Test
	void objectInputIsTheArguments() {
		JsonNode schema = JsonMapper.shared().readTree(translatorTool().getToolDefinition().inputSchema());

		assertThat(schema.get("type").asString()).isEqualTo("object");
		assertThat(schema.get("properties").propertyNames()).containsExactlyInAnyOrder("text", "language");
	}

	@Test
	void stringInputIsTheInputPropertyOfTheArguments() {
		Node<String, String> upperCase = Node.builder("upperCase")
			.inputType(String.class)
			.outputType(String.class)
			.action(text -> text.toUpperCase(Locale.ROOT))
			.build();
		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, upperCase).edge(upperCase, g.end));
		ToolCallback tool = AgentTools.asToolCallback(
				GraphAgent.builder(graph).name("upperCase").description("Converts text to upper case").build());

		// Models only accept tools taking an object
		JsonNode schema = JsonMapper.shared().readTree(tool.getToolDefinition().inputSchema());
		assertThat(schema.get("type").asString()).isEqualTo("object");
		assertThat(schema.get("properties").get(AgentTools.INPUT_PROPERTY).get("type").asString()).isEqualTo("string");
		assertThat(schema.get("required").get(0).asString()).isEqualTo(AgentTools.INPUT_PROPERTY);
		assertThat(tool.call("{\"input\":\"hello\"}")).isEqualTo("\"HELLO\"");
		assertThatExceptionOfType(ToolExecutionException.class).isThrownBy(() -> tool.call("{\"text\":\"hello\"}"))
			.withMessageContaining("'input'");
	}

	@Test
	void invalidArgumentsAreReportedToTheModel() {
		// A ToolExecutionException is converted to the result of the tool
		assertThatExceptionOfType(ToolExecutionException.class)
			.isThrownBy(() -> translatorTool().call("{\"text\":[\"hello\"]}"))
			.satisfies(ex -> assertThat(ex.getToolDefinition().name()).isEqualTo("translator"));
		assertThat(this.events).isEmpty();
	}

	private ToolCallback translatorTool() {
		Node<TranslationRequest, String> translate = Node.builder("translate")
			.inputType(TranslationRequest.class)
			.outputType(String.class)
			.action(request -> "[" + request.language() + "] " + request.text().toUpperCase(Locale.ROOT))
			.build();
		Graph<TranslationRequest, String> translatorGraph = Graph.builder()
			.inputType(TranslationRequest.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, translate).edge(translate, g.end));
		return AgentTools.asToolCallback(GraphAgent.builder(translatorGraph)
			.name("translator")
			.description("Translates text to a target language")
			.listener(AgentListener.of(AgentEvent.class, event -> {
				if (event instanceof RunEvent || event instanceof AgentLifecycleEvent) {
					this.events.add(event.getClass().getSimpleName() + "@" + event.path());
				}
			}))
			.build());
	}

	record TranslationRequest(String text, String language) {
	}

}
