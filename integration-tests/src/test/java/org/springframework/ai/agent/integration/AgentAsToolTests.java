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

import java.util.List;
import java.util.Locale;
import java.util.concurrent.CopyOnWriteArrayList;

import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.AttributeKey;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.chatclient.ChatClientAgent;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.graph.NodeEvent.NodeStartedEvent;
import org.springframework.ai.agent.graph.NodeListener;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.agent.graph.builtins.ToolCallLoop;
import org.springframework.ai.agent.test.ScriptedChatModel;
import org.springframework.ai.agent.tools.AgentTools;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;
import org.springframework.ai.model.tool.ToolCallingChatOptions;
import org.springframework.ai.tool.ToolCallback;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * Agent-as-tool composition: a translator agent is exposed as a {@link ToolCallback} with
 * {@link AgentTools#asToolCallback}, and the <em>model</em> of the parent agent decides
 * when to delegate to it, unlike
 * {@link org.springframework.ai.agent.graph.builtins.AgentNodes#subAgent
 * AgentNodes.subAgent(..)}, where the graph decides.
 * <p>
 * The translator runs nested in the context of the parent, with an isolated conversation:
 * it only knows what the model passed as arguments, while it inherits the attributes of
 * the parent and the features of the parent observe its steps.
 * <p>
 * The {@code caller} attribute shows why some values must not be tool arguments: the
 * translator gets the authenticated caller of the run from its context, which the model
 * can neither see nor forge.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class AgentAsToolTests {

	/**
	 * The authenticated caller of the run, resolved from its session.
	 */
	static final AttributeKey<Caller> CALLER = AttributeKey.of("caller", Caller.class);

	@Test
	void agentAsTool() {
		// The subagent: a self-contained unit, here without model
		Node<TranslationRequest, String> translate = AgentNodes.builder("translate")
			.inputType(TranslationRequest.class)
			.outputType(String.class)
			.action((request, ctx) -> "[%s, for %s] %s".formatted(request.language(),
					ctx.requireAttribute(CALLER).name(), request.text().toUpperCase(Locale.ROOT)))
			.build();
		Graph<TranslationRequest, String> translatorGraph = Graph.sequence(translate).build();
		Agent<TranslationRequest, String> translator = GraphAgent.builder(translatorGraph)
			.name("translator")
			.description("Translates text to a target language")
			.build();
		ToolCallback translatorTool = AgentTools.asToolCallback(translator);

		// The parent agent, whose model decides to call the translator
		ScriptedChatModel chatModel = new ScriptedChatModel()
			.replyWithToolCall("translator", "{\"text\":\"hello\",\"language\":\"French\"}")
			.reply("'hello' in French is 'bonjour'");
		List<String> steps = new CopyOnWriteArrayList<>();
		Agent<String, String> parent = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.toolCallbacks(translatorTool)
			.attribute(CALLER, ctx -> new Caller(ctx.getRunId().sessionId()))
			.listener(new NodeListener() {

				@Override
				public void onNodeStarted(NodeStartedEvent event) {
					steps.add(event.path() + event.node());
				}

			})
			.build();

		assertThat(parent.result("Please translate 'hello' to French", RunIdentification.forSession("alice")).output())
			.isEqualTo("'hello' in French is 'bonjour'");

		// The model sees the tool, described by the agent description and its input type
		Prompt firstPrompt = chatModel.getPrompts().get(0);
		assertThat(((ToolCallingChatOptions) firstPrompt.getOptions()).getToolCallbacks())
			.extracting(tool -> tool.getToolDefinition().name())
			.containsExactly("translator");
		assertThat(translatorTool.getToolDefinition().inputSchema()).contains("\"text\"", "\"language\"");
		// The translator ran nested in the parent, observed by its features, for the
		// caller of the run
		assertThat(steps).containsExactly("nodeSendInput", "nodeExecuteTool", "translator/translate",
				"nodeSendToolResult");
		ToolResponseMessage toolResponse = (ToolResponseMessage) chatModel.lastPrompt().getInstructions().get(2);
		assertThat(toolResponse.getResponses().get(0).responseData()).contains("[French, for alice] HELLO");
	}

	@Test
	void chatClientAgentAsToolOfAChatClient() {
		// The subagent, with a String input, the argument of the tool
		ScriptedChatModel weatherModel = new ScriptedChatModel().reply("Sunny in Seattle");
		Agent<String, String> weatherAgent = ChatClientAgent.builder(ChatClient.create(weatherModel))
			.name("weather")
			.description("Answers weather questions")
			.build();

		// The parent client, whose model decides to call the weather agent
		ScriptedChatModel chatModel = new ScriptedChatModel()
			.replyWithToolCall("weather", "{\"input\":\"What is the weather in Seattle?\"}")
			.reply("It is sunny in Seattle");
		ChatClient client = ChatClient.builder(chatModel).defaultTools(AgentTools.asToolCallback(weatherAgent)).build();

		assertThat(client.prompt().user("What is the weather in Seattle?").call().content())
			.isEqualTo("It is sunny in Seattle");
		assertThat(weatherModel.lastPrompt().getUserMessage().getText()).isEqualTo("What is the weather in Seattle?");
	}

	record TranslationRequest(String text, String language) {
	}

	record Caller(String name) {
	}

}
