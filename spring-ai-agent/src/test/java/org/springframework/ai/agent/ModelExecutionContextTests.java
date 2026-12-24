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

import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.model.SimpleModelAccessor;
import org.springframework.ai.agent.test.ScriptedChatModel;
import org.springframework.ai.agent.tools.ToolsContext;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.AssistantMessage.ToolCall;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.model.tool.ToolCallingChatOptions;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.function.FunctionToolCallback;
import org.springframework.ai.tool.metadata.ToolMetadata;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * Tests for the tools sent and executed by a {@link ModelExecutionContext}.
 *
 * @author Sebastien Deleuze
 */
class ModelExecutionContextTests {

	private final ToolCallback search = tool("search");

	private final ToolCallback readFile = tool("readFile");

	@Test
	void rootContextWithToolCallbacksIncludesTheToolsOfTheModelDefaultOptions() {
		ScriptedChatModel chatModel = chatModel(ToolCallingChatOptions.builder().toolCallbacks(this.search).build());
		ModelExecutionContext context = ModelExecutionContext.root(RunIdentification.random(),
				TestContexts.EMPTY_PIPELINE, new SimpleModelAccessor(chatModel), List.of(this.readFile));

		context.call(new UserMessage("question"));

		assertThat(toolNames(chatModel)).containsExactly("search", "readFile");
		var response = context.executeToolCalls(List.of(new ToolCall("1", "function", "search", "\"query\"")));
		assertThat(response.getResponses().get(0).responseData()).isEqualTo("\"search:query\"");
	}

	@Test
	void nestedContextWithToolCallbacksIncludesTheToolsOfTheModelDefaultOptions() {
		ScriptedChatModel chatModel = chatModel(ToolCallingChatOptions.builder().toolCallbacks(this.search).build());
		ModelExecutionContext context = ModelExecutionContext.nested(TestContexts.root(), TestContexts.EMPTY_PIPELINE,
				"nested", ExecutionContextPropagation.ISOLATED, new SimpleModelAccessor(chatModel),
				List.of(this.readFile));

		context.call(new UserMessage("question"));

		assertThat(toolNames(chatModel)).containsExactly("search", "readFile");
	}

	@Test
	void toolsContextReplacesTheToolsOfTheModelDefaultOptions() {
		ToolCallingChatOptions defaultOptions = ToolCallingChatOptions.builder().toolCallbacks(this.search).build();
		ScriptedChatModel chatModel = chatModel(defaultOptions);
		ModelExecutionContext context = ModelExecutionContext.root(RunIdentification.random(),
				TestContexts.EMPTY_PIPELINE, new SimpleModelAccessor(chatModel),
				new ToolsContext(List.of(this.readFile)));

		context.call(new UserMessage("question"));

		assertThat(toolNames(chatModel)).containsExactly("readFile");
		assertThat(defaultOptions.getToolCallbacks()).containsExactly(this.search);
	}

	@Test
	void emptyToolsContextRemovesTheToolsOfTheModelDefaultOptions() {
		ToolCallingChatOptions defaultOptions = ToolCallingChatOptions.builder().toolCallbacks(this.search).build();
		ScriptedChatModel chatModel = chatModel(defaultOptions);
		ModelExecutionContext context = ModelExecutionContext.root(RunIdentification.random(),
				TestContexts.EMPTY_PIPELINE, new SimpleModelAccessor(chatModel), new ToolsContext(List.of()));

		context.call(new UserMessage("question"));

		assertThat(toolNames(chatModel)).isEmpty();
		assertThat(defaultOptions.getToolCallbacks()).containsExactly(this.search);
	}

	@Test
	void modelDefaultOptionsWithoutToolSupportArePreservedWhenThereAreNoTools() {
		ChatOptions defaultOptions = ChatOptions.builder().model("scripted").temperature(0.5).build();
		ScriptedChatModel chatModel = chatModel(defaultOptions);
		ModelExecutionContext context = ModelExecutionContext.root(RunIdentification.random(),
				TestContexts.EMPTY_PIPELINE, new SimpleModelAccessor(chatModel), List.of());

		context.call(new UserMessage("question"));

		assertThat(chatModel.lastPrompt().getOptions()).isSameAs(defaultOptions);
	}

	@Test
	void toolsAreSentWithModelDefaultOptionsWithoutToolSupport() {
		ScriptedChatModel chatModel = chatModel(ChatOptions.builder().model("scripted").temperature(0.5).build());
		ModelExecutionContext context = ModelExecutionContext.root(RunIdentification.random(),
				TestContexts.EMPTY_PIPELINE, new SimpleModelAccessor(chatModel), List.of(this.readFile));

		context.call(new UserMessage("question"));

		assertThat(toolNames(chatModel)).containsExactly("readFile");
		ChatOptions options = chatModel.lastPrompt().getOptions();
		assertThat(options.getModel()).isEqualTo("scripted");
		assertThat(options.getTemperature()).isEqualTo(0.5);
	}

	@Test
	void resultsOfToolsAllReturningDirectlyAreNotSentToTheModel() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply(toolCalls("book", "pay"));
		ModelExecutionContext context = ModelExecutionContext.root(RunIdentification.random(),
				TestContexts.EMPTY_PIPELINE, new SimpleModelAccessor(chatModel),
				List.of(directTool("book"), directTool("pay"), this.search));
		UserMessage question = new UserMessage("question");
		AssistantMessage request = context.call(question);
		ToolResponseMessage results = context.executeToolCalls(request.getToolCalls());

		AssistantMessage reply = context.call(results);

		// The result of the first tool call, as with a ChatClient
		assertThat(reply.getText()).isEqualTo("\"book:flight\"");
		assertThat(chatModel.getPrompts()).hasSize(1);
		assertThat(context.getConversation().getMessages()).containsExactly(question, request, results, reply);
	}

	@Test
	void resultsOfARoundWithAToolNotReturningDirectlyAreSentToTheModel() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply(toolCalls("book", "search")).reply("answer");
		ModelExecutionContext context = ModelExecutionContext.root(RunIdentification.random(),
				TestContexts.EMPTY_PIPELINE, new SimpleModelAccessor(chatModel),
				List.of(directTool("book"), this.search));
		UserMessage question = new UserMessage("question");
		AssistantMessage request = context.call(question);
		ToolResponseMessage results = context.executeToolCalls(request.getToolCalls());

		AssistantMessage reply = context.call(results);

		assertThat(reply.getText()).isEqualTo("answer");
		assertThat(chatModel.lastPrompt().getInstructions()).containsExactly(question, request, results);
	}

	private static AssistantMessage toolCalls(String... toolNames) {
		List<ToolCall> toolCalls = Stream.of(toolNames)
			.map(toolName -> new ToolCall("call-" + toolName, "function", toolName, "\"flight\""))
			.toList();
		return AssistantMessage.builder().content("").properties(Map.of()).toolCalls(toolCalls).build();
	}

	private static ScriptedChatModel chatModel(ChatOptions defaultOptions) {
		return new ScriptedChatModel() {
			@Override
			public ChatOptions getOptions() {
				return defaultOptions;
			}
		}.reply("answer");
	}

	private static List<String> toolNames(ScriptedChatModel chatModel) {
		var options = (ToolCallingChatOptions) chatModel.lastPrompt().getOptions();
		return options.getToolCallbacks().stream().map(tool -> tool.getToolDefinition().name()).toList();
	}

	private static ToolCallback tool(String name) {
		return FunctionToolCallback.builder(name, (String input) -> name + ":" + input)
			.description("A tool")
			.inputType(String.class)
			.build();
	}

	private static ToolCallback directTool(String name) {
		return FunctionToolCallback.builder(name, (String input) -> name + ":" + input)
			.description("A tool returning its result directly")
			.inputType(String.class)
			.toolMetadata(ToolMetadata.builder().returnDirect(true).build())
			.build();
	}

}
