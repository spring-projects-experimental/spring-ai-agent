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

import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.locks.LockSupport;

import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.model.SimpleModelAccessor;
import org.springframework.ai.agent.test.ScriptedChatModel;
import org.springframework.ai.agent.tools.AgentTools;
import org.springframework.ai.agent.tools.ToolsContext;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.AssistantMessage.ToolCall;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.chat.messages.ToolResponseMessage.ToolResponse;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.model.tool.ToolCallingChatOptions;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.function.FunctionToolCallback;
import org.springframework.core.ParameterizedTypeReference;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.tuple;

/**
 * Tests for the model calls, the tool rounds and the tools of a
 * {@link ModelExecutionContext}.
 *
 * @author Sebastien Deleuze
 */
class ModelExecutionContextTests {

	@Test
	void toolCallRequestIsPendingUntilItsRoundCompletes() {
		ModelExecutionContext context = ModelExecutionContext.root(RunIdentification.random(),
				TestContexts.EMPTY_PIPELINE, new SimpleModelAccessor(new ScriptedChatModel()), List.of());
		UserMessage question = new UserMessage("Weather in Paris and Lyon?");
		AssistantMessage request = AssistantMessage.builder()
			.content("")
			.toolCalls(List.of(new ToolCall("1", "function", "getWeather", "{\"city\":\"Paris\"}")))
			.build();
		ToolResponseMessage results = ToolResponseMessage.builder()
			.responses(List.of(new ToolResponse("1", "getWeather", "Sunny")))
			.build();

		context.appendModelReply(List.of(question), request);
		assertThat(context.getConversation().getMessages()).containsExactly(question);
		assertThat(context.getPendingToolCallRequest()).isSameAs(request);

		assertThat(context.appendToolRound(results)).isTrue();
		assertThat(context.getConversation().getMessages()).containsExactly(question, request, results);
		assertThat(context.getPendingToolCallRequest()).isNull();
		assertThat(context.appendToolRound(results)).isFalse();

		// A request whose results are not sent is appended without them before the next
		// reply
		AssistantMessage answer = new AssistantMessage("Sunny in Paris");
		context.appendModelReply(List.of(), request);
		context.appendModelReply(List.of(), answer);
		ToolResponseMessage noResults = ToolResponseMessage.builder()
			.responses(List.of(new ToolResponse("1", "getWeather", "No result was recorded for this tool call.")))
			.build();
		assertThat(context.getConversation().getMessages()).containsExactly(question, request, results, request,
				noResults, answer);
		assertThat(context.getPendingToolCallRequest()).isNull();
	}

	/**
	 * Tool calls without ids, executed by the caller and polling the same status twice:
	 * the results of both rounds are equal.
	 */
	@Test
	void resultsEqualToTheOnesOfThePreviousRoundCompleteTheirRound() {
		AssistantMessage poll = toolCallRequest(new ToolCall("", "function", "poll", "{}"));
		ToolResponseMessage running = ToolResponseMessage.builder()
			.responses(List.of(new ToolResponse("", "poll", "RUNNING")))
			.build();
		UserMessage question = new UserMessage("Is it done?");
		AssistantMessage answer = new AssistantMessage("Not yet");
		ModelExecutionContext context = ModelExecutionContext.root(RunIdentification.random(),
				TestContexts.EMPTY_PIPELINE,
				new SimpleModelAccessor(new ScriptedChatModel().reply(poll).reply(poll).reply(answer)), List.of());

		context.call(question);
		context.call(running);
		context.call(running);

		assertThat(context.getConversation().getMessages()).containsExactly(question, poll, running, poll, running,
				answer);
	}

	@Test
	void requestPendingAtTheEndOfTheTurnOfACustomAgentIsAppended() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}");
		ParameterizedTypeReference<String> string = ParameterizedTypeReference.forType(String.class);
		Agent<String, String> agent = new AbstractAgent<>("custom", null, string, string, Map.of(),
				ExecutionPipeline.builder().build()) {

			@Override
			protected String execute(String input, ExecutionContext context) {
				return ((ModelExecutionContext) context).call(new UserMessage(input)).getToolCalls().get(0).name();
			}

			@Override
			protected ExecutionContext createRootContext(RunIdentification runId, ExecutionPipeline pipeline,
					boolean modelStreaming) {
				return ModelExecutionContext.root(runId, pipeline, new SimpleModelAccessor(chatModel), List.of());
			}

		};

		AgentRunResult<String> result = agent.result("Weather in Paris?");

		assertThat(result.output()).isEqualTo("getWeather");
		assertThat(result.messages()).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL);
	}

	@Test
	void toolCallsAreExecutedAgainWhenRequestedAgain() {
		List<String> paths = new ArrayList<>();
		ParameterizedTypeReference<String> string = ParameterizedTypeReference.forType(String.class);
		Agent<String, String> agent = new AbstractAgent<>("search", "Searches", string, string, Map.of(),
				ExecutionPipeline.builder().build()) {

			@Override
			protected String execute(String input, ExecutionContext context) {
				paths.add(context.getPath());
				return "result of " + input;
			}

		};
		List<ToolCall> toolCalls = List.of(new ToolCall("1", "function", "search", "{\"input\":\"first\"}"),
				new ToolCall("2", "function", "search", "{\"input\":\"second\"}"));
		ScriptedChatModel chatModel = new ScriptedChatModel()
			.reply(toolCallRequest(toolCalls.toArray(ToolCall[]::new)));
		ModelExecutionContext context = ModelExecutionContext.root(RunIdentification.random(),
				TestContexts.EMPTY_PIPELINE, new SimpleModelAccessor(chatModel),
				List.of(AgentTools.asToolCallback(agent)));
		context.call(new UserMessage("question"));

		ToolResponseMessage results = context.executeToolCalls(toolCalls);

		assertThat(paths).containsExactly("search/", "search/");
		assertThat(results.getResponses()).extracting(ToolResponse::id, ToolResponse::responseData)
			.containsExactly(tuple("1", "\"result of first\""), tuple("2", "\"result of second\""));
		// The round is complete
		assertThat(context.getPendingToolCallRequest()).isNull();
		assertThat(context.getConversation().getMessages()).last().isEqualTo(results);

		// Executed again when requested again, even without pending request
		paths.clear();
		context.executeToolCalls(toolCalls);
		context.executeToolCalls(toolCalls);
		assertThat(paths).hasSize(4).containsOnly("search/");
	}

	/**
	 * A client can execute the tool calls of a request in parallel: their steps are
	 * reported one at a time, so their checkpoints are not saved concurrently.
	 */
	@Test
	void toolCallsCompletedInParallelAreReportedOneAtATime() throws Exception {
		int threads = 4;
		AtomicInteger reporting = new AtomicInteger();
		AtomicBoolean overlapped = new AtomicBoolean();
		List<String> steps = new CopyOnWriteArrayList<>();
		TurnHook hook = (step, ctx) -> {
			steps.add(step);
			if (reporting.incrementAndGet() > 1) {
				overlapped.set(true);
			}
			LockSupport.parkNanos(Duration.ofMillis(10).toNanos());
			reporting.decrementAndGet();
		};
		ModelExecutionContext context = ModelExecutionContext.root(RunIdentification.random(),
				ExecutionPipeline.builder().installHook(hook).build(), new SimpleModelAccessor(new ScriptedChatModel()),
				List.of());
		CyclicBarrier barrier = new CyclicBarrier(threads);
		ExecutorService executor = Executors.newFixedThreadPool(threads);
		try {
			List<Future<String>> results = new ArrayList<>();
			for (int i = 0; i < 3 * threads; i++) {
				String arguments = "trip " + i;
				results.add(executor.submit(() -> context.completeToolCall("book", arguments, () -> {
					try {
						barrier.await(10, TimeUnit.SECONDS);
					}
					catch (Exception ex) {
						throw new IllegalStateException(ex);
					}
					return arguments;
				})));
			}
			for (Future<String> result : results) {
				assertThat(result.get(10, TimeUnit.SECONDS)).startsWith("trip");
			}
		}
		finally {
			executor.shutdownNow();
		}
		assertThat(steps).isNotEmpty().containsOnly("tool-call");
		assertThat(overlapped).isFalse();
	}

	private static AssistantMessage toolCallRequest(ToolCall... toolCalls) {
		return AssistantMessage.builder().content("").toolCalls(List.of(toolCalls)).build();
	}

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

}
