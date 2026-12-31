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

package org.springframework.ai.agent.chatclient;

import java.util.List;
import java.util.function.Supplier;

import org.jspecify.annotations.Nullable;

import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ModelExecutionContext;
import org.springframework.ai.agent.tools.ToolsContext;
import org.springframework.ai.chat.client.ChatClientRequest;
import org.springframework.ai.chat.client.ChatClientResponse;
import org.springframework.ai.chat.client.advisor.ToolCallingAdvisor;
import org.springframework.ai.chat.client.advisor.api.CallAdvisor;
import org.springframework.ai.chat.client.advisor.api.CallAdvisorChain;
import org.springframework.ai.chat.model.ToolContext;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.model.tool.ToolCallingChatOptions;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.definition.ToolDefinition;
import org.springframework.ai.tool.metadata.ToolMetadata;

/**
 * Advisor added per request by {@link ChatClientAgent}, making the tool loop of the
 * client execute the tools of the request with a {@link ToolsContext}, like a model-aware
 * graph: through the {@link org.springframework.ai.agent.tools.ToolCallInterceptor tool
 * call interceptors} of the run, which can proceed with another tool of the request, and
 * publishing tool events. Ordered before the {@link ToolCallingAdvisor}, so it sees the
 * request the tool loop will execute.
 * <p>
 * The tool loop still belongs to the client, with its {@code ToolCallingManager}: tool
 * call limits, confirmations, observations, tool context and exception processing.
 * <p>
 * Tools the client resolves by name rather than by callback are not intercepted.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
public class ToolEventsAdvisor implements CallAdvisor {

	/**
	 * The order of this advisor, before the {@link ToolCallingAdvisor}.
	 */
	public static final int DEFAULT_ORDER = ToolCallingAdvisor.DEFAULT_ORDER - 100;

	private final ExecutionContext context;

	/**
	 * Create an advisor running the tool calls of the requests through the interceptors
	 * of the given context, and publishing their events through its pipeline.
	 */
	public ToolEventsAdvisor(ExecutionContext context) {
		this.context = context;
	}

	@Override
	public ChatClientResponse adviseCall(ChatClientRequest request, CallAdvisorChain chain) {
		return chain.nextCall(interceptTools(request));
	}

	private ChatClientRequest interceptTools(ChatClientRequest request) {
		Prompt prompt = request.prompt();
		if (!(prompt.getOptions() instanceof ToolCallingChatOptions options)) {
			return request;
		}
		List<ToolCallback> callbacks = options.getToolCallbacks();
		if (callbacks == null || callbacks.isEmpty()) {
			return request;
		}
		ToolsContext toolsContext = new ToolsContext(callbacks);
		List<ToolCallback> intercepted = callbacks.stream()
			.<ToolCallback>map(callback -> new ToolsContextCallback(callback, toolsContext, this.context))
			.toList();
		ToolCallingChatOptions advised = options.mutate().toolCallbacks(intercepted).build();
		return request.mutate().prompt(prompt.mutate().chatOptions(advised).build()).build();
	}

	@Override
	public String getName() {
		return "agent-tool-events";
	}

	@Override
	public int getOrder() {
		return DEFAULT_ORDER;
	}

	/**
	 * A tool of the request, executed by the {@link ToolsContext}, a {@link ToolCallback}
	 * being the only thing the tool loop of the client can call.
	 */
	private record ToolsContextCallback(ToolCallback tool, ToolsContext toolsContext,
			ExecutionContext context) implements ToolCallback {

		@Override
		public ToolDefinition getToolDefinition() {
			return this.tool.getToolDefinition();
		}

		@Override
		public ToolMetadata getToolMetadata() {
			return this.tool.getToolMetadata();
		}

		@Override
		public String call(String toolInput) {
			return call(toolInput, null);
		}

		@Override
		public String call(String toolInput, @Nullable ToolContext toolContext) {
			String name = getToolDefinition().name();
			// Spring AI does not give the id of the call to the callback
			Supplier<String> execution = () -> this.toolsContext.executeToolCall(null, name, toolInput, toolContext,
					this.context);
			// Without a round in progress in the context, like for a client called by a
			// graph node, nothing tells when to forget the result
			return (this.context instanceof ModelExecutionContext modelContext
					&& modelContext.getPendingToolCallRequest() != null)
							? modelContext.completeToolCall(name, toolInput, execution) : execution.get();
		}

	}

}
