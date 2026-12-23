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

import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.tools.ToolsContext;
import org.springframework.ai.chat.client.ChatClientRequest;
import org.springframework.ai.chat.client.ChatClientResponse;
import org.springframework.ai.chat.client.advisor.ToolCallingAdvisor;
import org.springframework.ai.chat.client.advisor.api.CallAdvisor;
import org.springframework.ai.chat.client.advisor.api.CallAdvisorChain;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.model.tool.ToolCallingChatOptions;
import org.springframework.ai.tool.ToolCallback;

/**
 * Advisor added per request by {@link ChatClientAgent}, wrapping each tool callback of
 * the request so that its calls go through the
 * {@link org.springframework.ai.agent.tools.ToolCallInterceptor tool call interceptors}
 * of the run and publish tool events, as in a model-aware graph. Ordered before the
 * {@link ToolCallingAdvisor}, so it sees the request the tool loop will execute.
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
		List<ToolCallback> intercepted = callbacks.stream()
			.<ToolCallback>map(callback -> ToolsContext.intercept(callback, this.context))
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

}
