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

import org.springframework.ai.chat.messages.AssistantMessage.ToolCall;

/**
 * Represents the result of a single tool execution.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 * @param toolCall the tool call requested by the model
 * @param result the result of the tool, as returned by its
 * {@link org.springframework.ai.tool.ToolCallback}, typically already serialized as JSON
 * @param returnDirect whether the tool executed for the call
 * {@link org.springframework.ai.tool.metadata.ToolMetadata#returnDirect() returns its
 * result directly} to the caller instead of the model, {@code false} if no tool was
 * executed, an interceptor answering in its place
 */
public record ToolResult(ToolCall toolCall, String result, boolean returnDirect) {

	/**
	 * Return the identifier of the tool call.
	 */
	public String id() {
		return this.toolCall.id();
	}

	/**
	 * Return the name of the tool called.
	 */
	public String name() {
		return this.toolCall.name();
	}
}
