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

import org.springframework.ai.agent.AgentEvent;

/**
 * The events of the tool calls of a run, dispatched to {@link ToolListener}s. They are
 * published outside the {@link ToolCallInterceptor}s: they carry the arguments given to
 * the interceptors and the result they returned, or the exception they threw, including
 * when an interceptor does not proceed.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
public sealed interface ToolEvent extends AgentEvent {

	/**
	 * A tool call about to be executed.
	 *
	 * @param path the path of the context of the tool call
	 * @param id
	 * @param name the tool name
	 * @param arguments the tool arguments, as sent by the model, typically as JSON
	 */
	record ToolCallStartedEvent(String path, String id, String name, String arguments) implements ToolEvent {
	}

	/**
	 * A tool call that completed: the tool was executed, unlike a
	 * {@link org.springframework.ai.chat.model.frame.ChatModelFrame.ToolCallComplete
	 * ToolCallComplete} frame, which only means the model completed its request.
	 *
	 * @param path the path of the context of the tool call
	 * @param id
	 * @param name the tool name
	 * @param arguments the tool arguments, as sent by the model, typically as JSON
	 * @param result the tool result, as sent back to the model, typically as JSON
	 */
	record ToolCallCompletedEvent(String path, String id, String name, String arguments,
			String result) implements ToolEvent {
	}

	/**
	 * A tool call that failed, before the exception propagates.
	 *
	 * @param path the path of the context of the tool call
	 * @param id
	 * @param name the tool name
	 * @param arguments the tool arguments, as sent by the model, typically as JSON
	 * @param error the exception the call failed with
	 */
	record ToolCallFailedEvent(String path, String id, String name, String arguments,
			Exception error) implements ToolEvent {
	}

}
