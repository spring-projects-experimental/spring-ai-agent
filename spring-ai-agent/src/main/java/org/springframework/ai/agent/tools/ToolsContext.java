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
import java.util.Map;

import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallCompletedEvent;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallFailedEvent;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallStartedEvent;
import org.springframework.ai.chat.messages.AssistantMessage.ToolCall;
import org.springframework.ai.chat.model.ToolContext;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.execution.DefaultToolExecutionExceptionProcessor;
import org.springframework.ai.tool.execution.ToolExecutionException;
import org.springframework.ai.tool.execution.ToolExecutionExceptionProcessor;
import org.springframework.ai.tool.resolution.StaticToolCallbackResolver;
import org.springframework.ai.tool.resolution.ToolCallbackResolver;

/**
 * The tools of an agent, executing the tool calls requested by its model.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 */
public class ToolsContext {

	private static final ToolExecutionExceptionProcessor exceptionProcessor = DefaultToolExecutionExceptionProcessor
		.builder()
		.build();

	private final ToolCallbackResolver toolCallbackResolver;

	private final List<ToolCallback> toolCallbacks;

	/**
	 * Create a context with the given tools, resolved by name.
	 * @param toolCallbacks the tools, copied
	 */
	public ToolsContext(List<ToolCallback> toolCallbacks) {
		this.toolCallbacks = List.copyOf(toolCallbacks);
		this.toolCallbackResolver = new StaticToolCallbackResolver(this.toolCallbacks);
	}

	/**
	 * Execute the given tool call through the {@link ToolCallInterceptor}s of the run,
	 * publishing its {@link ToolEvent events}. The tool is resolved with the name the
	 * interceptors proceed with, and gets {@code context} from its {@link ToolContext},
	 * see {@link ExecutionContext#from(Map)}.
	 * <p>
	 * A {@link ToolExecutionException}, thrown by a tool like a {@code @Tool} method
	 * failing, is published as a {@link ToolCallFailedEvent}, then turned into the result
	 * sent to the model, like a {@code ChatClient} does by default, so the model can
	 * recover. Other exceptions fail the call.
	 * <p>
	 * An {@link InteractionRequiredException} thrown by a tool is not sent to the model:
	 * it is thrown as is to the interceptors, including when a {@code @Tool} method or a
	 * function wraps it in a {@link ToolExecutionException}, so that it interrupts the
	 * run.
	 * @throws IllegalStateException if no tool has the name the interceptors proceed with
	 * @throws InteractionRequiredException if the tool or an interceptor interrupts the
	 * run
	 */
	public ToolResult executeToolCall(ToolCall toolCall, ExecutionContext context) {
		String path = context.getPath();
		context.getPipeline().publish(new ToolCallStartedEvent(path, toolCall.name(), toolCall.arguments()));
		String result;
		try {
			result = context.getPipeline()
				.intercept(ToolCallInterceptor.class, this::call)
				.proceed(toolCall.name(), toolCall.arguments(), context);
		}
		catch (RuntimeException ex) {
			context.getPipeline().publish(new ToolCallFailedEvent(path, toolCall.name(), toolCall.arguments(), ex));
			if (ex instanceof ToolExecutionException toolEx) {
				return new ToolResult(toolCall, exceptionProcessor.process(toolEx));
			}
			throw ex;
		}
		context.getPipeline().publish(new ToolCallCompletedEvent(path, toolCall.name(), toolCall.arguments(), result));
		return new ToolResult(toolCall, result);
	}

	private String call(String name, String arguments, ExecutionContext context) {
		ToolCallback tcb = this.toolCallbackResolver.resolve(name);
		if (tcb == null) {
			throw new IllegalStateException("Tool Callback could not be resolved: " + name);
		}
		try {
			return tcb.call(arguments, new ToolContext(Map.of(ExecutionContext.KEY, context)));
		}
		catch (ToolExecutionException ex) {
			// @Tool methods and functions wrap what they throw: an interruption is not a
			// failure the model can recover from
			if (ex.getCause() instanceof InteractionRequiredException interruption) {
				throw interruption;
			}
			throw ex;
		}
	}

	/**
	 * Return the tools, as an immutable list.
	 */
	public List<ToolCallback> getToolCallbacks() {
		return this.toolCallbacks;
	}

}
