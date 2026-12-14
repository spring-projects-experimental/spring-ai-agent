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

import org.jspecify.annotations.Nullable;

import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.tools.ToolCallInterceptor;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallCompletedEvent;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallFailedEvent;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallStartedEvent;
import org.springframework.ai.chat.model.ToolContext;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.definition.ToolDefinition;
import org.springframework.ai.tool.execution.ToolExecutionException;
import org.springframework.ai.tool.metadata.ToolMetadata;

/**
 * A {@link ToolCallback} that runs the call it delegates to through the
 * {@link ToolCallInterceptor}s of a run, and publishes its tool events. The delegate is
 * called with the arguments the interceptors proceed with, a tool name changed by an
 * interceptor being ignored.
 * <p>
 * An {@link InteractionRequiredException} thrown by the delegate is thrown as is,
 * including when a {@code @Tool} method or a function wraps it in a
 * {@link ToolExecutionException}, so that it interrupts the run instead of being sent to
 * the model as the result of the call.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
final class InterceptedToolCallback implements ToolCallback {

	private final ToolCallback delegate;

	private final ExecutionContext context;

	InterceptedToolCallback(ToolCallback delegate, ExecutionContext context) {
		this.delegate = delegate;
		this.context = context;
	}

	@Override
	public ToolDefinition getToolDefinition() {
		return this.delegate.getToolDefinition();
	}

	@Override
	public ToolMetadata getToolMetadata() {
		return this.delegate.getToolMetadata();
	}

	@Override
	public String call(String toolInput) {
		return call(toolInput, null);
	}

	@Override
	public String call(String toolInput, @Nullable ToolContext toolContext) {
		String name = getToolDefinition().name();
		String path = this.context.getPath();
		this.context.getPipeline().publish(new ToolCallStartedEvent(path, name, toolInput));
		String result;
		try {
			result = this.context.getPipeline()
				.intercept(ToolCallInterceptor.class,
						(toolName, arguments, ctx) -> callDelegate(arguments, toolContext))
				.proceed(name, toolInput, this.context);
		}
		catch (RuntimeException ex) {
			this.context.getPipeline().publish(new ToolCallFailedEvent(path, name, toolInput, ex));
			throw ex;
		}
		this.context.getPipeline().publish(new ToolCallCompletedEvent(path, name, toolInput, result));
		return result;
	}

	private String callDelegate(String arguments, @Nullable ToolContext toolContext) {
		try {
			return this.delegate.call(arguments, toolContext);
		}
		catch (ToolExecutionException ex) {
			// @Tool methods and functions wrap what they throw: the tool loop of the
			// client would send the interruption to the model as the result of the call
			if (ex.getCause() instanceof InteractionRequiredException interruption) {
				throw interruption;
			}
			throw ex;
		}
	}

}
