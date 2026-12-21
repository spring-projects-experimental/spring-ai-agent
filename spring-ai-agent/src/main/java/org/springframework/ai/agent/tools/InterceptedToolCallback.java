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

import java.util.UUID;

import org.jspecify.annotations.Nullable;

import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallCompletedEvent;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallFailedEvent;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallStartedEvent;
import org.springframework.ai.chat.model.ToolContext;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.definition.ToolDefinition;
import org.springframework.ai.tool.metadata.ToolMetadata;

/**
 * A {@link ToolCallback} that runs the call it delegates to through the
 * {@link ToolCallInterceptor}s of a run, and publishes its tool events. The delegate is
 * called with the arguments the interceptors proceed with, a tool name changed by an
 * interceptor being ignored.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 * @see ToolsContext#intercept(ToolCallback, ExecutionContext)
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
		String id = UUID.randomUUID().toString();
		this.context.getPipeline().publish(new ToolCallStartedEvent(path, id, name, toolInput));
		String result;
		try {
			result = this.context.getPipeline()
				.intercept(ToolCallInterceptor.class,
						(toolName, arguments, ctx) -> this.delegate instanceof AttributeAwareToolCallback callback
								? callback.call(arguments, toolContext, new ContextAttributes(ctx))
								: this.delegate.call(arguments, toolContext))
				.proceed(name, toolInput, this.context);
		}
		catch (RuntimeException ex) {
			this.context.getPipeline().publish(new ToolCallFailedEvent(path, id, name, toolInput, ex));
			throw ex;
		}
		this.context.getPipeline().publish(new ToolCallCompletedEvent(path, id, name, toolInput, result));
		return result;
	}

}
