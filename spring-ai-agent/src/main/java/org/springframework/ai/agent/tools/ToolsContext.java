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

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

import org.jspecify.annotations.Nullable;

import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.model.ModelAccessor;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallCompletedEvent;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallFailedEvent;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallStartedEvent;
import org.springframework.ai.chat.messages.AssistantMessage.ToolCall;
import org.springframework.ai.chat.model.ToolContext;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.model.tool.ToolCallingChatOptions;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.execution.DefaultToolExecutionExceptionProcessor;
import org.springframework.ai.tool.execution.ToolExecutionException;
import org.springframework.ai.tool.execution.ToolExecutionExceptionProcessor;
import org.springframework.ai.tool.resolution.StaticToolCallbackResolver;
import org.springframework.ai.tool.resolution.ToolCallbackResolver;
import org.springframework.ai.tool.support.ToolUtils;
import org.springframework.util.Assert;
import org.springframework.util.CollectionUtils;
import org.springframework.util.StringUtils;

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
	 * @throws IllegalStateException if several tools have the same name
	 */
	public ToolsContext(List<ToolCallback> toolCallbacks) {
		Assert.noNullElements(toolCallbacks, "toolCallbacks must not contain null elements");
		List<String> duplicateToolNames = ToolUtils.getDuplicateToolNames(toolCallbacks);
		Assert.state(duplicateToolNames.isEmpty(),
				() -> "Multiple tools with the same name (" + String.join(", ", duplicateToolNames)
						+ "), check the tools of the agent and of the model default options");
		this.toolCallbacks = List.copyOf(toolCallbacks);
		this.toolCallbackResolver = new StaticToolCallbackResolver(this.toolCallbacks);
	}

	/**
	 * Create a context with the tools of the default options of the given model accessor,
	 * if any, followed by the given tools, resolved by name. The tools of the default
	 * options are read once, when creating this context.
	 * @param modelAccessor the accessor providing the default options of the model
	 * @param toolCallbacks the tools, copied
	 * @throws IllegalStateException if several tools have the same name
	 * @see ModelAccessor#getDefaultOptions()
	 */
	public ToolsContext(ModelAccessor modelAccessor, List<ToolCallback> toolCallbacks) {
		this(withDefaultToolCallbacks(modelAccessor.getDefaultOptions(), toolCallbacks));
	}

	private static List<ToolCallback> withDefaultToolCallbacks(ChatOptions defaultOptions,
			List<ToolCallback> toolCallbacks) {
		if (!(defaultOptions instanceof ToolCallingChatOptions options)
				|| CollectionUtils.isEmpty(options.getToolCallbacks())) {
			return toolCallbacks;
		}
		List<ToolCallback> merged = new ArrayList<>(options.getToolCallbacks());
		merged.addAll(toolCallbacks);
		return merged;
	}

	/**
	 * Return a tool callback running the calls of the given one through the
	 * {@link ToolCallInterceptor}s of the run of {@code context}, and publishing its
	 * {@link ToolEvent events}, for tools executed outside of a {@link ToolsContext}, for
	 * example by a {@code ChatClient}.
	 * <p>
	 * The given callback is called with the arguments the interceptors proceed with, a
	 * tool name changed by an interceptor being ignored.
	 * @param callback the tool callback to intercept
	 * @param context the context of the agent calling the tool
	 */
	public static ToolCallback intercept(ToolCallback callback, ExecutionContext context) {
		return new InterceptedToolCallback(callback, context);
	}

	/**
	 * Execute the given tool call through the {@link ToolCallInterceptor}s of the run,
	 * publishing its {@link ToolEvent events}. The tool is resolved with the name the
	 * interceptors proceed with, and gets the attributes of {@code context} if it is an
	 * {@link AttributeAwareToolCallback}.
	 * <p>
	 * A {@link ToolExecutionException}, thrown by a tool like a {@code @Tool} method
	 * failing, is published as a {@link ToolCallFailedEvent}, then turned into the result
	 * sent to the model, like a {@code ChatClient} does by default, so the model can
	 * recover. Other exceptions fail the call.
	 * <p>
	 * The result tells whether the tool executed returns its result directly, see
	 * {@link ToolResult#returnDirect()}.
	 * @throws IllegalStateException if no tool has the name the interceptors proceed with
	 */
	public ToolResult executeToolCall(ToolCall toolCall, ExecutionContext context) {
		String path = context.getPath();
		// Some model providers supply no id, which Spring AI can turn into an empty one
		@Nullable String id = StringUtils.hasText(toolCall.id()) ? toolCall.id() : null;
		context.getPipeline().publish(new ToolCallStartedEvent(path, id, toolCall.name(), toolCall.arguments()));
		AtomicBoolean returnDirect = new AtomicBoolean();
		String result;
		try {
			result = context.getPipeline()
				.intercept(ToolCallInterceptor.class,
						(name, arguments, ctx) -> call(name, arguments, ctx, returnDirect))
				.proceed(toolCall.name(), toolCall.arguments(), context);
		}
		catch (RuntimeException ex) {
			context.getPipeline().publish(new ToolCallFailedEvent(path, id, toolCall.name(), toolCall.arguments(), ex));
			if (ex instanceof ToolExecutionException toolEx) {
				return new ToolResult(toolCall, exceptionProcessor.process(toolEx), returnDirect.get());
			}
			throw ex;
		}
		context.getPipeline()
			.publish(new ToolCallCompletedEvent(path, id, toolCall.name(), toolCall.arguments(), result));
		return new ToolResult(toolCall, result, returnDirect.get());
	}

	/**
	 * Call the tool with the given name, the end of the chain of interceptors.
	 * @param returnDirect set to whether the tool returns its result directly, so that
	 * the tool executed decides, and not the one the model asked for
	 */
	private String call(String name, String arguments, ExecutionContext context, AtomicBoolean returnDirect) {
		ToolCallback tcb = this.toolCallbackResolver.resolve(name);
		if (tcb == null) {
			throw new IllegalStateException("Tool Callback could not be resolved: " + name);
		}
		returnDirect.set(tcb.getToolMetadata().returnDirect());
		ToolContext toolContext = new ToolContext(Map.of());
		return (tcb instanceof AttributeAwareToolCallback callback
				? callback.call(arguments, toolContext, new ContextAttributes(context))
				: tcb.call(arguments, toolContext));
	}

	/**
	 * Return the tools, as an immutable list.
	 */
	public List<ToolCallback> getToolCallbacks() {
		return this.toolCallbacks;
	}

}
