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

package org.springframework.ai.agent.integration;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;

import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.AttributeKey;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ExecutionPipeline;
import org.springframework.ai.agent.Feature;
import org.springframework.ai.agent.RunHook;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.ScriptedChatModel;
import org.springframework.ai.agent.WeatherTools;
import org.springframework.ai.agent.chatclient.ChatClientAgent;
import org.springframework.ai.agent.model.ModelCallInterceptor;
import org.springframework.ai.agent.tools.ToolCallInterceptor;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.ChatClientRequest;
import org.springframework.ai.chat.client.ChatClientResponse;
import org.springframework.ai.chat.client.advisor.api.CallAdvisor;
import org.springframework.ai.chat.client.advisor.api.CallAdvisorChain;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.core.Ordered;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * Features into a {@link ChatClientAgent}: the same features as any other agent, run,
 * model call and tool call events, the tools of the client being executed by its own tool
 * loop, and an advisor of the client reading the attributes of the run. The
 * {@code tenant} attribute is resolved for each run, and the {@code traceId} one is
 * contributed by the tracing feature, which works with any kind of agent: both reach the
 * advisor through the context of the run. There is no memory advisor: the conversation of
 * an agent already carries the history, and continuity across runs is provided by a
 * feature, see {@link ConversationMemoryTests}.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class ChatClientAdvisorsAndEventsTests {

	static final AttributeKey<Tenant> TENANT = AttributeKey.of("tenant", Tenant.class);

	static final AttributeKey<String> TRACE_ID = AttributeKey.of("traceId", String.class);

	@Test
	void featuresIntoAChatClientAgent() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Yes Alice, take an umbrella");
		List<String> advised = new ArrayList<>();
		List<String> traces = new ArrayList<>();
		Map<String, Tenant> tenantsBySession = Map.of("chat-1", new Tenant("globex"));
		// The tools of the client are executed by its own tool loop
		ChatClient client = ChatClient.builder(chatModel)
			.defaultAdvisors(new RunAwareAdvisor(advised))
			.defaultTools(new WeatherTools())
			.build();
		Agent<String, String> agent = ChatClientAgent.builder(client)
			.attribute(TENANT,
					ctx -> tenantsBySession.getOrDefault(ctx.getRunId().sessionId(), new Tenant("anonymous")))
			.enable(tracing(traces))
			.build();

		assertThat(agent.result("I am Alice, is it raining in Paris?", RunIdentification.forSession("chat-1")).output())
			.isEqualTo("Yes Alice, take an umbrella");
		assertThat(advised).containsExactly("path= tenant=globex trace=trace-1 messages=1",
				"path= tenant=globex trace=trace-1 messages=3");
		assertThat(traces).containsExactly("started trace-1", "model call -> tool calls [getWeather]",
				"tool call getWeather({\"city\":\"Paris\"}) -> \"It's sunny in Paris\"",
				"model call -> Yes Alice, take an umbrella", "completed trace-1");
	}

	/**
	 * A feature working with any kind of agent: it contributes a trace id with a run
	 * hook, and records the runs, model calls and tool calls with their trace id.
	 */
	private static Feature tracing(List<String> traces) {
		AtomicInteger runs = new AtomicInteger();
		return new Tracing(traces, runs);
	}

	private static String summary(ChatResponse response) {
		AssistantMessage output = response.getResult().getOutput();
		return output.hasToolCalls()
				? "tool calls " + output.getToolCalls().stream().map(AssistantMessage.ToolCall::name).toList()
				: output.getText();
	}

	record Tenant(String id) {
	}

	/**
	 * An ordinary advisor reading the context of the run from the request, and the
	 * attributes of the run through it: the tenant resolved for the run, and the trace id
	 * contributed by the tracing feature. Ordered after the tool calling advisor of a
	 * {@link ChatClientAgent}, so it applies to each model call of its tool loop.
	 */
	record RunAwareAdvisor(List<String> advised) implements CallAdvisor {

		@Override
		public ChatClientResponse adviseCall(ChatClientRequest request, CallAdvisorChain chain) {
			ExecutionContext context = ExecutionContext.from(request.context());
			if (context == null) {
				this.advised.add("no context");
				return chain.nextCall(request);
			}
			this.advised.add("path=%s tenant=%s trace=%s messages=%d".formatted(context.getPath(),
					context.requireAttribute(TENANT).id(), context.requireAttribute(TRACE_ID),
					request.prompt().getInstructions().size()));
			return chain.nextCall(request);
		}

		@Override
		public String getName() {
			return "run-aware";
		}

		@Override
		public int getOrder() {
			return Ordered.HIGHEST_PRECEDENCE + 500;
		}

	}

	private record Tracing(List<String> traces, AtomicInteger runs) implements Feature {

		@Override
		public void install(ExecutionPipeline.Builder pipeline) {
			pipeline.installHook(new RunHook() {

				@Override
				public void onRunStart(ExecutionContext context) {
					context.setAttribute(TRACE_ID, "trace-" + Tracing.this.runs.incrementAndGet());
					Tracing.this.traces.add("started " + context.requireAttribute(TRACE_ID));
				}

				@Override
				public void onRunCompletion(Object output, ExecutionContext context) {
					Tracing.this.traces.add("completed " + context.requireAttribute(TRACE_ID));
				}

			});
			// Inline, unlike listeners, so that the traces are in order with the ones of
			// the hook
			pipeline.installInterceptor((ModelCallInterceptor) (jp, prompt, context) -> {
				ChatResponse response = jp.proceed(prompt, context);
				Tracing.this.traces.add("model call -> " + summary(response));
				return response;
			});
			pipeline.installInterceptor((ToolCallInterceptor) (jp, name, arguments, context) -> {
				String result = jp.proceed(name, arguments, context);
				Tracing.this.traces.add("tool call %s(%s) -> %s".formatted(name, arguments, result));
				return result;
			});
		}

	}

}
