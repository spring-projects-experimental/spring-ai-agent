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

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;

import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.ExecutionPipeline.Builder;
import org.springframework.ai.agent.RunEvent.RunCompletedEvent;
import org.springframework.ai.agent.RunEvent.RunFailedEvent;
import org.springframework.ai.agent.RunEvent.RunInterruptedEvent;
import org.springframework.ai.agent.RunEvent.RunStartedEvent;
import org.springframework.ai.agent.chatclient.ChatClientAgent;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.graph.NodeEvent.NodeCompletedEvent;
import org.springframework.ai.agent.graph.NodeEvent.NodeFailedEvent;
import org.springframework.ai.agent.graph.NodeEvent.NodeStartedEvent;
import org.springframework.ai.agent.graph.NodeInterceptor;
import org.springframework.ai.agent.graph.NodeListener;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.agent.graph.builtins.ToolCallLoop;
import org.springframework.ai.agent.model.ModelCallInterceptor;
import org.springframework.ai.agent.model.ModelEvent.ModelCallCompletedEvent;
import org.springframework.ai.agent.model.ModelEvent.ModelCallFailedEvent;
import org.springframework.ai.agent.model.ModelEvent.ModelCallStartedEvent;
import org.springframework.ai.agent.model.ModelListener;
import org.springframework.ai.agent.model.SimpleModelAccessor;
import org.springframework.ai.agent.test.ScriptedChatModel;
import org.springframework.ai.agent.tools.ToolCallInterceptor;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallCompletedEvent;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallFailedEvent;
import org.springframework.ai.agent.tools.ToolEvent.ToolCallStartedEvent;
import org.springframework.ai.agent.tools.ToolListener;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.Generation;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;
import static org.assertj.core.api.Assertions.assertThatIllegalArgumentException;
import static org.assertj.core.api.Assertions.catchThrowable;

/**
 * The interceptors of model, tool and node calls, the listeners, and the failure events.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class ExecutionPipelineTests {

	@Test
	void aroundModelCallShortCircuitsTheModel() {
		ScriptedChatModel chatModel = new ScriptedChatModel();
		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.interceptor((ModelCallInterceptor) ExecutionPipelineTests::briefOrCached)
			.build();

		assertThat(agent.result("cached: weather in Paris?").output()).isEqualTo("Cached answer");
		assertThat(chatModel.getPrompts()).isEmpty();
	}

	@Test
	void aroundModelCallRewritesThePromptButNotTheConversation() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Paris is sunny");
		List<Message> conversation = new ArrayList<>();
		Agent<String, String> agent = ModelGraphAgent.builder(observing(ToolCallLoop.create(), conversation), chatModel)
			.interceptor((ModelCallInterceptor) ExecutionPipelineTests::briefOrCached)
			.build();

		assertThat(agent.result("Weather in Paris?").output()).isEqualTo("Paris is sunny");
		assertThat(texts(chatModel.lastPrompt().getInstructions())).containsExactly("Weather in Paris?", "Be brief");
		assertThat(texts(conversation)).containsExactly("Weather in Paris?", "Paris is sunny");
	}

	@Test
	void aroundModelCallOfAChatClientAgentShortCircuitsTheModel() {
		ScriptedChatModel chatModel = new ScriptedChatModel();
		Agent<String, String> agent = ChatClientAgent.builder(ChatClient.create(chatModel))
			.interceptor((ModelCallInterceptor) ExecutionPipelineTests::briefOrCached)
			.build();

		assertThat(agent.result("cached: weather in Paris?").output()).isEqualTo("Cached answer");
		assertThat(chatModel.getPrompts()).isEmpty();
	}

	@Test
	void aroundModelCallOfAChatClientAgentRewritesThePrompt() {
		ScriptedChatModel chatModel = new ScriptedChatModel().reply("Paris is sunny");
		Agent<String, String> agent = ChatClientAgent.builder(ChatClient.create(chatModel))
			.interceptor((ModelCallInterceptor) ExecutionPipelineTests::briefOrCached)
			.build();

		assertThat(agent.result("Weather in Paris?").output()).isEqualTo("Paris is sunny");
		assertThat(texts(chatModel.lastPrompt().getInstructions())).containsExactly("Weather in Paris?", "Be brief");
	}

	@Test
	void aroundToolCall() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Lyon");
		WeatherTools weatherTools = new WeatherTools();
		List<String> completed = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.tools(weatherTools)
			// Rewrite the arguments and decorate the result
			.interceptor((ToolCallInterceptor) (jp, name, arguments,
					ctx) -> jp.proceed(name, arguments.replace("Paris", "Lyon"), ctx) + " (checked)")
			.listener(new ToolListener() {

				@Override
				public void onToolCallCompleted(ToolCallCompletedEvent event) {
					completed.add(event.arguments() + " -> " + event.result());
				}

			})
			.build();

		assertThat(agent.result("Weather in Paris?").output()).isEqualTo("Sunny in Lyon");
		assertThat(weatherTools.invocations).hasValue(1);
		ToolResponseMessage toolResponse = (ToolResponseMessage) chatModel.lastPrompt().getInstructions().get(2);
		assertThat(toolResponse.getResponses().get(0).responseData()).isEqualTo("\"It's sunny in Lyon\" (checked)");
		// The events carry the arguments sent by the model and the result sent back to it
		assertThat(completed).containsExactly("{\"city\":\"Paris\"} -> \"It's sunny in Lyon\" (checked)");
	}

	@Test
	void aroundToolCallOfAChatClientAgent() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Lyon");
		WeatherTools weatherTools = new WeatherTools();
		ChatClient chatClient = ChatClient.builder(chatModel).defaultTools(weatherTools).build();
		Agent<String, String> agent = ChatClientAgent.builder(chatClient)
			.interceptor((ToolCallInterceptor) (jp, name, arguments,
					ctx) -> jp.proceed(name, arguments.replace("Paris", "Lyon"), ctx) + " (checked)")
			.build();

		assertThat(agent.result("Weather in Paris?").output()).isEqualTo("Sunny in Lyon");
		ToolResponseMessage toolResponse = (ToolResponseMessage) chatModel.lastPrompt().getInstructions().get(2);
		assertThat(toolResponse.getResponses().get(0).responseData()).isEqualTo("\"It's sunny in Lyon\" (checked)");
	}

	@Test
	void toolIsResolvedWithTheNameTheInterceptorsProceedWith() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getForecast", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		WeatherTools weatherTools = new WeatherTools();
		List<String> started = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.tools(weatherTools)
			// The model asks for a tool that was renamed
			.interceptor((ToolCallInterceptor) (jp, name, arguments, ctx) -> jp
				.proceed(name.equals("getForecast") ? "getWeather" : name, arguments, ctx))
			.listener(new ToolListener() {

				@Override
				public void onToolCallStarted(ToolCallStartedEvent event) {
					started.add(event.name());
				}

			})
			.build();

		assertThat(agent.result("Weather in Paris?").output()).isEqualTo("Sunny in Paris");
		assertThat(weatherTools.invocations).hasValue(1);
		// The events carry the name sent by the model, and so does the tool response
		assertThat(started).containsExactly("getForecast");
		ToolResponseMessage toolResponse = (ToolResponseMessage) chatModel.lastPrompt().getInstructions().get(2);
		assertThat(toolResponse.getResponses()).singleElement().satisfies(response -> {
			assertThat(response.name()).isEqualTo("getForecast");
			assertThat(response.responseData()).isEqualTo("\"It's sunny in Paris\"");
		});
	}

	@Test
	void unknownToolFailsTheToolCall() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getTime", "{\"city\":\"Paris\"}");
		FailureRecorder recorder = new FailureRecorder();
		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.tools(new WeatherTools())
			.enable(recorder)
			.build();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("Time in Paris?").output())
			.havingRootCause()
			.isInstanceOf(IllegalStateException.class)
			.withMessage("Tool Callback could not be resolved: getTime");
		assertThat(recorder.events).first()
			.isEqualTo("tool getTime({\"city\":\"Paris\"}): Tool Callback could not be resolved: getTime");
		assertThat(recorder.events).last().isEqualTo("agent: RunException");
	}

	@Test
	void failureEventsOfANodeAndAnAgent() {
		Node<String, String> fail = AgentNodes.builder("fail")
			.inputType(String.class)
			.outputType(String.class)
			.action(s -> {
				throw new IllegalStateException("simulated failure");
			})
			.build();
		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, fail).edge(fail, g.end));
		FailureRecorder recorder = new FailureRecorder();
		Agent<String, String> agent = GraphAgent.builder(graph).enable(recorder).build();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("input").output())
			.withRootCauseInstanceOf(IllegalStateException.class);
		assertThat(recorder.events).containsExactly("node fail(input): simulated failure", "agent: RunException");
		assertThat(recorder.runFailures).singleElement()
			.satisfies(error -> assertThat(error).rootCause().hasMessage("simulated failure"));
	}

	@Test
	void failureEventsOfAModelCall() {
		ScriptedChatModel chatModel = new ScriptedChatModel().failure("simulated outage");
		FailureRecorder recorder = new FailureRecorder();
		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.enable(recorder)
			.build();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("Weather in Paris?").output());
		assertThat(recorder.events).containsExactly("llm: simulated outage",
				"node nodeSendInput(Weather in Paris?): simulated outage", "agent: RunException");
		assertThat(recorder.runFailures).singleElement()
			.satisfies(error -> assertThat(error).rootCause().hasMessage("simulated outage"));
	}

	@Test
	void failureEventsOfAModelCallOfAChatClientAgent() {
		FailureRecorder recorder = new FailureRecorder();
		Agent<String, String> agent = ChatClientAgent
			.builder(ChatClient.create(new ScriptedChatModel().failure("simulated outage")))
			.enable(recorder)
			.build();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("Weather in Paris?").output());
		// Same events as for a graph based agent, without the node ones
		assertThat(recorder.events).containsExactly("llm: simulated outage", "agent: RunException");
		assertThat(recorder.runFailures).singleElement()
			.satisfies(error -> assertThat(error).rootCause().hasMessage("simulated outage"));
	}

	@Test
	void failureEventsOfAToolCall() {
		// A tool unknown to the agent fails the call, unlike a failure of the tool
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}");
		FailureRecorder recorder = new FailureRecorder();
		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.enable(recorder)
			.build();

		String error = "Tool Callback could not be resolved: getWeather";
		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("Weather in Paris?").output());
		assertThat(recorder.events).containsExactly("tool getWeather({\"city\":\"Paris\"}): " + error,
				"node nodeExecuteTool([ToolCall[id=call-1, type=function, name=getWeather, "
						+ "arguments={\"city\":\"Paris\"}]]): " + error,
				"agent: RunException");
		assertThat(recorder.runFailures).singleElement()
			.satisfies(failure -> assertThat(failure).rootCause().hasMessage(error));
	}

	@Test
	void interruptionIsNotReportedAsAFailure() {
		Node<String, String> approve = AgentNodes.interrupt("approve", String.class, String.class,
				s -> "Approve " + s + "?");
		Graph<String, String> graph = Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, approve).edge(approve, g.end));
		List<String> events = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = GraphAgent.builder(graph).listener(new RunListener() {

			@Override
			public void onRunFailed(RunFailedEvent event) {
				events.add("failed: " + event.error().getClass().getSimpleName());
			}

			@Override
			public void onRunInterrupted(RunInterruptedEvent event) {
				events.add("interrupted at " + event.path() + ": " + event.payload());
			}

		}).build();

		assertThatExceptionOfType(InteractionRequiredException.class).isThrownBy(() -> agent.result("draft").output());
		assertThat(events).containsExactly("interrupted at approve: Approve draft?");
	}

	@Test
	void featureInstallingAListenerPerConcernReceivesTheEventsOfEachConcern() {
		ScriptedChatModel chatModel = new ScriptedChatModel().replyWithToolCall("getWeather", "{\"city\":\"Paris\"}")
			.reply("Sunny in Paris");
		AllConcernsRecorder recorder = new AllConcernsRecorder();
		Agent<String, String> agent = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
			.tools(new WeatherTools())
			.enable(recorder)
			.build();

		assertThat(agent.result("Weather in Paris?").output()).isEqualTo("Sunny in Paris");
		assertThat(recorder.events).containsExactly("run started", "node started nodeSendInput", "model call started",
				"model call completed", "node completed nodeSendInput", "node started nodeExecuteTool",
				"tool call started getWeather", "tool call completed getWeather", "node completed nodeExecuteTool",
				"node started nodeSendToolResult", "model call started", "model call completed",
				"node completed nodeSendToolResult", "run completed Sunny in Paris");
	}

	@Test
	void interceptorProceedingSeveralTimes() {
		Node<Integer, Integer> increment = AgentNodes.builder("increment")
			.inputType(Integer.class)
			.outputType(Integer.class)
			.action(i -> i + 1)
			.build();
		Graph<Integer, Integer> graph = Graph.builder()
			.inputType(Integer.class)
			.outputType(Integer.class)
			.build(g -> g.edge(g.start, increment).edge(increment, g.end));
		List<String> calls = new ArrayList<>();
		Agent<Integer, Integer> agent = GraphAgent.builder(graph)
			// Inner interceptor, called once per proceed of the outer one
			.interceptor((NodeInterceptor) (jp, node, input, ctx) -> {
				calls.add("inner(" + input + ")");
				return jp.proceed(node, input, ctx);
			})
			// Outer interceptor, executing the node twice, on the output of the first
			// execution the second time
			.interceptor(
					(NodeInterceptor) (jp, node, input, ctx) -> jp.proceed(node, jp.proceed(node, input, ctx), ctx))
			.build();

		assertThat(agent.result(1).output()).isEqualTo(3);
		assertThat(calls).containsExactly("inner(1)", "inner(2)");
	}

	@Test
	void eventsAreRoutedToTheListenersOfTheirType() {
		List<String> received = new CopyOnWriteArrayList<>();
		RunListener runListener = new RunListener() {

			@Override
			public void onRunStarted(RunStartedEvent event) {
				received.add("run started");
			}

		};
		ModelListener modelListener = new ModelListener() {

			@Override
			public void onModelCallStarted(ModelCallStartedEvent event) {
				received.add("model call started");
			}

		};
		ExecutionPipeline pipeline = ExecutionPipeline.builder()
			.installListener(runListener)
			.installListener(modelListener)
			.installListener(AgentListener.of(RunEvent.class, event -> received.add("run event")))
			.installListener(AgentListener.of(AgentEvent.class, event -> received.add("any event")))
			.installListener(new ProgressListener(received))
			.build();

		publish(pipeline, new RunStartedEvent("", RunIdentification.random()), new ProgressEvent("", 50));

		// Each listener is notified on its own thread
		assertThat(received).containsExactlyInAnyOrder("run started", "run event", "any event", "any event",
				"progress 50%");
	}

	@Test
	void eventTypeOfAListenerSelectsTheEventsItReceives() {
		List<String> received = new CopyOnWriteArrayList<>();
		AgentListener<AgentEvent> any = AgentListener.of(AgentEvent.class, event -> received.add("any"));
		AgentListener<StatusEvent> typed = AgentListener.of(StatusEvent.class,
				event -> received.add("typed " + event.status()));
		AgentListener<StatusEvent> generic = new RecordingListener<>(StatusEvent.class, received);
		RunListener concern = new RunListener() {

			@Override
			public void onRunStarted(RunStartedEvent event) {
				received.add("run started");
			}

		};
		ExecutionPipeline pipeline = ExecutionPipeline.builder()
			.installListener(any)
			.installListener(typed)
			.installListener(generic)
			.installListener(concern)
			.build();

		assertThat(List.of(any, typed, generic, concern)).<Class<?>>map(AgentListener::eventType)
			.containsExactly(AgentEvent.class, StatusEvent.class, StatusEvent.class, RunEvent.class);
		publish(pipeline, new StatusEvent("", "indexing"), new ProgressEvent("", 50),
				new RunStartedEvent("", RunIdentification.random()));
		assertThat(received).containsExactlyInAnyOrder("any", "typed indexing", "recorded StatusEvent", "any", "any",
				"run started");
	}

	@Test
	void listenerReceivesSeveralCustomEventTypes() {
		List<String> received = new CopyOnWriteArrayList<>();

		publish(ExecutionPipeline.builder().installListener(new ProgressListener(received)).build(),
				new ProgressEvent("", 50), new StatusEvent("", "indexing"),
				new RunStartedEvent("", RunIdentification.random()));

		assertThat(received).containsExactly("progress 50%", "status indexing");
	}

	@Test
	void customConcernIsRoutedToItsListenerInterface() {
		List<String> received = new CopyOnWriteArrayList<>();
		StepListener stepListener = new StepListener() {

			@Override
			public void onStepStarted(StepStartedEvent event) {
				received.add("step started " + event.step());
			}

			@Override
			public void onStepDone(StepDoneEvent event) {
				received.add("step done " + event.step());
			}

		};
		RunListener runListener = new RunListener() {

			@Override
			public void onRunStarted(RunStartedEvent event) {
				received.add("run started");
			}

		};
		Feature feature = features -> features.installListener(stepListener).installListener(runListener);
		Builder builder = ExecutionPipeline.builder();
		feature.install(builder);

		// The events are given to all the listeners one after the other
		publish(builder.build(), new RunStartedEvent("", RunIdentification.random()), new StepStartedEvent("", "fetch"),
				new StepDoneEvent("", "fetch"));

		assertThat(received).containsExactly("run started", "step started fetch", "step done fetch");
	}

	@Test
	void featuresInstallListenersAndInterceptorsInOrder() {
		List<String> notified = new CopyOnWriteArrayList<>();
		RunListener runListener = new RunListener() {

			@Override
			public void onRunStarted(RunStartedEvent event) {
				notified.add("run");
			}

		};
		NodeListener nodeListener = new NodeListener() {

			@Override
			public void onNodeStarted(NodeStartedEvent event) {
				notified.add("node");
			}

		};
		List<String> calls = new ArrayList<>();
		NodeInterceptor first = (jp, node, input, ctx) -> {
			calls.add("first in");
			Object result = jp.proceed(node, input, ctx);
			calls.add("first out");
			return result;
		};
		NodeInterceptor second = (jp, node, input, ctx) -> {
			calls.add("second in");
			Object result = jp.proceed(node, input, ctx);
			calls.add("second out");
			return result;
		};
		NodeListenerFeature both = new NodeListenerFeature();
		Feature f1 = f -> f.installListener(runListener).installListener(nodeListener);
		Feature f2 = f -> f.installInterceptor(first);
		Feature f3 = f -> f.installInterceptor(second);

		Builder pipelineBuilder = ExecutionPipeline.builder();
		List.of(f1, f2, f3, both).forEach(f -> f.install(pipelineBuilder));
		ExecutionPipeline pipeline = pipelineBuilder.build();

		AgentEvent runStarted = new RunStartedEvent("", RunIdentification.random());
		publish(pipeline, runStarted, new NodeStartedEvent("", "node", "input"));
		// Each listener is notified on its own thread
		assertThat(notified).containsExactlyInAnyOrder("run", "node");
		assertThat(both.listenerThreads).hasSize(1);
		Object result = pipeline.intercept(NodeInterceptor.class, (node, input, ctx) -> {
			calls.add("target");
			return input;
		}).proceed(null, "result", null);
		assertThat(result).isEqualTo("result");
		assertThat(calls).containsExactly("second in", "first in", "target", "first out", "second out");
		assertThat(both.interceptorThreads).hasSize(1);
		ModelCallInterceptor.Joinpoint modelCall = (prompt, ctx) -> null;
		assertThat(pipeline.intercept(ModelCallInterceptor.class, modelCall)).isSameAs(modelCall);
		notified.clear();
		publish(pipeline.mutate().installListener(runListener).build(), runStarted);
		assertThat(notified).containsExactly("run", "run");

		Feature featureThatInstallsNothing = p -> {
		};
		Builder builder = ExecutionPipeline.builder();
		featureThatInstallsNothing.install(builder);
		ExecutionPipeline empty = builder.build();
		assertThat(empty.intercept(ModelCallInterceptor.class, modelCall)).isSameAs(modelCall);
		assertThat(empty.hasHooks(AgentHook.class)).isFalse();
		empty.assertPublishable();
	}

	private static ExecutionPipeline.LifecycleHooks.Builder<StepHook, String> lifecycle() {
		return ExecutionPipeline.LifecycleHooks.<StepHook, String>builder(StepHook.class)
			.onStart(StepHook::start)
			.onEnd((output, hook) -> hook.end(output))
			.onInterrupt((ex, hook) -> hook.interrupt())
			.onFail((error, hook) -> hook.fail(error));
	}

	@Test
	void lifecycleHooksSurroundTheBodyInOrderParentFirst() {
		List<String> log = new ArrayList<>();
		ExecutionPipeline parent = ExecutionPipeline.builder().installHook(new StepHook("parent", log)).build();
		ExecutionPipeline pipeline = ExecutionPipeline.builder()
			.installHook(new StepHook("a", log))
			.installHook(new StepHook("b", log))
			.build()
			.inheritingFrom(parent);

		String output = pipeline.withLifecycleHooks(lifecycle().build(), () -> {
			log.add("body");
			return "out";
		});

		assertThat(output).isEqualTo("out");
		assertThat(log).containsExactly("parent:start", "a:start", "b:start", "body", "parent:end:out", "a:end:out",
				"b:end:out");
		assertThat(pipeline.hasHooks(StepHook.class)).isTrue();
	}

	@Test
	void lifecycleHooksFailOnlyTheHooksStartedWhenAStartCallbackFails() {
		List<String> log = new ArrayList<>();
		IllegalStateException failure = new IllegalStateException("start");
		ExecutionPipeline pipeline = ExecutionPipeline.builder()
			.installHook(new StepHook("a", log))
			.installHook(new StepHook("b", log).failingOn("start", failure))
			.installHook(new StepHook("c", log))
			.build();

		Throwable thrown = catchThrowable(() -> pipeline.withLifecycleHooks(lifecycle().build(), () -> "out"));

		assertThat(thrown).isSameAs(failure);
		assertThat(log).containsExactly("a:start", "b:start", "a:fail:start");
	}

	@Test
	void lifecycleHooksFailAllStartedHooksWhenTheBodyFailsAndSuppressHookFailures() {
		List<String> log = new ArrayList<>();
		IllegalStateException failure = new IllegalStateException("body");
		IllegalArgumentException hookFailure = new IllegalArgumentException("fail callback");
		ExecutionPipeline pipeline = ExecutionPipeline.builder()
			.installHook(new StepHook("a", log))
			.installHook(new StepHook("b", log).failingOn("fail", hookFailure))
			.installHook(new StepHook("c", log))
			.build();

		Throwable thrown = catchThrowable(() -> pipeline.withLifecycleHooks(lifecycle().build(), () -> {
			throw failure;
		}));

		assertThat(thrown).isSameAs(failure);
		assertThat(failure.getSuppressed()).containsExactly(hookFailure);
		assertThat(log).containsExactly("a:start", "b:start", "c:start", "a:fail:body", "b:fail:body", "c:fail:body");
	}

	@Test
	void lifecycleHooksFailTheRemainingHooksWhenAnEndCallbackFails() {
		List<String> log = new ArrayList<>();
		IllegalStateException failure = new IllegalStateException("end");
		ExecutionPipeline pipeline = ExecutionPipeline.builder()
			.installHook(new StepHook("a", log))
			.installHook(new StepHook("b", log).failingOn("end", failure))
			.installHook(new StepHook("c", log))
			.build();

		Throwable thrown = catchThrowable(() -> pipeline.withLifecycleHooks(lifecycle().build(), () -> "out"));

		assertThat(thrown).isSameAs(failure);
		// The hook whose terminal callback failed is not given another one
		assertThat(log).containsExactly("a:start", "b:start", "c:start", "a:end:out", "b:end:out", "c:fail:end");
	}

	@Test
	void lifecycleHooksPropagateAnInterruptionUnchanged() {
		List<String> log = new ArrayList<>();
		InteractionRequiredException interruption = new InteractionRequiredException("question",
				RunIdentification.random(), "");
		ExecutionPipeline pipeline = ExecutionPipeline.builder()
			.installHook(new StepHook("a", log))
			.installHook(new StepHook("b", log))
			.build();

		Throwable thrown = catchThrowable(() -> pipeline.withLifecycleHooks(lifecycle().build(), () -> {
			throw interruption;
		}));

		assertThat(thrown).isSameAs(interruption);
		assertThat(interruption.getSuppressed()).isEmpty();
		assertThat(log).containsExactly("a:start", "b:start", "a:interrupt", "b:interrupt");
	}

	@Test
	void lifecycleHooksFailTheRemainingHooksWhenAnInterruptCallbackFails() {
		List<String> log = new ArrayList<>();
		InteractionRequiredException interruption = new InteractionRequiredException("question",
				RunIdentification.random(), "");
		IllegalStateException failure = new IllegalStateException("interrupt");
		ExecutionPipeline pipeline = ExecutionPipeline.builder()
			.installHook(new StepHook("a", log).failingOn("interrupt", failure))
			.installHook(new StepHook("b", log))
			.build();

		Throwable thrown = catchThrowable(() -> pipeline.withLifecycleHooks(lifecycle().build(), () -> {
			throw interruption;
		}));

		assertThat(thrown).isSameAs(failure);
		assertThat(failure.getSuppressed()).containsExactly(interruption);
		assertThat(log).containsExactly("a:start", "b:start", "a:interrupt", "b:fail:interrupt");
	}

	@Test
	void lifecycleHooksGiveTheMappedErrorToHooksAndPropagateIt() {
		List<String> log = new ArrayList<>();
		IllegalStateException failure = new IllegalStateException("body");
		ExecutionPipeline pipeline = ExecutionPipeline.builder().installHook(new StepHook("a", log)).build();

		Throwable thrown = catchThrowable(() -> pipeline.withLifecycleHooks(
				lifecycle().mapError(ex -> new UnsupportedOperationException("mapped", ex)).build(), () -> {
					throw failure;
				}));

		assertThat(thrown).isInstanceOf(UnsupportedOperationException.class).hasCause(failure);
		assertThat(log).containsExactly("a:start", "a:fail:mapped");
	}

	@Test
	void lifecycleHooksBuilderRequiresAllCallbacksButTheErrorMapper() {
		assertThatIllegalArgumentException().isThrownBy(
				() -> ExecutionPipeline.LifecycleHooks.<StepHook, String>builder(StepHook.class).onStart(hook -> {
				}).build());
	}

	@Test
	void factoryOfListener() {
		AgentListener<RunStartedEvent> listener = AgentListener.of(RunStartedEvent.class, event -> {
		});

		assertThat(listener.eventType()).isEqualTo(RunStartedEvent.class);
		assertThat(listener.toString()).startsWith("AgentListener<RunStartedEvent>[").endsWith("]");
	}

	@Test
	void interceptorRunsInlineAndListenerAsynchronously() {
		Node<Integer, Integer> increment = AgentNodes.builder("increment")
			.inputType(Integer.class)
			.outputType(Integer.class)
			.action(i -> i + 1)
			.build();
		Graph<Integer, Integer> graph = Graph.builder()
			.inputType(Integer.class)
			.outputType(Integer.class)
			.build(g -> g.edge(g.start, increment).edge(increment, g.end));
		NodeListenerFeature feature = new NodeListenerFeature();
		Agent<Integer, Integer> agent = GraphAgent.builder(graph).enable(feature).build();

		assertThat(agent.result(1).output()).isEqualTo(2);
		assertThat(feature.interceptorThreads).containsExactly(Thread.currentThread());
		assertThat(feature.listenerThreads).hasSize(2).doesNotContain(Thread.currentThread());
	}

	@Test
	void rootContextWithoutPublisherRejectsListeners() {
		ExecutionPipeline pipeline = ExecutionPipeline.builder().installListener(new RunListener() {
		}).build();

		assertThatIllegalArgumentException()
			.isThrownBy(() -> ExecutionContext.root(RunIdentification.random(), pipeline))
			.withMessageContaining("Listeners");
		assertThatIllegalArgumentException()
			.isThrownBy(() -> ModelExecutionContext.root(RunIdentification.random(), pipeline,
					new SimpleModelAccessor(new ScriptedChatModel()), List.of()))
			.withMessageContaining("Listeners");
	}

	/**
	 * Answer prompts starting with {@code cached:} without calling the model, and ask the
	 * model to be brief otherwise.
	 */
	private static ChatResponse briefOrCached(ModelCallInterceptor.Joinpoint jp, Prompt prompt, ExecutionContext ctx) {
		if (prompt.getUserMessage().getText().startsWith("cached:")) {
			return new ChatResponse(List.of(new Generation(new AssistantMessage("Cached answer"))));
		}
		List<Message> messages = new ArrayList<>(prompt.getInstructions());
		messages.add(new UserMessage("Be brief"));
		Prompt brief = prompt.mutate().messages(messages).build();
		return jp.proceed(brief, ctx);
	}

	/**
	 * A graph running {@code graph} as a fragment, then recording the conversation.
	 */
	private static Graph<String, String> observing(Graph<String, String> graph, List<Message> conversation) {
		Node<String, String> record = AgentNodes.builder("record")
			.inputType(String.class)
			.outputType(String.class)
			.action((s, ctx) -> {
				conversation.addAll(ctx.getConversation().getMessages());
				return s;
			})
			.build();
		return Graph.builder().inputType(String.class).outputType(String.class).build(g -> {
			var fragment = AgentNodes.subgraph("fragment", graph);
			g.edge(g.start, fragment).edge(fragment, record).edge(record, g.end);
		});
	}

	private static List<String> texts(List<Message> messages) {
		return messages.stream().map(Message::getText).toList();
	}

	/**
	 * Publish the given events from the root context of a run, bound to the given
	 * pipeline, whose listeners are done when this method returns.
	 */
	private static void publish(ExecutionPipeline pipeline, AgentEvent... events) {
		pipeline.withListeners(runPipeline -> {
			ExecutionContext context = ExecutionContext.root(RunIdentification.random(), runPipeline);
			for (AgentEvent event : events) {
				context.getPipeline().publish(event);
			}
			return null;
		});
	}

	/**
	 * A {@link NodeInterceptor} installing a {@link NodeListener}, recording the threads
	 * they run on.
	 */
	private static final class NodeListenerFeature implements Feature, NodeInterceptor {

		private final List<Thread> interceptorThreads = new CopyOnWriteArrayList<>();

		private final List<Thread> listenerThreads = new CopyOnWriteArrayList<>();

		private final NodeListener listener = new NodeListener() {

			@Override
			public void onNodeStarted(NodeStartedEvent event) {
				NodeListenerFeature.this.listenerThreads.add(Thread.currentThread());
			}

			@Override
			public void onNodeCompleted(NodeCompletedEvent event) {
				NodeListenerFeature.this.listenerThreads.add(Thread.currentThread());
			}

		};

		@Override
		public void install(ExecutionPipeline.Builder pipeline) {
			pipeline.installInterceptor(this);
			pipeline.installListener(this.listener);
		}

		@Override
		public Object aroundNode(NodeInterceptor.Joinpoint jp, Node<Object, Object> node, Object input,
				ExecutionContext ctx) {
			this.interceptorThreads.add(Thread.currentThread());
			return jp.proceed(node, input, ctx);
		}

	}

	/**
	 * A custom event.
	 */
	private record ProgressEvent(String path, int percent) implements AgentEvent {
	}

	/**
	 * Another custom event.
	 */
	private record StatusEvent(String path, String status) implements AgentEvent {
	}

	/**
	 * A listener of several custom events, with no listener interface.
	 */
	private static final class ProgressListener implements AgentListener<AgentEvent> {

		private final List<String> received;

		ProgressListener(List<String> received) {
			this.received = received;
		}

		@Override
		public Class<AgentEvent> eventType() {
			return AgentEvent.class;
		}

		@Override
		public void onEvent(AgentEvent event) {
			if (event instanceof ProgressEvent progress) {
				this.received.add("progress " + progress.percent() + "%");
			}
			else if (event instanceof StatusEvent status) {
				this.received.add("status " + status.status());
			}
		}

	}

	/**
	 * A generic listener, whose event type, erased at runtime, is given to its
	 * constructor.
	 *
	 * @param eventType the type of the events to receive
	 * @param received the received events
	 * @param <E> the type of the events to receive
	 */
	private record RecordingListener<E extends AgentEvent>(Class<E> eventType,
			List<String> received) implements AgentListener<E> {

		@Override
		public void onEvent(E event) {
			this.received.add("recorded " + event.getClass().getSimpleName());
		}

	}

	/**
	 * The events of a custom concern, dispatched to {@link StepListener}s.
	 */
	private sealed interface StepEvent extends AgentEvent {

	}

	/**
	 * A step of a custom concern that starts.
	 */
	private record StepStartedEvent(String path, String step) implements StepEvent {
	}

	/**
	 * A step of a custom concern that is done.
	 */
	private record StepDoneEvent(String path, String step) implements StepEvent {
	}

	/**
	 * The listener interface of the custom concern, routing its events to its methods.
	 */
	private interface StepListener extends AgentListener<StepEvent> {

		@Override
		default Class<StepEvent> eventType() {
			return StepEvent.class;
		}

		@Override
		default void onEvent(StepEvent event) {
			if (event instanceof StepStartedEvent started) {
				onStepStarted(started);
			}
			else if (event instanceof StepDoneEvent done) {
				onStepDone(done);
			}
		}

		default void onStepStarted(StepStartedEvent event) {
		}

		default void onStepDone(StepDoneEvent event) {
		}

	}

	/**
	 * Records the failure events, and the failures of the run.
	 */
	private static final class FailureRecorder implements Feature {

		private final List<String> events = new CopyOnWriteArrayList<>();

		private final List<RunException> runFailures = new CopyOnWriteArrayList<>();

		@Override
		public void install(ExecutionPipeline.Builder pipeline) {
			pipeline.installListener(new NodeListener() {

				@Override
				public void onNodeFailed(NodeFailedEvent event) {
					FailureRecorder.this.events
						.add("node " + event.node() + "(" + event.input() + "): " + event.error().getMessage());
				}

			});
			pipeline.installListener(new ModelListener() {

				@Override
				public void onModelCallFailed(ModelCallFailedEvent event) {
					FailureRecorder.this.events.add("llm: " + event.error().getMessage());
				}

			});
			pipeline.installListener(new ToolListener() {

				@Override
				public void onToolCallFailed(ToolCallFailedEvent event) {
					FailureRecorder.this.events
						.add("tool " + event.name() + "(" + event.arguments() + "): " + event.error().getMessage());
				}

			});
			pipeline.installListener(new RunListener() {

				@Override
				public void onRunFailed(RunFailedEvent event) {
					FailureRecorder.this.events.add("agent: " + event.error().getClass().getSimpleName());
					FailureRecorder.this.runFailures.add(event.error());
				}

			});
		}

	}

	/**
	 * Records the events of every concern, from a single feature.
	 */
	private static final class AllConcernsRecorder implements Feature {

		private final List<String> events = new CopyOnWriteArrayList<>();

		@Override
		public void install(ExecutionPipeline.Builder pipeline) {
			pipeline.installListener(new RunListener() {

				@Override
				public void onRunStarted(RunStartedEvent event) {
					AllConcernsRecorder.this.events.add("run started");
				}

				@Override
				public void onRunCompleted(RunCompletedEvent event) {
					AllConcernsRecorder.this.events.add("run completed " + event.output());
				}

			});
			pipeline.installListener(new NodeListener() {

				@Override
				public void onNodeStarted(NodeStartedEvent event) {
					AllConcernsRecorder.this.events.add("node started " + event.node());
				}

				@Override
				public void onNodeCompleted(NodeCompletedEvent event) {
					AllConcernsRecorder.this.events.add("node completed " + event.node());
				}

			});
			pipeline.installListener(new ModelListener() {

				@Override
				public void onModelCallStarted(ModelCallStartedEvent event) {
					AllConcernsRecorder.this.events.add("model call started");
				}

				@Override
				public void onModelCallCompleted(ModelCallCompletedEvent event) {
					AllConcernsRecorder.this.events.add("model call completed");
				}

			});
			pipeline.installListener(new ToolListener() {

				@Override
				public void onToolCallStarted(ToolCallStartedEvent event) {
					AllConcernsRecorder.this.events.add("tool call started " + event.name());
				}

				@Override
				public void onToolCallCompleted(ToolCallCompletedEvent event) {
					AllConcernsRecorder.this.events.add("tool call completed " + event.name());
				}

			});
		}

	}

	private static final class StepHook implements AgentHook {

		private final String name;

		private final List<String> log;

		private final Map<String, RuntimeException> failures = new HashMap<>();

		StepHook(String name, List<String> log) {
			this.name = name;
			this.log = log;
		}

		StepHook failingOn(String step, RuntimeException failure) {
			this.failures.put(step, failure);
			return this;
		}

		void start() {
			record("start", "start");
		}

		void end(String output) {
			record("end:" + output, "end");
		}

		void interrupt() {
			record("interrupt", "interrupt");
		}

		void fail(RuntimeException error) {
			record("fail:" + error.getMessage(), "fail");
		}

		private void record(String entry, String step) {
			this.log.add(this.name + ":" + entry);
			RuntimeException failure = this.failures.get(step);
			if (failure != null) {
				throw failure;
			}
		}

	}

}
