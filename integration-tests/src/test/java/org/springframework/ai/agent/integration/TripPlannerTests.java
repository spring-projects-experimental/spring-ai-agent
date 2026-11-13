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
import java.util.concurrent.atomic.AtomicInteger;

import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.AttributeKey;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.ExecutionContextPropagation;
import org.springframework.ai.agent.ExecutionPipeline;
import org.springframework.ai.agent.Feature;
import org.springframework.ai.agent.RunException;
import org.springframework.ai.agent.ScriptedChatModel;
import org.springframework.ai.agent.chatclient.ChatClientAgent;
import org.springframework.ai.agent.checkpointer.CheckpointerFeature;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.graph.builtins.AgentGraphs;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.agent.model.ModelCallInterceptor;
import org.springframework.ai.agent.tools.ToolCallInterceptor;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.ChatClientRequest;
import org.springframework.ai.chat.client.ChatClientResponse;
import org.springframework.ai.chat.client.advisor.api.CallAdvisor;
import org.springframework.ai.chat.client.advisor.api.CallAdvisorChain;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.chat.messages.SystemMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;
import org.springframework.ai.model.tool.ToolCallingChatOptions;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.function.FunctionToolCallback;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;

/**
 * The typical nesting: a graph based owner agent running other agents as nodes of its
 * graph with {@link AgentNodes#subAgent}, each under its own
 * {@link ExecutionContextPropagation}.
 * <p>
 * The owner, a model-aware graph agent with its model, tools and a {@code role}
 * attribute, runs two agents:
 * <ul>
 * <li>a researcher, another model-aware graph agent with a cheaper model, one of the
 * owner's tools plus one of its own, and a conversation of its own
 * ({@link ExecutionContextPropagation#ISOLATED}),</li>
 * <li>a packer, a {@link ChatClientAgent}, whose context propagation gives it a
 * conversation of its own seeded with the owner's notes, and overrides the {@code role}
 * attribute its advisor reads.</li>
 * </ul>
 * The owner's last step runs on its own model, tools, conversation and attributes again:
 * nothing was restored, because a context propagation never modifies the parent context.
 * <p>
 * With the {@link CheckpointerFeature} enabled on the owner, a failure of the model of
 * the researcher after its tool round is resumed inside the researcher, without calling
 * its tools again.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class TripPlannerTests {

	static final AttributeKey<String> ROLE = AttributeKey.of("role", String.class);

	@Test
	void planATrip() {
		ScriptedChatModel ownerModel = new ScriptedChatModel().reply("Lisbon: sunny, jazz festival, pack sunglasses");
		ScriptedChatModel researcherModel = new ScriptedChatModel()
			.replyWithToolCall("findEvents", "{\"city\":\"Lisbon\"}")
			.reply("Sunny, a jazz festival");
		ScriptedChatModel packerModel = new ScriptedChatModel().reply("Sunglasses");
		AtomicInteger eventSearches = new AtomicInteger();
		List<String> roles = new ArrayList<>();
		List<String> events = new ArrayList<>();

		Agent<String, String> owner = owner(ownerModel, researcherModel, packerModel, eventSearches, roles,
				new Reporting(events));

		assertThat(owner.result("Lisbon").output()).isEqualTo("Lisbon: sunny, jazz festival, pack sunglasses");

		// The researcher answers with its own model and tools, in its own conversation
		Prompt researchPrompt = researcherModel.getPrompts().get(0);
		assertThat(texts(researchPrompt.getInstructions()))
			.containsExactly("What is the weather and which events are on in Lisbon? Use your tools.");
		assertThat(toolNames(researchPrompt)).containsExactly("getWeather", "findEvents");
		assertThat(eventSearches).hasValue(1);

		// The packer starts from the owner's notes, and its advisor sees the overridden
		// role
		assertThat(packerModel.lastPrompt().getInstructions()).extracting(Message::getMessageType)
			.containsExactly(MessageType.SYSTEM, MessageType.USER);
		assertThat(packerModel.lastPrompt().getInstructions().get(0).getText())
			.isEqualTo("Context from earlier steps:\nResearch notes: Sunny, a jazz festival");
		assertThat(roles).containsExactly("packing assistant");

		// The owner's last step sees its own conversation, tools and role again
		assertThat(texts(ownerModel.lastPrompt().getInstructions())).containsExactly(
				"Research notes: Sunny, a jazz festival", "Packing advice: Sunglasses",
				"Write a two-line trip brief from the research notes and packing advice above.");
		assertThat(toolNames(ownerModel.lastPrompt())).containsExactly("getWeather", "getCurrency");
		assertThat(events).containsExactly("llm research/ role=trip planner",
				"tool research/ findEvents({\"city\":\"Lisbon\"}) -> \"A jazz festival in Lisbon\"",
				"llm research/ role=trip planner", "llm pack/ role=packing assistant", "llm  role=trip planner");
	}

	@Test
	void resumeAPlanAfterAFailure() {
		ScriptedChatModel ownerModel = new ScriptedChatModel().reply("Porto: sunny, jazz festival, pack sunglasses");
		// The model of the researcher fails after the tool round
		ScriptedChatModel researcherModel = new ScriptedChatModel()
			.replyWithToolCall("findEvents", "{\"city\":\"Porto\"}")
			.failure("simulated outage")
			.reply("Sunny, a jazz festival");
		ScriptedChatModel packerModel = new ScriptedChatModel().reply("Sunglasses");
		AtomicInteger eventSearches = new AtomicInteger();
		List<String> roles = new ArrayList<>();
		List<String> events = new ArrayList<>();

		Agent<String, String> owner = owner(ownerModel, researcherModel, packerModel, eventSearches, roles,
				new CheckpointerFeature(), new Reporting(events));

		RunException e = assertThatExceptionOfType(RunException.class).isThrownBy(() -> owner.result("Porto").output())
			.withStackTraceContaining("simulated outage")
			.actual();
		assertThat(eventSearches).hasValue(1);
		events.clear();

		// Re-run: the run resumes inside the researcher, whose conversation comes back
		// with the tool exchange, and the tool call is not repeated
		assertThat(owner.result("Porto", e.getRunId()).output())
			.isEqualTo("Porto: sunny, jazz festival, pack sunglasses");
		assertThat(eventSearches).hasValue(1);
		assertThat(researcherModel.getPrompts()).hasSize(3);
		assertThat(researcherModel.lastPrompt().getInstructions()).extracting(Message::getMessageType)
			.containsExactly(MessageType.USER, MessageType.ASSISTANT, MessageType.TOOL);
		// The attributes are set again, and the context propagation of the packer is
		// applied as usual
		assertThat(roles).containsExactly("packing assistant");
		assertThat(events).containsExactly("llm research/ role=trip planner", "llm pack/ role=packing assistant",
				"llm  role=trip planner");
	}

	private static Agent<String, String> owner(ScriptedChatModel ownerModel, ScriptedChatModel researcherModel,
			ScriptedChatModel packerModel, AtomicInteger eventSearches, List<String> roles, Feature... features) {

		// 1. The researcher, a model-aware graph agent with its own model and tools: one
		// shared with the owner, and one of its own. It runs with its own conversation.
		Agent<String, String> researcher = ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), researcherModel)
			.toolCallbacks(weather(), events(eventSearches))
			.build();
		Node<String, String> research = AgentNodes.subAgent("research", researcher,
				ExecutionContextPropagation.ISOLATED);

		// 2. The packer, a ChatClient agent whose advisor reads the role of the run
		ChatClient packerClient = ChatClient.builder(packerModel).defaultAdvisors(new RoleAdvisor(roles)).build();
		Agent<String, String> packer = ChatClientAgent.of(packerClient);
		ExecutionContextPropagation packingPropagation = ExecutionContextPropagation.builder()
			// A conversation of its own, started with the owner's notes: its own question
			// and answer never land in the owner's conversation
			.messages(parent -> List.of(new SystemMessage("Context from earlier steps:\n" + contents(parent))))
			.attributeValue(ROLE, "packing assistant")
			.build();
		Node<String, String> pack = AgentNodes.subAgent("pack", packer, packingPropagation);

		// 3. The owner's graph: research -> noteResearch -> pack -> notePacking -> brief
		Node<String, String> noteResearch = AgentNodes.contributeMessage("noteResearch", String.class,
				answer -> new UserMessage("Research notes: " + answer));
		Node<String, String> notePacking = AgentNodes.contributeMessage("notePacking", String.class,
				answer -> new UserMessage("Packing advice: " + answer));
		Node<String, AssistantMessage> brief = AgentNodes.callModel("brief");
		Graph<String, String> planGraph = Graph.sequence()
			.inputType(String.class)
			.transform(city -> "What is the weather and which events are on in " + city + "? Use your tools.")
			.then(research)
			.then(noteResearch)
			.transform(notes -> "In one sentence, what should the traveller pack?")
			.then(pack)
			.then(notePacking)
			.transform(advice -> "Write a two-line trip brief from the research notes and packing advice above.")
			.then(brief)
			.transform(AssistantMessage::getText)
			.outputType(String.class)
			.build();

		var builder = ModelGraphAgent.builder(planGraph, ownerModel)
			.toolCallbacks(weather(), currency())
			.attribute(ROLE, context -> "trip planner");
		for (Feature feature : features) {
			builder.enable(feature);
		}
		return builder.build();
	}

	private static String contents(ExecutionContext context) {
		return String.join("\n", texts(context.getConversation().getMessages()));
	}

	private static List<String> texts(List<Message> messages) {
		return messages.stream().map(Message::getText).toList();
	}

	private static List<String> toolNames(Prompt prompt) {
		return ((ToolCallingChatOptions) prompt.getOptions()).getToolCallbacks()
			.stream()
			.map(tool -> tool.getToolDefinition().name())
			.toList();
	}

	private static ToolCallback weather() {
		return FunctionToolCallback.<CityInput, String>builder("getWeather", in -> "It's sunny in " + in.city())
			.description("get the weather forecast for a city")
			.inputType(CityInput.class)
			.build();
	}

	private static ToolCallback events(AtomicInteger invocations) {
		return FunctionToolCallback.<CityInput, String>builder("findEvents", in -> {
			invocations.incrementAndGet();
			return "A jazz festival in " + in.city();
		}).description("find events happening in a city this week").inputType(CityInput.class).build();
	}

	private static ToolCallback currency() {
		return FunctionToolCallback.<CityInput, String>builder("getCurrency", in -> "The local currency is the euro")
			.description("get the local currency of a city")
			.inputType(CityInput.class)
			.build();
	}

	/**
	 * The packer's advisor, which gets the context of the run from the request.
	 */
	record RoleAdvisor(List<String> roles) implements CallAdvisor {

		@Override
		public ChatClientResponse adviseCall(ChatClientRequest request, CallAdvisorChain chain) {
			ExecutionContext context = ExecutionContext.from(request.context());
			this.roles.add((context != null) ? context.requireAttribute(ROLE) : "no context");
			return chain.nextCall(request);
		}

		@Override
		public String getName() {
			return "role";
		}

		@Override
		public int getOrder() {
			return 0;
		}

	}

	record CityInput(String city) {
	}

	/**
	 * Records every model call and tool call, with the path of the context and the role
	 * it holds, read from the context by interceptors.
	 */
	private record Reporting(List<String> events) implements Feature {

		@Override
		public void install(ExecutionPipeline.Builder pipeline) {
			pipeline.installInterceptor((ModelCallInterceptor) (jp, prompt, context) -> {
				ChatResponse response = jp.proceed(prompt, context);
				Reporting.this.events
					.add("llm %s role=%s".formatted(context.getPath(), context.requireAttribute(ROLE)));
				return response;
			});
			pipeline.installInterceptor((ToolCallInterceptor) (jp, name, arguments, context) -> {
				String result = jp.proceed(name, arguments, context);
				Reporting.this.events.add("tool %s %s(%s) -> %s".formatted(context.getPath(), name, arguments, result));
				return result;
			});
		}

	}

}
