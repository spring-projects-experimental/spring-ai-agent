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

import org.springframework.ai.agent.ModelExecutionContext;
import org.springframework.ai.agent.model.ModelCallInterceptor;
import org.springframework.ai.chat.client.ChatClientRequest;
import org.springframework.ai.chat.client.ChatClientResponse;
import org.springframework.ai.chat.client.advisor.ChatModelCallAdvisor;
import org.springframework.ai.chat.client.advisor.api.CallAdvisor;
import org.springframework.ai.chat.client.advisor.api.CallAdvisorChain;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.Generation;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.core.Ordered;

/**
 * Advisor ending the chain of each model round of a {@link ChatClientAgent} turn, in
 * place of the {@link ChatModelCallAdvisor} of the client: it calls the model with
 * {@link ModelExecutionContext#callModel(List, ChatOptions)}, so through the
 * {@link ModelCallInterceptor model interceptors} of the run and publishing its model
 * events.
 *
 * <p>
 * Only the replies requesting tool calls are recorded here, with
 * {@link ModelExecutionContext#appendModelReply(List, AssistantMessage)}, the input
 * messages of the turn with the first one. The final reply is left to
 * {@link ChatClientAgent}, once the other advisors modified it, or rejected it and called
 * the model again.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class ModelCallAdvisor implements CallAdvisor {

	/**
	 * Right before the {@link ChatModelCallAdvisor} it replaces.
	 */
	static final int DEFAULT_ORDER = Ordered.LOWEST_PRECEDENCE - 1;

	private final ModelExecutionContext context;

	/**
	 * Adds the structured output format instructions like the advisor of the client, but
	 * calls the model through the {@link #context}.
	 */
	private final ChatModelCallAdvisor delegate;

	/**
	 * The input messages of the turn, until they are appended to the conversation.
	 */
	private List<Message> pendingInput;

	/**
	 * Create the advisor of a turn.
	 * @param context the context of the agent
	 * @param input the input messages of the turn, appended to the conversation with the
	 * first tool call request of the model
	 */
	ModelCallAdvisor(ModelExecutionContext context, List<Message> input) {
		this.context = context;
		this.delegate = ChatModelCallAdvisor.builder()
			.chatModel(prompt -> context.callModel(prompt.getInstructions(), prompt.getOptions()))
			.build();
		this.pendingInput = List.copyOf(input);
	}

	@Override
	public ChatClientResponse adviseCall(ChatClientRequest request, CallAdvisorChain chain) {
		ChatClientResponse response = this.delegate.adviseCall(request, chain);
		ChatResponse chatResponse = response.chatResponse();
		Generation result = (chatResponse != null) ? chatResponse.getResult() : null;
		if (result != null && result.getOutput().hasToolCalls()) {
			this.context.appendModelReply(this.pendingInput, result.getOutput());
			this.pendingInput = List.of();
		}
		return response;
	}

	/**
	 * Return the input messages of the turn that are not in the conversation yet, no tool
	 * call request having been appended: the caller appends them with the final reply.
	 */
	List<Message> getPendingInput() {
		return this.pendingInput;
	}

	@Override
	public String getName() {
		return "agent-model-call";
	}

	@Override
	public int getOrder() {
		return DEFAULT_ORDER;
	}

}
