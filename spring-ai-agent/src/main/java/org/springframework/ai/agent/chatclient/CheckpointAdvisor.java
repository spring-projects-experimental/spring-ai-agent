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

import java.util.ArrayList;
import java.util.List;

import org.springframework.ai.agent.ModelExecutionContext;
import org.springframework.ai.chat.client.ChatClientRequest;
import org.springframework.ai.chat.client.ChatClientResponse;
import org.springframework.ai.chat.client.advisor.ToolCallingAdvisor;
import org.springframework.ai.chat.client.advisor.api.CallAdvisor;
import org.springframework.ai.chat.client.advisor.api.CallAdvisorChain;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.chat.messages.ToolResponseMessage.ToolResponse;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.Generation;
import org.springframework.ai.model.tool.ToolExecutionResult;
import org.springframework.core.Ordered;

/**
 * Advisor that records completed tool rounds and reports checkpoint boundaries.
 *
 * <p>
 * Requires {@link ToolCallingAdvisor} conversation history to be enabled. Rounds with
 * direct-return tools are recorded by {@link #completeTurn(ChatResponse)}.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class CheckpointAdvisor implements CallAdvisor {

	/**
	 * Inside the tool loop, before {@link ModelCallAdvisor}.
	 */
	public static final int DEFAULT_ORDER = Ordered.LOWEST_PRECEDENCE - 1001;

	private final ModelExecutionContext context;

	private int previousSize = -1;

	CheckpointAdvisor(ModelExecutionContext context) {
		this.context = context;
	}

	@Override
	public ChatClientResponse adviseCall(ChatClientRequest request, CallAdvisorChain chain) {
		checkpoint(request);
		return chain.nextCall(request);
	}

	/**
	 * Append the last tool round of the turn if its tools returned their result directly
	 * to the client, the responses of the tools being the generations of the response of
	 * the turn.
	 * @param response the response of the turn
	 */
	void completeTurn(ChatResponse response) {
		List<Generation> generations = response.getResults();
		if (this.context.getPendingToolCallRequest() == null || generations.isEmpty()
				|| !generations.stream().allMatch(CheckpointAdvisor::isReturnDirect)) {
			return;
		}
		List<ToolResponse> responses = new ArrayList<>();
		for (Generation generation : generations) {
			String id = generation.getMetadata().getOrDefault(ToolExecutionResult.METADATA_TOOL_ID, "");
			String name = generation.getMetadata().getOrDefault(ToolExecutionResult.METADATA_TOOL_NAME, "");
			String data = generation.getOutput().getText();
			responses.add(new ToolResponse(id, name, (data != null ? data : "")));
		}
		completeRound(ToolResponseMessage.builder().responses(responses).build());
	}

	private static boolean isReturnDirect(Generation generation) {
		return ToolExecutionResult.FINISH_REASON.equals(generation.getMetadata().getFinishReason());
	}

	private void checkpoint(ChatClientRequest request) {
		List<Message> history = request.prompt().getInstructions();
		if (this.previousSize >= 0 && history.size() > this.previousSize
				&& history.get(history.size() - 1) instanceof ToolResponseMessage results) {
			completeRound(results);
		}
		this.previousSize = history.size();
	}

	private void completeRound(ToolResponseMessage results) {
		if (this.context.appendToolRound(results)) {
			this.context.reportTurnProgress(ChatClientAgent.TOOL_ROUND);
		}
	}

	@Override
	public String getName() {
		return "agent-checkpoint";
	}

	@Override
	public int getOrder() {
		return DEFAULT_ORDER;
	}

}
