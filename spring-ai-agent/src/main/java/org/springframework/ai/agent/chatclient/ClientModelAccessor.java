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
import java.util.Map;

import io.spring.streamsource.Source;
import org.apache.commons.logging.Log;
import org.apache.commons.logging.LogFactory;
import org.jspecify.annotations.Nullable;
import reactor.core.publisher.Flux;

import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.model.ModelAccessor;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.ChatClientRequest;
import org.springframework.ai.chat.client.ChatClientResponse;
import org.springframework.ai.chat.client.advisor.ChatModelCallAdvisor;
import org.springframework.ai.chat.client.advisor.ChatModelStreamAdvisor;
import org.springframework.ai.chat.client.advisor.api.Advisor;
import org.springframework.ai.chat.client.advisor.api.BaseAdvisorChain;
import org.springframework.ai.chat.client.advisor.api.CallAdvisor;
import org.springframework.ai.chat.client.advisor.api.CallAdvisorChain;
import org.springframework.ai.chat.client.advisor.api.StreamAdvisor;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.frame.ChatModelFrame;
import org.springframework.ai.chat.model.frame.ChatModelFrames;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.streamsource.SourceAdapter;
import org.springframework.core.Ordered;
import org.springframework.util.Assert;

/**
 * {@link ModelAccessor} calling the model of a {@link ChatClient}. Since the client gives
 * no access to its model, it is called with the {@link ChatModelCallAdvisor} and
 * {@link ChatModelStreamAdvisor} ending the advisor chain of the client.
 * <p>
 * It gets them as the first advisor of each turn, since the chain copied by an advisor
 * calling it several times, like the tool loop, only has the call advisors. For the same
 * reason, it warns about the advisors of the client only implementing
 * {@link StreamAdvisor}, which do not apply since the client is never streamed.
 *
 * @author Sebastien Deleuze
 */
class ClientModelAccessor implements ModelAccessor, CallAdvisor {

	private static final Log logger = LogFactory.getLog(ClientModelAccessor.class);

	/**
	 * The advisors calling the model, set by the first turn, those of any turn calling
	 * the same model.
	 */
	private volatile @Nullable ModelAdvisors modelAdvisors;

	@Override
	public ChatClientResponse adviseCall(ChatClientRequest request, CallAdvisorChain chain) {
		if (this.modelAdvisors == null) {
			ModelAdvisors advisors = ModelAdvisors.from(chain);
			warnAboutStreamOnlyAdvisors(advisors.chain());
			this.modelAdvisors = advisors;
		}
		return chain.nextCall(request);
	}

	private static void warnAboutStreamOnlyAdvisors(BaseAdvisorChain chain) {
		List<String> names = chain.getStreamAdvisors()
			.stream()
			.filter(advisor -> !(advisor instanceof CallAdvisor) && !(advisor instanceof ChatModelStreamAdvisor))
			.map(Advisor::getName)
			.toList();
		if (!names.isEmpty()) {
			logger.warn("Advisors " + names + " only implement StreamAdvisor and are ignored: a ChatClientAgent "
					+ "always calls its ChatClient, even with model streaming. Implement CallAdvisor to apply them.");
		}
	}

	@Override
	public ChatResponse call(Prompt prompt, ExecutionContext context) {
		ModelAdvisors advisors = getModelAdvisors();
		ChatResponse response = advisors.call().adviseCall(toRequest(prompt), advisors.chain()).chatResponse();
		Assert.state(response != null, "The model call returned no ChatResponse");
		return response;
	}

	@Override
	public Source<ChatModelFrame> stream(Prompt prompt, ExecutionContext context) {
		ModelAdvisors advisors = getModelAdvisors();
		Flux<ChatResponse> chunks = advisors.stream()
			.adviseStream(toRequest(prompt), advisors.chain())
			.mapNotNull(ChatClientResponse::chatResponse);
		return SourceAdapter.toSource(ChatModelFrames.from(chunks));
	}

	private ModelAdvisors getModelAdvisors() {
		ModelAdvisors advisors = this.modelAdvisors;
		Assert.state(advisors != null, "The model of the ChatClient can only be called during a turn");
		return advisors;
	}

	/**
	 * Create a request without context, the prompt already having the structured output
	 * format instructions, if any.
	 */
	private static ChatClientRequest toRequest(Prompt prompt) {
		return new ChatClientRequest(prompt, Map.of());
	}

	@Override
	public String getName() {
		return "agent-model-access";
	}

	@Override
	public int getOrder() {
		return Ordered.HIGHEST_PRECEDENCE;
	}

	/**
	 * The advisors ending a chain, which call the model without using the chain.
	 */
	private record ModelAdvisors(ChatModelCallAdvisor call, ChatModelStreamAdvisor stream, BaseAdvisorChain chain) {

		static ModelAdvisors from(CallAdvisorChain chain) {
			Assert.state(chain instanceof BaseAdvisorChain,
					() -> "Unsupported advisor chain: " + chain.getClass().getName());
			BaseAdvisorChain baseChain = (BaseAdvisorChain) chain;
			return new ModelAdvisors(last(baseChain.getCallAdvisors(), ChatModelCallAdvisor.class),
					last(baseChain.getStreamAdvisors(), ChatModelStreamAdvisor.class), baseChain);
		}

		/**
		 * Find the last advisor of the given type, not always the last one of the chain:
		 * the advisors of the client with the same order are sorted after it, and never
		 * called.
		 */
		private static <T> T last(List<?> advisors, Class<T> type) {
			Object last = advisors.stream().filter(type::isInstance).reduce((first, second) -> second).orElse(null);
			Assert.state(last != null, () -> "The advisor chain has no " + type.getSimpleName());
			return type.cast(last);
		}

	}

}
