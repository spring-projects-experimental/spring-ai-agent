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

package org.springframework.ai.agent.conversation;

import java.util.List;

import org.springframework.ai.agent.AgentInterceptor;
import org.springframework.ai.agent.ExecutionContextPropagation;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.chat.messages.Message;

/**
 * An {@link AgentInterceptor} wrapping the updates of the main {@link Conversation} of a
 * run, for instance to persist or compact it, subgraphs included. The private
 * conversations of subagents are not intercepted, only the request and final answer a
 * {@link ExecutionContextPropagation#DELEGATED delegated} subagent appends to the main
 * conversation when it completes, see {@link ExecutionContextPropagation}.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
@FunctionalInterface
public interface ConversationInterceptor extends AgentInterceptor<ConversationInterceptor.Joinpoint> {

	/**
	 * Intercept an update of the conversation, which takes the messages the innermost
	 * {@link Joinpoint#proceed proceed} is given.
	 * @param jp the rest of the chain
	 * @param oldMessages the messages of the conversation before the update
	 * @param newMessages the messages of the conversation after the update
	 * @param runId the run identification
	 * @return the messages of the conversation after the update
	 */
	List<Message> aroundUpdate(Joinpoint jp, List<Message> oldMessages, List<Message> newMessages,
			RunIdentification runId);

	@Override
	default Joinpoint wrap(Joinpoint next) {
		return (oldMessages, newMessages, runId) -> aroundUpdate(next, oldMessages, newMessages, runId);
	}

	/**
	 * The rest of the chain of an update of the conversation.
	 */
	@FunctionalInterface
	interface Joinpoint {

		List<Message> proceed(List<Message> oldMessages, List<Message> newMessages, RunIdentification runId);

	}

}
