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

import java.util.List;

import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.metadata.Usage;

/**
 * Result of a completed agent invocation, including its conversation and model usage.
 *
 * <p>
 * Messages contain the final conversation, including restored history and any compaction.
 * Use {@link AgentRun#messages()} for messages emitted during execution. For a nested
 * invocation, the conversation is derived according to
 * {@link ExecutionContextPropagation}.
 *
 * <p>
 * Usage covers this invocation and its subagents, including work restored from
 * checkpoints. Work lost after the last checkpoint is not counted when the run resumes.
 *
 * @author Sebastien Deleuze
 * @param <O> the agent output type
 * @param runId the identification of the run
 * @param output the output of the agent
 * @param messages the final conversation of this invocation
 * @param usage the cumulative model usage of this invocation and its subagents
 * @see Agent#result(Object)
 * @see AgentRun#result()
 */
public record AgentRunResult<O>(RunIdentification runId, O output, List<Message> messages, Usage usage) {

	public AgentRunResult {
		messages = List.copyOf(messages);
	}

	/**
	 * Create a result from the given context and output.
	 */
	static <O> AgentRunResult<O> of(ExecutionContext context, O output) {
		return new AgentRunResult<>(context.getRunId(), output, context.getConversation().getMessages(),
				context.getUsage());
	}

}
