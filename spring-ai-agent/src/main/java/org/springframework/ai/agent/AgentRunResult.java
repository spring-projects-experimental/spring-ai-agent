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
 * The result of a run that completed, returned by {@link Agent#result(Object)},
 * {@link Agent#resumeResult(Object, RunIdentification, Object)} and
 * {@link AgentRun#result()}: its output, along with the conversation and the usage of the
 * run.
 * <p>
 * The result of an agent nested in another one, returned by
 * {@link Agent#nestedResult(Object, ExecutionContext, String, ExecutionContextPropagation)},
 * is made of the run identification it shares with its parent context, and of the
 * conversation and the usage of its nested context: depending on the
 * {@link ExecutionContextPropagation}, its messages thus include the ones it started
 * from, for instance a copy of the parent conversation.
 * <p>
 * The {@link #usage() usage} is the one of the whole run, kept in its checkpoints: the
 * result of a run resumed from a checkpoint covers what happened before it resumed too.
 * Model calls whose work was lost to a crash, after the last checkpoint, are not counted,
 * nor are the ones of a step interrupted before its checkpoint, since that step runs
 * again when the run resumes.
 * <p>
 * The messages added by the run alone are not part of the result, since they cannot be
 * told from the history of the conversation once the features compacted it: they are
 * published as
 * {@link org.springframework.ai.agent.conversation.ConversationEvent.MessageEvent events}
 * while the run progresses, see {@link AgentRun#messages()}.
 *
 * @author Sebastien Deleuze
 * @param <O> the agent output type
 * @param runId the identification of the run
 * @param output the output of the agent
 * @param messages the messages of the main conversation of the run once it completed,
 * including the ones restored at its start, for instance by the session feature, and as
 * compacted by the features, if any
 * @param usage the usage of the model calls of the run, sub agents included
 */
public record AgentRunResult<O>(RunIdentification runId, O output, List<Message> messages, Usage usage) {

	public AgentRunResult {
		messages = List.copyOf(messages);
	}

	/**
	 * The result of a run completed on the given root or nested context, with the given
	 * output.
	 */
	static <O> AgentRunResult<O> of(ExecutionContext context, O output) {
		return new AgentRunResult<>(context.getRunId(), output, context.getConversation().getMessages(),
				context.getUsage());
	}

}
