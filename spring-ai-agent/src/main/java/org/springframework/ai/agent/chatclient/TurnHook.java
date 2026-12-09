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

import org.springframework.ai.agent.AgentHook;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.ResumeState;
import org.springframework.ai.agent.RunException;

/**
 * Hook for checkpointing a turn of an agent at the points it can be resumed from.
 *
 * <p>
 * Invoked at any nesting level when the turn reaches such a point, after the conversation
 * and the storage are updated and before {@link TurnProgressedEvent} is published. Hook
 * failures prevent publication; {@link InteractionRequiredException} is wrapped in
 * {@link RunException}.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
@FunctionalInterface
public interface TurnHook extends AgentHook {

	/**
	 * Called when a turn progresses.
	 * @param step the name of the {@link ResumeState#getName() step} to resume, appended
	 * to the path of the context
	 * @param context the context of the agent running the step, whose
	 * {@link ExecutionContext#getConversation() conversation} and
	 * {@link ExecutionContext#getStorage() storage} are enough to resume the turn
	 */
	void onTurnProgress(String step, ExecutionContext context);

}
