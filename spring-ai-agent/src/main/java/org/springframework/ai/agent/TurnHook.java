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

/**
 * Hook for checkpointing the turn of an agent at the end of each of its steps, the points
 * it can be resumed from, like a completed tool round of a
 * {@link org.springframework.ai.agent.chatclient.ChatClientAgent}.
 *
 * <p>
 * Invoked at any nesting level after the conversation and the storage are updated and
 * before {@link TurnProgressedEvent} is published. Hook failures prevent publication;
 * {@link InteractionRequiredException} is wrapped in {@link RunException}.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
@FunctionalInterface
public interface TurnHook extends AgentHook {

	/**
	 * Called when a step of a turn completes.
	 * @param step the name of the completed step, see {@link TurnProgressedEvent#step()}
	 * @param context the context of the agent running the turn, whose
	 * {@link ExecutionContext#getConversation() conversation} and
	 * {@link ExecutionContext#getStorage() storage} are enough to resume the turn
	 */
	void onTurnProgress(String step, ExecutionContext context);

}
