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
 * Published when a step of the turn of an agent completes, reaching a point the turn can
 * be resumed from, like a completed tool round of a
 * {@link org.springframework.ai.agent.chatclient.ChatClientAgent}, once the
 * {@link TurnHook turn hooks} succeeded. The {@link ExecutionContext#getConversation()
 * conversation} and {@link ExecutionContext#getStorage() storage} of the context the
 * event is published from are enough to resume the turn, see {@link ResumeState}.
 * <p>
 * The name of the step describes what completed. It is not unique, a step executed
 * several times having the same name each time, and is not used to resume the turn.
 * <p>
 * Having no listener interface of its own, it is received by the {@link AgentListener}s
 * of its type.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 * @param path the path of the context of the agent running the turn
 * @param step the name of the completed step, like the name of a graph node or
 * {@link org.springframework.ai.agent.chatclient.ChatClientAgent#TOOL_ROUND}
 */
public record TurnProgressedEvent(String path, String step) implements AgentEvent {
}
