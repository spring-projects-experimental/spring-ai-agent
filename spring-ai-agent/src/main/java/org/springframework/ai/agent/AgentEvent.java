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

import org.springframework.ai.agent.conversation.ConversationEvent;

/**
 * Event published during an agent invocation.
 *
 * <p>
 * Events identify their source through {@link #path()} and are delivered to matching
 * {@link AgentListener listeners}. Custom event types may implement this interface.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 * @see ExecutionPipeline#publish(AgentEvent)
 * @see AgentRun#events()
 * @see RunEvent
 * @see AgentLifecycleEvent
 * @see ConversationEvent
 */
public interface AgentEvent {

	/**
	 * Return the {@link ExecutionContext#getPath() path} of the context the event is
	 * published on: empty for the root context of the top-level agent, and made of the
	 * names of the nested contexts for its subgraphs and subagents, e.g.
	 * {@code research/}.
	 * @see ExecutionContext#getPath()
	 */
	String path();

}
