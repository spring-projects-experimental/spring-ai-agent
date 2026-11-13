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

import org.springframework.ai.agent.AgentLifecycleEvent.AgentCompletedEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentFailedEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentInterruptedEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentResumedEvent;
import org.springframework.ai.agent.AgentLifecycleEvent.AgentStartedEvent;

/**
 * An {@link AgentListener} notified of the {@link AgentLifecycleEvent lifecycle events}
 * of every agent invocation, the top-level agent and subagents. A listener only handling
 * subagents checks that the {@link AgentEvent#path() path} of the event is not empty, the
 * one of the top-level agent.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
public interface AgentLifecycleListener extends AgentListener<AgentLifecycleEvent> {

	@Override
	default Class<AgentLifecycleEvent> eventType() {
		return AgentLifecycleEvent.class;
	}

	/**
	 * Dispatch the event to the method of this listener handling it.
	 */
	@Override
	default void onEvent(AgentLifecycleEvent event) {
		if (event instanceof AgentStartedEvent started) {
			onAgentStarted(started);
		}
		else if (event instanceof AgentResumedEvent resumed) {
			onAgentResumed(resumed);
		}
		else if (event instanceof AgentCompletedEvent completed) {
			onAgentCompleted(completed);
		}
		else if (event instanceof AgentFailedEvent failed) {
			onAgentFailed(failed);
		}
		else if (event instanceof AgentInterruptedEvent interrupted) {
			onAgentInterrupted(interrupted);
		}
	}

	/**
	 * Called when an agent starts with an input.
	 * @param event the event
	 */
	default void onAgentStarted(AgentStartedEvent event) {
	}

	/**
	 * Called when an agent resumes from a resume state, without input.
	 * @param event the event
	 */
	default void onAgentResumed(AgentResumedEvent event) {
	}

	/**
	 * Called when an agent completes.
	 * @param event the event
	 */
	default void onAgentCompleted(AgentCompletedEvent event) {
	}

	/**
	 * Called when an agent fails.
	 * @param event the event
	 */
	default void onAgentFailed(AgentFailedEvent event) {
	}

	/**
	 * Called when an agent is interrupted by an {@link InteractionRequiredException}.
	 * @param event the event
	 */
	default void onAgentInterrupted(AgentInterruptedEvent event) {
	}

}
