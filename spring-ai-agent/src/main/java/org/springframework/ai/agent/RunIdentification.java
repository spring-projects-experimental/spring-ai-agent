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

import java.util.UUID;

/**
 * The identification of an agent run, see {@link Agent} for how its components are used.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 * @param sessionId correlates the successive runs of a conversation, across
 * {@link Agent#result(Object, RunIdentification) invocations}
 * @param runId correlates the attempts of a single run, interrupted by a failure or a
 * human-in-the-loop pause, until it completes
 */
public record RunIdentification(String sessionId, String runId) {

	/**
	 * Create an identification with a random {@code sessionId} and {@code runId}.
	 */
	public static RunIdentification random() {
		return new RunIdentification(UUID.randomUUID().toString(), UUID.randomUUID().toString());
	}

	/**
	 * Create an identification with the given {@code sessionId} and a random
	 * {@code runId}, to start a new run in an existing conversation.
	 */
	public static RunIdentification forSession(String sessionId) {
		return new RunIdentification(sessionId, UUID.randomUUID().toString());
	}

}
