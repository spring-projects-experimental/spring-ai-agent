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
 * Identification of a conversation session and a run within it.
 *
 * <p>
 * Use {@link #forSession(String)} to start a new run in an existing session. Reuse the
 * same identification to retry a failed run or resume an interrupted one. Session
 * persistence and checkpoint recovery require the corresponding features.
 *
 * <p>
 * {@link #random()} starts a new session and run. The generated identification is
 * available from {@link AgentRunResult#runId()}, {@link AgentRun#getRunId()}, or
 * {@link RunException#getRunId()}.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 * @param sessionId correlates the successive runs of a conversation, across
 * {@link Agent#result(Object, RunIdentification) invocations}
 * @param runId correlates the attempts of a single run, interrupted by a failure or a
 * human-in-the-loop pause, until it completes
 * @see Agent#result(Object, RunIdentification)
 * @see Agent#resumeResult(RunIdentification, Object)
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
