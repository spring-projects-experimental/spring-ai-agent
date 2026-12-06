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

package org.springframework.ai.agent.session;

import org.springframework.ai.session.EventType;

/**
 * The session events an agent run writes next to its messages, and the keys of their
 * payloads. The status of a run is not among them: it is the turn status of the session,
 * which the turn service keeps.
 *
 * @author Christian Tzolov
 * @see SessionCheckpointFeature
 */
public final class AgentEventTypes {

	/**
	 * A completed step of a run: the state to resume after it. Written in one append with
	 * the messages of the step.
	 */
	public static final EventType CHECKPOINT = EventType.of("AGENT.CHECKPOINT");

	/**
	 * The record of an attempt of a run: its run id and its attempt series, and what went
	 * wrong when the attempt failed. Written with the status event that starts or ends
	 * the attempt.
	 */
	public static final EventType RUN = EventType.of("AGENT.RUN");

	/**
	 * Payload key of both events: the run id.
	 */
	public static final String PAYLOAD_RUN_ID = "runId";

	/**
	 * Payload key of both events: the id of the attempt series, which is the attempts of
	 * a run that go on with the same work. It is the id of the status event that started
	 * the first of them.
	 */
	public static final String PAYLOAD_ATTEMPT_SERIES_ID = "attemptSeriesId";

	/**
	 * Payload key of a checkpoint event: the resume state, as plain JSON values.
	 */
	public static final String PAYLOAD_STATE = "state";

	/**
	 * Payload key of a run event: why the attempt ended, when it did not complete.
	 */
	public static final String PAYLOAD_ERROR = "error";

	/**
	 * The kind of the question a run parks its session on when a node or a tool needs a
	 * person. Its payload holds {@link #QUESTION_PATH} and {@link #QUESTION_PAYLOAD}.
	 */
	public static final String QUESTION_KIND = "agentInteraction";

	/**
	 * Key in the payload of a question: the path of the point that asked.
	 */
	public static final String QUESTION_PATH = "path";

	/**
	 * Key in the payload of a question: what the run asks, as plain JSON values.
	 */
	public static final String QUESTION_PAYLOAD = "payload";

	/**
	 * Metadata key of a message event: the run that wrote the message.
	 */
	public static final String METADATA_RUN_ID = "agentRunId";

	private AgentEventTypes() {
	}

}
