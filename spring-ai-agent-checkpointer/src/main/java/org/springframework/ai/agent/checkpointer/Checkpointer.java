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

package org.springframework.ai.agent.checkpointer;

import org.jspecify.annotations.Nullable;
import tools.jackson.databind.JsonNode;

import org.springframework.ai.agent.ResumeState;
import org.springframework.ai.agent.RunIdentification;

/**
 * Store and retrieve the {@link ResumeState} snapshots of agent runs, and the input of
 * the interrupted ones, see {@link CheckpointerFeature}.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 */
public interface Checkpointer {

	/**
	 * Save a (possibly hierarchical) {@link ResumeState} pertaining to a given
	 * {@link RunIdentification#runId()}.
	 * <p>
	 * Implementations may also persist the {@link RunIdentification#sessionId()}, but the
	 * key used for persistence must be based on the {@link RunIdentification#runId()}.
	 */
	void save(RunIdentification runId, ResumeState snapshot);

	/**
	 * Retrieve the latest {@link ResumeState} available for a given
	 * {@link RunIdentification#runId()}, or {@code null} if no such state exists yet.
	 */
	@Nullable ResumeState getLatestSnapshot(RunIdentification runId);

	/**
	 * Save the serialized input of an interrupted run, for a given
	 * {@link RunIdentification#runId()}, replacing the previous one if any.
	 */
	void saveInput(RunIdentification runId, JsonNode input);

	/**
	 * Retrieve the serialized input saved for a given {@link RunIdentification#runId()},
	 * or {@code null} if none was saved.
	 */
	@Nullable JsonNode getInput(RunIdentification runId);

	/**
	 * Delete the snapshots and the input of a given {@link RunIdentification#runId()}, if
	 * any, for example once the run completed, so that running it again starts from
	 * scratch.
	 */
	void delete(RunIdentification runId);

}
