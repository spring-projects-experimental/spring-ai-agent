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

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

import org.jspecify.annotations.Nullable;
import tools.jackson.databind.JsonNode;

import org.springframework.ai.agent.ResumeState;
import org.springframework.ai.agent.RunIdentification;

/**
 * A {@link Checkpointer} that keeps the latest snapshot and the input of each run in
 * memory, until they are {@link #delete(RunIdentification) deleted}.
 * <p>
 * Its snapshots do not survive a JVM restart, so it is meant for tests, not for
 * production.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 */
public class InMemoryCheckpointer implements Checkpointer {

	private final Map<RunIdentification, ResumeState> snapshots = new ConcurrentHashMap<>();

	private final Map<RunIdentification, JsonNode> inputs = new ConcurrentHashMap<>();

	@Override
	public void save(RunIdentification runId, ResumeState snapshot) {
		this.snapshots.put(runId, snapshot);
	}

	@Override
	public @Nullable ResumeState getLatestSnapshot(RunIdentification runId) {
		return this.snapshots.get(runId);
	}

	@Override
	public void saveInput(RunIdentification runId, JsonNode input) {
		this.inputs.put(runId, input);
	}

	@Override
	public @Nullable JsonNode getInput(RunIdentification runId) {
		return this.inputs.get(runId);
	}

	@Override
	public void delete(RunIdentification runId) {
		this.snapshots.remove(runId);
		this.inputs.remove(runId);
	}

}
