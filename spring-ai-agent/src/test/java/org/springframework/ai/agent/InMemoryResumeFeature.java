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

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

import org.jspecify.annotations.Nullable;
import tools.jackson.databind.JsonNode;

/**
 * A minimal {@link Feature} with a {@link ResumeHook}, keeping the input of the
 * interrupted runs in memory until they complete, to resume them in tests that cannot
 * depend on {@code CheckpointerFeature}.
 *
 * @author Sebastien Deleuze
 */
public class InMemoryResumeFeature implements Feature, ResumeHook, RunHook {

	private final Map<RunIdentification, JsonNode> inputs = new ConcurrentHashMap<>();

	@Override
	public void install(ExecutionPipeline.Builder pipeline) {
		pipeline.installHook(this);
	}

	@Override
	public void saveInput(JsonNode input, ExecutionContext context) {
		this.inputs.put(context.getRunId(), input);
	}

	@Override
	public @Nullable JsonNode loadInput(RunIdentification runId) {
		return this.inputs.get(runId);
	}

	@Override
	public void onRunCompletion(Object output, ExecutionContext context) {
		this.inputs.remove(context.getRunId());
	}

}
