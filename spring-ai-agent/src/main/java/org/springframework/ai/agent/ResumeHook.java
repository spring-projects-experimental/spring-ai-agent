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

import org.jspecify.annotations.Nullable;
import tools.jackson.databind.JsonNode;

/**
 * An {@link AgentHook} persisting the input of an interrupted run, so that the run can be
 * resumed with {@link Agent#resumeResult(RunIdentification, Object)} or
 * {@link AgentRun#resume(Object)} without the caller providing the input again.
 * <p>
 * Resuming a run requires exactly one resume hook, installed by a feature like
 * {@code CheckpointerFeature}, which also persists the state the run resumes from and
 * restores it in {@link RunHook#onRunStart}.
 * <p>
 * Like {@link RunHook run hooks}, resume hooks are used for the top-level agent of a run
 * only: the ones installed by the features of a sub agent are never invoked.
 *
 * @author Sebastien Deleuze
 */
public interface ResumeHook extends AgentHook {

	/**
	 * Called when the run is interrupted by an {@link InteractionRequiredException},
	 * before the {@link RunHook#onRunInterruption} hooks, see {@link RunLifecycle}. An
	 * exception thrown by this method fails the run.
	 * @param input the input of the interrupted run, serialized with
	 * {@link ExecutionContext#getJsonMapper()}
	 * @param context the root context of the run
	 */
	void saveInput(JsonNode input, ExecutionContext context);

	/**
	 * Return the serialized input of the interrupted run to resume.
	 * @param runId the identification of the run
	 * @return the serialized input, or {@code null} if there is nothing to resume,
	 * because the run was never interrupted or has completed since
	 */
	@Nullable JsonNode loadInput(RunIdentification runId);

}
