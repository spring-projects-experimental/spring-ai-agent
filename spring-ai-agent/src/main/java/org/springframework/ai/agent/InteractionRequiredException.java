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
 * Thrown when the agent interrupts its run to give control back to the caller, typically
 * for a human-in-the-loop interaction.
 * <p>
 * An interruption is not a failure, so it is not a {@link RunException}: a caller
 * retrying failed runs does not catch it.
 * <p>
 * The {@link #getPayload() payload} describes what the agent expects, and the caller
 * provides the corresponding value when
 * {@link Agent#resumeResult(Object, RunIdentification, Object) resuming} the run.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 */
public class InteractionRequiredException extends RuntimeException {

	private final RunIdentification runId;

	private final Object payload;

	private final String path;

	/**
	 * Create an exception interrupting the given run.
	 * @param payload the payload describing what is expected to resume
	 * @param runId the identification of the interrupted run
	 * @param fullPath the full path of the element that triggered the interruption, like
	 * a node of a graph, see {@link #getPath()}
	 */
	public InteractionRequiredException(Object payload, RunIdentification runId, String fullPath) {
		this.runId = runId;
		this.payload = payload;
		this.path = fullPath;
	}

	/**
	 * The identification of the interrupted run, to
	 * {@link Agent#resumeResult(Object, RunIdentification, Object) resume} it with.
	 */
	public RunIdentification getRunId() {
		return this.runId;
	}

	/**
	 * The payload describing what is expected to resume.
	 */
	public Object getPayload() {
		return this.payload;
	}

	/**
	 * The full path of the element that triggered the interruption.
	 */
	public String getPath() {
		return this.path;
	}

}
