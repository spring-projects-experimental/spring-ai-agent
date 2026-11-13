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

/**
 * Core API of Spring AI Agent: the {@link org.springframework.ai.agent.Agent agents},
 * their {@link org.springframework.ai.agent.ExecutionContext execution contexts}, how the
 * context of a subagent derives from its parent with an
 * {@link org.springframework.ai.agent.ExecutionContextPropagation}, the
 * {@link org.springframework.ai.agent.AttributeKey attributes} of a run, and the
 * {@link org.springframework.ai.agent.Feature features} installing hooks, listeners and
 * interceptors into its {@link org.springframework.ai.agent.ExecutionPipeline}.
 */
@NullMarked
package org.springframework.ai.agent;

import org.jspecify.annotations.NullMarked;
