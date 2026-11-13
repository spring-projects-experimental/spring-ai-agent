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
 * Graph based {@link org.springframework.ai.agent.Agent agents}.
 * <p>
 * {@link org.springframework.ai.agent.graph.GraphAgent} has no model and orchestrates
 * plain nodes, subgraphs and subagents, on a plain
 * {@link org.springframework.ai.agent.ExecutionContext}.
 * {@link org.springframework.ai.agent.graph.ModelGraphAgent} has a model and tools, which
 * its nodes call through a {@link org.springframework.ai.agent.ModelExecutionContext}.
 * Node actions choose the context type they need, and building an agent from a graph with
 * nodes needing a context the agent does not provide fails.
 */
@NullMarked
package org.springframework.ai.agent.graph;

import org.jspecify.annotations.NullMarked;
