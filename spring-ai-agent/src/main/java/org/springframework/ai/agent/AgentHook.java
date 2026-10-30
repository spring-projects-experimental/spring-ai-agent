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
 * A hook participating in a run at its execution boundaries, installed by a
 * {@link Feature} with {@link ExecutionPipeline.Builder#installHook(AgentHook)}. Each
 * boundary has its own hook interface:
 * <ul>
 * <li>{@link RunHook}: the lifecycle of the run, for the top-level agent only;</li>
 * <li>{@link ResumeHook}: the persistence of the input of an interrupted run, to resume
 * it, for the top-level agent only;</li>
 * <li>{@link AgentLifecycleHook}: the lifecycle of every agent invocation, top-level and
 * nested;</li>
 * <li>{@link org.springframework.ai.agent.chatclient.TurnHook TurnHook}: the rounds of
 * the tool loop of a {@link org.springframework.ai.agent.chatclient.ChatClientAgent
 * ChatClientAgent}.</li>
 * </ul>
 * <p>
 * Hooks run inline, on the thread of the agent, with the {@link ExecutionContext}, which
 * they can read and change, like setting an attribute or restoring a resume state, except
 * that the hooks of the later rounds of a
 * {@link org.springframework.ai.agent.chatclient.ChatClientAgent ChatClientAgent} run on
 * Reactor threads when streaming, without the {@code ThreadLocal}s of the agent thread.
 * They are invoked in the order they were installed, the ones of the outer agents before
 * the ones of a sub agent. An exception thrown by a hook propagates as a failure, even an
 * {@link InteractionRequiredException}: a hook cannot interrupt the run.
 * <p>
 * Unlike an {@link AgentInterceptor}, a hook does not wrap an operation, so it cannot
 * retry or skip anything. A single object can implement several hook interfaces: it is
 * installed once and invoked at each boundary it implements.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
public interface AgentHook {

}
