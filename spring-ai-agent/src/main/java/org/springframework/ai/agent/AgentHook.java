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
 * Callback at an agent execution boundary, with access to the {@link ExecutionContext}.
 *
 * <p>
 * Hooks run inline and may update the context. Exceptions fail the invocation; throwing
 * {@link InteractionRequiredException} from a hook does not interrupt it.
 *
 * <p>
 * A hook may implement several boundary interfaces and be installed once. Ordering is
 * defined by {@link ExecutionPipeline#invokeHooks(Class, java.util.function.Consumer)}.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 * @see RunHook
 * @see AgentLifecycleHook
 * @see TurnHook
 * @see AgentInterceptor
 * @see AgentListener
 */
public interface AgentHook {

}
