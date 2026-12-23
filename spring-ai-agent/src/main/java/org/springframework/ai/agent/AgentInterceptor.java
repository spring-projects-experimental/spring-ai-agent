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
 * Interceptor for an agent operation, such as a model call, tool call, or graph node.
 *
 * <p>
 * Implementations can change arguments and results, or proceed zero or more times.
 * {@link #wrap(Object)} connects the interceptor to the next operation in the chain.
 * Ordering is defined by {@link ExecutionPipeline#intercept(Class, Object)}.
 *
 * <p>
 * Interceptors run inline and propagate exceptions to the caller.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 * @param <J> the joinpoint type of the intercepted operation
 * @see ExecutionPipeline#intercept(Class, Object)
 * @see org.springframework.ai.agent.model.ModelCallInterceptor
 * @see org.springframework.ai.agent.tools.ToolCallInterceptor
 * @see org.springframework.ai.agent.graph.NodeInterceptor
 * @see org.springframework.ai.agent.conversation.ConversationInterceptor
 */
public interface AgentInterceptor<J> {

	/**
	 * Wrap the rest of the chain with this interceptor.
	 * @param next the rest of the chain
	 * @return a joinpoint calling this interceptor, which proceeds with {@code next}
	 */
	J wrap(J next);

}
