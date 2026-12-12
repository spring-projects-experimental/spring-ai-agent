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

import org.springframework.util.Assert;
import org.springframework.util.ClassUtils;

/**
 * Typed key for a run-scoped {@link ExecutionContext#getAttribute(AttributeKey)
 * attribute}, such as a tenant, service, or execution limit.
 *
 * <p>
 * Attributes are inherited by nested contexts and can be overridden there. They are not
 * checkpointed and must be supplied again when a run resumes. Mutable execution state
 * belongs in {@link ExecutionContext#getStorage() storage}.
 *
 * <p>
 * Keys are compared by name and type and are typically declared as constants. Primitive
 * types are normalized to their wrapper classes to match the stored values.
 *
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 * @param <T> the type of the attribute value
 * @param name the name of the attribute
 * @param type the type of the attribute value
 * @see AbstractAgentBuilder#attribute(AttributeKey, java.util.function.Function)
 * @see ExecutionContext#setAttribute(AttributeKey, Object)
 */
public record AttributeKey<T>(String name, Class<T> type) {

	@SuppressWarnings("unchecked")
	public AttributeKey {
		Assert.hasText(name, "name must not be empty");
		Assert.notNull(type, "type must not be null");
		type = (Class<T>) ClassUtils.resolvePrimitiveIfNecessary(type);
	}

	/**
	 * Create a key with the given name and value type.
	 */
	public static <T> AttributeKey<T> of(String name, Class<T> type) {
		return new AttributeKey<>(name, type);
	}

}
