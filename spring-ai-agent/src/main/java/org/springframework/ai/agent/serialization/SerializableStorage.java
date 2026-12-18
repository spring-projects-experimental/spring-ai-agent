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

package org.springframework.ai.agent.serialization;

import java.util.HashMap;
import java.util.Map;
import java.util.NoSuchElementException;
import java.util.Objects;
import java.util.function.UnaryOperator;

import org.jspecify.annotations.Nullable;
import tools.jackson.databind.JavaType;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import org.springframework.core.ParameterizedTypeReference;
import org.springframework.util.Assert;

/**
 * A thread-safe storage of the data produced by a run, indexed by typed {@link Key keys},
 * see {@link org.springframework.ai.agent.ExecutionContext#getStorage()}.
 * <p>
 * Values are persisted with the checkpoints of the run, so they must be serializable to
 * JSON with the given {@link JsonMapper}, which is not enforced at compile time. Null
 * values are not permitted.
 * <p>
 * When restored from serialized form, values are deserialized lazily, on first access,
 * with the type captured by the key.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 */
public class SerializableStorage {

	/**
	 * The "live" map of objects, populated when a direct call to
	 * {@link #set(Key, Object)} is made.
	 */
	private final Map<Key<?>, Object> liveMap = new HashMap<>();

	/**
	 * The serialized view of data, maybe read from long term storage. The values of this
	 * map are JSON representations of data, whose type is unknown until a {@link Key} is
	 * used to retrieve it, which promotes it to the {@link #liveMap}. A value is never in
	 * both maps.
	 *
	 * @see #doGet(Key)
	 */
	private final Map<String, JsonNode> unresolvedMap = new HashMap<>();

	private final JsonMapper jsonMapper;

	/**
	 * Create an empty storage.
	 * @param jsonMapper the mapper serializing and deserializing the values
	 */
	public SerializableStorage(JsonMapper jsonMapper) {
		this.jsonMapper = jsonMapper;
	}

	/**
	 * Set a value in the storage, replacing any previous value.
	 */
	public synchronized <V> void set(Key<V> key, V value) {
		this.liveMap.put(key, value);
		this.unresolvedMap.remove(key.name());
	}

	/**
	 * Get the value associated with the given named key, or {@code null} if no such value
	 * exists.
	 */
	public synchronized <V> @Nullable V getOrNull(Key<V> key) {
		return doGet(key);
	}

	/**
	 * Get the value associated with the given named key, or the non-null
	 * {@code defaultValue} if no mapping exists.
	 */
	public synchronized <V> V getOrDefault(Key<V> key, V defaultValue) {
		V result = doGet(key);
		if (result == null) {
			return defaultValue;
		}
		return result;
	}

	/**
	 * Get the value associated with the given named key, or fail with a
	 * {@link NoSuchElementException} if no mapping exists.
	 */
	public synchronized <V> V get(Key<V> key) {
		V value = (V) this.getOrNull(key);
		if (value == null) {
			throw new NoSuchElementException("'%s' element not found".formatted(key.name()));
		}
		return value;
	}

	/**
	 * Atomically replace the value associated with the given key, or {@code defaultValue}
	 * if none, with the one returned by {@code updater}, and return it. The storage is
	 * left unchanged if {@code updater} throws.
	 */
	public synchronized <V> V update(Key<V> key, V defaultValue, UnaryOperator<V> updater) {
		Assert.notNull(defaultValue, "defaultValue must not be null");
		V value = Objects.requireNonNull(updater.apply(getOrDefault(key, defaultValue)),
				() -> "The updater of '%s' returned null".formatted(key.name()));
		set(key, value);
		return value;
	}

	/**
	 * Remove the mapping for the given key, returning its value, or {@code null} if none.
	 */
	public synchronized <V> @Nullable V remove(Key<V> key) {
		V value = this.getOrNull(key);
		this.liveMap.remove(key);
		return (V) value;
	}

	/**
	 * Return the JSON representation of all mappings, by key name.
	 */
	public synchronized Map<String, JsonNode> toSerializedForm() {
		Map<String, JsonNode> serializedForm = new HashMap<>();
		for (Map.Entry<Key<?>, Object> entry : this.liveMap.entrySet()) {
			serializedForm.put(entry.getKey().name(), serialize(entry.getKey(), entry.getValue()));
		}
		serializedForm.putAll(this.unresolvedMap);
		return serializedForm;
	}

	/**
	 * Serialize a value with its runtime type, specialized with the generic type of its
	 * key, so that the elements of a generic value, like a {@code List<Message>}, keep
	 * their polymorphic type ids, which type erasure would otherwise drop.
	 */
	private JsonNode serialize(Key<?> key, Object value) {
		JavaType type = this.jsonMapper.constructType(key.type.getType());
		if (!type.getRawClass().isInstance(value)) {
			return this.jsonMapper.valueToTree(value);
		}
		type = this.jsonMapper.getTypeFactory().constructSpecializedType(type, value.getClass());
		return this.jsonMapper.writerFor(type).valueToTree(value);
	}

	/**
	 * Replace the contents of this storage with the given serialized mappings.
	 */
	public synchronized void restoreFrom(Map<String, JsonNode> serializedForm) {
		this.liveMap.clear();
		this.unresolvedMap.clear();
		this.unresolvedMap.putAll(serializedForm);
	}

	/**
	 * Return the output present in the {@link #liveMap}, or fallback to the serialized
	 * state, now that we know which type to use.
	 */
	private <V> @Nullable V doGet(Key<V> key) {
		V value = (V) this.liveMap.get(key);
		if (value != null) {
			return value;
		}
		JsonNode json = this.unresolvedMap.get(key.name());
		if (json != null) {
			value = this.jsonMapper.treeToValue(json, this.jsonMapper.constructType(key.type.getType()));
			if (value != null) {
				this.liveMap.put(key, value);
				this.unresolvedMap.remove(key.name());
			}
		}
		return value;
	}

	/**
	 * A named key used to store and retrieve values from storage.
	 * <p>
	 * Equality is based on name alone, the captured type being used to deserialize a
	 * restored value.
	 *
	 * @param <T> the type of the value associated with this key
	 */
	public static final class Key<T> {

		private final String name;

		private final ParameterizedTypeReference<T> type;

		/**
		 * @param name the name of the key
		 * @param type used to capture and remember the type {@code T}
		 */
		public Key(String name, ParameterizedTypeReference<T> type) {
			this.name = name;
			this.type = type;
		}

		/**
		 * Create a key with the given name and value type.
		 */
		public static <T> Key<T> of(String name, Class<T> type) {
			return new Key<>(name, ParameterizedTypeReference.forType(type));
		}

		/**
		 * Create a key with the given name and generic value type.
		 */
		public static <T> Key<T> of(String name, ParameterizedTypeReference<T> type) {
			return new Key<>(name, type);
		}

		/**
		 * Return the name of the key, identifying it.
		 */
		public String name() {
			return this.name;
		}

		/**
		 * Return the type of the values associated with the key.
		 */
		public ParameterizedTypeReference<T> type() {
			return this.type;
		}

		@Override
		public boolean equals(@Nullable Object obj) {
			if (obj == this) {
				return true;
			}
			if (obj == null || obj.getClass() != this.getClass()) {
				return false;
			}
			var that = (Key<?>) obj;
			return Objects.equals(this.name, that.name);
		}

		@Override
		public int hashCode() {
			return Objects.hash(this.name);
		}

		@Override
		public String toString() {
			return "Key[" + this.name + "]";
		}

	}

}
