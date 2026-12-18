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

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.NoSuchElementException;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

import org.junit.jupiter.api.Test;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import org.springframework.ai.agent.serialization.SerializableStorage.Key;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.core.ParameterizedTypeReference;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

/**
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 */
class SerializableStorageTests {

	private static final Key<String> GREETING = Key.of("greeting", String.class);

	private static final Key<Person> PERSON = Key.of("person", Person.class);

	private static final Key<List<Person>> PEOPLE = Key.of("people", new ParameterizedTypeReference<>() {
	});

	private final JsonMapper jsonMapper = JsonMapper.builder().build();

	private final SerializableStorage storage = new SerializableStorage(this.jsonMapper);

	// ---------------------------------------------------------------- basic operations

	@Test
	void setThenGetReturnsValue() {
		this.storage.set(GREETING, "hello");
		assertThat(this.storage.get(GREETING)).isEqualTo("hello");
		assertThat(this.storage.getOrNull(GREETING)).isEqualTo("hello");
	}

	@Test
	void setReplacesPreviousValue() {
		this.storage.set(GREETING, "hello");
		this.storage.set(GREETING, "bonjour");
		assertThat(this.storage.get(GREETING)).isEqualTo("bonjour");
	}

	@Test
	void getOrNullReturnsNullWhenMissing() {
		assertThat(this.storage.getOrNull(GREETING)).isNull();
	}

	@Test
	void getOrDefaultFallsBackOnlyWhenMissing() {
		assertThat(this.storage.getOrDefault(GREETING, "default")).isEqualTo("default");
		this.storage.set(GREETING, "hello");
		assertThat(this.storage.getOrDefault(GREETING, "default")).isEqualTo("hello");
	}

	@Test
	void getFailsWhenMissing() {
		assertThatExceptionOfType(NoSuchElementException.class).isThrownBy(() -> this.storage.get(GREETING))
			.withMessageContaining("greeting");
	}

	@Test
	void removeReturnsAndDeletesValue() {
		this.storage.set(GREETING, "hello");
		assertThat(this.storage.remove(GREETING)).isEqualTo("hello");
		assertThat(this.storage.getOrNull(GREETING)).isNull();
		assertThat(this.storage.toSerializedForm()).isEmpty();
	}

	@Test
	void removeReturnsNullWhenMissing() {
		assertThat(this.storage.remove(GREETING)).isNull();
	}

	@Test
	void keysAreEqualByNameOnly() {
		Key<String> asString = Key.of("k", String.class);
		Key<Integer> asInteger = Key.of("k", Integer.class);
		assertThat(asString).isEqualTo(asInteger).hasSameHashCodeAs(asInteger);
		assertThat(asString).isNotEqualTo(Key.of("other", String.class));
	}

	@Test
	void updateStartsFromDefaultWhenMissing() {
		Key<Integer> count = Key.of("count", Integer.class);

		assertThat(this.storage.update(count, 0, value -> value + 1)).isEqualTo(1);
		assertThat(this.storage.update(count, 0, value -> value + 1)).isEqualTo(2);
		assertThat(this.storage.get(count)).isEqualTo(2);
	}

	@Test
	void updateResolvesUnresolvedValue() {
		Key<Integer> count = Key.of("count", Integer.class);
		this.storage.restoreFrom(Map.of("count", this.jsonMapper.valueToTree(41)));

		assertThat(this.storage.update(count, 0, value -> value + 1)).isEqualTo(42);
	}

	@Test
	void updateLeavesStorageUnchangedWhenUpdaterFails() {
		this.storage.set(GREETING, "hello");

		assertThatThrownBy(() -> this.storage.update(GREETING, "", value -> {
			throw new IllegalStateException("boom");
		})).isInstanceOf(IllegalStateException.class).hasMessage("boom");
		assertThatThrownBy(() -> this.storage.update(GREETING, "", value -> null))
			.isInstanceOf(NullPointerException.class)
			.hasMessage("The updater of 'greeting' returned null");
		assertThat(this.storage.get(GREETING)).isEqualTo("hello");
	}

	@Test
	void updateRequiresADefaultValue() {
		assertThatThrownBy(() -> this.storage.update(GREETING, null, value -> value))
			.isInstanceOf(IllegalArgumentException.class)
			.hasMessage("defaultValue must not be null");
	}

	// ------------------------------------------------------------------- serialization

	@Test
	void emptyStorageSerializesToEmptyMap() {
		assertThat(this.storage.toSerializedForm()).isEmpty();
	}

	@Test
	void liveValuesAreSerializedToJson() {
		this.storage.set(GREETING, "hello");
		this.storage.set(PERSON, new Person("Ada", 36));

		Map<String, JsonNode> serialized = this.storage.toSerializedForm();

		assertThat(serialized).containsOnlyKeys("greeting", "person");
		assertThat(serialized.get("greeting").asString()).isEqualTo("hello");
		assertThat(serialized.get("person").get("name").asString()).isEqualTo("Ada");
		assertThat(serialized.get("person").get("age").asInt()).isEqualTo(36);
	}

	@Test
	void serializedFormIsASnapshot() {
		this.storage.set(GREETING, "hello");
		Map<String, JsonNode> serialized = this.storage.toSerializedForm();

		this.storage.set(PERSON, new Person("Ada", 36));
		serialized.clear();

		assertThat(this.storage.toSerializedForm()).containsOnlyKeys("greeting", "person");
	}

	@Test
	void roundTripRestoresValuesOfRightType() {
		this.storage.set(GREETING, "hello");
		this.storage.set(PERSON, new Person("Ada", 36));
		this.storage.set(PEOPLE, List.of(new Person("Bob", 1), new Person("Eve", 2)));
		Map<String, JsonNode> serialized = this.storage.toSerializedForm();

		SerializableStorage restored = new SerializableStorage(this.jsonMapper);
		restored.restoreFrom(serialized);

		assertThat(restored.get(GREETING)).isEqualTo("hello");
		assertThat(restored.get(PERSON)).isEqualTo(new Person("Ada", 36));
		// Generic type must be resurrected thanks to the ParameterizedTypeReference
		List<Person> people = restored.get(PEOPLE);
		assertThat(people).containsExactly(new Person("Bob", 1), new Person("Eve", 2));
	}

	@Test
	void roundTripRestoresPolymorphicElementsOfGenericValues() {
		JsonMapper messageMapper = JsonMapper.builder().addModule(new MessageModule()).build();
		Key<List<Message>> messages = Key.of("messages", new ParameterizedTypeReference<>() {
		});
		SerializableStorage storage = new SerializableStorage(messageMapper);
		storage.set(messages, List.of(new UserMessage("Weather in Paris?"), new AssistantMessage("Sunny")));

		SerializableStorage restored = new SerializableStorage(messageMapper);
		restored.restoreFrom(storage.toSerializedForm());

		assertThat(restored.get(messages)).containsExactly(new UserMessage("Weather in Paris?"),
				new AssistantMessage("Sunny"));
	}

	@Test
	void unresolvedValuesAreKeptInSerializedFormUntilRequested() {
		this.storage.restoreFrom(Map.of("person", this.jsonMapper.valueToTree(new Person("Ada", 36))));

		// never requested: still available verbatim
		assertThat(this.storage.toSerializedForm()).containsOnlyKeys("person");
	}

	@Test
	void unknownKeysSurviveRoundTripWithoutBeingResolved() {
		JsonNode mystery = this.jsonMapper.valueToTree(Map.of("whatever", 1));
		this.storage.restoreFrom(Map.of("mystery", mystery));
		this.storage.set(GREETING, "hello");

		Map<String, JsonNode> serialized = this.storage.toSerializedForm();

		assertThat(serialized).containsOnlyKeys("mystery", "greeting");
		assertThat(serialized.get("mystery")).isEqualTo(mystery);
	}

	@Test
	void resolvedValueIsPromotedAndNotDuplicated() {
		this.storage.restoreFrom(Map.of("person", this.jsonMapper.valueToTree(new Person("Ada", 36))));

		Person first = this.storage.get(PERSON);
		Person second = this.storage.get(PERSON);

		// Promoted to the live map: same instance, no new deserialization
		assertThat(second).isSameAs(first);
		assertThat(this.storage.toSerializedForm()).containsOnlyKeys("person");
	}

	@Test
	void promotedValueReflectsLaterSet() {
		this.storage.restoreFrom(Map.of("greeting", this.jsonMapper.valueToTree("hello")));
		this.storage.set(GREETING, "bonjour");

		assertThat(this.storage.get(GREETING)).isEqualTo("bonjour");
		assertThat(this.storage.toSerializedForm().get("greeting").asString()).isEqualTo("bonjour");
	}

	@Test
	void removeDropsUnresolvedValue() {
		this.storage.restoreFrom(Map.of("person", this.jsonMapper.valueToTree(new Person("Ada", 36))));

		assertThat(this.storage.remove(PERSON)).isEqualTo(new Person("Ada", 36));

		assertThat(this.storage.getOrNull(PERSON)).isNull();
		assertThat(this.storage.toSerializedForm()).isEmpty();
	}

	@Test
	void restoreFromReplacesEverything() {
		this.storage.set(GREETING, "hello");
		this.storage.restoreFrom(Map.of("person", this.jsonMapper.valueToTree(new Person("Ada", 36))));

		assertThat(this.storage.getOrNull(GREETING)).isNull();
		assertThat(this.storage.toSerializedForm()).containsOnlyKeys("person");
	}

	@Test
	void restoreFromDefensivelyCopiesInput() {
		Map<String, JsonNode> input = new java.util.HashMap<>();
		input.put("greeting", this.jsonMapper.valueToTree("hello"));
		this.storage.restoreFrom(input);

		input.clear();

		assertThat(this.storage.get(GREETING)).isEqualTo("hello");
	}

	@Test
	void restoreFromEmptyMapClearsStorage() {
		this.storage.set(GREETING, "hello");
		this.storage.restoreFrom(Map.of());
		assertThat(this.storage.getOrNull(GREETING)).isNull();
		assertThat(this.storage.toSerializedForm()).isEmpty();
	}

	@Test
	void incompatibleJsonFailsOnAccess() {
		this.storage.restoreFrom(Map.of("person", this.jsonMapper.valueToTree("not a person")));

		assertThatThrownBy(() -> this.storage.get(PERSON)).isInstanceOf(RuntimeException.class);
	}

	@Test
	void jsonNullIsTreatedAsMissing() {
		this.storage.restoreFrom(Map.of("person", this.jsonMapper.nullNode()));

		assertThat(this.storage.getOrNull(PERSON)).isNull();
		assertThat(this.storage.getOrDefault(PERSON, new Person("Default", 0))).isEqualTo(new Person("Default", 0));
	}

	// ------------------------------------------------------------ synchronized access

	@Test
	void operationsBlockWhileMonitorIsHeldByAnotherThread() throws Exception {
		this.storage.set(GREETING, "hello");
		ExecutorService executor = Executors.newCachedThreadPool();
		try {
			List<Future<?>> blocked = new ArrayList<>();
			synchronized (this.storage) {
				blocked.add(executor.submit(() -> this.storage.set(GREETING, "other")));
				blocked.add(executor.submit(() -> this.storage.getOrNull(GREETING)));
				blocked.add(executor.submit(() -> this.storage.getOrDefault(GREETING, "d")));
				blocked.add(executor.submit(() -> this.storage.get(GREETING)));
				blocked.add(executor.submit(() -> this.storage.remove(PERSON)));
				blocked.add(executor.submit(() -> this.storage.toSerializedForm()));
				blocked.add(executor.submit(
						() -> this.storage.restoreFrom(Map.of("greeting", this.jsonMapper.valueToTree("restored")))));

				for (Future<?> future : blocked) {
					assertThatExceptionOfType(TimeoutException.class)
						.isThrownBy(() -> future.get(100, TimeUnit.MILLISECONDS));
				}
			}
			// Once released, all of them complete
			for (Future<?> future : blocked) {
				future.get(5, TimeUnit.SECONDS);
			}
		}
		finally {
			executor.shutdownNow();
		}
	}

	@Test
	void concurrentSetsOfDistinctKeysAreAllRetained() throws Exception {
		int threads = 16;
		int perThread = 200;
		runConcurrently(threads, t -> {
			for (int i = 0; i < perThread; i++) {
				String name = "k-" + t + "-" + i;
				this.storage.set(Key.of(name, Integer.class), t * perThread + i);
			}
		});

		Map<String, JsonNode> serialized = this.storage.toSerializedForm();
		assertThat(serialized).hasSize(threads * perThread);
		assertThat(this.storage.get(Key.of("k-3-7", Integer.class))).isEqualTo(3 * perThread + 7);
	}

	@Test
	void concurrentUpdatesOfTheSameKeyAreNotLost() throws Exception {
		Key<Integer> count = Key.of("count", Integer.class);
		int threads = 16;
		int perThread = 200;
		runConcurrently(threads, t -> {
			for (int i = 0; i < perThread; i++) {
				this.storage.update(count, 0, value -> value + 1);
			}
		});

		assertThat(this.storage.get(count)).isEqualTo(threads * perThread);
	}

	@Test
	void concurrentFirstAccessOfUnresolvedValueIsConsistent() throws Exception {
		int threads = 16;
		this.storage.restoreFrom(Map.of("person", this.jsonMapper.valueToTree(new Person("Ada", 36))));
		List<Person> seen = java.util.Collections.synchronizedList(new ArrayList<>());

		runConcurrently(threads, t -> seen.add(this.storage.get(PERSON)));

		// Deserialized exactly once and shared by all threads
		assertThat(seen).hasSize(threads);
		assertThat(seen).allSatisfy(p -> assertThat(p).isSameAs(seen.get(0)));
		assertThat(this.storage.toSerializedForm()).containsOnlyKeys("person");
	}

	@Test
	void concurrentSerializationDuringWritesDoesNotFail() throws Exception {
		int threads = 8;
		runConcurrently(threads, t -> {
			for (int i = 0; i < 200; i++) {
				if (t % 2 == 0) {
					this.storage.set(Key.of("k-" + t + "-" + i, Integer.class), i);
				}
				else {
					// would throw ConcurrentModificationException if not synchronized
					this.storage.toSerializedForm();
				}
			}
		});

		assertThat(this.storage.toSerializedForm()).hasSize(4 * 200);
	}

	/**
	 * Run the body in {@code threads} threads released simultaneously, rethrowing the
	 * first failure.
	 */
	private static void runConcurrently(int threads, ThreadBody body) throws Exception {
		ExecutorService executor = Executors.newFixedThreadPool(threads);
		try {
			CountDownLatch ready = new CountDownLatch(threads);
			CountDownLatch go = new CountDownLatch(1);
			List<Future<?>> futures = new ArrayList<>();
			for (int t = 0; t < threads; t++) {
				int index = t;
				futures.add(executor.submit(() -> {
					ready.countDown();
					go.await();
					body.run(index);
					return null;
				}));
			}
			assertThat(ready.await(5, TimeUnit.SECONDS)).isTrue();
			go.countDown();
			for (Future<?> future : futures) {
				future.get(30, TimeUnit.SECONDS);
			}
		}
		finally {
			executor.shutdownNow();
		}
	}

	@FunctionalInterface
	private interface ThreadBody {

		void run(int threadIndex) throws Exception;

	}

	record Person(String name, int age) {
	}

}
