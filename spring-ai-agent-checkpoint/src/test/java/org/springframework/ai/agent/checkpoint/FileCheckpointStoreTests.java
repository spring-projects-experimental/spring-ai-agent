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

package org.springframework.ai.agent.checkpoint;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import tools.jackson.databind.node.NullNode;

import org.springframework.ai.agent.ResumeState;
import org.springframework.ai.agent.RunIdentification;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * @author Sebastien Deleuze
 */
class FileCheckpointStoreTests {

	@Test
	void returnsTheLatestSnapshot(@TempDir Path dir) {
		FileCheckpointStore checkpointStore = new FileCheckpointStore(dir.toFile());
		RunIdentification runId = RunIdentification.random();

		checkpointStore.save(runId, snapshot("first"));
		checkpointStore.save(runId, snapshot("second"));

		assertThat(checkpointStore.getLatestSnapshot(runId)).extracting(ResumeState::getName).isEqualTo("second");
	}

	@Test
	void lookupDoesNotCreateAFile(@TempDir Path dir) throws IOException {
		FileCheckpointStore checkpointStore = new FileCheckpointStore(dir.toFile());

		assertThat(checkpointStore.getLatestSnapshot(RunIdentification.random())).isNull();
		assertThat(filesIn(dir)).isEmpty();
	}

	@Test
	void idsDoNotSelectAPathOutsideOfTheDirectory(@TempDir Path dir) throws IOException {
		Path checkpoints = Files.createDirectory(dir.resolve("checkpoints"));
		FileCheckpointStore checkpointStore = new FileCheckpointStore(checkpoints.toFile());
		RunIdentification runId = new RunIdentification("../../escaped", "../escaped");

		checkpointStore.save(runId, snapshot("step"));

		assertThat(filesIn(dir)).containsExactly(checkpoints);
		assertThat(filesIn(checkpoints)).singleElement()
			.satisfies(file -> assertThat(file.getFileName().toString()).matches("[0-9a-f]{64}-[0-9a-f]{64}\\.json"));
		assertThat(checkpointStore.getLatestSnapshot(runId)).extracting(ResumeState::getName).isEqualTo("step");
	}

	@Test
	void runsDoNotShareAFile(@TempDir Path dir) {
		FileCheckpointStore checkpointStore = new FileCheckpointStore(dir.toFile());

		checkpointStore.save(new RunIdentification("a-b", "c"), snapshot("first"));

		assertThat(checkpointStore.getLatestSnapshot(new RunIdentification("a", "b-c"))).isNull();
	}

	@Test
	void leavesNoTemporaryFile(@TempDir Path dir) throws IOException {
		FileCheckpointStore checkpointStore = new FileCheckpointStore(dir.toFile());
		RunIdentification runId = RunIdentification.random();

		checkpointStore.save(runId, snapshot("first"));
		checkpointStore.save(runId, snapshot("second"));

		assertThat(filesIn(dir)).singleElement()
			.satisfies(file -> assertThat(file.getFileName().toString()).endsWith(".json"));
	}

	@Test
	void deletesTheSnapshotOfARun(@TempDir Path dir) throws IOException {
		FileCheckpointStore checkpointStore = new FileCheckpointStore(dir.toFile());
		RunIdentification runId = RunIdentification.random();
		RunIdentification otherRunId = RunIdentification.random();
		checkpointStore.save(runId, snapshot("first"));
		checkpointStore.save(otherRunId, snapshot("other"));

		checkpointStore.delete(runId);
		checkpointStore.delete(RunIdentification.random());

		assertThat(checkpointStore.getLatestSnapshot(runId)).isNull();
		assertThat(checkpointStore.getLatestSnapshot(otherRunId)).extracting(ResumeState::getName).isEqualTo("other");
		assertThat(filesIn(dir)).hasSize(1);
	}

	private static ResumeState snapshot(String name) {
		return ResumeState.forNonLeaf(name, List.of(), Map.of(), ResumeState.forLeaf(List.of(), Map.of(), null), null,
				NullNode.instance);
	}

	private static List<Path> filesIn(Path dir) throws IOException {
		try (Stream<Path> files = Files.list(dir)) {
			return files.toList();
		}
	}

}
