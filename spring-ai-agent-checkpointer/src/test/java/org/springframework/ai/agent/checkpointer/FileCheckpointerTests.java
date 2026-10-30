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

package org.springframework.ai.agent.checkpointer;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import org.springframework.ai.agent.ResumeState;
import org.springframework.ai.agent.RunIdentification;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * @author Sebastien Deleuze
 */
class FileCheckpointerTests {

	@Test
	void returnsTheLatestSnapshot(@TempDir Path dir) {
		FileCheckpointer checkpointer = new FileCheckpointer(dir.toFile());
		RunIdentification runId = RunIdentification.random();

		checkpointer.save(runId, snapshot("first"));
		checkpointer.save(runId, snapshot("second"));

		assertThat(checkpointer.getLatestSnapshot(runId)).extracting(ResumeState::getName).isEqualTo("second");
	}

	@Test
	void lookupDoesNotCreateAFile(@TempDir Path dir) throws IOException {
		FileCheckpointer checkpointer = new FileCheckpointer(dir.toFile());

		assertThat(checkpointer.getLatestSnapshot(RunIdentification.random())).isNull();
		assertThat(filesIn(dir)).isEmpty();
	}

	@Test
	void idsDoNotSelectAPathOutsideOfTheDirectory(@TempDir Path dir) throws IOException {
		Path checkpoints = Files.createDirectory(dir.resolve("checkpoints"));
		FileCheckpointer checkpointer = new FileCheckpointer(checkpoints.toFile());
		RunIdentification runId = new RunIdentification("../../escaped", "../escaped");

		checkpointer.save(runId, snapshot("step"));

		assertThat(filesIn(dir)).containsExactly(checkpoints);
		assertThat(filesIn(checkpoints)).singleElement()
			.satisfies(file -> assertThat(file.getFileName().toString()).matches("[0-9a-f]{64}-[0-9a-f]{64}\\.json"));
		assertThat(checkpointer.getLatestSnapshot(runId)).extracting(ResumeState::getName).isEqualTo("step");
	}

	@Test
	void runsDoNotShareAFile(@TempDir Path dir) {
		FileCheckpointer checkpointer = new FileCheckpointer(dir.toFile());

		checkpointer.save(new RunIdentification("a-b", "c"), snapshot("first"));

		assertThat(checkpointer.getLatestSnapshot(new RunIdentification("a", "b-c"))).isNull();
	}

	@Test
	void leavesNoTemporaryFile(@TempDir Path dir) throws IOException {
		FileCheckpointer checkpointer = new FileCheckpointer(dir.toFile());
		RunIdentification runId = RunIdentification.random();

		checkpointer.save(runId, snapshot("first"));
		checkpointer.save(runId, snapshot("second"));

		assertThat(filesIn(dir)).singleElement()
			.satisfies(file -> assertThat(file.getFileName().toString()).endsWith(".json"));
	}

	@Test
	void deletesTheSnapshotsOfARun(@TempDir Path dir) throws IOException {
		FileCheckpointer checkpointer = new FileCheckpointer(dir.toFile());
		RunIdentification runId = RunIdentification.random();
		RunIdentification otherRunId = RunIdentification.random();
		checkpointer.save(runId, snapshot("first"));
		checkpointer.save(otherRunId, snapshot("other"));

		checkpointer.delete(runId);
		checkpointer.delete(RunIdentification.random());

		assertThat(checkpointer.getLatestSnapshot(runId)).isNull();
		assertThat(checkpointer.getLatestSnapshot(otherRunId)).extracting(ResumeState::getName).isEqualTo("other");
		assertThat(filesIn(dir)).hasSize(1);
	}

	@Test
	void savesTheInputAlongWithTheSnapshots(@TempDir Path dir) {
		FileCheckpointer checkpointer = new FileCheckpointer(dir.toFile());
		RunIdentification runId = RunIdentification.random();
		JsonNode input = JsonMapper.builder().build().readTree("{\"city\":\"Paris\"}");

		checkpointer.save(runId, snapshot("first"));
		checkpointer.saveInput(runId, input);
		checkpointer.save(runId, snapshot("second"));

		assertThat(checkpointer.getInput(runId)).isEqualTo(input);
		assertThat(checkpointer.getLatestSnapshot(runId)).extracting(ResumeState::getName).isEqualTo("second");
		assertThat(new FileCheckpointer(dir.toFile()).getInput(runId)).isEqualTo(input);
	}

	@Test
	void returnsNoInputIfNoneWasSaved(@TempDir Path dir) throws IOException {
		FileCheckpointer checkpointer = new FileCheckpointer(dir.toFile());
		RunIdentification runId = RunIdentification.random();

		assertThat(checkpointer.getInput(runId)).isNull();
		checkpointer.save(runId, snapshot("first"));
		assertThat(checkpointer.getInput(runId)).isNull();
	}

	@Test
	void deletesTheInputOfARun(@TempDir Path dir) throws IOException {
		FileCheckpointer checkpointer = new FileCheckpointer(dir.toFile());
		RunIdentification runId = RunIdentification.random();
		checkpointer.saveInput(runId, JsonMapper.builder().build().readTree("\"hello\""));

		checkpointer.delete(runId);

		assertThat(checkpointer.getInput(runId)).isNull();
		assertThat(filesIn(dir)).isEmpty();
	}

	private static ResumeState snapshot(String name) {
		return ResumeState.forLeaf(name, List.of(), Map.of(), null);
	}

	private static List<Path> filesIn(Path dir) throws IOException {
		try (Stream<Path> files = Files.list(dir)) {
			return files.toList();
		}
	}

}
