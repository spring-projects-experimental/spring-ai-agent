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

import java.io.File;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;

import org.jspecify.annotations.Nullable;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import org.springframework.ai.agent.ResumeState;
import org.springframework.ai.agent.RunIdentification;

/**
 * A {@link Checkpointer} that writes {@link ResumeState}s, along with the input of the
 * interrupted runs, as JSON to files in a local directory, one file per run named
 * {@code <sha256(sessionId)>-<sha256(runId)>.json}, so that the ids, which can come from
 * a client, never select a path outside of the directory, and two runs never share a
 * file.
 * <p>
 * Each {@link #save(RunIdentification, ResumeState) save} and
 * {@link #saveInput(RunIdentification, JsonNode) input save} writes a temporary file then
 * moves it over the previous one, so a crash during a save leaves the previous content
 * intact. Saves of the same run are not synchronized, since the attempts of a run are
 * expected to be sequential.
 * <p>
 * The whole file is re-read and re-parsed on each save, and the file of a run is only
 * {@link #delete(RunIdentification) deleted} once it completes, so it is not meant for
 * production use as-is, at least not without an external way of cleaning the files of
 * runs never completed.
 *
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 */
public class FileCheckpointer implements Checkpointer {

	private final Path checkpointDir;

	private final JsonMapper jsonMapper = JsonMapper.builder().build();

	public FileCheckpointer(File checkpointDir) {
		this.checkpointDir = checkpointDir.toPath();
		try {
			Files.createDirectories(this.checkpointDir);
		}
		catch (IOException ex) {
			throw new UncheckedIOException(ex);
		}
	}

	@Override
	public void save(RunIdentification runId, ResumeState snapshot) {
		Path file = fileForRunId(runId);
		Checkpoint checkpoint = read(file);
		List<ResumeState> snapshots = new ArrayList<>(checkpoint.snapshots());
		snapshots.add(snapshot);
		write(file, new Checkpoint(checkpoint.input(), snapshots));
	}

	@Override
	public void saveInput(RunIdentification runId, JsonNode input) {
		Path file = fileForRunId(runId);
		write(file, new Checkpoint(input, read(file).snapshots()));
	}

	@Override
	public @Nullable ResumeState getLatestSnapshot(RunIdentification runId) {
		List<ResumeState> snapshots = read(fileForRunId(runId)).snapshots();
		return snapshots.isEmpty() ? null : snapshots.get(snapshots.size() - 1);
	}

	@Override
	public @Nullable JsonNode getInput(RunIdentification runId) {
		JsonNode input = read(fileForRunId(runId)).input();
		// A JSON null is read as a NullNode
		return (input == null || input.isNull()) ? null : input;
	}

	@Override
	public void delete(RunIdentification runId) {
		try {
			Files.deleteIfExists(fileForRunId(runId));
		}
		catch (IOException ex) {
			throw new UncheckedIOException(ex);
		}
	}

	private Path fileForRunId(RunIdentification runId) {
		return this.checkpointDir.resolve(sha256(runId.sessionId()) + "-" + sha256(runId.runId()) + ".json");
	}

	private Checkpoint read(Path file) {
		if (!Files.exists(file)) {
			return new Checkpoint(null, List.of());
		}
		return this.jsonMapper.readValue(file.toFile(), Checkpoint.class);
	}

	/**
	 * Write a temporary file then move it over the previous one, so that a crash during
	 * the write leaves the previous content intact.
	 */
	private void write(Path file, Checkpoint checkpoint) {
		byte[] json = this.jsonMapper.writeValueAsBytes(checkpoint);
		try {
			Path temp = Files.createTempFile(this.checkpointDir, file.getFileName().toString(), ".tmp");
			try {
				try (FileChannel channel = FileChannel.open(temp, StandardOpenOption.WRITE)) {
					channel.write(ByteBuffer.wrap(json));
					channel.force(true);
				}
				move(temp, file);
			}
			finally {
				Files.deleteIfExists(temp);
			}
		}
		catch (IOException ex) {
			throw new UncheckedIOException(ex);
		}
	}

	private static void move(Path source, Path target) throws IOException {
		try {
			Files.move(source, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
		}
		catch (AtomicMoveNotSupportedException ex) {
			Files.move(source, target, StandardCopyOption.REPLACE_EXISTING);
		}
	}

	private static String sha256(String value) {
		try {
			byte[] digest = MessageDigest.getInstance("SHA-256").digest(value.getBytes(StandardCharsets.UTF_8));
			return HexFormat.of().formatHex(digest);
		}
		catch (NoSuchAlgorithmException ex) {
			throw new IllegalStateException(ex);
		}
	}

	/**
	 * The content of the file of a run: the input of the run if it was interrupted, and
	 * its snapshots.
	 */
	private record Checkpoint(@Nullable JsonNode input, List<ResumeState> snapshots) {

	}

}
