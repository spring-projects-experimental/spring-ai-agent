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

package org.springframework.ai.agent.a2a.client;

import java.net.URI;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Base64;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.function.BiConsumer;
import java.util.function.Consumer;
import java.util.function.Function;
import java.util.stream.Collectors;

import org.a2aproject.sdk.client.Client;
import org.a2aproject.sdk.client.ClientEvent;
import org.a2aproject.sdk.client.MessageEvent;
import org.a2aproject.sdk.client.TaskEvent;
import org.a2aproject.sdk.client.TaskUpdateEvent;
import org.a2aproject.sdk.client.transport.spi.interceptors.ClientCallContext;
import org.a2aproject.sdk.spec.A2AClientException;
import org.a2aproject.sdk.spec.AgentCard;
import org.a2aproject.sdk.spec.Artifact;
import org.a2aproject.sdk.spec.CancelTaskParams;
import org.a2aproject.sdk.spec.DataPart;
import org.a2aproject.sdk.spec.FileContent;
import org.a2aproject.sdk.spec.FilePart;
import org.a2aproject.sdk.spec.FileWithBytes;
import org.a2aproject.sdk.spec.FileWithUri;
import org.a2aproject.sdk.spec.Message;
import org.a2aproject.sdk.spec.Message.Role;
import org.a2aproject.sdk.spec.MessageSendParams;
import org.a2aproject.sdk.spec.Part;
import org.a2aproject.sdk.spec.Task;
import org.a2aproject.sdk.spec.TaskArtifactUpdateEvent;
import org.a2aproject.sdk.spec.TaskQueryParams;
import org.a2aproject.sdk.spec.TaskStatusUpdateEvent;
import org.a2aproject.sdk.spec.TextPart;
import org.jspecify.annotations.Nullable;
import tools.jackson.databind.ObjectMapper;

import org.springframework.ai.agent.AbstractAgent;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.ResumeState;
import org.springframework.ai.agent.RunException;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.TurnProgressedEvent;
import org.springframework.ai.agent.a2a.client.A2AClientEvent.A2AMessageEvent;
import org.springframework.ai.agent.a2a.client.A2AClientEvent.A2ATaskEvent;
import org.springframework.ai.agent.a2a.client.A2AClientEvent.A2ATaskUpdateEvent;
import org.springframework.ai.agent.serialization.SerializableStorage.Key;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.messages.part.MediaPart;
import org.springframework.ai.chat.messages.part.MessagePart;
import org.springframework.ai.content.Media;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.util.Assert;
import org.springframework.util.MimeTypeUtils;

/**
 * An {@link org.springframework.ai.agent.Agent} standing for a remote A2A agent, in
 * protocol types: it sends the parts of a message and answers with the artifacts of the
 * completed task. {@link A2ARemoteAgent} wraps it to convert domain values.
 * <p>
 * A task that asks for input or authentication interrupts the run with an
 * {@link InteractionRequiredException}, whose payload is the text of the status message.
 * The task id is kept in the storage of the context, so that
 * {@link #resume(ExecutionContext)} resumes that task with the answer. A remote agent
 * that answers with a message, or completes a task with only a status message, yields no
 * artifacts, unless {@link A2ANativeRemoteAgentBuilder#messageReplyAsArtifact(boolean)}
 * is set.
 * <p>
 * The input, the status messages of the task and any answering message are added to the
 * conversation of the run as they occur, and kept if the run fails. Each event the A2A
 * client delivers is published on the run as an {@link A2AClientEvent}.
 *
 * @author Ilayaperumal Gopinathan
 * @author Eric Bottard
 */
public class A2ANativeRemoteAgent extends AbstractAgent<List<Part<?>>, List<Artifact>> implements AutoCloseable {

	/**
	 * The name of the {@link TurnProgressedEvent#step() step} completed when the task
	 * asks for input.
	 */
	public static final String INPUT_REQUIRED = "input-required";

	/**
	 * The name of the {@link TurnProgressedEvent#step() step} completed when the task
	 * asks for authentication.
	 */
	public static final String AUTH_REQUIRED = "auth-required";

	private static final ParameterizedTypeReference<List<Part<?>>> PARTS = new ParameterizedTypeReference<>() {
	};

	private static final ParameterizedTypeReference<List<Artifact>> ARTIFACTS = new ParameterizedTypeReference<>() {
	};

	private static final Key<String> TASK_ID = Key.of("taskId", String.class);

	private final Client streamingClient;

	private final Client nonStreamingClient;

	private final Duration timeout;

	private final Function<ExecutionContext, @Nullable ClientCallContext> callContextFactory;

	private final boolean messageReplyAsArtifact;

	A2ANativeRemoteAgent(A2ANativeRemoteAgentBuilder builder, Client streamingClient, Client nonStreamingClient) {
		super(builder, PARTS, ARTIFACTS);
		this.streamingClient = streamingClient;
		this.nonStreamingClient = nonStreamingClient;
		this.timeout = builder.timeout;
		this.callContextFactory = builder.callContextFactory;
		this.messageReplyAsArtifact = builder.messageReplyAsArtifact;
	}

	/**
	 * Create a builder for an agent calling the remote agent of the given agent card.
	 */
	public static A2ANativeRemoteAgentBuilder builder(AgentCard agentCard) {
		return new A2ANativeRemoteAgentBuilder(agentCard);
	}

	@Override
	protected List<Artifact> execute(List<Part<?>> parts, ExecutionContext context) {
		return sendMessage(parts, null, context);
	}

	@Override
	protected List<Artifact> resume(ExecutionContext context) {
		context.restoreResumeState(ResumeState.class);

		List<Part<?>> answer = context.consumeResumeValue(PARTS);
		Assert.notNull(answer, "should not be null");

		String taskId = context.getStorage().get(TASK_ID);
		return sendMessage(answer, taskId, context);
	}

	private List<Artifact> sendMessage(List<Part<?>> parts, @Nullable String taskId, ExecutionContext context) {
		Message message = Message.builder()
			.messageId(UUID.randomUUID().toString())
			.role(Message.Role.ROLE_USER)
			.contextId(context.getRunId().sessionId())
			.taskId(taskId)
			.parts(parts)
			.build();
		MessageSendParams params = MessageSendParams.builder().message(message).build();

		context.getConversation().appendMessages(context, List.of(toSpringAIMessage(message)));

		ResponseConsumer consumer = new ResponseConsumer(context, taskId);
		return sendAndAwait(params, consumer, context);
	}

	private List<Artifact> sendAndAwait(MessageSendParams params, ResponseConsumer consumer, ExecutionContext context) {
		RunIdentification runId = context.getRunId();
		try {
			var clientToUse = context.isModelStreaming() ? this.streamingClient : this.nonStreamingClient;
			ClientCallContext ccc = this.callContextFactory.apply(context);
			clientToUse.sendMessage(params, List.of(consumer), errorHandler(clientToUse, consumer), ccc);
		}
		catch (A2AClientException ex) {
			throw new RunException(runId, ex);
		}

		try {
			return consumer.response.get(this.timeout.toMillis(), TimeUnit.MILLISECONDS);
		}
		catch (ExecutionException ex) {
			if (ex.getCause() instanceof RunException || ex.getCause() instanceof InteractionRequiredException) {
				throw (RuntimeException) ex.getCause();
			}
			throw new RunException(runId, (ex.getCause() != null) ? ex.getCause() : ex);
		}
		catch (TimeoutException ex) {
			throw new RunException(runId, new IllegalStateException(
					"Remote A2A agent '" + getName() + "' did not end its task within " + this.timeout, ex));
		}
		catch (InterruptedException ex) {
			consumer.cancelTask();
			// Doesn't really matter what we throw here as this will get caught by the
			// streaming infrastructure
			// and the run is canceled/closed already anyway
			throw new RunException(runId, ex);
		}
	}

	/**
	 * Handle the errors the A2A client reports outside of its events, on a streamed call:
	 * an HTTP or JSON-RPC error, or a broken stream. They fail the response at once,
	 * where the caller would otherwise wait out the timeout, and still reach a handler
	 * set on the client with {@code configureClient(..)}.
	 */
	private static Consumer<Throwable> errorHandler(Client client, ResponseConsumer consumer) {
		Consumer<Throwable> configured = client.getStreamingErrorHandler();
		return error -> {
			try {
				if (configured != null) {
					configured.accept(error);
				}
			}
			finally {
				consumer.fail(error);
			}
		};
	}

	static org.springframework.ai.chat.messages.Message toSpringAIMessage(Message message) {
		if (message.role() == Role.ROLE_USER) {
			return UserMessage.builder()
				.parts(message.parts().stream().map(A2ANativeRemoteAgent::toSpringAIMessagePart).toList())
				.build();
		}
		else if (message.role() == Role.ROLE_AGENT) {
			return AssistantMessage.builder()
				.parts(message.parts().stream().map(A2ANativeRemoteAgent::toSpringAIMessagePart).toList())
				.build();
		}
		else {
			throw new IllegalStateException();
		}
	}

	private static MessagePart toSpringAIMessagePart(Part<?> a2a) {
		if (a2a instanceof FilePart fp) {
			return toMediaPart(fp);
		}
		else if (a2a instanceof TextPart tp) {
			return new org.springframework.ai.chat.messages.part.TextPart(tp.text(), null, Collections.emptyMap());
		}
		else if (a2a instanceof DataPart dp) {
			var json = new ObjectMapper().writerWithDefaultPrettyPrinter().writeValueAsString(dp.data());
			return new org.springframework.ai.chat.messages.part.TextPart(json, null, Collections.emptyMap());
		}
		else {
			throw new IllegalStateException();
		}
	}

	private static MediaPart toMediaPart(FilePart filePart) {
		FileContent file = filePart.file();
		Media.Builder media = Media.builder().mimeType(MimeTypeUtils.parseMimeType(file.mimeType()));
		if (file instanceof FileWithBytes withBytes) {
			media.data(Base64.getDecoder().decode(withBytes.bytes()));
		}
		else if (file instanceof FileWithUri withUri) {
			media.data(URI.create(withUri.uri()));
		}
		else {
			throw new IllegalStateException("Unsupported file content: " + file.getClass().getName());
		}
		media.name(file.name());
		return new MediaPart(media.build(), null, attributes(filePart.metadata()));
	}

	// Only string metadata values fit the string attributes of a message part.
	private static Map<String, String> attributes(@Nullable Map<String, Object> metadata) {
		if (metadata == null || metadata.isEmpty()) {
			return Collections.emptyMap();
		}
		Map<String, String> attributes = new LinkedHashMap<>();
		metadata.forEach((key, value) -> {
			if (value instanceof String stringValue) {
				attributes.put(key, stringValue);
			}
		});
		return attributes;
	}

	private static String concatenatedTextOf(@Nullable Message msg) {
		if (msg == null) {
			return "";
		}
		return msg.parts()
			.stream()
			.filter(TextPart.class::isInstance)
			.map(TextPart.class::cast)
			.map(TextPart::text)
			.collect(Collectors.joining());
	}

	@Override
	public void close() {
		this.streamingClient.close();
		this.nonStreamingClient.close();
	}

	/**
	 * Handles the events of the A2A client, where it delivers them: the thread of the
	 * caller for a call that blocks, or a thread of the client for a streamed one. It
	 * publishes them as {@link A2AClientEvent}s, records the status messages of the task,
	 * and completes the response the caller waits for.
	 */
	private final class ResponseConsumer implements BiConsumer<ClientEvent, AgentCard> {

		private final CompletableFuture<List<Artifact>> response = new CompletableFuture<>();

		private final ExecutionContext context;

		private final Map<String, Artifact> artifacts = new LinkedHashMap<>();

		private volatile @Nullable String taskId;

		ResponseConsumer(ExecutionContext context, @Nullable String taskId) {
			this.context = context;
			this.taskId = taskId;
			if (taskId != null) {
				// If we're resuming from an already open task, make sure to re-synch our
				// view of the artifacts first
				var task = A2ANativeRemoteAgent.this.nonStreamingClient.getTask(
						TaskQueryParams.builder().id(taskId).build(),
						A2ANativeRemoteAgent.this.callContextFactory.apply(context));
				resetArtifactsIfPresent(task);
			}

		}

		private void resetArtifactsIfPresent(Task task) {
			if (task.artifacts() != null) {
				this.artifacts.clear();
				// Make sure to honor encounter order
				for (Artifact artifact : task.artifacts()) {
					this.artifacts.put(artifact.artifactId(), artifact);
				}
			}
		}

		@Override
		public void accept(ClientEvent event, AgentCard card) {
			String path = this.context.getPath();
			if (event instanceof MessageEvent messageEvent) {
				Assert.state(this.taskId == null, "A message was received, but a task was already created");
				this.context.getPipeline().publish(new A2AMessageEvent(path, messageEvent));
				this.context.getConversation()
					.appendMessages(this.context, List.of(toSpringAIMessage(messageEvent.getMessage())));
				if (A2ANativeRemoteAgent.this.messageReplyAsArtifact) {
					this.response.complete(List.of(asArtifact(messageEvent.getMessage())));
				}
				else {
					this.response.complete(List.of());
				}
			}
			else if (event instanceof TaskEvent taskEvent) {
				// Bound first, as a listener of the event may cancel the task
				Task task = bind(taskEvent.getTask());
				this.context.getPipeline().publish(new A2ATaskEvent(path, taskEvent));
				recordTaskStatusMessageIfPresent(task);
				reactToTaskState(task);
			}
			else if (event instanceof TaskUpdateEvent update) {
				// Bound first, as a listener of the event may cancel the task
				Task task = bind(update.getTask());
				this.context.getPipeline().publish(new A2ATaskUpdateEvent(path, update));
				if (update.getUpdateEvent() instanceof TaskStatusUpdateEvent) {
					recordTaskStatusMessageIfPresent(task);
					reactToTaskState(task);
				}
				else if (update.getUpdateEvent() instanceof TaskArtifactUpdateEvent artifactUpdate) {
					if (Boolean.TRUE.equals(artifactUpdate.append())) {
						this.artifacts.computeIfPresent(artifactUpdate.artifact().artifactId(), (id, a) -> {
							List<Part<?>> parts = new ArrayList<>(a.parts());
							parts.addAll(artifactUpdate.artifact().parts());
							return Artifact.builder(a).parts(parts).build();
						});
					}
					else {
						this.artifacts.put(artifactUpdate.artifact().artifactId(), artifactUpdate.artifact());
					}

				}
			}
			else {
				// throw exception if not handled
				throw new IllegalStateException("Unexpected event " + event);
			}
		}

		private static Artifact asArtifact(Message message) {
			return Artifact.builder()
				.artifactId(message.messageId())
				.parts(message.parts())
				.metadata(message.metadata())
				.build();
		}

		private Task bind(Task task) {
			Assert.state(this.taskId == null || task.id().equals(this.taskId), "Unexpected task id " + task.id());
			this.taskId = task.id();
			return task;
		}

		private void recordTaskStatusMessageIfPresent(Task task) {
			Optional.ofNullable(task.status().message())
				.ifPresent(m -> this.context.getConversation()
					.appendMessages(this.context, List.of(toSpringAIMessage(m))));
		}

		private void reactToTaskState(Task task) {
			switch (task.status().state()) {
				case TASK_STATE_COMPLETED -> {
					resetArtifactsIfPresent(task);
					Message reply = task.status().message();
					if (A2ANativeRemoteAgent.this.messageReplyAsArtifact && this.artifacts.isEmpty() && reply != null) {
						this.response.complete(List.of(asArtifact(reply)));
					}
					else {
						this.response.complete(new ArrayList<>(this.artifacts.values()));
					}
				}
				case TASK_STATE_SUBMITTED, TASK_STATE_WORKING -> {
					// In progress: the next updates are awaited
				}
				case TASK_STATE_FAILED, TASK_STATE_REJECTED, TASK_STATE_CANCELED -> reportFailure(task);
				case TASK_STATE_INPUT_REQUIRED -> reportInteractionRequired(task, INPUT_REQUIRED);
				case TASK_STATE_AUTH_REQUIRED -> reportInteractionRequired(task, AUTH_REQUIRED);
				default -> throw new UnsupportedOperationException("unsupported state " + task.status().state());
			}
		}

		private void reportInteractionRequired(Task task, String step) {
			this.context.getStorage().set(TASK_ID, task.id());
			// Checkpointed, to resume the task with the answer
			this.context.reportTurnProgress(step);
			this.response.completeExceptionally(new InteractionRequiredException(
					concatenatedTextOf(task.status().message()), this.context.getRunId(), this.context.getPath()));
		}

		private void reportFailure(Task task) {
			String text = concatenatedTextOf(task.status().message());
			this.response
				.completeExceptionally(new RunException(this.context.getRunId(), new IllegalStateException(text)));
		}

		void fail(Throwable error) {
			// No effect once the response is complete, as for an error reported after the
			// last event of the task
			this.response.completeExceptionally(new RunException(this.context.getRunId(), error));
		}

		public void cancelTask() {
			String taskId = this.taskId;
			if (taskId != null) {
				A2ANativeRemoteAgent.this.nonStreamingClient.cancelTask(CancelTaskParams.builder().id(taskId).build());
			}
		}

	}

}
