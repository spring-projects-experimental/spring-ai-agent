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

import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;
import java.util.function.BiFunction;
import java.util.function.Consumer;

import org.a2aproject.sdk.client.ClientBuilder;
import org.a2aproject.sdk.spec.AgentCard;
import org.a2aproject.sdk.spec.Artifact;
import org.a2aproject.sdk.spec.DataPart;
import org.a2aproject.sdk.spec.Part;
import org.a2aproject.sdk.spec.TextPart;
import tools.jackson.databind.ObjectMapper;

import org.springframework.ai.agent.AbstractAgentBuilder;
import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.core.ResolvableType;
import org.springframework.util.Assert;

/**
 * Builder of an {@link A2ARemoteAgent}.
 *
 * @param <I> the input type of the agent
 * @param <O> the output type of the agent
 * @author Eric Bottard
 * @author Ilayaperumal Gopinathan
 */
public class A2ARemoteAgentBuilder<I, O> extends AbstractAgentBuilder<A2ARemoteAgentBuilder<I, O>> {

	private static final ObjectMapper OBJECT_MAPPER = new ObjectMapper();

	protected final A2ANativeRemoteAgentBuilder nativeBuilder;

	protected final ParameterizedTypeReference<I> inputType;

	protected final BiFunction<Object, ExecutionContext, List<Part<?>>> inputConverter;

	protected final ParameterizedTypeReference<O> outputType;

	protected final BiFunction<List<Artifact>, ExecutionContext, O> outputConverter;

	A2ARemoteAgentBuilder(A2ANativeRemoteAgentBuilder nativeBuilder, ParameterizedTypeReference<I> inputType,
			BiFunction<Object, ExecutionContext, List<Part<?>>> inputConverter,
			ParameterizedTypeReference<O> outputType, BiFunction<List<Artifact>, ExecutionContext, O> outputConverter) {
		Assert.notNull(nativeBuilder, "nativeBuilder must not be null");
		Assert.notNull(inputType, "inputType must not be null");
		Assert.notNull(inputConverter, "inputConverter must not be null");
		Assert.notNull(outputType, "outputType must not be null");
		Assert.notNull(outputConverter, "outputConverter must not be null");

		this.nativeBuilder = nativeBuilder;
		this.inputType = inputType;
		this.inputConverter = inputConverter;
		this.outputType = outputType;
		this.outputConverter = outputConverter;
	}

	/**
	 * Set how long to wait for the remote agent to end its task.
	 * @see A2ANativeRemoteAgentBuilder#timeout(Duration)
	 */
	public A2ARemoteAgentBuilder<I, O> timeout(Duration timeout) {
		Assert.notNull(timeout, "timeout must not be null");
		this.nativeBuilder.timeout(timeout);
		return self();
	}

	/**
	 * Customize the builder of the A2A clients.
	 * @see A2ANativeRemoteAgentBuilder#configureClient(Consumer)
	 */
	public A2ARemoteAgentBuilder<I, O> configureClient(Consumer<ClientBuilder> clientBuilderCustomizer) {
		this.nativeBuilder.configureClient(clientBuilderCustomizer);
		return self();
	}

	/**
	 * Build the agent, wrapping an {@link A2ANativeRemoteAgent}.
	 */
	public Agent<I, O> build() {
		A2ANativeRemoteAgent underlying = this.nativeBuilder.build();
		return new A2ARemoteAgent<>(this, underlying, this.inputConverter, this.outputConverter);
	}

	public static List<Part<?>> defaultInputConverter(Object o, ExecutionContext context) {
		if (o instanceof Iterable<?> iterable) {
			List<Part<?>> result = new ArrayList<>();
			for (Object object : iterable) {
				result.add(singlePartConverter(object));
			}
			return result;
		}
		else {
			return List.of(singlePartConverter(o));
		}
	}

	private static Part<?> singlePartConverter(Object o) {
		if (o instanceof String s) {
			return new TextPart(s);
		}
		else {
			var jsonRepresentation = OBJECT_MAPPER.convertValue(o, Object.class);
			return new DataPart(jsonRepresentation);
		}
	}

	public static <T> T defaultOutputConverter(List<Artifact> artifacts, ExecutionContext context) {
		if (artifacts.size() == 1) {
			return defaultOutputElementConverter(artifacts.get(0), context);
		}
		else {
			// Provide your own outputConverter logic to support these cases
			throw new UnsupportedOperationException(
					"Default conversion does not support zero or more-than-one artifact result. Consider using promoteLastMessageToArtifactThen()");
		}
	}

	/**
	 * Lifts the provided outputConverter function so that we first look at the artifacts
	 * list, and if it is empty, use the last conversation message (provided it is an
	 * assistant message, ie a Role.Agent message) as a synthetic artifact result. All
	 * other cases end up forwarding the artifact list as-is.
	 * <p>
	 * This helps with agents that don't use a task result at all, or mis-use the message
	 * exchange as a way to convey result.
	 */
	public static <T> BiFunction<List<Artifact>, ExecutionContext, T> promoteLastMessageToArtifactThen(
			BiFunction<List<Artifact>, ExecutionContext, T> outputConverter) {
		return (artifacts, ctx) -> {
			if (artifacts.isEmpty()) {
				var conversation = ctx.getConversation().getMessages();
				if (!conversation.isEmpty()
						&& conversation.get(conversation.size() - 1) instanceof AssistantMessage assistantMessage) {
					List<Part<?>> parts = assistantMessage.getParts()
						.stream()
						.<Part<?>>map(A2ANativeRemoteAgent::toA2APart)
						.toList();
					Artifact artifact = Artifact.builder()
						.artifactId(UUID.randomUUID().toString())
						.parts(parts)
						.build();
					return outputConverter.apply(List.of(artifact), ctx);
				}
				else {
					// Otherwise, forward downstream and hope some other logic does the
					// job
					return outputConverter.apply(artifacts, ctx);
				}
			}
			else {
				return outputConverter.apply(artifacts, ctx);
			}
		};
	}

	@SuppressWarnings("unchecked")
	public static <U> U defaultOutputElementConverter(Artifact artifact, ExecutionContext context) {
		if (artifact.parts().size() == 1) {
			if (artifact.parts().get(0) instanceof TextPart textPart) {
				return (U) textPart.text();
			}
			else {
				throw new UnsupportedOperationException(
						"Unsupported part type:" + artifact.parts().get(0).getClass().getSimpleName());
			}
		}
		else {
			// Provide your own outputConverter logic to support these cases
			// Even concatenating several TextParts should not be sensible a priori
			throw new UnsupportedOperationException("Default conversion does not support multiple parts");
		}
	}

	/**
	 * First stage of the builder, setting the input type and converter.
	 */
	public static class PartialBuilderWithClient {

		protected final A2ANativeRemoteAgentBuilder nativeBuilder;

		/**
		 * Create a builder for the remote agent of the given agent card.
		 */
		public PartialBuilderWithClient(AgentCard agentCard) {
			this.nativeBuilder = A2ANativeRemoteAgent.builder(agentCard);
		}

		/**
		 * Variant of {@link #inputConverter(ParameterizedTypeReference, BiFunction)} with
		 * a {@code Class} type.
		 */
		public <I> PartialBuilderWithInputType<I> inputConverter(Class<I> inputType,
				BiFunction<Object, ExecutionContext, List<Part<?>>> inputConverter) {
			Assert.notNull(inputType, "inputType must not be null");
			Assert.notNull(inputConverter, "inputConverter must not be null");
			return this.inputConverter(ParameterizedTypeReference.forType(inputType), inputConverter);
		}

		/**
		 * Set the input type, and how the input, or a value the agent is resumed with, is
		 * converted to the parts of the message sent to the remote agent.
		 */
		public <I> PartialBuilderWithInputType<I> inputConverter(ParameterizedTypeReference<I> inputType,
				BiFunction<Object, ExecutionContext, List<Part<?>>> inputConverter) {
			Assert.notNull(inputType, "inputType must not be null");
			Assert.notNull(inputConverter, "inputConverter must not be null");
			return new PartialBuilderWithInputType<I>(this.nativeBuilder, inputType, inputConverter);
		}

		/**
		 * Variant of {@link #inputType(ParameterizedTypeReference)} with a {@code Class}
		 * type.
		 */
		public <I> PartialBuilderWithInputType<I> inputType(Class<I> inputType) {
			Assert.notNull(inputType, "inputType must not be null");
			return inputConverter(ParameterizedTypeReference.forType(inputType),
					A2ARemoteAgentBuilder::defaultInputConverter);
		}

		/**
		 * Set the input type, with the default input converter: a {@code String} becomes
		 * a {@link TextPart}, any other value a {@link DataPart}, and each element of an
		 * {@link Iterable} becomes a part of its own.
		 */
		public <I> PartialBuilderWithInputType<I> inputType(ParameterizedTypeReference<I> inputType) {
			return inputConverter(inputType, A2ARemoteAgentBuilder::defaultInputConverter);
		}

	}

	/**
	 * Second stage of the builder, setting the output type and converter.
	 *
	 * @param <I> the input type of the agent
	 */
	public static class PartialBuilderWithInputType<I> {

		protected final A2ANativeRemoteAgentBuilder nativeBuilder;

		protected final ParameterizedTypeReference<I> inputType;

		protected final BiFunction<Object, ExecutionContext, List<Part<?>>> inputConverter;

		/**
		 * Create a builder with the given native builder, input type and input converter.
		 */
		public PartialBuilderWithInputType(A2ANativeRemoteAgentBuilder nativeBuilder,
				ParameterizedTypeReference<I> inputType,
				BiFunction<Object, ExecutionContext, List<Part<?>>> inputConverter) {
			Assert.notNull(nativeBuilder, "nativeBuilder must not be null");
			Assert.notNull(inputType, "inputType must not be null");
			Assert.notNull(inputConverter, "inputConverter must not be null");
			this.nativeBuilder = nativeBuilder;
			this.inputType = inputType;
			this.inputConverter = inputConverter;
		}

		/**
		 * Variant of {@link #outputType(ParameterizedTypeReference)} with a {@code Class}
		 * type.
		 */
		public <O> A2ARemoteAgentBuilder<I, O> outputType(Class<O> outputType) {
			Assert.notNull(outputType, "outputType must not be null");
			return this.outputType(ParameterizedTypeReference.forType(outputType));
		}

		/**
		 * Set the output type, which must be {@code String}, with the default output
		 * converter returning the text of the single {@link TextPart} of the single
		 * artifact of the task.
		 */
		public <O> A2ARemoteAgentBuilder<I, O> outputType(ParameterizedTypeReference<O> outputType) {
			Assert.notNull(outputType, "outputType must not be null");
			// A bit weird to only accept a single type, but this keeps the builder API
			// consistent with other builders in the project
			// Revise this list if defaultOutputConverter() and downstream default
			// converters used end up supporting more than String
			Assert.isTrue(ParameterizedTypeReference.forType(String.class).equals(outputType),
					"only String outputType is supported when no custom converter is provided");
			return this.outputConverter(outputType, A2ARemoteAgentBuilder::defaultOutputConverter);
		}

		/**
		 * Variant of {@link #outputElementType(ParameterizedTypeReference)} with a
		 * {@code Class} type.
		 */
		public <E> A2ARemoteAgentBuilder<I, List<E>> outputElementType(Class<E> outputElementType) {
			Assert.notNull(outputElementType, "outputElementType must not be null");
			return this.outputElementType(ParameterizedTypeReference.forType(outputElementType));
		}

		/**
		 * Set a {@code List} output type, whose element type must be {@code String}, with
		 * the default element converter returning the text of the single {@link TextPart}
		 * of each artifact of the task.
		 */
		public <E> A2ARemoteAgentBuilder<I, List<E>> outputElementType(
				ParameterizedTypeReference<E> outputElementType) {
			Assert.notNull(outputElementType, "outputElementType must not be null");
			Assert.isTrue(ParameterizedTypeReference.forType(String.class).equals(outputElementType),
					"only String outputElementType is supported when no custom converter is provided");
			return this.outputElementConverter(outputElementType, A2ARemoteAgentBuilder::defaultOutputElementConverter);
		}

		/**
		 * Variant of {@link #outputConverter(ParameterizedTypeReference, BiFunction)}
		 * with a {@code Class} type.
		 */
		public <O> A2ARemoteAgentBuilder<I, O> outputConverter(Class<O> outputType,
				BiFunction<List<Artifact>, ExecutionContext, O> outputConverter) {
			Assert.notNull(outputType, "outputType must not be null");
			Assert.notNull(outputConverter, "outputConverter must not be null");
			return this.outputConverter(ParameterizedTypeReference.forType(outputType), outputConverter);
		}

		/**
		 * Set the output type, and how the artifacts of the task are converted to the
		 * output.
		 */
		public <O> A2ARemoteAgentBuilder<I, O> outputConverter(ParameterizedTypeReference<O> outputType,
				BiFunction<List<Artifact>, ExecutionContext, O> outputConverter) {
			Assert.notNull(outputType, "outputType must not be null");
			Assert.notNull(outputConverter, "outputConverter must not be null");
			return new A2ARemoteAgentBuilder<>(this.nativeBuilder, this.inputType, this.inputConverter, outputType,
					outputConverter);
		}

		/**
		 * Variant of
		 * {@link #outputElementConverter(ParameterizedTypeReference, BiFunction)} with a
		 * {@code Class} type.
		 */
		public <E> A2ARemoteAgentBuilder<I, List<E>> outputElementConverter(Class<E> outputElementType,
				BiFunction<Artifact, ExecutionContext, E> outputElementConverter) {
			Assert.notNull(outputElementType, "outputElementType must not be null");
			Assert.notNull(outputElementConverter, "outputElementConverter must not be null");
			return this.outputElementConverter(ParameterizedTypeReference.forType(outputElementType),
					outputElementConverter);
		}

		/**
		 * Set a {@code List} output type, and how each artifact of the task is converted
		 * to an element of the output.
		 */
		public <E> A2ARemoteAgentBuilder<I, List<E>> outputElementConverter(
				ParameterizedTypeReference<E> outputElementType,
				BiFunction<Artifact, ExecutionContext, E> outputElementConverter) {
			Assert.notNull(outputElementType, "outputElementType must not be null");
			Assert.notNull(outputElementConverter, "outputElementConverter must not be null");
			return this.outputConverter(typeForListOf(outputElementType),
					(list, context) -> list.stream().map(a -> outputElementConverter.apply(a, context)).toList());
		}

		private static <T> ParameterizedTypeReference<List<T>> typeForListOf(
				ParameterizedTypeReference<T> elementType) {
			return ParameterizedTypeReference.forType(
					ResolvableType.forClassWithGenerics(List.class, ResolvableType.forType(elementType)).getType());
		}

	}

}
