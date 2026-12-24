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

package org.springframework.ai.agent.a2a.server;

import java.net.URL;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.function.BiFunction;
import java.util.regex.Pattern;

import org.a2aproject.sdk.spec.Artifact;
import org.a2aproject.sdk.spec.DataPart;
import org.a2aproject.sdk.spec.FileContent;
import org.a2aproject.sdk.spec.FilePart;
import org.a2aproject.sdk.spec.FileWithBytes;
import org.a2aproject.sdk.spec.FileWithUri;
import org.a2aproject.sdk.spec.Part;
import org.a2aproject.sdk.spec.TextPart;
import org.jspecify.annotations.Nullable;
import tools.jackson.databind.json.JsonMapper;

import org.springframework.ai.agent.AbstractAgentBuilder;
import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.ExecutionContext;
import org.springframework.ai.chat.messages.part.MediaPart;
import org.springframework.ai.content.Media;
import org.springframework.core.ResolvableType;
import org.springframework.util.Assert;

/**
 * Builder of {@link ConvertingAgent}.
 * <p>
 * Without an explicit {@link #inputConverter(BiFunction) input converter}, a single
 * {@link TextPart} is converted to a {@code String} if it is the input type of the
 * delegate, and a single {@link DataPart} is converted to the input type of the delegate.
 * Without an explicit {@link #outputConverter(BiFunction) output converter}, a
 * {@code String} becomes an artifact with a single {@link TextPart}, a {@link MediaPart}
 * or {@link Media} an artifact with a single {@link FilePart}, a {@code List} becomes one
 * artifact per element and any other value becomes an artifact with a single
 * {@link DataPart}.
 * <p>
 * Without an explicit {@link #resumeValueConverter(BiFunction) resume value converter}, a
 * single {@link TextPart} is converted to a {@code String}, a single {@link DataPart} to
 * its data, and other parts are left as is. Without an explicit
 * {@link #interruptionPayloadConverter(BiFunction) interruption payload converter}, a
 * {@code String} becomes a {@link TextPart}, a {@link MediaPart} or {@link Media} a
 * {@link FilePart} and any other payload, except parts, a {@link DataPart}.
 *
 * @param <I> the input type of the delegate
 * @param <O> the output type of the delegate
 * @author Eric Bottard
 * @author Ilayaperumal Gopinathan
 */
public class ConvertingAgentBuilder<I, O> extends AbstractAgentBuilder<ConvertingAgentBuilder<I, O>> {

	private static final Pattern URI_SCHEME_PATTERN = Pattern.compile("[a-zA-Z][a-zA-Z0-9+.-]*");

	private static final JsonMapper JSON_MAPPER = new JsonMapper();

	final Agent<I, O> delegate;

	private @Nullable BiFunction<List<Part<?>>, ExecutionContext, I> inputConverter;

	private @Nullable BiFunction<O, ExecutionContext, List<Artifact>> outputConverter;

	private @Nullable BiFunction<List<Part<?>>, ExecutionContext, Object> resumeValueConverter;

	private @Nullable BiFunction<Object, ExecutionContext, List<Part<?>>> interruptionPayloadConverter;

	ConvertingAgentBuilder(Agent<I, O> delegate) {
		Assert.notNull(delegate, "delegate must not be null");
		this.delegate = delegate;
	}

	/**
	 * Set how the parts of the incoming message are converted to the input of the
	 * delegate.
	 */
	public ConvertingAgentBuilder<I, O> inputConverter(BiFunction<List<Part<?>>, ExecutionContext, I> inputConverter) {
		Assert.notNull(inputConverter, "inputConverter must not be null");
		this.inputConverter = inputConverter;
		return self();
	}

	/**
	 * Set how the output of the delegate is converted to artifacts.
	 */
	public ConvertingAgentBuilder<I, O> outputConverter(
			BiFunction<O, ExecutionContext, List<Artifact>> outputConverter) {
		Assert.notNull(outputConverter, "outputConverter must not be null");
		this.outputConverter = outputConverter;
		return self();
	}

	/**
	 * Set how each element of the output of the delegate is converted to an artifact.
	 * This is only valid if the delegate returns a {@code List}.
	 */
	@SuppressWarnings("unchecked")
	public <E> ConvertingAgentBuilder<I, O> outputElementConverter(
			BiFunction<E, ExecutionContext, Artifact> outputElementConverter) {
		Assert.notNull(outputElementConverter, "outputElementConverter must not be null");
		return outputConverter((out, context) -> {
			Assert.state(out instanceof List, "outputElementConverter requires the delegate to return a List");
			return ((List<E>) out).stream().map(e -> outputElementConverter.apply(e, context)).toList();
		});
	}

	/**
	 * Set how the parts answering an interruption of the delegate are converted to the
	 * value it is resumed with.
	 */
	public ConvertingAgentBuilder<I, O> resumeValueConverter(
			BiFunction<List<Part<?>>, ExecutionContext, Object> resumeValueConverter) {
		Assert.notNull(resumeValueConverter, "resumeValueConverter must not be null");
		this.resumeValueConverter = resumeValueConverter;
		return self();
	}

	/**
	 * Set how the payload of an interruption of the delegate is converted to the parts
	 * asking for input.
	 */
	public ConvertingAgentBuilder<I, O> interruptionPayloadConverter(
			BiFunction<Object, ExecutionContext, List<Part<?>>> interruptionPayloadConverter) {
		Assert.notNull(interruptionPayloadConverter, "interruptionPayloadConverter must not be null");
		this.interruptionPayloadConverter = interruptionPayloadConverter;
		return self();
	}

	/**
	 * Build the {@link ConvertingAgent}.
	 */
	public Agent<List<Part<?>>, List<Artifact>> build() {
		return new ConvertingAgent<>(this);
	}

	BiFunction<List<Part<?>>, ExecutionContext, I> inputConverter() {
		return (this.inputConverter != null) ? this.inputConverter : this::defaultInputConverter;
	}

	BiFunction<O, ExecutionContext, List<Artifact>> outputConverter() {
		return (this.outputConverter != null) ? this.outputConverter : this::defaultOutputConverter;
	}

	BiFunction<List<Part<?>>, ExecutionContext, Object> resumeValueConverter() {
		return (this.resumeValueConverter != null) ? this.resumeValueConverter
				: ConvertingAgentBuilder::defaultResumeValueConverter;
	}

	BiFunction<Object, ExecutionContext, List<Part<?>>> interruptionPayloadConverter() {
		return (this.interruptionPayloadConverter != null) ? this.interruptionPayloadConverter
				: ConvertingAgentBuilder::defaultInterruptionPayloadConverter;
	}

	@SuppressWarnings("unchecked")
	private I defaultInputConverter(List<Part<?>> parts, ExecutionContext context) {
		if (parts.size() != 1) {
			// Provide your own inputConverter logic to support these cases
			throw new UnsupportedOperationException(
					"Default conversion only supports a single part, got %d".formatted(parts.size()));
		}
		Part<?> part = parts.get(0);
		ResolvableType inputType = ResolvableType.forType(this.delegate.getInputType());
		if (part instanceof TextPart textPart && String.class.equals(inputType.resolve())) {
			return (I) textPart.text();
		}
		else if (part instanceof DataPart dataPart) {
			return JSON_MAPPER.convertValue(dataPart.data(), JSON_MAPPER.constructType(inputType.getType()));
		}
		else {
			throw new UnsupportedOperationException(
					"Unsupported conversion of %s to %s".formatted(part.getClass().getSimpleName(), inputType));
		}
	}

	private List<Artifact> defaultOutputConverter(O output, ExecutionContext context) {
		if (output instanceof List<?> list) {
			List<Artifact> result = new ArrayList<>(list.size());
			for (Object element : list) {
				result.add(artifact(element));
			}
			return result;
		}
		return List.of(artifact(output));
	}

	private static Object defaultResumeValueConverter(List<Part<?>> parts, ExecutionContext context) {
		if (parts.size() == 1) {
			Part<?> part = parts.get(0);
			if (part instanceof TextPart textPart) {
				return textPart.text();
			}
			if (part instanceof DataPart dataPart) {
				// Can't do better than deserialize to Object.
				// For custom cases that need/know which resume types to target,
				// users need to provide a custom resumeValueConverter.
				return JSON_MAPPER.convertValue(dataPart.data(), JSON_MAPPER.constructType(Object.class));
			}
		}
		return parts;
	}

	@SuppressWarnings("unchecked")
	private static List<Part<?>> defaultInterruptionPayloadConverter(Object payload, ExecutionContext context) {
		if (payload instanceof List<?> list && list.stream().allMatch(Part.class::isInstance)) {
			return (List<Part<?>>) list;
		}
		return List.of(part(payload));
	}

	private static Artifact artifact(Object value) {
		return Artifact.builder().artifactId(UUID.randomUUID().toString()).parts(part(value)).build();
	}

	private static Part<?> part(Object value) {
		if (value instanceof CharSequence s) {
			return new TextPart(s.toString());
		}
		if (value instanceof MediaPart mediaPart) {
			return filePart(mediaPart.media(), mediaPart.attributes());
		}
		if (value instanceof Media media) {
			return filePart(media, Map.of());
		}
		var jsonStructure = JSON_MAPPER.convertValue(value, Object.class);
		return new DataPart(jsonStructure);
	}

	private static FilePart filePart(Media media, Map<String, String> attributes) {
		String mimeType = media.getMimeType().toString();
		String name = media.getName();
		Object data = media.getData();
		FileContent file;
		if (data instanceof byte[] bytes) {
			file = new FileWithBytes(mimeType, name, bytes);
		}
		else if (data instanceof URL url) {
			file = new FileWithUri(mimeType, name, url.toString());
		}
		else if (data instanceof String string && isUri(string)) {
			file = new FileWithUri(mimeType, name, string);
		}
		else if (data instanceof String base64) {
			file = new FileWithBytes(mimeType, name, base64);
		}
		else {
			throw new IllegalStateException("Unsupported media data: " + data.getClass().getName());
		}
		return new FilePart(file, new LinkedHashMap<>(attributes));
	}

	// Base64 data never contains a colon, so a scheme prefix marks a URI.
	private static boolean isUri(String value) {
		int colon = value.indexOf(':');
		return colon > 0 && URI_SCHEME_PATTERN.matcher(value.substring(0, colon)).matches();
	}

}
