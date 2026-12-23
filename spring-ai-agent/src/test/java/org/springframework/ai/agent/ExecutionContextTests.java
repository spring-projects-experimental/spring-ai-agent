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

import java.time.Clock;
import java.time.Instant;
import java.time.ZoneOffset;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.function.Function;

import org.junit.jupiter.api.Test;
import tools.jackson.databind.node.NullNode;

import org.springframework.ai.agent.chatclient.ChatClientAgent;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.NodeInterceptor;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.agent.model.ModelCallInterceptor;
import org.springframework.ai.agent.serialization.SerializableStorage;
import org.springframework.ai.agent.test.ScriptedChatModel;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.util.Assert;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;
import static org.assertj.core.api.Assertions.assertThatIllegalStateException;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

/**
 * @author Sebastien Deleuze
 * @author Eric Bottard
 * @author Christian Tzolov
 */
class ExecutionContextTests {

	static final AttributeKey<Clock> CLOCK = AttributeKey.of("clock", Clock.class);

	static final AttributeKey<Locale> LOCALE = AttributeKey.of("locale", Locale.class);

	static final AttributeKey<Actor> ACTOR = AttributeKey.of("actor", Actor.class);

	static final AttributeKey<Actor> CALLER = AttributeKey.of("caller", Actor.class);

	static final AttributeKey<Integer> LIMIT = AttributeKey.of("limit", Integer.class);

	static final SerializableStorage.Key<Integer> SPENT = SerializableStorage.Key.of("spent", Integer.class);

	static final ParameterizedTypeReference<Actor> ACTOR_TYPE = ParameterizedTypeReference.forType(Actor.class);

	static final Clock FIXED = Clock.fixed(Instant.parse("2026-09-10T12:00:00Z"), ZoneOffset.UTC);

	@Test
	void missingAttribute() {
		Agent<String, String> agent = GraphAgent.builder(stampAndGreet()).build();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("invoice").output())
			.havingRootCause()
			.isInstanceOf(IllegalStateException.class)
			.withMessageStartingWith("Attribute 'clock' is not available in run");
	}

	@Test
	void attributesOfTheAgentBuilder() {
		Agent<String, String> agent = GraphAgent.builder(stampAndGreet())
			.attribute(CLOCK, ctx -> FIXED)
			.attribute(LOCALE, ctx -> ctx.getRunId().sessionId().endsWith("-fr") ? Locale.FRENCH : Locale.ENGLISH)
			.build();

		assertThat(agent.result("invoice", new RunIdentification("customer-fr", "r1")).output())
			.isEqualTo("bonjour, invoice processed at 2026-09-10T12:00:00Z (locale fr)");
		assertThat(agent.result("invoice", new RunIdentification("customer-us", "r1")).output())
			.isEqualTo("hi, invoice processed at 2026-09-10T12:00:00Z (locale en)");
	}

	@Test
	void optionalAttribute() {
		Agent<String, String> agent = GraphAgent.builder(stampAndGreet()).attribute(CLOCK, ctx -> FIXED).build();

		assertThat(agent.result("invoice").output())
			.isEqualTo("hello, invoice processed at 2026-09-10T12:00:00Z (no locale)");
	}

	@Test
	void attributesOfNestedAgentBuilders() {
		// A graph agent acting on behalf of the actor it inherits
		Node<String, String> work = AgentNodes.builder("work")
			.inputType(String.class)
			.outputType(String.class)
			.action((topic, ctx) -> topic + " researched by " + ctx.requireAttribute(ACTOR).name())
			.build();
		Agent<String, String> researcher = GraphAgent.builder(graph(work))
			.attribute(ACTOR, ctx -> ctx.requireAttribute(ACTOR).delegate("researcher"))
			.build();
		// A ChatClientAgent acting as its own service identity
		ChatClient reviewerClient = ChatClient.builder(new ScriptedChatModel().reply("reviewed")).build();
		Agent<String, String> reviewer = ChatClientAgent.builder(reviewerClient)
			.attribute(ACTOR, ctx -> new Actor("reviewer"))
			.build();
		Node<String, String> report = AgentNodes.builder("report")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> text + " for " + ctx.requireAttribute(ACTOR).name())
			.build();
		Graph<String, String> graph = Graph.builder().inputType(String.class).outputType(String.class).build(g -> {
			var research = AgentNodes.subAgent("research", researcher);
			var review = AgentNodes.subAgent("review", reviewer);
			g.edge(g.start, research).edge(research, review).edge(review, report).edge(report, g.end);
		});
		List<String> audit = new ArrayList<>();
		Agent<String, String> agent = GraphAgent.builder(graph)
			.attribute(ACTOR, ctx -> new Actor("owner"))
			.enable(features -> features.installInterceptor((NodeInterceptor) (jp, node, input, context) -> {
				audit.add(node.getName() + ": " + context.requireAttribute(ACTOR).name());
				return jp.proceed(node, input, context);
			}).installInterceptor((ModelCallInterceptor) (jp, prompt, context) -> {
				audit.add("llm: " + context.requireAttribute(ACTOR).name());
				return jp.proceed(prompt, context);
			}))
			.build();

		assertThat(agent.result("invoice").output()).isEqualTo("reviewed for owner");
		// Each agent acts as its own actor, which does not leak to the outer agent
		assertThat(audit).containsExactly("research: owner", "work: researcher for owner", "review: owner",
				"llm: reviewer", "report: owner");
	}

	@Test
	void limitOverriddenByAPropagationAndConsumptionInTheStorageOfTheRootContext() {
		// A helper agent spending one unit of the run, within the limit it gets
		Node<String, String> spend = AgentNodes.builder("spend")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> text + ", " + spend(ctx) + " of " + ctx.requireAttribute(LIMIT))
			.build();
		Agent<String, String> helper = GraphAgent.builder(graph(spend)).build();
		Node<String, String> report = AgentNodes.builder("report")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> text + ", " + ctx.getStorage().get(SPENT) + " spent by the run")
			.build();
		Graph<String, String> graph = Graph.builder().inputType(String.class).outputType(String.class).build(g -> {
			// Spends within the limit of the run, which it inherits
			var shared = AgentNodes.subAgent("shared", helper);
			// Spends within a lower limit, given where it is nested
			var capped = AgentNodes.subAgent("capped", helper,
					ExecutionContextPropagation.DELEGATED.mutate().attributeValue(LIMIT, 3).build());
			g.edge(g.start, shared).edge(shared, capped).edge(capped, report).edge(report, g.end);
		});
		Agent<String, String> agent = GraphAgent.builder(graph).attribute(LIMIT, ctx -> 10).build();

		assertThat(agent.result("task").output()).isEqualTo("task, 1 of 10, 2 of 3, 2 spent by the run");
		// A new root context, so a new storage, for each run
		assertThat(agent.result("task").output()).isEqualTo("task, 1 of 10, 2 of 3, 2 spent by the run");
	}

	@Test
	void builderAttributesAreSetInOrder() {
		// Each attribute derives from the previous one, so any other order fails the run
		List<AttributeKey<Integer>> keys = new ArrayList<>();
		for (int i = 0; i < 10; i++) {
			keys.add(AttributeKey.of("level-" + i, Integer.class));
		}
		Node<String, String> report = AgentNodes.builder("report")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> text + " at level " + ctx.requireAttribute(keys.get(9)))
			.build();
		var builder = GraphAgent.builder(graph(report)).attribute(keys.get(0), ctx -> 0);
		for (int i = 1; i < 10; i++) {
			AttributeKey<Integer> previous = keys.get(i - 1);
			builder.attribute(keys.get(i), ctx -> ctx.requireAttribute(previous) + 1);
		}

		assertThat(builder.build().result("task").output()).isEqualTo("task at level 9");
	}

	@Test
	void builderAttributeDerivedFromAFeatureAttribute() {
		Node<String, String> report = AgentNodes.builder("report")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> text + " for " + ctx.requireAttribute(ACTOR).name())
			.build();
		Agent<String, String> agent = GraphAgent.builder(graph(report))
			.enable(attributeFeature(CALLER, ctx -> new Actor(ctx.getRunId().sessionId())))
			.attribute(ACTOR, ctx -> ctx.requireAttribute(CALLER).delegate("reporter"))
			.build();

		assertThat(agent.result("report", new RunIdentification("alice", "r1")).output())
			.isEqualTo("report for reporter for alice");
	}

	@Test
	void rootContextOfTheRun() {
		ExecutionContext root = TestContexts.root(new RunIdentification("s-1", "r-1"));
		ExecutionContext nested = TestContexts.nested(root, "nested", ExecutionContextPropagation.ISOLATED);
		ExecutionContext subgraph = nested.nested("part");

		assertThat(root.getRoot()).isSameAs(root);
		assertThat(nested.getRoot()).isSameAs(root);
		assertThat(subgraph.getRoot()).isSameAs(root);
	}

	@Test
	void restoreResumeStateOfAnotherType() {
		ExecutionContext context = TestContexts.root(new RunIdentification("s-1", "r-1"));
		assertThat(context.restoreResumeState(OtherResumeState.class)).isNull();
		context.setResumeState(ResumeState.forLeaf(List.of(), Map.of(), null));

		assertThatIllegalStateException().isThrownBy(() -> context.restoreResumeState(OtherResumeState.class))
			.withMessageStartingWith("The resume state of the context at path '' of run")
			.withMessageContaining("is a ResumeState, not a OtherResumeState");
	}

	@Test
	void consumeResumeValueOfTheExpectedType() {
		ExecutionContext context = TestContexts.root();
		Actor actor = new Actor("alice");
		context.setResumeValue(actor);

		assertThat(context.consumeResumeValue(ACTOR_TYPE)).isSameAs(actor);
		assertThat(context.consumeResumeValue(ACTOR_TYPE)).isNull();
	}

	@Test
	void thereCanOnlyBeASingleResumeValue() {
		ExecutionContext root = TestContexts.root();
		root.setResumeValue("of the run");
		ExecutionContext nested = TestContexts.nested(root, "nested", ExecutionContextPropagation.ISOLATED);

		// A resumeValue set by a sub-agent only makes sense if it is derived (by
		// conversion) from
		// the parent resumeValue (which thus should have been consumed). There can only
		// ever be ONE resumeValue
		// for a given run, anywhere in the EC tree
		assertThatThrownBy(() -> nested.setResumeValue("of the subagent")).isInstanceOf(IllegalStateException.class)
			.hasMessage("there is already a pending resumeValue");
	}

	@Test
	void primitiveAttributeKeyIsEqualToWrapperAttributeKey() {
		AttributeKey<Integer> limit = AttributeKey.of("limit", int.class);
		assertThat(limit.type()).isEqualTo(Integer.class);
		assertThat(limit).isEqualTo(LIMIT).hasSameHashCodeAs(LIMIT);
	}

	@Test
	void primitiveAttributeKeyCanBeSetAndOverriddenInNestedContext() {
		AttributeKey<Integer> limit = AttributeKey.of("limit", int.class);
		ExecutionContext root = TestContexts.root();
		root.setAttribute(limit, 10);
		assertThat(root.requireAttribute(limit)).isEqualTo(10);

		ExecutionContextPropagation propagation = ExecutionContextPropagation.builder()
			.attributeValue(limit, 5)
			.build();
		ExecutionContext nested = TestContexts.nested(root, "nested", propagation);
		assertThat(nested.requireAttribute(limit)).isEqualTo(5);
		assertThat(root.requireAttribute(limit)).isEqualTo(10);
	}

	@Test
	void attributeIsImmutableOnceSet() {
		ExecutionContext context = TestContexts.root(new RunIdentification("s-1", "r-1"));
		context.setAttribute(CLOCK, FIXED);

		assertThatIllegalStateException().isThrownBy(() -> context.setAttribute(CLOCK, Clock.systemUTC()))
			.withMessageStartingWith("Attribute 'clock' is already set on the context at path '' of run");
		assertThatIllegalStateException().isThrownBy(() -> context.setAttributes(Map.of(CLOCK, ctx -> FIXED)))
			.withMessageStartingWith("Attribute 'clock' is already set");
		assertThat(context.requireAttribute(CLOCK)).isSameAs(FIXED);
		// Still overridable on a nested context, without changing the parent one
		ExecutionContext nested = TestContexts.nested(context, "nested", ExecutionContextPropagation.ISOLATED);
		nested.setAttribute(CLOCK, Clock.systemUTC());
		assertThat(nested.requireAttribute(CLOCK)).isNotSameAs(FIXED);
		assertThat(context.requireAttribute(CLOCK)).isSameAs(FIXED);
	}

	@Test
	void attributeSetTwiceOnANestedContext() {
		ExecutionContext root = TestContexts.root(new RunIdentification("s-1", "r-1"));
		ExecutionContext nested = TestContexts.nested(root, "nested", ExecutionContextPropagation.ISOLATED);
		nested.setAttribute(CLOCK, FIXED);

		// Only the attributes overridden by the context propagation are skipped
		assertThatIllegalStateException()
			.isThrownBy(() -> nested.setAttributes(Map.of(CLOCK, ctx -> Clock.systemUTC())))
			.withMessageStartingWith("Attribute 'clock' is already set on the context at path 'nested/'");
		ExecutionContext subgraph = nested.nested("part");
		subgraph.setAttribute(CLOCK, FIXED);
		assertThatIllegalStateException()
			.isThrownBy(() -> subgraph.setAttributes(Map.of(CLOCK, ctx -> Clock.systemUTC())))
			.withMessageStartingWith("Attribute 'clock' is already set");
	}

	@Test
	void attributeSetByBothTheBuilderAndAFeature() {
		Agent<String, String> agent = GraphAgent.builder(stampAndGreet())
			.attribute(CLOCK, ctx -> FIXED)
			.enable(attributeFeature(CLOCK, ctx -> Clock.systemUTC()))
			.build();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("invoice").output())
			.havingRootCause()
			.isInstanceOf(IllegalStateException.class)
			.withMessageStartingWith("Attribute 'clock' is already set");
	}

	@Test
	void builderAttributeOverriddenByThePropagationOfANestedAgent() {
		// The clock of the subagent is a default, the outer agent decides where it
		// nests it
		Agent<String, String> nested = GraphAgent.builder(stampAndGreet()).attribute(CLOCK, ctx -> FIXED).build();
		Clock other = Clock.fixed(Instant.parse("2026-01-01T00:00:00Z"), ZoneOffset.UTC);
		ExecutionContextPropagation propagation = ExecutionContextPropagation.DELEGATED.mutate()
			.attributeValue(CLOCK, other)
			.build();
		Agent<String, String> overriding = GraphAgent.builder(graph(AgentNodes.subAgent("nested", nested, propagation)))
			.build();
		Agent<String, String> defaulting = GraphAgent.builder(graph(AgentNodes.subAgent("nested", nested))).build();

		assertThat(overriding.result("invoice").output())
			.isEqualTo("hello, invoice processed at 2026-01-01T00:00:00Z (no locale)");
		assertThat(defaulting.result("invoice").output())
			.isEqualTo("hello, invoice processed at 2026-09-10T12:00:00Z (no locale)");
	}

	@Test
	void reportTurnProgressInvokesTheTurnHooksThenPublishesTheEvent() {
		List<String> reported = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = GraphAgent.builder(graph(turnProgress()))
			.hook((TurnHook) (step, context) -> reported.add("hook " + context.getPath() + step))
			.listener(AgentListener.of(TurnProgressedEvent.class,
					event -> reported.add("event " + event.path() + event.step())))
			.build();

		agent.result("go");

		// Reported by the node, then by the walker once the node completes, the events
		// being received asynchronously
		assertThat(reported).startsWith("hook half")
			.endsWith("event progress")
			.containsExactlyInAnyOrder("hook half", "event half", "hook progress", "event progress");
	}

	@Test
	void interactionRequiredByATurnHookFailsTheRun() {
		List<TurnProgressedEvent> published = new CopyOnWriteArrayList<>();
		Agent<String, String> agent = GraphAgent.builder(graph(turnProgress())).hook((TurnHook) (step, context) -> {
			throw new InteractionRequiredException("Approve?", context.getRunId(), context.getPath());
		}).listener(AgentListener.of(TurnProgressedEvent.class, published::add)).build();

		assertThatExceptionOfType(RunException.class).isThrownBy(() -> agent.result("go"))
			.withCauseInstanceOf(InteractionRequiredException.class);
		assertThat(published).isEmpty();
	}

	private static Node<String, String> turnProgress() {
		return AgentNodes.builder("progress").inputType(String.class).outputType(String.class).action((input, ctx) -> {
			ctx.reportTurnProgress("half");
			return input;
		}).build();
	}

	/**
	 * A feature setting an attribute on the root context of the run, like a tracing
	 * feature its trace id.
	 */
	private static <T> Feature attributeFeature(AttributeKey<T> key, Function<ExecutionContext, T> factory) {
		return features -> features.installHook(new RunHook() {

			@Override
			public void onRunStart(ExecutionContext context) {
				context.setAttribute(key, factory.apply(context));
			}

		});
	}

	/**
	 * Spend one unit of the run, counted in the storage of the root context, failing
	 * beyond the limit of the given context, and return the units spent by the run.
	 */
	private static int spend(ExecutionContext context) {
		int limit = context.requireAttribute(LIMIT);
		return context.getRoot().getStorage().update(SPENT, 0, spent -> {
			Assert.state(spent < limit, "Limit exceeded");
			return spent + 1;
		});
	}

	/**
	 * {@code stamp} requires the clock, {@code greet} uses the locale if the run has one.
	 */
	private static Graph<String, String> stampAndGreet() {
		Node<String, String> stamp = AgentNodes.builder("stamp")
			.inputType(String.class)
			.outputType(String.class)
			.action((work, ctx) -> work + " processed at " + ctx.requireAttribute(CLOCK).instant())
			.build();
		Node<String, String> greet = AgentNodes.builder("greet")
			.inputType(String.class)
			.outputType(String.class)
			.action((text, ctx) -> {
				Locale locale = ctx.getAttribute(LOCALE);
				if (locale == null) {
					return "hello, " + text + " (no locale)";
				}
				return (Locale.FRENCH.equals(locale) ? "bonjour" : "hi") + ", " + text + " (locale " + locale + ")";
			})
			.build();
		return Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, stamp).edge(stamp, greet).edge(greet, g.end));
	}

	private static Graph<String, String> graph(Node<String, String> node) {
		return Graph.builder()
			.inputType(String.class)
			.outputType(String.class)
			.build(g -> g.edge(g.start, node).edge(node, g.end));
	}

	/**
	 * An identity a run acts as.
	 */
	record Actor(String name) {

		/**
		 * The identity of an agent acting on behalf of this one.
		 */
		Actor delegate(String agent) {
			return new Actor(agent + " for " + this.name);
		}

	}

	static class OtherResumeState extends ResumeState {

		OtherResumeState() {
			super(List.of(), Map.of(), null, null, null, NullNode.instance);
		}

	}

}
