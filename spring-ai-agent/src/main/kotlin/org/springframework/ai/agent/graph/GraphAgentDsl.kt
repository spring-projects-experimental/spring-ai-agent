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

package org.springframework.ai.agent.graph

import org.springframework.ai.agent.AbstractAgentBuilder
import org.springframework.ai.agent.Agent
import org.springframework.ai.agent.AgentHook
import org.springframework.ai.agent.AgentInterceptor
import org.springframework.ai.agent.AgentListener
import org.springframework.ai.agent.AttributeKey
import org.springframework.ai.agent.ExecutionContext
import org.springframework.ai.agent.ExecutionContextPropagation
import org.springframework.ai.agent.Feature
import org.springframework.ai.agent.ModelExecutionContext
import org.springframework.ai.agent.SelectionPolicy
import org.springframework.ai.agent.graph.builtins.AgentNodes
import org.springframework.ai.agent.model.ModelAccessor
import org.springframework.ai.agent.model.StructuredResponse
import org.springframework.ai.chat.messages.AssistantMessage
import org.springframework.ai.chat.messages.AssistantMessage.ToolCall
import org.springframework.ai.chat.messages.ToolResponseMessage
import org.springframework.ai.chat.model.ChatModel
import org.springframework.ai.graph.AbstractGraphDsl
import org.springframework.ai.graph.Graph
import org.springframework.ai.graph.Node
import org.springframework.ai.graph.inputType
import org.springframework.ai.tool.ToolCallback
import org.springframework.core.ParameterizedTypeReference

/**
 * Kotlin DSL for building a [GraphAgent], declaring the agent and the nodes and edges of
 * its graph.
 *
 * The nodes created with `node(name) { input, ctx -> }` receive the [ExecutionContext]
 * the agent provides, and the built-in nodes calling a model are not available, so that
 * a graph needing a model does not compile. Nodes created outside of the DSL are checked
 * when the agent is built.
 *
 * ```kotlin
 * val agent = graphAgent<String, Int> {
 *     name("length")
 *     val trim = node<String, String>("trim") { it.trim() }
 *     val length = node<String, Int>("length") { input, ctx -> input.length }
 *     start then trim then length then end
 * }
 * ```
 *
 * @author Sebastien Deleuze
 * @param I the input type of the agent and its graph
 * @param O the output type of the agent and its graph
 * @see modelGraphAgent
 */
inline fun <reified I : Any, reified O : Any> graphAgent(noinline dsl: GraphAgentDsl<I, O>.() -> Unit): GraphAgent<I, O> =
	buildGraphAgent(object : ParameterizedTypeReference<I>() {}, object : ParameterizedTypeReference<O>() {}, dsl)

/**
 * Kotlin DSL for building a [ModelGraphAgent] calling the given [chatModel], declaring
 * the agent and the nodes and edges of its graph.
 *
 * The nodes created with `node(name) { input, ctx -> }` receive the
 * [ModelExecutionContext] the agent provides, and the built-in nodes calling a model,
 * like [ModelGraphAgentDsl.callModel], are available.
 *
 * ```kotlin
 * val agent = modelGraphAgent<String, String>(chatModel) {
 *     tools(weatherTools)
 *     val ask = node<String, String>("ask") { question, ctx ->
 *         ctx.call(UserMessage(question)).text.orEmpty()
 *     }
 *     start then ask then end
 * }
 * ```
 *
 * @author Sebastien Deleuze
 * @param I the input type of the agent and its graph
 * @param O the output type of the agent and its graph
 * @see graphAgent
 */
inline fun <reified I : Any, reified O : Any> modelGraphAgent(chatModel: ChatModel,
		noinline dsl: ModelGraphAgentDsl<I, O>.() -> Unit): ModelGraphAgent<I, O> =
	buildModelGraphAgent(object : ParameterizedTypeReference<I>() {}, object : ParameterizedTypeReference<O>() {},
			{ ModelGraphAgent.builder(it, chatModel) }, dsl)

/**
 * Variant of [modelGraphAgent] with a [ModelAccessor], a lower-level alternative to a
 * [ChatModel], to call the model through a
 * [org.springframework.ai.chat.client.ChatClient] or to switch models per call.
 *
 * @author Sebastien Deleuze
 * @param I the input type of the agent and its graph
 * @param O the output type of the agent and its graph
 */
inline fun <reified I : Any, reified O : Any> modelGraphAgent(modelAccessor: ModelAccessor,
		noinline dsl: ModelGraphAgentDsl<I, O>.() -> Unit): ModelGraphAgent<I, O> =
	buildModelGraphAgent(object : ParameterizedTypeReference<I>() {}, object : ParameterizedTypeReference<O>() {},
			{ ModelGraphAgent.builder(it, modelAccessor) }, dsl)

@PublishedApi
internal fun <I : Any, O : Any> buildGraphAgent(inputType: ParameterizedTypeReference<I>,
		outputType: ParameterizedTypeReference<O>, dsl: GraphAgentDsl<I, O>.() -> Unit): GraphAgent<I, O> {
	lateinit var agentDsl: GraphAgentDsl<I, O>
	val graph = Graph.builder().inputType(inputType).outputType(outputType).build { agentDsl = GraphAgentDsl(it).apply(dsl) }
	return agentDsl.configure(GraphAgent.builder(graph)).build()
}

@PublishedApi
internal fun <I : Any, O : Any> buildModelGraphAgent(inputType: ParameterizedTypeReference<I>,
		outputType: ParameterizedTypeReference<O>, builder: (Graph<I, O>) -> ModelGraphAgentBuilder<I, O>,
		dsl: ModelGraphAgentDsl<I, O>.() -> Unit): ModelGraphAgent<I, O> {
	lateinit var agentDsl: ModelGraphAgentDsl<I, O>
	val graph = Graph.builder().inputType(inputType).outputType(outputType).build { agentDsl = ModelGraphAgentDsl(it).apply(dsl) }
	return agentDsl.configure(builder(graph)).build()
}

/**
 * Base class of [GraphAgentDsl] and [ModelGraphAgentDsl], declaring an agent whose graph
 * runs with a context of type [C].
 *
 * @author Sebastien Deleuze
 * @param I the input type of the agent and its graph
 * @param O the output type of the agent and its graph
 * @param C the type of context the agent provides to the nodes of its graph
 * @param B the type of builder of the agent
 */
abstract class AbstractGraphAgentDsl<I : Any, O : Any, C : ExecutionContext, B : AbstractAgentBuilder<B>>(
		builder: Graph.GraphBuilder<I, O>, @PublishedApi internal val contextType: Class<C>) : AbstractGraphDsl<I, O>(builder) {

	private val customizers = mutableListOf<(B) -> Unit>()

	/**
	 * Create a node named [name] whose [action] needs the context the agent provides.
	 * @param T the input type of the node
	 * @param R the output type of the node
	 */
	inline fun <reified T : Any, reified R : Any> node(name: String, noinline action: (T, C) -> R): Node<T, R> =
		Node.builder(name).inputType<T>().outputType<R>().action(contextType, action).build()

	/**
	 * Create a node running [agent] as a subagent, with its own model, tools and
	 * instructions, on a context nested in the one of the node and derived from it with
	 * [propagation]. The node only needs an [ExecutionContext], so it suits any agent.
	 * @param T the input type of the subagent
	 * @param R the output type of the subagent
	 * @see AgentNodes.subAgent
	 */
	fun <T : Any, R : Any> subAgent(name: String, agent: Agent<T, R>,
			propagation: ExecutionContextPropagation = ExecutionContextPropagation.DELEGATED): Node<T, R> =
		AgentNodes.subAgent(name, agent, propagation)

	/**
	 * Create a node walking [graph] as a subgraph, a fragment of the same agent, on a
	 * nested context. The node needs the context the nodes of [graph] need, checked when
	 * the agent is built.
	 * @param T the input type of the subgraph
	 * @param R the output type of the subgraph
	 * @see AgentNodes.subgraph
	 */
	fun <T : Any, R : Any> subgraph(name: String, graph: Graph<T, R>): Node<T, R> = AgentNodes.subgraph(name, graph)

	/**
	 * Create a node interrupting the run with the payload created by [payload] from its
	 * input, like a question for a human, and returning the value of type [R] the run is
	 * resumed with. The node only needs an [ExecutionContext], so it suits any agent.
	 * @param T the input type of the node
	 * @param R the type of the value the run is resumed with, generic types such as
	 * `List<String>` included
	 * @see AgentNodes.interrupt
	 */
	inline fun <reified T : Any, reified R : Any> interrupt(name: String, noinline payload: (T) -> Any): Node<T, R> =
		AgentNodes.interrupt(name, object : ParameterizedTypeReference<T>() {}, object : ParameterizedTypeReference<R>() {},
				payload)

	/**
	 * Create a node executing [nodes] concurrently until [policy] selects some of them,
	 * like in `parallel("reviews", SelectionPolicy.all(), security, style)`, and returning
	 * the outputs of the selected nodes in declaration order, the other ones being
	 * cancelled.
	 * @param T the input type of the nodes
	 * @param R the output type of the nodes
	 * @see AgentNodes.parallel
	 */
	fun <T : Any, R : Any> parallel(name: String, policy: SelectionPolicy<R>, vararg nodes: Node<T, R>,
			propagation: ExecutionContextPropagation = ExecutionContextPropagation.FORKED): Node<T, List<R>> =
		AgentNodes.parallel(name, nodes.toList(), policy, propagation)

	/**
	 * Create a node executing [nodes] concurrently until [policy] selects some of them,
	 * and combining the outputs of the selected nodes, like in
	 * `parallel("vote", SelectionPolicy.all(), a, b, c) { votes -> majority(votes) }`.
	 * The combiner receives one output per node, in declaration order, `null` for the
	 * nodes not selected.
	 * @param T the input type of the nodes
	 * @param O the output type of the nodes, possibly a supertype of theirs
	 * @param R the combined output type, possibly generic
	 * @see AgentNodes.parallel
	 */
	inline fun <T : Any, O : Any, reified R : Any> parallel(name: String, policy: SelectionPolicy<O>,
			vararg nodes: Node<T, out O>, propagation: ExecutionContextPropagation = ExecutionContextPropagation.FORKED,
			noinline combiner: (List<O?>) -> R): Node<T, R> =
		AgentNodes.parallel(name, nodes.toList(), policy, propagation, combiner,
				object : ParameterizedTypeReference<R>() {})

	/**
	 * Set the [name][org.springframework.ai.agent.Agent.getName] of the agent.
	 * @see AbstractAgentBuilder.name
	 */
	fun name(name: String) = customize { it.name(name) }

	/**
	 * Set the [description][org.springframework.ai.agent.Agent.getDescription] of the agent.
	 * @see AbstractAgentBuilder.description
	 */
	fun description(description: String) = customize { it.description(description) }

	/**
	 * Set an attribute computed by [factory] on each context the agent creates.
	 * @see AbstractAgentBuilder.attribute
	 */
	fun <T : Any> attribute(key: AttributeKey<T>, factory: (ExecutionContext) -> T) =
		customize { it.attribute(key, factory) }

	/**
	 * Enable a feature.
	 * @see AbstractAgentBuilder.enable
	 */
	fun enable(feature: Feature) = customize { it.enable(feature) }

	/**
	 * Install a hook, invoked inline.
	 * @see AbstractAgentBuilder.hook
	 */
	fun hook(hook: AgentHook) = customize { it.hook(hook) }

	/**
	 * Install a listener, notified asynchronously.
	 * @see AbstractAgentBuilder.listener
	 */
	fun listener(listener: AgentListener<*>) = customize { it.listener(listener) }

	/**
	 * Install an interceptor, invoked inline.
	 * @see AbstractAgentBuilder.interceptor
	 */
	fun interceptor(interceptor: AgentInterceptor<*>) = customize { it.interceptor(interceptor) }

	/**
	 * Apply [customizer] to the builder of the agent, once the graph is built.
	 */
	protected fun customize(customizer: (B) -> Unit) {
		customizers += customizer
	}

	@PublishedApi
	internal fun configure(builder: B): B {
		customizers.forEach { it(builder) }
		return builder
	}

}

/**
 * Kotlin DSL declaring a [GraphAgent] and its graph, provided by [graphAgent].
 *
 * @author Sebastien Deleuze
 * @param I the input type of the agent and its graph
 * @param O the output type of the agent and its graph
 */
class GraphAgentDsl<I : Any, O : Any> @PublishedApi internal constructor(builder: Graph.GraphBuilder<I, O>) :
	AbstractGraphAgentDsl<I, O, ExecutionContext, GraphAgentBuilder<I, O>>(builder, ExecutionContext::class.java)

/**
 * Kotlin DSL declaring a [ModelGraphAgent] and its graph, provided by [modelGraphAgent].
 *
 * @author Sebastien Deleuze
 * @param I the input type of the agent and its graph
 * @param O the output type of the agent and its graph
 */
class ModelGraphAgentDsl<I : Any, O : Any> @PublishedApi internal constructor(builder: Graph.GraphBuilder<I, O>) :
	AbstractGraphAgentDsl<I, O, ModelExecutionContext, ModelGraphAgentBuilder<I, O>>(builder,
		ModelExecutionContext::class.java) {

	/**
	 * Add the [org.springframework.ai.tool.annotation.Tool] annotated methods of the given
	 * objects as tools.
	 * @see ModelGraphAgentBuilder.tools
	 */
	fun tools(vararg toolObjects: Any) = customize { it.tools(*toolObjects) }

	/**
	 * Add tools the model can request, executed by the graph.
	 * @see ModelGraphAgentBuilder.toolCallbacks
	 */
	fun toolCallbacks(vararg toolCallbacks: ToolCallback) = customize { it.toolCallbacks(*toolCallbacks) }

	/**
	 * Add tools the model can request, executed by the graph.
	 * @see ModelGraphAgentBuilder.toolCallbacks
	 */
	fun toolCallbacks(toolCallbacks: List<ToolCallback>) = customize { it.toolCallbacks(toolCallbacks) }

	/**
	 * Set the instructions of the agent, sent as a system message with each model call.
	 * @see ModelGraphAgentBuilder.instructions
	 */
	fun instructions(instructions: String) = customize { it.instructions(instructions) }

	/**
	 * Create a node sending its input to the model.
	 * @see AgentNodes.callModel
	 */
	fun callModel(name: String): Node<String, AssistantMessage> = AgentNodes.callModel(name)

	/**
	 * Create a node sending its input to the model, asking for a structured answer of
	 * type [T], generic types such as `List<String>` included.
	 * @see AgentNodes.callModelStructured
	 */
	inline fun <reified T : Any> callModelStructured(name: String): Node<String, StructuredResponse<T>> =
		AgentNodes.callModelStructured(name, object : ParameterizedTypeReference<T>() {})

	/**
	 * Create a node executing the tool calls requested by the model.
	 * @see AgentNodes.executeToolCalls
	 */
	fun executeToolCalls(name: String): Node<List<ToolCall>, ToolResponseMessage> = AgentNodes.executeToolCalls(name)

	/**
	 * Create a node sending the results of tool calls back to the model, unless they
	 * are returned directly.
	 * @see AgentNodes.sendToolResults
	 */
	fun sendToolResults(name: String): Node<ToolResponseMessage, AssistantMessage> = AgentNodes.sendToolResults(name)

}
