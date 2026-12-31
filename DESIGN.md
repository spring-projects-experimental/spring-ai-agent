# Spring AI Agent design

## Key ideas

- **Agents compose agents.** An agent runs other agents as [subagents](#subagents), as nodes of a graph or as tools.
- **Two main use cases for graphs:**
  - **multi-agents orchestration**: a `GraphAgent` without model whose nodes run other agents, each bringing its own model and tools,
  - **agent as a graph**: a `ModelGraphAgent` whose graph is the agent itself, mixing model and tool calls with other steps like deterministic checks or human-in-the-loop interrupts, as an alternative to the more monolithic `ChatClientAgent`.
- **Strongly typed.** Agents, graphs and nodes are typed by their input and output (`Agent<I, O>`, `Graph<I, O>`, `Node<I, O>`), so the compiler checks that each edge connects compatible nodes.
- **The conversation is part of the run.** Each run carries a `Conversation` in its `ExecutionContext`, which the model calls of every agent read and update.
- **Agent-level vs run-level.** The model, tools, instructions and builder attributes belong to an agent and apply wherever it runs: the instructions are sent with each model call, not stored in the conversation, so they are neither propagated to subagents nor persisted in sessions.
  Features belong to a run: the ones of the top-level agent observe the subagents too.
- **Subgraph vs subagent.** A subgraph is a fragment of the *same* agent, sharing its model, tools and conversation.
  A subagent is *another* agent, with its own model, tools, instructions, features and conversation.
  Both run on a context nested in the one of their parent.
- **Java and Kotlin.** [Kotlin extensions and DSL](#kotlin-extensions-and-dsl) are provided where they bring a real benefit.
- **Integrates any agent.** `Agent<I, O>` can expose an existing `ChatClient`, see [Integration with `ChatClient`](#integration-with-chatclient), or external and remote agents, for example through [A2A](#a2a).
- **A virtual thread-friendly programming model**, for both synchronous and asynchronous runs, while providing Java 17 compatibility if needed.

## Vocabulary

The terms are aligned with the [turn status](https://spring-ai-community.github.io/spring-ai-session-extensions/latest-snapshot/turn/turn-status/) of Spring AI Session Extensions.

- **Run**: the work of an agent for one input, identified by a `RunIdentification` across its attempts, the first one and the resumed ones, see `AgentRun`.
- **Turn**: what one attempt of an agent does, from its input to its output, like from a user message to the last answer of the model, with every tool call in between.
  A subagent runs a turn nested in the one of its parent.
- **Tool round**: a tool call request of the model and the results of its tool calls.
- **Step**: a part of a turn ending at a point the turn can be resumed from, like a completed graph node, a completed tool call, a tool call request or a completed tool round of a `ChatClientAgent`, or an A2A task asking for input.
  Agents report the end of each step with `ExecutionContext#reportTurnProgress(step)`, which invokes the `TurnHook`s, like the one of the `SessionFeature` saving a checkpoint, then publishes a `TurnProgressedEvent`.
  The conversation and storage of the context are then enough to resume the turn: the name of a step, like the one of a graph node, `tool-call-request`, `tool-call` or `tool-round`, only tells hooks and listeners what completed, and is not unique.
- **Resume state**: a checkpoint, the chain of the states of the nested contexts of the run, from the root one to the innermost one, see `ResumeState`.
  Each level but the innermost one is a `ParentResumeState`, naming the nested context its child resumes in, like the graph node running a subagent.
  A level can omit its conversation when it is held elsewhere: by a session for the main one, or by the parent level for a subgraph.

## Agents

`Agent<I, O>` is the entry point of the framework:

```java
AgentRunResult<O> result(I input);                                              // synchronous
<R> AgentRunResult<O> resumeResult(RunIdentification runId, R value);           // resume an interrupted run, synchronous

AgentRun<O> run(I input);                                                       // asynchronous, see Asynchronous runs
<R> AgentRun<O> resumeRun(RunIdentification runId, R value);                    // resume an interrupted run, asynchronous

AgentRunResult<O> nestedResult(I input, ...);                                   // as a subagent
<R> AgentRunResult<O> resumeNestedResult(..., R value);                         // resume as a subagent
```

A run starts with an input or resumes with a value, top-level, synchronously or asynchronously, or nested in another run.
A nested invocation is always synchronous, since it is part of the run of its parent, whose thread, event stream and cancellation it shares.

| | Top-level, synchronous | Top-level, asynchronous | Nested, synchronous |
| --- | --- | --- | --- |
| Start | `result(input, runId)` | `run(input, runId)` | `nestedResult(input, parent, name)` |
| Resume | `resumeResult(runId, value)` | `resumeRun(runId, value)` | `resumeNestedResult(parent, name, value)` |

The framework provides the following kinds of agents:

| Agent | Use case | Tool loop | Built with |
| --- | --- | --- | --- |
| `GraphAgent` | Orchestrating subagents | None: no model, tools or instructions | `GraphAgent.builder(graph)` |
| `ModelGraphAgent` | Compose your `Agent` as a `Graph` | Owned by the graph, like `ToolCallLoop.create()` | `ModelGraphAgent.builder(graph, chatModel or modelAccessor)`, then `.tools(..)`, `.toolCallbacks(..)`, `.instructions(..)` |
| `ChatClientAgent` | Expose `ChatClient` as an `Agent` (to use it as a subagent for example) | Owned by the client, with its advisors | `ChatClientAgent.of(chatClient[, outputType])` or `builder(chatClient)` |
| `A2ARemoteAgent` | Expose a remote A2A agent as an `Agent` | Owned by the remote agent | `A2ARemoteAgent.builder(agentCard)`, then `.inputType(..)` and `.outputType(..)`, or converters |

```java
Agent<String, String> researcher = ModelGraphAgent.builder(ToolCallLoop.create(), chatModel)
    .tools(new WeatherTools()).build();
Agent<String, String> reviewer = ChatClientAgent.of(reviewerClient);
Graph<String, String> graph = Graph.sequence(AgentNodes.subAgent("research", researcher))
    .then(AgentNodes.subAgent("review", reviewer))
    .build();
Agent<String, String> agent = GraphAgent.builder(graph).build();

String answer = agent.result("Weather in Paris?").output();
```

- A `RunIdentification` has a **session id**, keying the conversation kept by the `SessionFeature`, and a **run id**, keying its [checkpoints](#durability-and-human-in-the-loop).
  Both are generated when not given.
- **`AbstractAgent<I, O>`** is the base class of the agents.
- **`ChatClientAgent`** sends the whole conversation followed by its input through the client, and appends to the conversation like a `ModelExecutionContext`: the input once the model requests tool calls, then each complete tool round, and the final reply once the client responded, with the input if no tool call was requested.
  The final reply is the one of the response of the client, so as modified by its advisors, like one redacting it, and without the replies an advisor rejected before calling the model again, like the `StructuredOutputValidationAdvisor`.
  Its instructions are the `defaultSystem` of the client, and no memory advisor should be configured, since the conversation already carries the history.
  The model calls and tool callbacks of the client go through the interceptors of the run and publish their events.
  Its tool loop, with the tool call limits, confirmations, observations and exception processing of its `ToolCallingManager`, executes the tools of the request with `ToolsContext#executeToolCall`, like a `ModelExecutionContext`.
  `inputType(type[, inputMapper])` makes it take any input type, sent as the text of the user message, and `promptInput()` makes it take a `Prompt`.

### Run result

`result(..)`, `resumeResult(..)` and `AgentRun#result()` return an `AgentRunResult<O>`, also carried by the `RunCompletedEvent` of an asynchronous run.
Besides `runId()` and `output()`:

- **`messages()`** is the main conversation once the run completed, session history included.
  For the messages of the run alone, read `AgentRun#messages()`, the messages appended to the main conversation during the run, or the `MessageEvent`s, which also include the private conversations of subagents.
- **`usage()`** sums the model calls of the run, subagents included, the ones restored from a checkpoint on resume included.
- **A subagent** gets the run id of its parent, and the messages and usage of its nested context.

## Execution contexts

An `ExecutionContext` is created when an attempt to run an agent starts, and ends with that attempt.
It holds what a run shares: the run identification, the `ExecutionPipeline` publishing the [events](#features), whether the model streams its responses, the `Conversation`, its own `SerializableStorage`, typed [attributes](#attributes), its parent and root contexts, and its `getPath()` from the root, like `research/`.
Advisors find it under `ExecutionContext.KEY`, with `ExecutionContext.from(Map)`.
It is not part of the `ToolContext` of tools, which can be serialized, for example by MCP tools: tools implementing `AttributeAwareToolCallback` get the attributes instead, and a `ToolCallInterceptor` the whole context.

Contexts form a tree: the **root context** of the top-level agent, and the **nested contexts**, each with a parent, created for:

- **a subagent**, with `ExecutionContext.nested(parent, pipeline, name, propagation)`: another agent, whose conversation is its own, derived from the one of its parent by its [propagation](#subagents),
- **a subgraph**, with `context.nested(name)`: a fragment of the same agent, sharing the conversation of its parent,
- **a parallel branch**, created by `ParallelExecution`: like a subgraph, but with a conversation derived by a [propagation](#subagents), see [Parallel execution](#parallel-execution).

`getParent()` is `null` for the root context only, and `getPath()` is empty for the root context only.
An `AgentLifecycleEvent` carries the path of the context of its agent, so its path is empty for the top-level agent and not empty for a subagent.

**`ModelExecutionContext`** adds model calls and tool execution, without exposing the model or the tools: `call()`, `call(Message)`, `callStructured(Message, type)`, `executeToolCalls(List<ToolCall>)` and a read-only `getToolCallbacks()`.

- A call sends the instructions as a system message, followed by a snapshot of the conversation, calls the model outside of the conversation lock, then appends the request and the reply in a single update.
- A reply with tool calls is kept pending in the storage of the context owning the conversation, shared with its subgraphs, see `getPendingToolCallRequest()`, until `executeToolCalls(..)`, or the next call, sends its results: the tool call request and its results are then appended in a single update, so the conversation only holds complete tool rounds, also when resuming from a checkpoint.
  A pending request whose results are not sent is appended before the next model call or at the end of the turn, with the result `No result was recorded for this tool call.` for each of its tool calls, like the session extensions do.
  `AbstractAgent` completes the turn of each agent, so a custom agent running on a `ModelExecutionContext` gets it too.
- `callStructured(..)` also sends format instructions, not stored either, and keeps the tools available: its `StructuredResponse<T>` holds the converted value, or the tool calls to execute.
- `executeToolCalls(..)` returns the message of a `ToolExecutionException` caused by a `RuntimeException`, thrown by a failing `@Tool` method or function, as the result of the call, like a `ChatClient` does by default, so the model can recover.
  Other exceptions, like a tool name unknown to the agent, fail the call.
- Tools configured with `returnDirect=true` are not supported, since the model always gets the result of its tool calls: building the tools of an agent fails with the names of such tools.
- The model is called through a `ModelAccessor`: `SimpleModelAccessor` wraps a `ChatModel`, and a custom one can switch models per call.
- `callModel(List<Message>, ChatOptions)` calls the model with messages and optional options built by the caller, through the interceptors of the run, publishing its events and adding its usage, without the instructions, options and tools of the context, and leaves the conversation unchanged; `appendModelReply(..)`, `appendToolRound(..)` and `appendPendingToolCallRequest()` then append the messages with the rules above.
  A `ChatClientAgent` runs on a `ModelExecutionContext` too, without instructions nor tools, whose prompts are built by the advisors of its client, so both agents share the same model calls and conversation rules, while `ExecutionContext` stays free of model concerns for the agents that do not call a model, like A2A ones.

## Graphs

`Node<I, O>` and `Graph<I, O>`, in the `spring-ai-graph` module, have no context type parameter: a node declares the context it needs, and the agent running the graph provides it.
The `spring-ai-agent-graph` module provides the graph-based agents and their built-in nodes, on top of the `spring-ai-agent-core` one: its `GraphWalker`, stateless and thread-safe, executes a graph.

- A node action is `action(I -> O)` or `action(contextType, (I, C) -> O)`.
  `AgentNodes.builder(..)` adds `action((I, ExecutionContext) -> O)` and `actionWithModel((I, ModelExecutionContext) -> O)`.
  A `GraphAgent` fails to build if a node needs a `ModelExecutionContext`.
- An edge is `g.edge(from, to)`, a `conditionalEdge(..)` taken only when the output of `from` matches, or a `transformingEdge(..)` converting it to the input of `to`.
  Outgoing edges are tested in the order they were added, and cycles are allowed, like in `ToolCallLoop.create()`.

  ```java
  Node<String, Forecast> forecast = AgentNodes.builder("forecast")
      .inputType(String.class)
      .outputType(Forecast.class)
      .actionWithModel((city, ctx) -> ctx.callStructured(new UserMessage("Forecast in " + city), Forecast.class).value())
      .build();
  Node<Forecast, Boolean> umbrella = AgentNodes.builder("umbrella")
      .inputType(Forecast.class)
      .outputType(Boolean.class)
      .action(f -> !f.sunny())
      .build();
  Graph<String, Boolean> graph = Graph.builder()
      .inputType(String.class)
      .outputType(Boolean.class)
      .build(g -> g.edge(g.start, forecast).edge(forecast, umbrella).edge(umbrella, g.end));
  // g.edge(g.start, umbrella) does not compile: the String input is not a Forecast
  ```

- A linear graph is built with `Graph.sequence(firstNode).then(node)…build()`, and `transform(fn)` converts the value between two steps.
  A sequence starting with a conversion needs `Graph.sequence().inputType(..)`, and one ending with a conversion needs `outputType(..)`, since the result type of a function is not known at runtime.
  A node appears once in a sequence, since repeating it would make a cycle: use `Graph.builder()` for that.

  ```java
  Graph<String, Approval> graph = Graph.sequence().inputType(String.class)
      .transform(topic -> "Write a short poem about " + topic)
      .then(draft)                                  // Node<String, AssistantMessage>
      .transform(AssistantMessage::getText)
      .then(approve)                                // Node<String, Approval>
      .build();
  ```

- **Built-in nodes**: `AgentNodes.callModel(..)`, `callModelStructured(..)`, `executeToolCalls(..)`, `sendToolResults(..)` and the `ToolCallLoop` graph need a model, while `AgentNodes.subAgent(..)`, `contributeMessage(..)` and `interrupt(..)` do not, and `subgraph(..)` needs what its graph needs.
  The structured `ToolCallLoop.create(Forecast.class)` ends on the converted value of the final answer, and a `String` output type keeps a text answer, without format instructions.
- **Business types**: `ToolCallLoop.builder()` builds the tool call loop for any input and output types, with `inputType(type[, inputMapper])` and `outputType(type)`, `ToolCallLoop.create([outputType])` being shortcuts for a `String` input.
  The `inputMapper` function creates the text of the user message from the input.
  Without it, a `String` input is sent as is and any other input as JSON, the instructions of the agent describing the task.
  `ModelGraphAgent.builder(ToolCallLoop.builder().inputType(Trip.class).outputType(Forecast.class).build(), chatModel).build()` builds an `Agent<Trip, Forecast>`.
  `ToolCallLoop` also defines the names of its nodes, for interceptors and listeners.
- **`AgentNodes.subgraph(name, graph)`** walks a fragment of the same agent on a `nested(name)` context, sharing its model, tools, instructions, conversation, attributes and pipeline, with its own storage.
  Its boundaries are the `Node*Event`s of its node.
  **`AgentNodes.subAgent(..)`** runs a [subagent](#subagents) instead.
- **`AgentNodes.parallel(..)`** runs nodes at once, then joins their outputs, see [Parallel execution](#parallel-execution).

### Parallel execution

A graph has a single cursor, so parallel steps are run by a **composite node**, created by `AgentNodes.parallel(..)`, returning once its branches all ended.
A branch is any node, like a `subgraph(..)` or a `subAgent(..)`.
Fork and join edges are not supported: they would make the walker a multi-cursor scheduler and break the single path of a resume state.

```java
// All: the outputs of every branch, in declaration order
Node<String, List<Review>> reviews = AgentNodes.parallel("reviews", List.of(security, perf, style),
    SelectionPolicy.all());

// Race: the first successful output wins, the other branches are cancelled
Node<String, List<Answer>> fastest = AgentNodes.parallel("fastest", List.of(modelA, modelB),
    SelectionPolicy.first());

// Quorum: the outputs of the branches that succeeded within 30 seconds, at least 2
Node<String, List<Answer>> answers = AgentNodes.parallel("answers", List.of(modelA, modelB, modelC),
    SelectionPolicy.atLeast(2, Duration.ofSeconds(30)));

// Combiner: the outputs of nodes of different types, at the index of their node
Node<String, Trip> trip = AgentNodes.parallel("trip", List.<Node<String, ?>>of(flights, hotels),
    SelectionPolicy.all(), outputs -> new Trip((Flight) outputs.get(0), (Hotel) outputs.get(1)), Trip.class);
```

- **Selection.** A `SelectionPolicy` decides which branches to select, and when to stop waiting for the other ones, which are then cancelled.
  It is consulted before the branches start, then on each completion, and once when its optional timeout elapses, with the `BranchState` of every branch: its name, completion order, and output or failure.
  It returns a `Selection`: keep waiting, select branches by index, fail with an exception thrown as is, or declare itself unsatisfiable, failing with an `IllegalStateException` caused by the branch failures.
  The built-in policies are `all()`, `first([n])`, `firstMatching([n, ]predicate)`, `atLeast(n[, timeout])` and `succeededWithin(timeout)`.
  `withTimeout(timeout)` gives any policy a timeout: a policy still waiting once it elapsed cannot be satisfied.
- **Outputs.** Without a combiner, a parallel node returns the selected outputs in declaration order, its nodes having the same output type.
  A combiner turns them into the output of the node, like a majority vote, or a plan made of the outputs of nodes of different types, with the output type restoring it on resume.
  It receives one output per node, in declaration order, `null` for the nodes not selected, so that the output of a given node is at its index.
- **Contexts.** Each branch runs on its own thread, virtual on Java 21+, and on a nested context named `name[branch]`, like `reviews[security]/`.
  Its conversation is `FORKED` by default, or `ISOLATED`, and never merged back: branches join through their outputs only, so `DELEGATED` is rejected.
- **Nodes.** Each branch walks a graph made of its node only, so the node goes through the `NodeInterceptor`s, publishes its `Node*Event`s and counts against `GraphWalker.MAX_ITERATIONS`.
  Branch nodes must be thread-safe.
- **Failure.** Branches not selected are cancelled by interrupting their threads, and the node returns or throws once they all ended, even after a timeout, so no branch event follows the last event of the node.
  With `SelectionPolicy.all()`, the first failure is thrown as is, while `first()` and the other policies ignore failures as long as enough branches may succeed.
  An `InteractionRequiredException` is thrown at once, whatever the policy.
- **Durability.** A parallel node is atomic: no checkpoint is saved within its branches, where the `ParallelExecution.BRANCH` attribute is set, so a run resumes by executing it again as a whole.
  The tools of the completed branches are executed again, a parallel node first in its run cannot be resumed after an interruption, and at most one branch should interrupt the run.

### Kotlin extensions and DSL

Kotlin extensions with reified type parameters replace the class or `ParameterizedTypeReference` arguments of the Java API, capturing generic types: `inputType<..>()` and `outputType<..>()` of the node, graph and sequence builders, `toolCallLoop<I, O>([inputMapper])`, `callStructured<T>(..)`, `consumeResumeValue<R>()`, `attributeKey<T>(..)` and `storageKey<T>(..)`.

```kotlin
val forecasts = AgentNodes.builder("forecasts")
    .inputType<List<String>>()
    .outputType<List<Forecast>>()
    .actionWithModel { cities, ctx -> ctx.callStructured<List<Forecast>>(UserMessage("Forecasts in $cities")).value() }
    .build()
val agent = ModelGraphAgent.builder(toolCallLoop<List<Trip>, List<Forecast>>(), chatModel).build()
```

The `graph<I, O> { }`, `graphAgent<I, O> { }` and `modelGraphAgent<I, O>(chatModel) { }` DSLs build a graph, or an agent with its graph, without builders.
`node<I, O>(name) { input, ctx -> }` receives the context the agent provides, the built-in nodes mirror `AgentNodes`, the model ones being only available in `modelGraphAgent`, and edges are chained with `then` or added with `edge(..)` and `transformingEdge(..)`.
Nodes created outside of the DSL are checked when the agent is built.

```kotlin
val agent = modelGraphAgent<String, Boolean>(chatModel) {
    instructions("You are a weather forecaster")
    val forecast = node<String, Forecast>("forecast") { city, ctx -> ctx.callStructured<Forecast>(UserMessage("Forecast in $city")).value() }
    val umbrella = node<Forecast, Boolean>("umbrella") { !it.sunny() }
    start then forecast then umbrella then end
}
```

## Subagents

A subagent runs on a context nested in the one of its parent, created by its `createNestedContext(..)`, `ExecutionContext.nested(parent, pipeline, name, propagation)` by default, in two ways:

| | `AgentNodes.subAgent(name, agent[, propagation])` | `AgentTools.asToolCallback(agent)` |
|---|---|---|
| Who decides to call it | The *graph* | The *model* of the parent agent |
| Input and output | The typed input and output of the agent | JSON arguments chosen by the model, the output serialized as JSON |
| Propagation | `DELEGATED` by default | `ISOLATED`: the agent only knows what the model passes |
| Path of the context | The node name | The tool name, after the required `name(..)` and `description(..)` of the agent |

### `ExecutionContext` propagation

An `ExecutionContextPropagation` decides what the conversation of a subagent starts from, and which attributes it overrides.
The run identification comes from the parent, the pipeline and attributes are inherited, and each context has its own storage.
The model, tools and instructions never are inherited.

| Mode | Conversation of the subagent |
|---|---|
| `DELEGATED` | Starts from a copy of the parent's messages. On completion, only its request and final answer are appended to the parent, not its tool exchanges. |
| `FORKED` | Starts from a copy of the parent's messages, nothing goes back to the parent. |
| `ISOLATED` | Starts empty: the black-box behavior. |
| Custom | `ExecutionContextPropagation.builder()`, `DELEGATED` by default, or `mutate()` of another mode, overrides attributes with `attribute(..)` or `attributeValue(..)`, and seeds a private conversation with `messages(..)`. |

```java
ExecutionContextPropagation propagation = ExecutionContextPropagation.builder()
    .messages(parent -> List.of(new SystemMessage("Notes: " + summary(parent))))  // seeded, private
    .attributeValue(GraphWalker.MAX_ITERATIONS, 5)                                // a lower limit
    .build();
Node<String, String> pack = AgentNodes.subAgent("pack", packer, propagation);
```

- **The parent conversation and attributes are never touched while the subagent runs**: overridden attributes are set on the nested context only, and only `DELEGATED` writes to the parent conversation, on completion.
  The propagation is applied again when a run resumes inside the subagent.
  Messages are handed over to and from subagents without their `ReasoningPart`s, which some providers bind to the agent they were produced for.
- **Only the main conversation** goes through the `ConversationInterceptor`s and is kept by the `SessionFeature`: private conversations are neither part of the one of the session nor compacted, only held by the checkpoints taken inside their subagent.
  Their messages are still published as `MessageEvent`s, with `mainConversation()` false, on the path of the subagent, while the exchange appended by `DELEGATED` is published on the path of the parent, and is the only part of the subagent that can be in `AgentRun#messages()`.
- **Events.** A subagent publishes `Agent*Event`s, not `Run*Event`s, within the `Node*Event`s or `ToolCall*Event`s of its parent, to the listeners and event stream of the outer run.
- **Features.** The ones of the subagent apply during its invocation, within the ones of the outer agents.
  A subagent has no run of its own, so invoking one whose features install `RunHook`s, like the `SessionFeature`, fails with an `IllegalStateException` instead of silently ignoring them: such features are enabled on the top-level agent.
- **Failure and interruption.** An exception fails the node or tool call of the parent.
  An interrupt reaches the caller of the top-level agent, and resuming re-enters the subagent.

### Integration with `ChatClient`

`ChatClientAgent`, in the `spring-ai-agent-chatclient` module, lets a `GraphAgent` orchestrate existing `ChatClient`s as subagents, each with its own model, tools and advisors.

```java
Agent<String, Forecast> forecaster = ChatClientAgent.of(forecasterClient, Forecast.class);
Agent<String, String> advisor = ChatClientAgent.of(advisorClient);
Graph<String, String> graph = Graph.sequence(AgentNodes.subAgent("forecast", forecaster))
    .transform(Forecast::toString)
    .then(AgentNodes.subAgent("advise", advisor))
    .build();
Agent<String, String> agent = GraphAgent.builder(graph).build();
```

Conversely, `AgentTools.asToolCallback(agent)` lets a plain `ChatClient` run any `Agent<I, O>` as a tool, in a run of its own.
Since model providers require tools to take a JSON object, an input type that does not map to one, like `String`, is the `input` property of the tool arguments.

```java
ChatClient client = ChatClient.builder(chatModel)
    .defaultTools(AgentTools.asToolCallback(subAgent))   // any Agent<I, O>
    .build();
```

## A2A

The `spring-ai-agent-a2a-client` and `spring-ai-agent-a2a-server` modules map an `Agent` to an [A2A](https://a2a-protocol.org/) agent, in both directions, on top of the A2A Java SDK.
An A2A task is a run: its `contextId` is the session id and its id is the run id, an input-required task is an interrupted run, and the answering message resumes it.

### Calling a remote A2A agent

`A2ARemoteAgent` exposes the remote agent of an `AgentCard` as an `Agent<I, O>`, usable as a subagent, a graph node or a tool, named and described by its card.

```java
Agent<Trip, String> planner = A2ARemoteAgent.builder(agentCard)
    .inputType(Trip.class)          // sent as a DataPart
    .outputType(String.class)       // the text of the single artifact of the task
    .build();
Graph<Trip, String> graph = Graph.sequence(AgentNodes.subAgent("plan", planner))
    .then(AgentNodes.subAgent("review", reviewer))
    .build();
```

- **Conversions.** By default, a `String` input is sent as a `TextPart`, any other value as a `DataPart`, and each element of an `Iterable` as a part of its own.
  The default output is the text of the single artifact, or with `outputElementType(String.class)` one text per artifact.
  Other types need `inputConverter(..)`, `outputConverter(..)` or `outputElementConverter(..)`, the input converter also converting the resume values.
  `A2ANativeRemoteAgent` is the underlying `Agent<List<Part<?>>, List<Artifact>>`, in protocol types.

  ```java
  Agent<String, Forecast> forecaster = A2ARemoteAgent.builder(agentCard)
      .inputType(String.class)
      .outputConverter(Forecast.class, (artifacts, ctx) -> toForecast(artifacts.get(0)))
      .build();
  ```

- **Client.** It uses the JSON-RPC transport by default, customized with `configureClient(..)`, and waits 5 minutes for the task to end, or the `timeout(..)` of the builder.
  It calls the remote agent with streaming when the run streams its model responses, like with `run(..)`, and with a blocking call otherwise.
- **Human in the loop.** A task asking for input or authentication interrupts the run with an `InteractionRequiredException`, whose payload is the text of the status message, after saving a checkpoint, so a `SessionFeature` with checkpointing must be enabled on the top-level agent.
  Resuming the run sends the resume value to the same task.

  ```java
  Agent<Trip, String> agent = GraphAgent.builder(graph)
      .enable(SessionFeature.builder(sessionService).checkpointing(true).build())
      .build();
  try {
      agent.result(trip, runId);
  }
  catch (InteractionRequiredException ex) {     // ex.getPayload(): "Confirm the booking?"
      agent.resumeResult(runId, "Yes");
  }
  ```

- **Run.** The sent and received messages are appended to the conversation of the run, and each event of the client is published as an `A2AClientEvent`.
  A failed, rejected or canceled task fails the run with a `RunException`, and cancelling the run cancels the task.

### Exposing an agent with A2A

`AgentExecutorAdapter` is an A2A SDK `AgentExecutor` running an `Agent<List<Part<?>>, List<Artifact>>`, and `ConvertingAgent` adapts any agent to these protocol types.

```java
Agent<List<Part<?>>, List<Artifact>> a2aPlanner = ConvertingAgent.builder(planner)  // Agent<Trip, Itinerary>
    .enable(SessionFeature.builder(sessionService)  // conversation kept per A2A contextId
        .checkpointing(true)                        // tasks asking for input are resumed
        .build())
    .build();
AgentExecutor executor = AgentExecutorAdapter.builder(a2aPlanner).build();  // given to the A2A SDK request handler
```

- **Conversions.** By default, a single `TextPart` is converted to a `String` input and a single `DataPart` to the input type, while a `String` output becomes an artifact with a `TextPart`, a `List` one artifact per element, and any other value an artifact with a `DataPart`.
  `inputConverter(..)`, `outputConverter(..)` and `outputElementConverter(..)` replace them.
- **Human in the loop.** An interruption of the agent moves the task to input-required, with its payload converted to parts by the `interruptionPayloadConverter(..)`, and the next message of the task resumes the run with its parts converted by the `resumeValueConverter(..)`, which requires a `SessionFeature` with checkpointing.
  A session then has [one run at a time](#durability-and-human-in-the-loop), so an A2A context has one task at a time: a task sent while another one of its context is working or waiting for input fails.
  Cancelling a task waiting for input does not free its session, whose question must be abandoned.
- **Features.** The wrapped agent runs as a subagent, so the run-level features, like the `SessionFeature`, are enabled on the `ConvertingAgent`.
- **Task.** Every call is handled as a task, completed with the artifacts of the output, or failed when the run fails, and cancelling the task cancels the run.

### Serving an agent with Spring Boot

`spring-ai-agent-a2a-server-autoconfigure` serves each `AdvertisedAgent` bean, an agent card with its request handler, over the A2A transports on the classpath: `spring-ai-agent-a2a-server-jsonrpc`, `spring-ai-agent-a2a-server-httpjson` and `spring-ai-agent-a2a-server-grpc`.

```java
@Bean
AdvertisedAgent planner(Agent<Trip, Itinerary> planner, ExecutorService executorService) {
    AgentCard card = AgentCard.builder()
        .name("planner")
        .supportedInterfaces(List.of(new AgentInterface("JSONRPC", "http://localhost:8080/planner")))
        // description, version, capabilities, skills, ...
        .build();
    return AdvertisedAgent.of(card, planner, executorService);  // converted with the ConvertingAgent defaults
}
```

- **Conversions.** `AdvertisedAgent.of(..)` adapts the agent with a default `ConvertingAgent`, unless it already exposes A2A types, like a `ConvertingAgent` built with its own converters or features.
- **Interfaces.** Each 1.0 interface of the card is served by the transport of its protocol binding: JSON-RPC and HTTP+JSON as Spring Web MVC functional endpoints on the path of the interface URL, and gRPC as an `A2AGrpcService` bean, a `BindableService` to serve with a gRPC server.
  The request handler is shared by the transports, so a task is visible over all of them.
- **Agent card.** The card is served at `/.well-known/agent-card.json` for a single agent, and at `/{agentName}/.well-known/agent-card.json` for several.
- **Tasks.** Tasks are kept in memory, and push notifications are not supported.

`spring-ai-agent-a2a-test-support` provides an in-process transport, `InProcessClientTransport`, to test a client against an A2A server without network.

## Features

A **`Feature`** installs into the `ExecutionPipeline` of an agent, with `installHook(..)`, `installListener(..)` and `installInterceptor(..)`:

| Mechanism | Purpose | Execution |
| --- | --- | --- |
| [Hooks](#hooks) (`AgentHook`) | Participate at the boundaries of a run, read and change its context | Inline, fail-fast, in installation order, the ones of a parent first |
| [Interceptors](#interceptors) (`AgentInterceptor<J>`) | Wrap operations, change their arguments or result, retry or skip them | Inline, fail-fast, the last installed outermost, the ones of a parent outermost |
| [Listeners](#listeners) (`AgentListener<E>`) | Logging, tracing, metrics, user interfaces, evaluation | Asynchronous, with the event only, failures logged and isolated |

A feature can implement the interfaces it needs and install itself, like an `AuditFeature implements Feature, RunHook, TurnHook`.
It is enabled with `.enable(feature)` on an agent builder, or a lambda: `.enable(pipeline -> pipeline.installHook(..).installInterceptor(..))`.
The `.hook(..)`, `.listener(..)` and `.interceptor(..)` builder shortcuts enable a single one.

| Feature | Extension points |
| --- | --- |
| `SessionFeature` | `RunHook#onRunStart` restores the conversation of the session, a `ConversationInterceptor` only allows appending to it, and `RunHook#onRunCompletion` appends the messages of the run to it, then compacts it if configured |
| `SessionFeature` with checkpointing | `RunHook#onRunStart` starts a turn of the session and also restores the latest checkpoint of the run, `TurnHook#onTurnProgress` appends the messages of each [step](#vocabulary) with a checkpoint, and the other `RunHook` callbacks end the turn as completed, failed, cancelled or waiting for an answer |

**Events** are immutable records implementing `AgentEvent`, an open interface, carrying a `path()`, typically the one of their context, published once with `context.getPipeline().publish(event)`.
Each listener interface routes the events of its concern to its methods with `instanceof` checks, so a concern added by another module follows the same pattern without changing the core.

| Events | Published | Listener | Hook | Interceptor |
| --- | --- | --- | --- | --- |
| `RunStartedEvent`, `RunCompletedEvent`, `RunFailedEvent`, `RunInterruptedEvent` | By the top-level agent only, when the run starts or resumes, and when it ends | `RunListener` | `RunHook` | |
| `AgentStartedEvent`, `AgentResumedEvent`, `AgentCompletedEvent`, `AgentFailedEvent`, `AgentInterruptedEvent` | By every agent, the top-level one and subagents, around its invocation | `AgentLifecycleListener` | `AgentLifecycleHook` | |
| `TurnProgressedEvent` | At the end of each [step](#vocabulary) of a turn: when a graph node completes, when the model of a `ChatClientAgent` requests tool calls, before executing a tool call following a completed one of the same request, when the tool round of a `ChatClientAgent` completes, or when the task of an `A2ANativeRemoteAgent` asks for input or authentication | `AgentListener<TurnProgressedEvent>` | `TurnHook` | |
| `NodeStartedEvent`, `NodeCompletedEvent`, `NodeFailedEvent` | Around each node execution | `NodeListener` | | `NodeInterceptor` |
| `ModelCallStartedEvent`, `ModelCallCompletedEvent`, `ModelCallFailedEvent` | Around each model call | `ModelListener` | | `ModelCallInterceptor` |
| `ModelFrameEvent` | For each content frame of a model response: its deltas with model streaming, then its complete frames | `ModelListener` | | |
| `MessageEvent` | By the conversation, for each message appended to it, the private conversations of subagents included, see `mainConversation()` | `ConversationListener` | | `ConversationInterceptor` |
| `ToolCallStartedEvent`, `ToolCallCompletedEvent`, `ToolCallFailedEvent` | Around each tool call, by a graph or a `ChatClient` | `ToolListener` | | `ToolCallInterceptor` |

### Hooks

Hooks get the `ExecutionContext`, which they can change, like setting an attribute or restoring a resume state, and run inline on the agent thread, or on the thread of a [parallel branch](#parallel-execution): an exception thrown by a hook fails the run.
They are named `on` + the event published right after them, while `before`/`after`/`around` is reserved for interceptors.

| Scope | Hooks | Listeners |
| --- | --- | --- |
| Top-level agent | `RunHook` | `RunListener` |
| Every agent | `AgentLifecycleHook` | `AgentLifecycleListener` |
| Subagents only | `AgentLifecycleHook` checking `context.getParent() != null` | `AgentLifecycleListener` checking `!event.path().isEmpty()` |

- **`RunHook`** (`onRunStart`, `onRunCompletion`, `onRunFailure`, `onRunCancellation`, `onRunInterruption`) is invoked on the root context, each resumption included.
  In `onRunStart`, `ExecutionContext#getInputValue()` is `null` when the run is started by a resume call.
  **`AgentLifecycleHook`** (`onAgentStart`, ...) is invoked for every agent invocation.
  A subgraph is part of the same agent, so its nested context invokes no `AgentLifecycleHook`.
- **Exactly one terminal callback** is invoked on each hook whose start callback returned normally, so a hook releasing what it set up must do it in all of them.
  `onRunCancellation` calls `onRunFailure` by default, for hooks handling a cancellation like any other failure.
  A hook whose start callback throws must clean up itself.
- **`TurnHook#onTurnProgress(step, context)`** is invoked at the end of each [step](#vocabulary) of a turn, before the `TurnProgressedEvent`, at any nesting level, see `ExecutionContext#reportTurnProgress(step)`.
  The `GraphWalker` records the name and output of each completed node in the storage of the context before reporting it, while the `NodeEvent`s of a graph keep the details specific to its nodes, like their input and output.

### Lifecycles

A run, or a resumption, invokes the `onRunStart` hooks, sets the attributes of the agent builder, which can derive from the ones set by the hooks, publishes the `RunStartedEvent`, runs the agent, then invokes the `onRunCompletion` hooks and publishes the `RunCompletedEvent`.
Each agent invocation, subagents included, does the same with `AgentLifecycleHook`s and `Agent*Event`s, except that the attributes of its builder are already set when its `onAgentStart` hooks are invoked.

A run ends with at most one terminal event, none when it is cancelled or fails with an `Error`:

- **Failure**: a `RuntimeException` is wrapped in a `RunException`, unless it is already one of this run, the `onRunFailure` hooks run, then the `RunFailedEvent` is published.
  An `InteractionRequiredException` thrown by a hook is a failure, not an interruption.
- **Interruption**: an `InteractionRequiredException` thrown by the agent runs the `onRunInterruption` hooks, publishes the `RunInterruptedEvent` and is thrown as is, through each enclosing agent.
- **Cancellation**: a cancelled run invokes the `onRunCancellation` hooks but publishes no `RunFailedEvent`, and its consumer receives the cancellation as the failure of the stream.
  An `Error` propagates without hooks nor events.

### Listeners

Listeners observe a run, always asynchronously and with the event only.
Participating in the run is the job of hooks and interceptors.

- **`AgentListener<E>`** gives its event type with `Class<E> eventType()`, since lambdas and generic classes do not carry their type argument at runtime, so it is not a functional interface: use `AgentListener.of(eventType, event -> ..)`.
  An `AgentListener<AgentEvent>` receives every event, custom ones included.
- **`RunListener`, `AgentLifecycleListener`, `NodeListener`, `ModelListener`, `ConversationListener` and `ToolListener`** route the events of their concern to one no-op default method per event.
  A class can implement only one of them, so a feature observing several concerns installs one listener per concern.
- **Dispatch**: listeners are notified off the agent thread, concurrently with each other, each in publication order: an event is dispatched once all listeners are done with the previous one.
  A slow listener eventually pauses the agent, through backpressure.
- **Completion**: listeners are done with the run before `result(..)` returns or throws, and before the consumer of `run(..)` gets the terminal event, and the ones of a subagent with it before its invocation returns.
- **Failures and cancellation**: a listener that throws is logged and stays connected.
  Cancelling a run discards the queued events and interrupts the callbacks in progress.

### Interceptors

Interceptors wrap an operation: they can change its arguments, proceed zero, one or several times, and change its result.
They are the seam for durability, retries, fallback models, guardrails or tool approval.
The events of an operation are published outside of its interceptors, except the `ModelFrameEvent`s with [model streaming](#model-streaming).
Since they run inline, unlike listeners, a feature installing both is responsible for the thread safety of their shared state.
They must be thread-safe, since they run concurrently within [parallel branches](#parallel-execution).

## Durability and human in the loop

- **Conversation memory**: the `SessionFeature` keeps the main conversation in a `SessionService`, keyed by the session id, optionally compacted after each completed run.
  By default, the messages of a run are appended once it completes, in a single write, so a run that fails or is interrupted leaves the session unchanged, and cannot be resumed.
  The messages of concurrent runs on the same session are all kept, in the order the runs complete.
- **Checkpointing** stores each step of a run in the same session when it completes, in a single write made of its messages and of a checkpoint.

  ```java
  SessionFeature.builder(sessionService).checkpointing(true).build()
  ```

  Running the same `RunIdentification` again after a failure, a cancellation or a crash resumes after the last completed step, inside subgraphs and subagents included, its input being ignored.
  The messages of the completed steps of a failed run stay in the conversation, even if it is never resumed.
  An interrupted run resumes from its last checkpoint, executing again the step that interrupted it, so it can only be resumed if a graph node completed, or the model of a `ChatClientAgent` requested tool calls, before the interruption.
- **Checkpoints** are `AGENT.CHECKPOINT` events of the session log, so they are as durable as the session repository, like the JDBC one.
  The newest one of the session decides what to resume: a completed run writes one without a state, so running it again starts from scratch.
  They do not repeat the main conversation, held by the session, but one taken inside a subagent holds its whole private conversation, and they stay in the log once the run completed.
  The tool calls to execute are read from them, so end users must not have write access to the session.
- **One run at a time per session**: with checkpointing, an attempt of a run holds its session from its start to its end.
  The `TurnService` of Spring AI Session Extensions, which tells the status of a session from any instance of the application, records it as a single turn, whatever the number of [turns](#vocabulary) of its agents.
  Another run is refused while one executes or waits for the answer to its interruption, a `Question` of kind `SessionFeature.QUESTION_KIND`, and so is an answer sent twice.
  `TurnService#stop` stops a run from outside: it fails when its current step completes, and can be resumed.
  A run whose process died, or that failed with an `Error`, holds its session until it is run again with the same `RunIdentification` and its input, which takes over the previous attempt, or until it is stopped.
  A session waiting for an answer has no turn to stop: to abandon the question, call `TurnService#resume` then `TurnService#end`.
- **Tool rounds of a `ChatClientAgent`**: each one saves a checkpoint when the model requests the tool calls, reported by the `ModelCallAdvisor`, and another one when the round is appended to the conversation, reported by the `CheckpointAdvisor`, so the tools of previous rounds are not executed again.
  A turn resumed with a pending request replays it in place of its first model call: the tool calls are executed as first requested, and the replayed round has no model events and adds no usage.
  A tool call that failed the run is executed again as is, like with a `ModelGraphAgent`, so one that cannot succeed, like the one of an unknown tool, requires a new run id.
  The `ChatOptions` of a call are not restored, so a tool only provided there cannot be executed on resume.
- **Tool calls**: with a `ChatClientAgent`, or a graph node executing the tool calls requested by a previous one, like `AgentNodes.executeToolCalls(..)` in the `ToolCallLoop`, a checkpoint holding the results of the completed tool calls of a request, including the failures sent to the model, is saved before executing the next one, so they are not executed again.
  The first tool call executed on resume is then the one that was interrupted, which gets the resume value, or the state of the agent it was running, even when the request calls the same tool several times.
  Each of these checkpoints repeats the previous results of the request, so their total size grows with the square of its number of tool calls.
  This requires tool calls executed one at a time, like a `ChatClient` does by default: a run using a `ToolCallingManager` executing them in parallel may not resume where it left off.
- **How a run resumes**: at any nesting depth, where it left off.
  A graph follows its edges again from the output of the last completed node, or from its input if none completed, so its edge conditions and transformers must be pure.
  The next node is executed again, and an agent or a subgraph it was running, whatever its name, resumes when it is started again.
  A [parallel node](#parallel-execution) is atomic: it is executed again as a whole.
- **Human in the loop**: `AgentNodes.interrupt(..)`, or a node, an interceptor or a `ToolCallback` throwing an `InteractionRequiredException`, pauses the run with a question.
  The one thrown by a `@Tool` method or a function is a tool failure like any other, sent to the model, since Spring AI wraps it: ask from a `ToolCallInterceptor` instead.
  `result(..)` throws the exception, and an asynchronous run ends with a `RunInterruptedEvent`.
  `resumeResult(runId, value)` or `resumeRun(runId, value)` resumes it with the answer, even with an agent built again after a restart, given a durable session repository like the JDBC one.
  An answer is refused unless the session waits for it, and is discarded once the resumed run completes a step without consuming it.
  A run that failed, even after an answer, only resumes when run again with its input, and asks its question again if the answered step did not complete: an answer is used once.
  The run resumes from its last checkpoint, executing again the step that interrupted it, without its input, which requires a feature calling `ExecutionPipeline.Builder#resumable()` when installed, like a `SessionFeature` with checkpointing, otherwise an `IllegalStateException` is thrown.
  Each agent resuming is invoked with `AbstractAgent#resume(context)` and publishes an `AgentResumedEvent`.
  A subagent resumes when its parent invokes it with `nestedResult(..)` while resuming from the step running it, its input being ignored, or with `resumeNestedResult(..)`, without input and optionally with a value of its own: an agent wrapping another one, like an adapter converting its input and output, uses it to resume the wrapped agent with the resume value converted.
  A run has a single resume value, held by its root context: `ExecutionContext#consumeResumeValue(type)` returns and clears it without converting it, failing with a `ClassCastException` if it is not assignable to the raw type.
- **Iteration budget**: the `GraphWalker.MAX_ITERATIONS` attribute bounds the node executions of an agent, subgraphs and subagents included, to 100 by default, high enough for long tool loops while stopping runaway cycles.
  A subagent can set its own budget, with its builder or, taking precedence, its propagation, but not raise the ones of the agents it runs in: a node execution counts against the budget of every agent it runs in, and executes only while each count is below its budget.
  The counts are restored on resume.

## Asynchronous runs

Two independent choices apply to a run:

- **Synchronous or asynchronous**: `Agent#result(..)` runs the agent on the caller's thread and returns its result, while `Agent#run(..)` runs **the same code** on a producer thread and returns an `AgentRun<O>`, consumed through its event stream, message stream, output or result, the streams being [stream-source](https://github.com/spring-projects-experimental/stream-source/) `Source`s.
  `run(..)` returns immediately, but consuming the `AgentRun` blocks the consumer thread, so prefer a virtual thread: this is not a non-blocking API in the reactive sense.
- **Model streaming**: whether the model is asked to stream its responses as deltas, with `ModelAccessor#stream(..)`, or to return them whole, with `ModelAccessor#call(..)`, see [Model streaming](#model-streaming).

| | `result(..)` | `run(..)` |
| --- | --- | --- |
| Returns | An `AgentRunResult` | An `AgentRun` |
| Runs on | The caller's thread | A producer thread owned by the run, virtual on Java 21+ |
| Model streaming | Disabled | Enabled, unless `run(input, runId, false)` |
| Interruption | Throws `InteractionRequiredException` | Ends with a `RunInterruptedEvent` |
| Resume | `resumeResult(runId, value)` | `resumeRun(runId, value)`, a new `AgentRun` with the same run id |

```java
try (AgentRun<String> run = agent.run("Weather in Paris?")) {
    Source<AgentEvent> events = run.events();
    while (events.receiveNext()) {
        if (events.next() instanceof ModelFrameEvent event && event.frame() instanceof TextDelta delta) {
            System.out.print(delta.text());
        }
    }
}
```

- **Views**: an `AgentRun` has a single consumer, which picks `events()`, `messages()`, `output()` or `result()`.
  The first call claims the run, another one then throws.
- **End of the stream**: after a `RunCompletedEvent` or a `RunInterruptedEvent`, which is not a failure.
  A failed run throws its failure after the `RunFailedEvent`.
  `output()`, `result()` and `messages()` throw the original exception instances, the `InteractionRequiredException` keeping its payload.
- **Backpressure**: events go through a bounded queue, so a consumer that stops reading eventually pauses the agent.
- **Cancellation**: `AgentRun#cancel()` requests the cancellation of the run, from any thread: it interrupts the agent thread, and in turn the threads of the parallel branches and the listener callbacks in progress, without waiting for the agent to stop.
  The stream then ends with the cancellation, after the events published before, which releases a consumer blocked on another thread.
  `close()`, which releases the run at the end of try-with-resources, cancels it, waits for the agent to stop, and discards the unread events, so the stream must not be consumed afterwards.
  It is called by the consumer, since stream-source does not support closing a `Source` while a receive is in progress.
  Cancellation is cooperative, see the [cancellation notes of stream-source](https://github.com/spring-projects-experimental/stream-source/blob/main/CANCELLATION.md).
  An agent handling results on other threads, like the callbacks of a client, hands them over to the agent thread, for example through a stream-source `Exchange`, so that their handling stops with it.
- **Parallel branches**: their events interleave, in the same order in the stream and for the listeners, told apart by their `path()`, like `reviews[security]/`.

## Model streaming

`ModelAccessor#stream(..)` returns a `Source` of `ChatModelFrame`s: the `Delta`s (`TextDelta`, `ReasoningDelta`), then the `Complete`s (`TextComplete`, `ReasoningComplete`, `ToolCallComplete`) of the aggregated response, then an `End`.
Each content frame is published as a `ModelFrameEvent` as it is received, so a call retried by a `ModelCallInterceptor` publishes its frames again, and a response it changes is not reflected.
Without model streaming, the complete frames of the response returned by the interceptors are published once the call completes, so they are available with and without model streaming.
Deltas are a preview, not taken back if the call fails.
`ChatModelFrame` and `ChatModelFrames`, in the `spring-ai-chat-model-frame` module, do not depend on the agents.

`ExecutionContext#isModelStreaming()` tells an agent whether to call or stream the model, the same for every context of the run, subagents included.
A `ChatClientAgent` always calls its client, never streams it: in place of the last advisor of the client, its `ModelCallAdvisor` calls the model of the client with `ModelExecutionContext#callModel(List<Message>, ChatOptions)`, like a `ModelExecutionContext` does, streaming it and publishing its frames with model streaming.
Since a `ChatClient` gives no access to its model, a `ClientModelAccessor`, the first advisor of each turn, calls it with the two advisors ending the chain of the client, `ChatModelCallAdvisor` and `ChatModelStreamAdvisor`.
So the tool loop of the client runs on the agent thread, and advisors only implementing `StreamAdvisor` do not apply, which the first turn of the agent logs as a warning.

## Attributes

| | Storage | Attributes |
|---|---|---|
| Holds | Data produced by the run, like an intermediate result or a count | Objects given to the run, like a tenant, the authenticated caller, a trace id, a clock or a limit |
| Visibility | Owned by its context, the root one holding the data shared by the whole run | Inherited by nested contexts |
| Mutability | Updated at will | Immutable once set on a context, only overridden on a nested one |
| On resume | Restored from the checkpoint | Not serialized, set again, so they can hold live objects |
| Set by | The code of the run, typically nodes | Agent builders, features and propagations |

Use an attribute for a value given to the run rather than produced by it, computed again rather than restored on resume, or that must reach code which does not own the graph: subagents, advisors, tools, model accessors and features.
A limit is an attribute, while its consumption belongs to the storage, like the [iteration budget](#durability-and-human-in-the-loop).
A dependency that is the same for every run is simpler captured by the node action, and data passed from a node to the next one is simpler its output.

| Set with | Applies to | Typical use |
|---|---|---|
| `attribute(key, factory)` of an agent builder | Each context the agent creates, as the top-level agent or as a subagent | What the agent needs wherever it runs, possibly derived from an inherited attribute or from the run identification |
| `setAttribute(..)` in the `RunHook#onRunStart` of a feature | The root context, for the top-level agent | What the feature provides to the run, like a trace id |
| `attribute(..)` or `attributeValue(..)` of a propagation | The nested context of the subagent run with it | What the outer agent decides for a subagent, like a lower limit |

`requireAttribute(..)` fails when an attribute is missing, and `getAttribute(..)` returns `null`.
Setting an attribute twice on the same context fails, except that the factory of a builder is skipped for an attribute overridden by the propagation, so that the outer agent decides.

## Known limitations

- **Parallel branches.** `ThreadLocal`s, like the ones of tracing or logging, are not propagated to their threads.
- **Graph nodes calling a model and executing its tool calls.** Such a node is executed again as a whole, so a run where several of its tool calls ask for an approval never completes.
  An agent it was running as a tool resumes with its previous input, even if the model requests something else, and the interrupted request stays in the conversation, without results.
  Use a `ToolCallLoop`, or a node of its own for the tool calls, with `AgentNodes.executeToolCalls(..)`.
- **`ChatClient` called by a graph node.** With a `ToolEventsAdvisor`, while a tool call request of the graph is pending, a tool call identical to a previous one gets its result without being executed.
- **Answers.** An answer does not tell which question it answers: it goes to the first one consuming the resume value.
  An answer sent again once the run waits at its next question, for example by a double click, answers this one: compare `TurnService#pendingQuestion` with the question that was shown before resuming.
  A step can only ask one question, since it is executed again with the last answer only: use a graph node, or a tool call, for each of them, outside of a parallel node.
  A `ToolCallInterceptor` asking to approve the call of an agent, which asks a question itself, is executed again on resume and consumes the answer to this question, so the run never completes.
- **Reactor.** Model streaming currently adapts the Reactor `Flux` of `ChatModel#stream` to a `Source`, consumed on the agent thread.
  The target is to replace this Reactor-based infrastructure with a pure `Source` one in Spring AI 3.0.