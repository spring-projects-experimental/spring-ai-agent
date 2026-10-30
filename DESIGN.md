# Spring AI Agent design

## Key ideas

- **Agents compose agents.** An agent runs other agents as [sub agents](#sub-agents), as nodes of a graph or as tools.
- **Two main use cases for graphs:**
  - **multi-agents orchestration**: a `GraphAgent` without model whose nodes run other agents, each bringing its own model and tools,
  - **agent as a graph**: a `ModelGraphAgent` whose graph is the agent itself, mixing model and tool calls with other steps like deterministic checks or human-in-the-loop interrupts, as an alternative to the more monolithic `ChatClientAgent`.
- **Strongly typed.** Agents, graphs and nodes are typed by their input and output (`Agent<I, O>`, `Graph<I, O>`, `Node<I, O>`), so the compiler checks that each edge connects compatible nodes.
- **The conversation is part of the run.** Each run carries a `Conversation` in its `ExecutionContext`, which the model calls of every agent read and update.
- **Agent-level vs run-level.** The model, tools, instructions and builder attributes belong to an agent and apply wherever it runs: the instructions are sent with each model call, not stored in the conversation, so they are neither propagated to sub agents nor persisted in sessions. Features belong to a run: the ones of the top-level agent observe the sub agents too.
- **Subgraph vs sub agent.** A subgraph is a fragment of the *same* agent, sharing its model, tools and conversation. A sub agent is *another* agent, with its own model, tools, instructions, features and conversation.
- **Java and Kotlin.** Kotlin extensions are provided where they bring a real benefit, typically reified type parameters capturing generic types, like `inputType<List<String>>()`.
- **Integrates any agent.** `Agent<I, O>` can expose external or remote agents, for example through A2A or ACP. This is not implemented yet.
- Unified API designed for Virtual Threads, for both blocking and streaming modes, while providing Java 17 compatibility if needed. 

## Agents

`Agent<I, O>` is the entry point of the framework:

```java
AgentRunResult<O> result(I input);                                              // blocking, also with a RunIdentification
AgentRun<I, O> run(I input);                                                    // streamed, see Streaming
<R> AgentRunResult<O> resumeResult(RunIdentification runId, R value);  // resume an interrupted run, requires CheckpointerFeature
AgentRunResult<O> nestedResult(I input, ExecutionContext parent, String name, ExecutionContextPropagation propagation);  // as a sub agent
```

| Agent | What it runs | Tool loop | Built with |
| --- | --- | --- | --- |
| `GraphAgent` | A `Graph` on an `ExecutionContext` | None: no model, tools or instructions | `GraphAgent.builder(graph)` |
| `ModelGraphAgent` | A `Graph` on a `ModelExecutionContext` | Owned by the graph, like `AgentGraphs.toolCallLoop()` | `ModelGraphAgent.builder(graph, chatModel or modelAccessor)`, then `.tools(..)`, `.toolCallbacks(..)`, `.instructions(..)` |
| `ChatClientAgent` | One turn of a `ChatClient` | Owned by the client, with its advisors | `ChatClientAgent.of(chatClient[, outputType])` or `builder(chatClient)` |

```java
Agent<String, String> researcher = ModelGraphAgent.builder(AgentGraphs.toolCallLoop(), chatModel)
    .tools(new WeatherTools()).build();
Agent<String, String> reviewer = ChatClientAgent.of(reviewerClient);            // its own model and tools
Graph<String, String> graph = Graph.sequence(AgentNodes.agent("research", researcher))
    .then(AgentNodes.agent("review", reviewer))                                     // sees the research answer
    .build();
Agent<String, String> agent = GraphAgent.builder(graph).build();                 // orchestrator, no model

String answer = agent.result("Weather in Paris?").output();
```

- A `RunIdentification` has a **session id**, keying the conversation kept by the `SessionFeature`, and a **run id**, keying the checkpoints of the `CheckpointerFeature`. Both are generated when not given.
- **`AbstractAgent<I, O>`** is the base class of the agents: a subclass implements `execute(input, context)`, the same code for top-level, streamed, resumed and nested runs, and can override `createRootContext(..)` and `createNestedContext(..)`, like `ModelGraphAgent` does to use a `ModelExecutionContext`. `AbstractAgentBuilder<B>` provides `name(..)`, `description(..)`, `attribute(..)`, `enable(..)`, `hook(..)`, `listener(..)` and `interceptor(..)`.
- **`ChatClientAgent`** appends its input to the conversation, sends the whole conversation through the client, and appends the reply. Its instructions are the `defaultSystem` of the client, and no memory advisor should be configured, since the conversation already carries the history. Per-request advisors route the model and tool calls of the client through the interceptors of the run and publish their events. `promptInput()` makes it take a `Prompt`.

### Run result

`result(..)`, `resumeResult(..)` and `AgentRun#result()` return an `AgentRunResult<O>`, inspired by the one of [Pydantic AI](https://pydantic.dev/docs/ai/api/pydantic-ai/run/#pydantic_ai.run.AgentRunResult): its `runId()`, `output()`, `messages()`, the main conversation once the run completed, session history included, and `usage()`, the sum of the usages of the model calls of the run, sub agents included. A streamed run carries it in its `RunCompletedEvent`. The result of a sub agent has the run id of its parent, and the conversation and usage of its nested context, which depending on the propagation starts from a copy of the parent conversation.

- **No messages of the run alone**: telling them from the history of a session would need extra state surviving compaction and resume. Read `AgentRun#messages()` or the `MessageEvent`s instead.
- **The usage belongs to the run**, not to one execution of it. `ExecutionContext#getUsage()` gives the usage of a context and its descendants, each model call adding its own with `addToUsage(..)`. The `CheckpointerFeature` saves it with each level of the `ResumeState`, so a resumed run counts the calls made before, except the ones of a step that runs again.

## Execution contexts

An `ExecutionContext` is created when an attempt to run an agent starts, and ends with that attempt. It holds what a run shares: the run identification, the `ExecutionPipeline` publishing the [events](#features), whether model responses stream, the `Conversation`, its own `SerializableStorage`, typed [attributes](#attributes), its parent and root contexts, and its `getPath()` from the root, like `research/`. Advisors and tools find it under `ExecutionContext.KEY`, with `ExecutionContext.from(Map)`.

**`ModelExecutionContext`** adds model calls and tool execution, without exposing the model or the tools: `call()`, `call(Message)`, `callStructured(Message, type)`, `executeToolCalls(List<ToolCall>)` and a read-only `getToolCallbacks()`.

- A call sends the instructions as a system message, followed by a snapshot of the conversation, calls the model outside of the conversation lock, then appends the request and the reply in a single update.
- `callStructured(..)` also sends format instructions, not stored either, and keeps the tools available: its `StructuredResponse<T>` holds the converted value, or the tool calls to execute.
- The model is called through a `ModelAccessor`: `SimpleModelAccessor` wraps a `ChatModel`, and a custom one can switch models per call.

## Graphs

`Node<I, O>` and `Graph<I, O>`, in the `spring-ai-graph` module, have no context type parameter: a node declares the context it needs, and the agent running the graph provides it. A `GraphWalker`, stateless and thread-safe, executes a graph.

- A node action is `action(I -> O)` or `action(contextType, (I, C) -> O)`. `AgentNodes.builder(..)` adds `action((I, ExecutionContext) -> O)` and `actionWithModel((I, ModelExecutionContext) -> O)`. A `GraphAgent` fails to build if a node needs a `ModelExecutionContext`.
- An edge is `g.edge(from, to)`, a `conditionalEdge(..)` taken only when the output of `from` matches, or a `transformingEdge(..)` converting it to the input of `to`. Outgoing edges are tested in the order they were added, and cycles are allowed, like in `AgentGraphs.toolCallLoop()`.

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

  ```kotlin
  val umbrella = AgentNodes.builder("umbrella").inputType<Forecast>().outputType<Boolean>().action { !it.sunny() }.build()
  ```

- A linear graph is built with `Graph.sequence(firstNode).then(node)…build()`, and `transform(fn)` converts the value between two steps. A sequence starting with a conversion needs `Graph.sequence().inputType(..)`, and one ending with a conversion needs `outputType(..)`, since the result type of a function is not known at runtime. Nodes keep the edges of their graph, so a node appears once in a sequence and a builder builds once.

  ```java
  Graph<String, Approval> graph = Graph.sequence().inputType(String.class)
      .transform(topic -> "Write a short poem about " + topic)
      .then(draft)                                  // Node<String, AssistantMessage>
      .transform(AssistantMessage::getText)
      .then(approve)                                // Node<String, Approval>
      .build();
  ```

- **Built-in nodes**: `AgentNodes.callModel(..)`, `callModelStructured(..)`, `executeToolCalls(..)`, `sendToolResults(..)` and `AgentGraphs.toolCallLoop([outputType])` need a model, while `AgentNodes.agent(..)`, `contributeMessage(..)` and `interrupt(..)` do not, and `subgraph(..)` needs what its graph needs. The structured `toolCallLoop(Forecast.class)` ends on the converted value of the final answer.
- **`AgentNodes.subgraph(name, graph)`** walks a fragment of the same agent on a `child(name)` context, sharing its model, tools, instructions, conversation, attributes and pipeline, with its own storage. Its boundaries are the `Node*Event`s of its node. **`AgentNodes.agent(..)`** runs a [sub agent](#sub-agents) instead.

## Sub agents

A sub agent runs on a context nested in the one of its parent, created by its `createNestedContext(..)`, `ExecutionContext.nested(..)` by default, in two ways:

| | `AgentNodes.agent(name, agent[, propagation])` | `AgentTools.asToolCallback(agent, inputType)` |
|---|---|---|
| Who decides to call it | The *graph* | The *model* of the parent agent |
| Input and output | The typed input and output of the agent | JSON arguments chosen by the model, the output serialized as JSON |
| Propagation | `DELEGATED` by default | `ISOLATED`: the agent only knows what the model passes |
| Path of the context | The node name | The tool name, after the required `name(..)` and `description(..)` of the agent |

An `ExecutionContextPropagation` decides what the conversation of a sub agent starts from, and which attributes it overrides. The run identification and pipeline always come from the parent, attributes are inherited, and each context has its own storage. The model, tools and instructions never are inherited.

| Mode | Conversation of the sub agent |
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
Node<String, String> pack = AgentNodes.agent("pack", packer, propagation);
```

- **The parent is never touched while the sub agent runs**: overridden attributes are set on the nested context only, and only `DELEGATED` writes to the parent conversation, on completion. The propagation is applied again when a run resumes inside the sub agent.
- **Only the main conversation** goes through the `ConversationInterceptor`s, like the one of the `SessionFeature`: private conversations are neither persisted by the session nor compacted.
- **Events.** A sub agent publishes `Agent*Event`s, not `Run*Event`s, within the `Node*Event`s or `ToolCall*Event`s of its parent, to the listeners and stream of the outer run.
- **Features.** The ones of the outer agents apply, and the ones of the sub agent on top of them during its invocation, except its `RunHook`s, since it has no run of its own.
- **Failure and interruption.** An exception fails the node or tool call of the parent. An interrupt reaches the caller of the top-level agent, and resuming re-enters the sub agent.

## Features

A **`Feature`** installs into the `ExecutionPipeline` of an agent, with `installHook(..)`, `installListener(..)` and `installInterceptor(..)`:

| Mechanism | Purpose | Execution |
| --- | --- | --- |
| [Hooks](#hooks) (`AgentHook`) | Participate at the boundaries of a run, read and change its context | Inline, fail-fast, in installation order, the ones of a parent first |
| [Interceptors](#interceptors) (`AgentInterceptor<J>`) | Wrap operations, change their arguments or result, retry or skip them | Inline, fail-fast, the last installed outermost, the ones of a parent outermost |
| [Listeners](#listeners) (`AgentListener<E>`) | Logging, tracing, metrics, user interfaces, evaluation | Asynchronous, with the event only, failures logged and isolated |

A feature can implement the interfaces it needs and install itself, like `CheckpointerFeature implements Feature, RunHook, TurnHook, NodeInterceptor`. It is enabled with `.enable(feature)` on an agent builder, or a lambda: `.enable(pipeline -> pipeline.installHook(..).installInterceptor(..))`. The `.hook(..)`, `.listener(..)` and `.interceptor(..)` builder shortcuts enable a single one, and are not `enable(..)` overloads, which would be ambiguous for a class like `CheckpointerFeature`.

| Feature | Extension points |
| --- | --- |
| `SessionFeature` | `RunHook#onRunStart` restores the conversation of the session, and a `ConversationInterceptor` appends the new messages to it, compacting it if configured |
| `CheckpointerFeature` | `RunHook#onRunStart` restores the latest checkpoint, a `NodeInterceptor` saves one after each node, `TurnHook#onTurnProgress` one after each tool round of a `ChatClientAgent`, `ResumeHook#saveInput` saves the input of an interrupted run for `ResumeHook#loadInput` to restore it on resume, and `RunHook#onRunCompletion` deletes them |

**Events** are immutable records implementing `AgentEvent`, an open interface, carrying the `path()` of their context, published once with `context.getPipeline().publish(event)`. Each listener interface routes the events of its concern to its methods with `instanceof` checks, so a concern added by another module follows the same pattern without changing the core.

| Events | Published | Listener | Hook | Interceptor |
| --- | --- | --- | --- | --- |
| `RunStartedEvent`, `RunCompletedEvent`, `RunFailedEvent`, `RunInterruptedEvent` | By the top-level agent only, when the run starts or resumes, and when it ends | `RunListener` | `RunHook` | |
| `AgentStartedEvent`, `AgentCompletedEvent`, `AgentFailedEvent`, `AgentInterruptedEvent` | By every agent, top-level and nested, around its invocation | `AgentLifecycleListener` | `AgentLifecycleHook` | |
| `TurnProgressedEvent` | When a `ChatClientAgent` completes a round of its tool loop | `AgentListener<TurnProgressedEvent>` | `TurnHook` | |
| `NodeStartedEvent`, `NodeCompletedEvent`, `NodeFailedEvent` | Around each node execution | `NodeListener` | | `NodeInterceptor` |
| `ModelCallStartedEvent`, `ModelCallCompletedEvent`, `ModelCallFailedEvent` | Around each model call | `ModelListener` | | `ModelCallInterceptor` |
| `ModelFrameEvent` | For each content frame of a model response: its deltas when streaming, then its complete frames | `ModelListener` | | |
| `MessageEvent` | For each message appended to the conversation by a model call or a tool round | `ConversationListener` | | `ConversationInterceptor` |
| `ToolCallStartedEvent`, `ToolCallCompletedEvent`, `ToolCallFailedEvent` | Around each tool call, by a graph or a `ChatClient` | `ToolListener` | | `ToolCallInterceptor` |

### Hooks

Hooks get the `ExecutionContext`, which they can change, like setting an attribute or restoring a resume state, and run inline on the agent thread, except in the later rounds of a streamed `ChatClientAgent` (see [Reactor](#known-limitations)): an exception thrown by a hook fails the run. They are named `on` + the event published right after them, while `before`/`after`/`around` is reserved for interceptors.

| Scope | Hooks | Listeners |
| --- | --- | --- |
| Top-level agent | `RunHook`, `ResumeHook` | `RunListener` |
| Every agent | `AgentLifecycleHook` | `AgentLifecycleListener` |
| Sub agents only | `AgentLifecycleHook` checking `context.isNested()` | `AgentLifecycleListener` checking `event.isNested()` |

- **`RunHook`** (`onRunStart`, `onRunCompletion`, `onRunFailure`, `onRunInterruption`) is invoked by `RunLifecycle` on the root context, each resumption included. **`AgentLifecycleHook`** (`onAgentStart`, ...) is invoked by `AgentLifecycle` for every agent invocation. A subgraph is part of the same agent: its child context is not nested.
- **Exactly one terminal callback** is invoked on each hook whose start callback returned normally, so a hook releasing what it set up must do it in all three. A hook whose start callback throws must clean up itself.
- **`ResumeHook`** (`saveInput`, `loadInput`) persists the input of an interrupted run: `RunLifecycle` serializes the input and invokes `saveInput` before the `onRunInterruption` hooks, and `AbstractAgent` loads and decodes it with `loadInput` to resume. Resuming requires exactly one.
- **`TurnHook#onTurnProgress(step, context)`** is invoked by the `CheckpointAdvisor` of a `ChatClientAgent` after each round of its tool loop, before the `TurnProgressedEvent`, at any nesting level.

### Lifecycles

`RunLifecycle.execute(..)` runs a top-level run, or a resumption: the `onRunStart` hooks, then the attributes of the agent builder, which can derive from the ones set by the hooks, then the `RunStartedEvent`, the [agent lifecycle](#lifecycles), the `onRunCompletion` hooks and the `RunCompletedEvent`. `AgentLifecycle.invoke(..)`, or `AgentLifecycle.nested(..)` for a sub agent, does the same around each agent invocation with `AgentLifecycleHook`s and `Agent*Event`s.

A run ends with exactly one terminal event:

- **Failure**: a `RuntimeException` is wrapped in a `RunException`, unless it is already one of this run, the `onRunFailure` hooks run, then the `RunFailedEvent` is published. An `InteractionRequiredException` thrown by a hook is a failure, not an interruption.
- **Interruption**: an `InteractionRequiredException` thrown by the agent saves the input with the `ResumeHook`s, if any, runs the `onRunInterruption` hooks, publishes the `RunInterruptedEvent` and is thrown as is, through each enclosing agent.
- **Cancellation**: a run closed by the consumer of its stream publishes no `RunFailedEvent`, since nobody would receive it. An `Error` propagates without hooks nor events.

### Listeners

Listeners observe a run, always asynchronously and with the event only. Participating in the run is the job of hooks and interceptors.

- **`AgentListener<E>`** gives its event type with `Class<E> eventType()`, since lambdas and generic classes do not carry their type argument at runtime, so it is not a functional interface: use `AgentListener.of(eventType, event -> ..)`. An `AgentListener<AgentEvent>` receives every event, custom ones included.
- **`RunListener`, `AgentLifecycleListener`, `NodeListener`, `ModelListener`, `ConversationListener` and `ToolListener`** route the events of their concern to one no-op default method per event. A class can implement only one of them, so a feature observing several concerns installs one listener per concern.
- **Dispatch**: the agent thread queues the events, 128 per run level, applying backpressure once full. Each listener is notified on its own thread, a virtual thread on Java 21+, in publication order, in lock-step with the others.
- **Completion**: listeners are done with the run before `result(..)` returns or throws, and before the consumer of `run(..)` gets the terminal event, and with a sub agent before its invocation returns.
- **Failures and cancellation**: a listener that throws is logged and stays connected. Closing a run discards the queued events and interrupts the callbacks in progress.

### Interceptors

Interceptors wrap an operation: they can change its arguments, proceed zero, one or several times, and change its result. They are the seam for durability, retries, fallback models, guardrails or tool approval. The events of an operation are published outside of its interceptors, except the `ModelFrameEvent`s, published as the response is received: a retrying `ModelCallInterceptor` publishes them again, and a response it changes is not reflected. Since they run inline, unlike listeners, a feature installing both is responsible for the thread safety of their shared state.

## Durability and human in the loop

- **`CheckpointerFeature`** saves a checkpoint after each node and each turn progress, with an `InMemoryCheckpointer` or a `FileCheckpointer`. Running the same `RunIdentification` again after a crash resumes after the last completed step, inside nested graphs and agents included. The checkpoints of a run are deleted once it completes. When the run is interrupted, it also saves its input, through the `ResumeHook` SPI used by `AbstractAgent` and `RunLifecycle`. For a `ChatClientAgent`, the `CheckpointAdvisor` appends each completed tool round to the conversation and reports a turn progress, so the tools of previous rounds are not executed again.
- **How a run resumes**: a checkpoint is a chain of `ResumeState`s, one per nesting level on the path of the resume point, each with the step to resume and the conversation, storage and usage of its level. Each nested or child context takes the pending state over from its parent, so an agent nested at any depth resumes where it left off. A `NodeResumeState` adds the output of the node to resume after, decoded with its declared type.
- **Human in the loop**: `AgentNodes.interrupt(..)`, or a tool throwing an `InteractionRequiredException`, pauses the run with a question. `result(..)` throws the exception, and a streamed run ends with a `RunInterruptedEvent`. `resumeResult(runId, value)` or `AgentRun#resume(value)` resumes it with the answer, even with an agent built again after a restart. Resuming requires a feature with a `ResumeHook`, like `CheckpointerFeature`: it restores the input of the run, so the caller does not provide it again, and the state the run resumes from, so each answer reaches the step that asked for it, even with consecutive interruptions. Resuming without such a feature, or a run that has nothing to resume, throws an `IllegalStateException`. The input of a resumable run must therefore be serializable to JSON.
- **Conversation memory**: the `SessionFeature` keeps the main conversation in a `SessionService`, keyed by the session id, optionally compacted.
- **Iteration budget**: the `GraphWalker.MAX_ITERATIONS` attribute bounds the node executions of an agent, nested graphs and sub agents included, to 10 by default. A sub agent can set its own budget, with its builder or, taking precedence, its propagation, but not raise the ones of the agents it runs in: a node execution counts against the budget of every agent it runs in, and executes only while each count is below its budget. The count of an agent is in the storage of its root or nested context, so it is restored on resume.

## Streaming

`Agent#run(..)` runs **the same code** as `result(..)`, on a producer thread, and returns an `AgentRun<I, O>` streaming the events of the run as a [stream-source](https://github.com/spring-projects-experimental/stream-source/) `Source<AgentEvent>`.

| | `result(..)` | `run(..)` |
| --- | --- | --- |
| Returns | An `AgentRunResult` | An `AgentRun` |
| Runs on | The caller's thread | A producer thread owned by the run, virtual on Java 21+ |
| Model responses | Whole | Streamed as deltas, unless `run(input, runId, false)` |
| Interruption | Throws `InteractionRequiredException` | Ends with a `RunInterruptedEvent` |
| Resume (requires `CheckpointerFeature`) | `resumeResult(runId, value)` | `AgentRun#resume(value)`, a new `AgentRun` with the same run id and the restored input |

```java
try (AgentRun<String, String> run = agent.run("Weather in Paris?")) {
    Source<AgentEvent> events = run.events();
    while (events.receiveNext()) {
        if (events.next() instanceof ModelFrameEvent event && event.frame() instanceof TextDelta delta) {
            System.out.print(delta.text());
        }
    }
}
```

- **Views**: an `AgentRun` has a single consumer, which picks `events()`, `messages()`, `output()` or `result()`. The first call claims the run, another one then throws.
- **End of the stream**: after a `RunCompletedEvent` or a `RunInterruptedEvent`, which is not a failure. A failed run throws its failure after the `RunFailedEvent`. `output()`, `result()` and `messages()` throw the original exception instances, the `InteractionRequiredException` keeping its payload.
- **Backpressure and cancellation**: events go through a bounded queue, so a consumer that stops reading eventually pauses the agent. Closing the run interrupts the agent thread and the listener callbacks in progress.
- **Model streaming**: `ModelAccessor#stream(..)` returns a `Source` of `ChatModelFrame`s: the `Delta`s (`TextDelta`, `ReasoningDelta`), then the `Complete`s (`TextComplete`, `ReasoningComplete`, `ToolCallComplete`) of the aggregated response, then an `End` holding it opaquely, so that the frames API can outlive `ChatResponse`. Each content frame is published as a `ModelFrameEvent`, inside the `ModelCallInterceptor`s, which see one aggregated `ChatResponse`. Without streaming, the complete frames are published as well, so they are available in both modes. Deltas are a preview, not taken back if the call fails. `ChatModelFrame` and `ChatModelFrames`, in the `spring-ai-chat-model-frame` module, do not depend on the agents.
- **`ChatClientAgent`** streams through `ChatClient#stream`: its `ModelEventsAdvisor` publishes the frames of each model round of the client's tool loop.

## Attributes

| | Storage | Attributes |
|---|---|---|
| Holds | Data produced by the run, like an intermediate result or a count | Objects given to the run, like a tenant, the authenticated caller, a trace id, a clock or a limit |
| Visibility | Owned by its context, the data of the whole run being in the root one | Inherited by child and nested contexts |
| Mutability | Updated at will | Immutable once set on a context, only overridden on a nested one |
| On resume | Restored from the checkpoint | Not serialized, set again, so they can hold live objects |
| Set by | The code of the run, typically nodes | Agent builders, features and propagations |

Use an attribute for a value given to the run rather than produced by it, computed again rather than restored on resume, or that must reach code which does not own the graph: sub agents, advisors, tools, model accessors and features. A limit is an attribute, while its consumption belongs to the storage, like the [iteration budget](#durability-and-human-in-the-loop). A dependency that is the same for every run is simpler captured by the node action, and data passed from a node to the next one is simpler its output.

| Set with | Applies to | Typical use |
|---|---|---|
| `attribute(key, factory)` of an agent builder | Each context the agent creates, top level or nested | What the agent needs wherever it runs, possibly derived from an inherited attribute or from the run identification |
| `setAttribute(..)` in the `RunHook#onRunStart` of a feature | The root context, for the top-level agent | What the feature provides to the run, like a trace id |
| `attribute(..)` or `attributeValue(..)` of a propagation | The context of the agent nested with it | What the outer agent decides for a sub agent, like a lower limit |

`requireAttribute(..)` fails when an attribute is missing, and `getAttribute(..)` returns `null`. Setting an attribute twice on the same context fails, except that the factory of a builder is skipped for an attribute overridden by the propagation, so that the outer agent decides.

## Known limitations

- **Agents as tools.** The context of a sub agent exposed as a tool is named after the tool, which is not unique when the model calls it more than once in a run, so resuming from a checkpoint taken inside it fails.
- **`ChatClientAgent` checkpoints** require the conversation history of the `ToolCallingAdvisor`, enabled by default, which the advisors between it and the `CheckpointAdvisor` must not rewrite. The `ChatOptions` of a `Prompt` input are not restored on resume, nor when the input of an interrupted run is restored.
- **Tool call limit.** When the tool call limit of the client ends the tool loop of a `ChatClientAgent`, the last tool round, whose tool calls may lack a response, is not appended to the conversation, only the reply reporting the limit.
- **Threads.** `run(..)` runs the agent on a producer thread, so the `ThreadLocal`s of the caller are not propagated: code that must run on the caller's thread must use `result(..)`, without listeners, which always run on their own threads.
- **Streaming.** A custom `ModelAccessor` must implement `stream(..)`, or be used with `run(input, runId, false)`.
- **Reactor.** Streaming support currently adapts a Reactor `Flux` to a `Source`, and a streamed `ChatClientAgent` runs its tools and later model rounds, with their hooks and interceptors, on Reactor's `boundedElastic` threads, without the `ThreadLocal`s of the agent thread. The target is to replace this Reactor-based infrastructure with a pure `Source` one in Spring AI 3.0.
