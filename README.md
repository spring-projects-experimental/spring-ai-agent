# Spring AI Agent

Spring AI Agent is an incubating dedicated agentic abstraction for [Spring AI](https://github.com/spring-projects/spring-ai).
It provides agents that compose other agents, graph-based workflows, execution contexts carrying conversation messages, and cross-cutting features like durability and conversation management.

See [the announcement blog post](https://spring.io/blog/2026/12/03/spring-ai-agent-announcement) for an overview of Spring AI Agent, as well as:
 - [Inside ModelGraphAgent: your agent as a graph](https://spring.io/blog/2026/12/09/spring-ai-modelgraphagent) blog post
 - [DESIGN.md](DESIGN.md) for more details on the design and of the features supported.

## Getting started

The easiest way to get starter is via [start.spring.io](https://start.spring.io/#!jvmVersion=25&dependencies=spring-ai-agent).

Otherwise to get started, add the `spring-ai-agent` dependency to your Spring AI 2.1 project.

With Maven, in `pom.xml`:

```xml
<dependencies>
	<dependency>
		<groupId>org.springframework.experimental.ai</groupId>
		<artifactId>spring-ai-agent</artifactId>
		<version>0.8.0</version>
	</dependency>
</dependencies>
```

With Gradle, in `build.gradle` or `build.gradle.kts`:

```kotlin
dependencies {
	implementation("org.springframework.experimental.ai:spring-ai-agent:0.8.0")
}
```

Snapshots are published on https://repo.spring.io/snapshot.

See the [integration tests](#integration-tests) for more use cases.

## Dependencies

All the dependencies use the `org.springframework.experimental.ai` group id.

| Artifact | Content |
| --- | --- |
| `spring-ai-agent` | Agents, graph-based workflows, synchronous and asynchronous runs, execution contexts, events, features and model streaming, under `org.springframework.ai.agent` |
| `spring-ai-agent-checkpoint` | `CheckpointFeature`, to resume a run after a crash or an interruption |
| `spring-ai-agent-session` | `SessionFeature`, to keep conversations in a spring-ai-session `SessionService`, and `SessionCheckpointFeature`, to keep runs there too and resume them |
| `spring-ai-agent-a2a-client` | `A2ARemoteAgent` and `A2ANativeRemoteAgent`, to call a remote A2A (Agent2Agent) agent as a Spring AI agent, under `org.springframework.ai.agent.a2a.client` |
| `spring-ai-agent-a2a-server` | `AgentExecutorAdapter` and `ConvertingAgent`, to expose a Spring AI agent as a remote-callable A2A agent, under `org.springframework.ai.agent.a2a.server` |

## Building

The project requires JDK 17.0.19 or later (see `.sdkmanrc`).

Build the project with the Maven wrapper:

```shell
./mvnw clean install
```

## Integration tests

The `integration-tests` module shows the main use cases end to end.
The tests run offline with a `ScriptedChatModel`: replace it with a real `ChatModel` to talk to an actual model.

| Use case | Test class |
| --- | --- |
| A `ChatClientAgent`, a `GraphAgent`, and a `ModelGraphAgent` with a custom node driving the model and tools | [`HelloAgentsTests`](integration-tests/src/test/java/org/springframework/ai/agent/integration/HelloAgentsTests.java), and [`HelloAgentsKotlinTests`](integration-tests/src/test/kotlin/org/springframework/ai/agent/integration/HelloAgentsKotlinTests.kt) for the Kotlin variant |
| Agents built with the type-safe Kotlin `graphAgent { }` and `modelGraphAgent { }` DSLs: a branching graph, a tool call loop with a cycle, a custom node driving the model, a subagent and a subgraph | [`GraphDslKotlinTests`](integration-tests/src/test/kotlin/org/springframework/ai/agent/integration/GraphDslKotlinTests.kt) |
| Structured output with a node, a `ModelGraphAgent` and a `ChatClientAgent` | [`StructuredOutputTests`](integration-tests/src/test/java/org/springframework/ai/agent/integration/StructuredOutputTests.java) |
| An agent exposed as a tool with `AgentTools`, running nested in the parent with its attributes, like the authenticated caller the model can not forge | [`AgentAsToolTests`](integration-tests/src/test/java/org/springframework/ai/agent/integration/AgentAsToolTests.java) |
| An orchestrator running a graph-based researcher, then a `ChatClientAgent` reviewer, and an agent as one step of a deterministic workflow | [`MultiAgentCompositionTests`](integration-tests/src/test/java/org/springframework/ai/agent/integration/MultiAgentCompositionTests.java) |
| Running steps at once, then joining them: research subagents, and model calls whose streamed deltas are told apart by path | [`ParallelTests`](integration-tests/src/test/java/org/springframework/ai/agent/integration/ParallelTests.java) |
| The advisors of a `ChatClient` applied to a graph, and the features of a `ChatClientAgent`, both reading the attributes of the run | [`ChatClientAdvisorsAndEventsTests`](integration-tests/src/test/java/org/springframework/ai/agent/integration/ChatClientAdvisorsAndEventsTests.java) |
| Asynchronous runs: frames with model streaming, messages, custom progress events, a multi-agent run, and the tool loop of a `ChatClientAgent` | [`AsynchronousRunTests`](integration-tests/src/test/java/org/springframework/ai/agent/integration/AsynchronousRunTests.java) |
| A trip planner running a researcher and a `ChatClientAgent` packer under their own propagation, resumed inside the researcher after a model failure | [`TripPlannerTests`](integration-tests/src/test/java/org/springframework/ai/agent/integration/TripPlannerTests.java) |
| Conversations kept in a session by the `SessionFeature`, for a graph-based agent and a `ChatClientAgent` | [`ConversationMemoryTests`](integration-tests/src/test/java/org/springframework/ai/agent/integration/ConversationMemoryTests.java) |
| Pausing a run for a human to approve a draft of the model, and resuming it with a typed answer, on an agent rebuilt after a restart or in an asynchronous run | [`HumanInTheLoopTests`](integration-tests/src/test/java/org/springframework/ai/agent/integration/HumanInTheLoopTests.java) |
| The session id continuing the conversation, the run id keying the checkpoints, so a crashed run is re-attempted without repeating its steps | [`RunIdentityTests`](integration-tests/src/test/java/org/springframework/ai/agent/integration/RunIdentityTests.java) |
| A run kept in its session by the `SessionCheckpointFeature`, and what that adds: a crashed run re-attempted with the session alone, a failed write that leaves only whole steps, a question that waits in the session, one run at a time, and a run seen and stopped by another instance | [`SessionRunTests`](integration-tests/src/test/java/org/springframework/ai/agent/integration/SessionRunTests.java) |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the contribution guidelines.

## License

Spring AI Agent is Open Source software released under the [Apache 2.0 license](https://www.apache.org/licenses/LICENSE-2.0.html).
