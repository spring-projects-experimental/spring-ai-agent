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

package org.springframework.ai.agent.graph;

import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * @author Eric Bottard
 * @author Sebastien Deleuze
 * @author Christian Tzolov
 */
class GraphAgentTests {

	@Test
	void runsItsGraph() {
		Node<String, Integer> node = AgentNodes.builder("computation")
			.inputType(String.class)
			.outputType(Integer.class)
			.action((s, c) -> s.length())
			.build();
		Graph<String, Integer> graph = Graph.builder()
			.inputType(String.class)
			.outputType(Integer.class)
			.build(g -> g.edge(g.start, node).edge(node, g.end));

		Agent<String, Integer> agent = GraphAgent.builder(graph).build();

		assertThat(agent.result("hello").output()).isEqualTo(5);
	}

}
