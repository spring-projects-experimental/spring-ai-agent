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

import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;
import tools.jackson.databind.node.NullNode;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatIllegalArgumentException;

/**
 * Tests for {@link ParentResumeState}.
 *
 * @author Sebastien Deleuze
 */
class ParentResumeStateTests {

	private final ResumeState child = new ResumeState(List.of(), Map.of(), null, NullNode.instance);

	@Test
	void childAndItsNameAreMandatory() {
		assertThatIllegalArgumentException()
			.isThrownBy(() -> new ParentResumeState(List.of(), Map.of(), null, NullNode.instance, null, this.child))
			.withMessage("childName must not be null");
		assertThatIllegalArgumentException()
			.isThrownBy(() -> new ParentResumeState(List.of(), Map.of(), null, NullNode.instance, "child", null))
			.withMessage("child must not be null");
	}

	@Test
	void restoringAParentStateLeavesItsChildPendingForTheContextOfItsName() {
		ExecutionContext context = TestContexts.root();
		context
			.setResumeState(new ParentResumeState(List.of(), Map.of(), null, NullNode.instance, "child", this.child));

		assertThat(context.restoreResumeState(ResumeState.class)).isInstanceOf(ParentResumeState.class);
		assertThat(context.nested("other").restoreResumeState(ResumeState.class)).isNull();
		assertThat(context.nested("child").restoreResumeState(ResumeState.class)).isSameAs(this.child);
		assertThat(context.hasResumeState()).isFalse();
	}

}
