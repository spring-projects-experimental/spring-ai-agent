# AGENTS.md

See [CONTRIBUTING.md](CONTRIBUTING.md) for full details.

## Build

* JDK: use the one from `.sdkmanrc` (`sdk env`); artifacts target Java 17.
* Version: defined once by the `revision` property in the root `pom.xml`, read by the GitHub Actions release workflow.
* Full build with tests, including the `integration-tests` module: `./mvnw clean install`
* Build without the Maven build cache, to use when the build is broken for an unidentified reason or at the end of big changes to validate the result: `./mvnw -Dmaven.build.cache.enabled=false clean package`
* Integration tests only: `./mvnw -am -pl integration-tests verify` (offline, `ScriptedChatModel`, no API key needed)
* Single integration test class: `./mvnw -am -pl integration-tests -Dsurefire.failIfNoSpecifiedTests=false -Dtest=HelloAgentsTests verify`
* Format code: `./mvnw process-sources` (does not fix import order); check only: `./mvnw spring-javaformat:validate`
* Javadoc check: `./mvnw javadoc:javadoc`

## Code style

* Spring Framework code style, enforced by spring-javaformat and checkstyle.
* Tabs, LF line endings, no trailing whitespace, Javadoc wrapped at 90 chars, code at ~120 chars.
* Do not reformat existing code for its own sake.
* In `.md` and `.adoc` files, one sentence per line.
* Import order: `java.*`, blank, `javax.*` + `jakarta.*`, blank, others, blank, `org.springframework.*`, blank, static imports.
* No wildcard imports. No static imports in production code (except constants and third-party DSL factory methods); use them in tests (e.g. `assertThat`).
* Each source file: Apache 2.0 license header (`Copyright 2023-present the original author or authors.`), package, imports, exactly one top-level class, separated by one blank line.
* Add `@since` tags on new public API types and methods.
* Add tests exercising added or modified code.

## Commits

* Title: under ~50 chars, starts with an uppercase verb, no `fix:`/`feat:` prefixes, no issue/PR number.
* Body wrapped at ~72 chars, followed by `Fixes #123` / `Closes #123` / `See #123` when relevant.
* Enclose annotations in backticks to avoid mentioning GitHub users.
* End with a `Signed-off-by: Name <email>` trailer (DCO).
