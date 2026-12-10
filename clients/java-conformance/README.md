# Java binding conformance suite

The tests every in-process Java binding of `libturbo` runs, so a caller sees
the same spans, labels, probabilities, vectors and errors whichever bridge
is loaded: the Panama binding (`clients/java-panama`, Java 25 or newer) and
the JNI binding (`clients/java-jni`, Java 21 or newer and Android).

The suite is a test dependency of both bindings, built by the clients'
Gradle build (`clients/gradlew`).
Both bindings extend `AnalyzerConformance`, `SessionConformance` and
`RuntimeConformance` and provide the actual `TurboRuntime` implementation.
There is no per-binding data adapter: calls use the shared Java API.
`Row` and `Graph` are only test fixture snapshots used to compare the
native results, not a second public application API.

The expectations cover the seeded heads in `testdata/tiny-bert-heads-bundle`
and `testdata/tiny-bert-segment-bundle`,
rule tokenization and sentence splitting, PII, graph round trips, native
error details, retained owners and closed views. Loader tests run fresh
JVM processes for automatic selection, explicit overrides and missing jars.

`./gradlew :turboembed-conformance:build` in `clients/` builds the API and
suite on Java 21. `./gradlew :turboembed-jni:test` runs the JNI suites, and
`./gradlew :turboembed-panama:test` with Java 25+ runs Panama. Build
`libturbo` first.
