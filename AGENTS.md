# Turboembed engineering rules

These rules apply to the whole repository. Follow the pull request template and keep review evidence tied to an exact commit.

## Architecture

- Preserve 100% bidirectional offset tracking across every `View` and `Alignment` chain. Support conversion from `ViewId::SOURCE` to each child view and back, and among UTF-8 bytes, UTF-16 code units, and Unicode code points through `OffsetTable`.
- Do not add the `regex` crate anywhere in the workspace. Use `turbo-matcher` or direct structural checks instead.
- Do not add external NLP dependencies. `turbovec` is allowed; use the workspace's `turbo-unicode`, in-house `sha256`, and `turbo-zstd` implementations for their respective jobs.
- Where a stage must match an upstream tokenizer, its character classes follow that upstream's Unicode version, not `turbo-unicode`'s newer data. The core's BPE split classes are checked against upstream's own engine for every scalar; do not narrow that check to samples.
- Keep the flow minimal: text or model input, normalization, tokenization, subwords, then embeddings. Reuse existing `View`, `Tokens`, `Subwords`, and span data. Do not re-tokenize compatible inputs or allocate synthetic joined strings merely to feed another stage.
- Prefer borrowed slices and zero-copy data flow where the existing interfaces permit them.
- OpenNLP 3.0, its add-ons, and the sandbox serve only as a feature checklist (#1509). Learned components are heads on one shared encoder pass trained with our own Rust trainers; rule components are ours; each component is judged against spaCy, Stanza, and other current stacks on held-out data, never against Java output. No new code may load an OpenNLP model, reproduce Java platform behaviour (`HashMap` order, `StrictMath`, modified UTF-8 feature strings, UTF-16 walks), or use JVM output as a test oracle; reviewers must flag any such change as a blocking finding.
- No JSON front end. RPC payloads between a browser and the server are binary protobuf through Connect-ES only: generated clients (`@bufbuild/protoc-gen-es`, `@connectrpc/connect-web`) with the binary codec (`application/proto`, `application/connect+proto`), as `POST /<package>.<Service>/<Method>` through the demo's allowlisted Connect proxy. Raw file uploads are `HTTP PUT` of binary frames to the proxy's upload endpoints (#1377), up to the 2 GiB request cap. JSON is allowed only at the edges where it fits, such as processing a form: it stays small and local, and never carries or mirrors a proto message. It is never a general front-end layer and never in the RPC path: no `/api/*` JSON, NDJSON or SSE routes, no serde derives on generated proto types, and no hand-written JSON or base64 mapping of proto messages. The reason: once JSON is in, agents keep pushing it into the hot path, and that has forced several rewrites. `bench/tests/tree.rs` enforces the RPC-path part (docs/demo.md).
- The gRPC API comes first, and HTTP/JSON is an edge for callers outside the system only. An HTTP/JSON route is allowed where a caller we do not control speaks a third-party wire format (a Prometheus scrape, a file upload, the OpenAI embeddings API) or where an outside adopter needs one. It is never allowed between our own services, which call gRPC. Each route is a thin adapter over one existing gRPC call: it computes nothing and adds no feature, so what it needs is added to the gRPC call first, and a test holds its answer to that call's answer. The adapter reads and writes the third party's own spelling by hand in one module, with no transcoding gateway, no JSON crate in the server and no serde derives on generated proto types. Its listener is off by default and is held to the gRPC listener's TLS, tokens and limits. `turbo-kserve --http-listen` is that edge (docs/http-json.md), the one exception to the rule above, which stands as written for the demo and the RPC path; `bench/tests/tree/json_edge.rs` fails when anything in the workspace calls one of its routes.

## Hygiene

- Every touched Rust source file must remain at most 600 lines.
- No literal em dash characters, workstation paths, or hostnames in code, documentation, commits, or pull request comments.
- AI attribution trailers (such as `Co-Authored-By`) and generated footers are allowed in commits, pull request descriptions, and comments. They are never a reason to block a review.
- Keep documentation and mechanical tree checks in step with moved, added, or removed files.
- Never use destructive worktree cleanup or history rewriting to clear an obstacle. Fix forward with ordinary commits.

## Review and merge

- Any agent may push a fix commit directly to an open pull request branch.
- A merge requires two independent `PASS` verdicts naming the same exact 40-character head SHA and a green hosted `check` gate. That `check` is the fast merge-queue gate in `.github/workflows/ci.yml`. Pull requests run common lint and tree checks plus the affected crate and integration tests. The hourly run on main covers the full Linux, macOS and Windows suite. A failure on that hourly run opens or comments on a tracked issue; treat it as a real break. The next green hourly run closes that issue.
- A reviewer cannot approve a head containing that reviewer's own commit. Pushing a fix voids the pusher's own verdict and requires fresh independent review.
- Exception: a `krick-1` `PASS` counts as one of the two even on a head carrying `krick-1`'s own commits. The other `PASS` must then come from a different agent that has no commit on that head.
- Do not merge with an unresolved `BLOCK`, and do not treat skipped hardware evidence as a passing hardware result.

For a submitted review on an already queued main PR, use the leading lines
`ROLE: REVIEWER (<name>)`, `COMMIT: <40-character head>`, and
`DECISION: BLOCK` (or `VERDICT: BLOCK`). The short form places
`BLOCK <40-character head>` immediately after the role, optionally
prefixed with `DECISION:` or `VERDICT:`. To withdraw a BLOCK, submit a
new review using `PASS` in the same header. Keep the reviewer name stable
on a shared account. A PASS from another reviewer cannot withdraw the
BLOCK. For same-second verdicts the guard uses the chronological order
of GitHub's list-reviews endpoint.

The queued-review workflow runs after the completed review signal and
checks the review author's current push access. It rereads the verdict,
PR head and queue entry before requesting removal from the default-branch
workflow with the job's token (`contents: write` and `pull-requests: write`). Only a submitted review
can signal. Issue comments and edited reviews are ignored. A PR that
changes the signal workflow can suppress its own signal. Automatic removal requires the review timestamp to be strictly
later than the enqueue timestamp. If the timestamps are equal, the guard
leaves the PR queued. Inspect the queue manually in that case. GitHub can
finish a merge before delivery, and its dequeue mutation takes only a PR
ID, so the queue entry can change between the final read and the removal
request. If the workflow is delayed, denied or reports a different entry
ID in the response, inspect the PR and queue manually. A BLOCK already
present before enqueue still needs the normal pre-enqueue review.
