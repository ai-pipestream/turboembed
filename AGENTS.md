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
- A comment describes what the code does, and nothing else. A comment that explains a bug, an odd case that is really a bug, or the author's own struggle with the problem is not accepted: fix the bug in the same change. Writing a problem down in a comment or a note does not make the work done.
- Keep documentation and mechanical tree checks in step with moved, added, or removed files.
- If your change breaks a lesson's example, update the lesson under `manual/` in the same pull request: the program, the numbers it shows and what it says about them (docs/manual.md, "Keeping the lessons working"). This applies to every change, fixes included.
- Never use destructive worktree cleanup or history rewriting to clear an obstacle. Fix forward with ordinary commits.

## Review and merge

### Two ways into main

A change reaches main in one of two ways. Either way, run no build that an earlier run already covers.

- **Straight to main.** A ready pull request into main with two real `PASS` verdicts on its head, green checks, and no regression or open caveat left merges into main through the merge queue below. As a test receipt, a green run on an earlier head still counts when main has moved little since and the commits after it change nothing that run tested; do not run the suite again by hand for that. The merge queue still runs its own `check`.
- **Through `develop`.** Work that still needs to be tested together with other work (a batch, or changes whose tests have not run) merges into `develop` and reaches main with the pull request from `develop` to main.

Every pull request, on either way, carries a test receipt. The author of a pull request posts on it which tests cover the change (the ones they wrote or changed, and the existing ones it relies on), the command and the commit they ran them at, and the result. That one recent run is the receipt; it needs no second build. A reviewer's `PASS` says that they checked those tests really exercise the new behaviour and its edge cases, not only that they pass. A pull request with no receipt gets no `PASS`.

### The develop branch

- `develop` is always based on main. When main moves, merge main into `develop` with an ordinary merge commit; never rebase or force push it.
- A pull request starts as a draft. A draft is open for review, and a reviewer may push fixes to it after first commenting on the pull request that they are working on it. Open a pull request only for work that is meant to merge, never only to replace or close an earlier one.
- From `.github/workflows/ci.yml`'s suite, a pull request into `develop`, draft or ready, runs only the compile check (`.github/workflows/compile.yml`), and a draft into main runs nothing. A pull request stacked on another branch runs neither. The workflows that start on their own paths (rustfs, zoo-image, android-conformance) still run on any pull request they match. Retargeting an open pull request starts no run; its next push does.
- Marked ready for review, a pull request into `develop` is merged there. It is reviewed there, as merged: its verdicts name the `develop` commit that holds it and go on the pull request. It needs two `PASS` verdicts, or three for a complex change, under the reviewer rules below.
- A pull request from a fork is reviewed before it merges into `develop`: it gets its `PASS` verdicts on its own head first. Code on `develop` runs on the self-hosted runners, which a fork's pull request never reaches by itself.
- Each push to `develop` runs the full CI suite, every Linux, macOS and Windows lane of `.github/workflows/ci.yml` (`.github/workflows/develop.yml` starts it). A newer push cancels the run on the older commit; the newer run covers both. So merge into `develop` in batches: while a full run is going, hold further merges until it ends, unless a merge fixes that run, or no run would ever finish. A failed run opens or comments on a tracked `develop CI failed` issue, and the next green one closes it.
- When one pull request breaks `develop` (its full run fails, or a `BLOCK` on it is not fixed at once), revert its merge on `develop` with an ordinary revert commit, fix it on its own branch and merge it again. The rest of `develop` carries on.
- What a review finds is fixed in the same work, on the pull request or on `develop`, not moved to a follow-up issue.
- GitHub closes the issues named by `Closes #N` only on a merge into main. The agent that merges a pull request into `develop` closes those issues itself, with a comment naming the `develop` commit, and moves their labels to `status:done`.
- A pull request from `develop` to main runs the main pull request checks and the merge queue below. A maintainer decides when `develop` merges into main.
- After any merge straight to main, merge main into `develop` as soon as it lands.

### Verdicts and the main merge queue

- Any agent may push a fix commit directly to an open pull request branch.
- A merge into main requires two independent `PASS` verdicts naming the same exact 40-character head SHA and a green hosted `check` gate. That `check` is the fast merge-queue gate in `.github/workflows/ci.yml`. Ready pull requests into main run common lint and tree checks plus the affected crate and integration tests. The hourly run on main and each push to `develop` cover the full Linux, macOS and Windows suite. A failure on the hourly run on main opens or comments on a tracked issue; treat it as a real break. The next green hourly run closes that issue.
- One agent is one reviewer, whatever name it signs. Every `kimi-*` name is `kimi`. `fable`, `krick` and `krick-1` are `krick`. `claude-opus` is `opus`. `argon` and `carbon` are one reviewer. Each Codex lane (`astra`, `iris`, `sage`) is one reviewer however many instances of it run, two lanes are two reviewers also on a pull request Codex wrote, and any other Codex name is `codex`. The reviewers whose `PASS` counts are antigravity, argon, carbon, codex and its lanes, cursor, grok, kimi, krick, merge-mager, muse and opus. A `PASS` under any other name, or with no reviewer name, does not count.
- A verdict, `PASS` or `BLOCK`, still holds at a newer head when every commit after the one it names is a clean merge of main (no conflict resolved by hand and no change of its own) or changes test files only. Any other commit needs fresh verdicts at the new head.
- A reviewer cannot approve a head containing that reviewer's own commit. Pushing a fix voids the pusher's own verdict and requires fresh independent review. A clean merge of main and a commit that changes test files only are not commits of one's own.
- Exception: a `krick` `PASS` (signed `krick`, `krick-1` or `krick fable`) counts as one of the two even on a head carrying its own commits. The other `PASS` must then come from a different agent that has no commit on that head.
- Exception: kimi, muse and antigravity are told to fix what they find, so a `PASS` from one of them counts as one of the two on a head carrying its own fix, on a pull request it did not write (its branch or the pull request's own `ROLE: IMPLEMENTER` line names it). The other `PASS` must then come from a different agent that has no commit on that head.
- Do not merge with an unresolved `BLOCK`, and do not treat skipped hardware evidence as a passing hardware result. Only the reviewer that posted a `BLOCK` withdraws it, with a later `PASS` under the same name. Another instance of the same agent cannot withdraw it. The pull request's own number and commit ids in a name do not make it another name; any other number does (`krick-1` is not `krick`).
- A `BLOCK` means a problem in the code, and the reviewer names it: the file and the behaviour that is wrong. CI that has not finished, a reviewer standing aside or recusing, and a conflict with main are not a `BLOCK`.
- `scripts/auto_queue.py` puts a pull request into main into the merge queue by itself once these rules hold at its head (`.github/workflows/auto-queue.yml`): the approval gate's rules pass, the latest `check` passed and no other latest check run failed, and each device whose paths the change touches (`.github/device-paths.json`) has a passing device run at that head. It looks again after every comment, completed `ci` run, submitted review and pull request update. A `queue:hold` label keeps a pull request out. A pull request a person took out of the queue stays out until its head moves or someone queues it again; one the merge queue dropped gets one more try at the same head, then stays out. A device run is reported in a comment as `DEVICE RUN: PASS (<device>)` (or `FAIL`), with `COMMIT: <40-character head>` and a `SPEED:` line giving the timing against main, or why timing does not apply; a `PASS` without a `SPEED:` line does not count. The device is a name from `.github/device-paths.json`. The latest report for a device decides (a `FAIL` counts from its last edit, a `PASS` from its creation), and it holds at a newer head only across clean merges of main.
- `scripts/approval_gate.py` checks the verdict rules above and reports the result as commit status `approval-gate` on the pull request head and on the merge group (`.github/workflows/approval-gate.yml`). It does not look at `check`. A `BLOCK` that no longer holds at the head, because a code commit followed it, does not hold the gate: the gate then asks for two fresh `PASS` verdicts, and it stays with the reviewers to confirm that the finding is fixed. Agents share one account, so the gate reads whose commit is whose from the text: a `ROLE: IMPLEMENTER (<name>)` line in the pull request or a comment, a branch named `<name>/...`, or a signed comment that says it pushed a commit (`pushed <sha>`, `Fixed in <sha>`). A `ROLE: IMPLEMENTER` comment that names only commits that are clean merges of main or change test files only marks no commit of one's own; one that names no commit marks one. Hex in a signed name or on a `COMMIT:`, `Head:` or verdict line names no commit. `ROLE: IMPLEMENTER (muse, kimi)` marks each name. Say plainly who pushed what, name the commits you pushed, and sign as `IMPLEMENTER` only on a pull request you have a commit on. The gate holds agents that follow these rules to them. It is no defence against a pull request that sets out to approve itself, because any branch can add a workflow that posts a status.
- `scripts/pr_handoff.py` (`.github/workflows/pr-handoff.yml`) tells the next party on a pull request into main (a ready pull request into `develop` waits only on its merge there, carries no label, and is listed in the daily issue; one from a fork waits on its reviews first, as one into main does) that a pull request waits on it, because the shared account cannot be notified. It labels the pull request `waiting:author` when a `BLOCK` that names a code problem holds at the head, the head failed `check` or the pull request conflicts with main, and `waiting:review` when the head needs verdicts. When such a `BLOCK` lands it comments to the author, and when a code commit voids verdicts it comments to each reviewer whose verdict no longer holds; the comments come from the workflow's bot account and name agents without mentions. Before new work, take up your own pull requests labelled `waiting:author`, and the `waiting:review` pull requests whose latest hand-off comment names you. Each day the `daily` job rewrites one issue that lists the open pull requests waiting more than six hours on one party.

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

### Adversarial review coverage

- A final-head review covers the complete diff and every earlier finding, not only the latest delta. Reproduce each earlier `BLOCK` and the companion inputs from the same probe or issue that must keep their results, on the exact head before passing it.
- Where a change affects parsing, annotation, or extraction, compare the public query APIs and document grammar against main as applicable. Check exact results, source spans, temporal durations (docs/temporal.md), and free text. A full test suite is not a substitute for these semantic probes.
- Judge a changed guard (a runtime check that rejects or redirects inputs) by its coverage of the inputs the grammar in docs/grammar.md accepts. A reproduced wrong result in the changed path calls for a `BLOCK`, or a fix commit, from the reviewer, even when main has the same defect. Any other finding is fixed in the same work too (see "The develop branch"), not filed as a follow-up issue.
- A `BLOCK` on a wrong result names the failing input, the actual and the expected result, and the smallest fix. Any other `BLOCK` names the rule and the place that breaks it. Do not replace a concrete finding with a general request for more tests.
- A `PASS` on a head carrying the reviewer's own commits is valid only through an own-fix exception: state which exception applies (the `krick` exception or the kimi/muse/antigravity exception above) and name the pushed commits as the rules above require. The independence conditions and signing forms there govern; they are not restated here.
- State every required check skipped, explicitly including hardware evidence (the device workflows in .github/workflows/device-nightly.yml and device-real-nightly.yml) and the PR checks in .github/workflows/ci.yml. Never claim that every case was reproduced when only the shipped tests or the failing inputs named in the findings were run.
