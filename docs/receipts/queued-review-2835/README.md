# Queued review guard live check (#2835, #2845)

#2845 added `.github/workflows/queued-review.yml`, which removes a PR from
the merge queue when a trusted reviewer submits an exact-head BLOCK while
the PR is queued. A `workflow_run` handler only runs from the default
branch, so the live check happens after merge.

This PR is the scratch subject of that check:

1. Enqueue this PR at its head.
2. While it is queued, submit a review from an account with push access whose
   header is `ROLE: REVIEWER (...)`, `COMMIT: <head>`, `DECISION: BLOCK`.
3. Expect a "Review submitted" run titled `review <pr> <review node> <head>`,
   then a "Check queued review" run on main that dequeues this PR.

Results are recorded below and on #2835.

## Result (2026-12-01): FAILED, guard reverted

- #2845 merged to main at `5867c2afe6ad1ec67875cdd66515d6b5cd493174` (19:40:52 UTC).
- #3087 entered the merge queue at 19:51:56 UTC at head
  `b8e081ad27b8843a371dd05d20f1d207dcb89337`.
- Exact-head BLOCK review `PRR_kwDOUZQW6s8AAAABbefeEg` (account with push
  access, `ROLE`/`COMMIT`/`DECISION: BLOCK` header) at 19:52:12 UTC.
- "Review submitted" run 46731237591 succeeded, titled
  `review 3087 PRR_kwDOUZQW6s8AAAABbefeEg b8e081ad27b8843a371dd05d20f1d207dcb89337`.
- "Check queued review" run 46731254334 on main at `5867c2af` completed
  `skipped`: the `check-review` job condition was false and no step ran.
- A second exact-head BLOCK review at 20:00:49 UTC gave the same result:
  signal run 46732864901, handler run 46732879111 `skipped`.
- #3087 stayed in the queue and merged at 20:04:56 UTC.

The guard was reverted in the same PR that records this result. The skipped
handler is tracked in #3088.

## Second live check (#3090, 2026-12-02)

#3090 re-landed the guard with the handler triggered on `workflow_run`
`completed` and without the `display_title` job condition (#3088). This PR
is the scratch subject: it is enqueued, then receives a trusted exact-head
BLOCK while queued. Results follow.

### Result: GitHub refused the dequeue request

- #3090 merged at `3e82806a` (16:02 UTC). #3105 entered the queue at
  16:19:27 UTC at head `9d08a10de32d5562f87d21149711245b87b169c0`.
- Exact-head BLOCK review `PRR_kwDOUZQW6s8AAAABbtpcJA` at 16:20:26 UTC.
- "Review submitted" run 46925502898 was created at 16:26:02 UTC (about six
  minutes after the review) and succeeded.
- "Check queued review" run 46926148884 on main started at 16:30:49 UTC. Its
  log shows every check passing (`event_title_matched=True`,
  `api_fallback=False`), then `gh: Resource not accessible by integration`
  on the `dequeuePullRequest` mutation, so the job failed and nothing was
  dequeued. #3105 merged at 16:32:44 UTC.
- The proposed workflow adds `contents: write` alongside
  `pull-requests: write`. The offline test checks those declarations.
  Hosted authorization with the proposed token remains unverified.

## Third attempt: token permission probe before re-landing

Before re-landing with `contents: write`, a push-triggered scratch
workflow (never merged) on branch `claude/project-thread-yuuq5j`, commit
`c458ef51`, ran run 47027796704 on 2026-12-03 at 03:27 UTC. Two jobs sent
the same `dequeuePullRequest` mutation for merged PR #3106 (so nothing
real could be removed), each with `pull-requests: write`:

- `contents: read`: `FORBIDDEN`, "Resource not accessible by integration",
  the same refusal as run 46926148884.
- `contents: write`: `UNPROCESSABLE`, "Failed to remove PR #3106", meaning
  GitHub authorized the call and only refused because #3106 is not queued.

So the hosted token needs `contents: write` for this mutation, which this
re-land declares.

### Result: a real queued entry removed by the guard script

Codex asked for a hosted run that removes a live queue entry. With Kristian's
approval, scratch PR #3115 (branch `claude/project-thread-yuuq5j-probe`, head
`c8c5f2f1c7679c5a7b6d09e063640d644aba1892`, this PR's tree plus one scratch
workflow; closed and deleted afterwards) was used:

- #3115 entered the queue at 06:13:06 UTC on 2026-12-03, entry
  `MQE_lQDOUZQW6s8AAAABTwjZks4ABO7ZzgSINd8`.
- Exact-head BLOCK review `PRR_kwDOUZQW6s8AAAABb2_2nA` at 06:13:36 UTC.
- "Review submitted" run 47048423512 succeeded with title
  `review 3115 PRR_kwDOUZQW6s8AAAABb2_2nA c8c5f2f1...`.
- Scratch run 47048423585 (`pull_request_review`, token `actions: read`,
  `contents: write`, `pull-requests: write`, the same as the handler job) fed
  that run, shaped as the `workflow_run` `completed` event, to the real
  `scripts/queued_review.py`. Log: `event_title_matched=True`,
  `api_fallback=False`, then `Dequeued #3115 at c8c5f2f1...`. The script only
  prints that after the mutation returns the observed entry ID. The queue
  entry read straight after was `null`, and GitHub sent
  `pull_request.dequeued` by `github-actions[bot]` at 06:14:01 UTC.

The one part not exercised before merge is the `workflow_run` trigger
itself, which GitHub only runs from main; the second live check already
showed that trigger firing and reaching the mutation (run 46926148884). The
live check after this merges covers the whole path again.

## Third live check, after #3114

#3114 merged the guard with `contents: write` on 2026-12-03 at 07:38 UTC.
This PR is the scratch subject: it is enqueued, then receives a trusted
exact-head BLOCK while queued, and the handler on main must remove it from
the queue. Results follow.

### Result: the guard dequeued the PR on its own

- #3121 entered the queue at 07:46:48 UTC at head
  `1689f2d14fd5ba91992ef9fe66d69abd64771edd`.
- Exact-head BLOCK review `PRR_kwDOUZQW6s8AAAABb388sg` at 07:47:14 UTC.
- "Review submitted" run 47060817427 was created at 07:47:17 UTC and
  succeeded.
- "Check queued review" run 47060840632 on main, created by `workflow_run`
  at 07:47:27 UTC, logged `event_title_matched=True`, `api_fallback=False`,
  then `Dequeued #3121 at 1689f2d1...`. The PR timeline shows
  `removed_from_merge_queue` by `github-actions[bot]` at 07:47:39 UTC, 25
  seconds after the review.
- An earlier exact-head PASS that quoted the word BLOCK (review
  `PRR_kwDOUZQW6s8AAAABb38CKQ`, before enqueue) also signalled: handler run
  47060656807 logged `No current queued BLOCK.` and removed nothing.

The guard works end to end on main. #2835 can close.
