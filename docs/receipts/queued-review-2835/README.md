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
