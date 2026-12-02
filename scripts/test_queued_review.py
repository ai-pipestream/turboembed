"""Offline review and queue responses. No GitHub token, runner or queue required."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import queued_review as guard

HEAD = "a" * 40
OTHER = "b" * 40
REPO = "example/project"
ACTOR = 123
REVIEW = "PRR_test"
RUN_ID = 42
EVENT = {
    "action": "completed",
    "repository": {"full_name": REPO},
    "workflow": {"path": ".github/workflows/review-submitted.yml"},
    "workflow_run": {
        "id": RUN_ID,
        "event": "pull_request_review",
        "conclusion": "success",
        "path": ".github/workflows/review-submitted.yml",
        "display_title": f"review 5 {REVIEW} {HEAD}",
        "repository": {"full_name": REPO},
        "actor": {"id": ACTOR},
        "run_attempt": 1,
        "pull_requests": [{"number": 5, "head": {"sha": HEAD}}],
    },
}
BLOCK = {
    "id": REVIEW,
    "state": "COMMENTED",
    "author": {"login": "reviewer", "databaseId": ACTOR},
    "body": f"ROLE: REVIEWER (Codex)\nCOMMIT: {HEAD}\n\nVERDICT: BLOCK\n\nEvidence.",
    "commit": {"oid": HEAD},
    "editor": None,
    "lastEditedAt": None,
    "authorCanPushToRepository": True,
    "isMinimized": False,
    "submittedAt": "2026-01-01T12:00:00Z",
}
QUEUE = {"id": "entry", "enqueuedAt": "2026-01-01T11:00:00Z"}
PR = {
    "id": "pr",
    "state": "OPEN",
    "baseRefName": "main",
    "headRefOid": HEAD,
    "mergeQueueEntry": QUEUE,
    "headRefName": "patch",
    "headRepository": {"databaseId": 9},
    "reviews": {"nodes": [BLOCK], "pageInfo": {"hasPreviousPage": False, "startCursor": "cursor"}},
}


def reviews(*rows):
    return dict(PR, reviews=dict(PR["reviews"], nodes=list(rows)))


class GuardTest(unittest.TestCase):
    def run_guard(self, *snapshots, event=EVENT, removed="entry", api_run=None):
        pages = iter(snapshots)
        self.writes = []

        def graphql(query, **params):
            if query == guard.QUERY:
                self.assertTrue(snapshots, "unexpected API read")
                return {"repository": {"pullRequest": next(pages, snapshots[-1])}}
            self.assertEqual(query, guard.DEQUEUE)
            self.writes.append(params)
            return {"dequeuePullRequest": {"mergeQueueEntry": {"id": removed}}}

        def fetch_run(repo, run_id):
            self.assertEqual(repo, REPO)
            if api_run is None:
                self.fail(f"unexpected REST run lookup for {run_id}")
            return api_run

        with patch.object(guard, "graphql", graphql), patch.object(guard, "fetch_run", fetch_run):
            return guard.handle(event, REPO)

    def test_current_block_then_duplicate_delivery(self):
        self.run_guard(PR, PR)
        self.assertEqual(self.writes, [{"id": "pr"}])
        self.run_guard(dict(PR, mergeQueueEntry=None))
        self.assertFalse(self.writes)

    def test_review_must_postdate_current_queue_entry(self):
        for submitted, writes in (
            ("2026-01-01T10:59:59Z", []),
            (QUEUE["enqueuedAt"], []),
            ("2026-01-01T11:00:01Z", [{"id": "pr"}]),
        ):
            with self.subTest(submitted=submitted):
                self.run_guard(reviews(dict(BLOCK, submittedAt=submitted)))
                self.assertEqual(self.writes, writes)

    def test_other_reviewer_pass_and_historical_pass_do_not_clear_block(self):
        later = dict(BLOCK, id="another", submittedAt="2026-01-01T12:05:00Z")
        different_lane = dict(later, body=f"ROLE: REVIEWER (Other)\nPASS {HEAD}")
        earlier = dict(later, body=f"ROLE: REVIEWER (Codex)\nPASS {HEAD}", submittedAt="2026-01-01T11:30:00Z")
        pr = reviews(earlier, BLOCK, different_lane)
        self.run_guard(pr, pr)
        self.assertEqual(self.writes, [{"id": "pr"}])

    def test_no_dequeue_after_review_or_queue_changes(self):
        cleared = dict(
            BLOCK,
            id="later",
            body=f"ROLE: REVIEWER (Codex)\nPASS {HEAD}",
            submittedAt="2026-01-01T12:05:00Z",
        )
        for changed in (
            dict(PR, headRefOid=OTHER),
            dict(PR, baseRefName="other"),
            dict(PR, state="MERGED"),
            dict(PR, mergeQueueEntry=None),
            dict(PR, mergeQueueEntry=dict(QUEUE, id="replacement")),
            reviews(),
            reviews(dict(BLOCK, state="DISMISSED")),
            reviews(dict(BLOCK, authorCanPushToRepository=False)),
            reviews(dict(BLOCK, body=BLOCK["body"].replace("BLOCK", "PASS"))),
            reviews(BLOCK, cleared),
        ):
            with self.subTest(changed=changed):
                self.run_guard(PR, changed)
                self.assertFalse(self.writes)

    def test_initially_ineligible(self):
        for pr in (
            None,
            dict(PR, headRefOid=OTHER),
            dict(PR, mergeQueueEntry=None),
            dict(PR, mergeQueueEntry=dict(QUEUE, enqueuedAt="2026-01-02T11:00:00Z")),
            reviews(dict(BLOCK, commit={"oid": OTHER})),
            reviews(dict(BLOCK, isMinimized=True)),
            reviews(dict(BLOCK, authorCanPushToRepository=False)),
            reviews(dict(BLOCK, editor={"login": "other"})),
            reviews(dict(BLOCK, author={"databaseId": 456})),
            reviews(dict(BLOCK, body=BLOCK["body"].replace(HEAD, OTHER))),
            reviews(dict(BLOCK, body="A previous review said:\n" + BLOCK["body"])),
            reviews(dict(BLOCK, body="\n".join("    " + line for line in BLOCK["body"].splitlines()))),
            reviews(dict(BLOCK, body=BLOCK["body"].replace("BLOCK", "PASS"))),
        ):
            with self.subTest(pr=pr):
                self.run_guard(pr)
                self.assertFalse(self.writes)

    def test_only_matching_review_signals(self):
        for fields in (
            {"path": "another.yml"},
            {"event": "push"},
            {"conclusion": "skipped"},
            {"conclusion": "failure"},
            {"repository": {"full_name": "other/project"}},
            {"run_attempt": 2},
        ):
            self.run_guard(event=dict(EVENT, workflow_run=dict(EVENT["workflow_run"], **fields)))
            self.assertFalse(self.writes)
        for action in ("requested", "in_progress"):
            self.run_guard(event=dict(EVENT, action=action))
            self.assertFalse(self.writes)

    def test_stale_webhook_display_title_uses_api_run_fallback(self):
        stale = dict(EVENT, workflow_run=dict(EVENT["workflow_run"], display_title="docs: commit subject (#1)"))
        result = self.run_guard(PR, PR, event=stale, api_run=EVENT["workflow_run"])
        self.assertIn("Dequeued #5", result)
        self.assertEqual(self.writes, [{"id": "pr"}])

    def test_missing_workflow_run_path_uses_workflow_path_and_api_fallback(self):
        omitted_path = dict(EVENT["workflow_run"])
        del omitted_path["path"]
        ev = dict(EVENT, workflow_run=omitted_path)
        result = self.run_guard(PR, PR, event=ev, api_run=EVENT["workflow_run"])
        self.assertIn("Dequeued #5", result)
        self.assertEqual(self.writes, [{"id": "pr"}])

        # Omitted workflow_run.path without matching workflow.path must fail closed without API lookup.
        bad_wf = dict(ev, workflow={"path": ".github/workflows/other.yml"})
        self.assertEqual(self.run_guard(event=bad_wf), "No review signal.")

    def test_api_fallback_rejects_mismatched_run_metadata(self):
        stale = dict(EVENT, workflow_run=dict(EVENT["workflow_run"], display_title="commit subject"))
        for bad in (
            {"id": RUN_ID + 1},
            {"event": "push"},
            {"conclusion": "skipped"},
            {"path": ".github/workflows/other.yml"},
            {"run_attempt": 2},
            {"repository": {"full_name": "other/project"}},
            {"display_title": "still not a review title"},
        ):
            with self.subTest(bad=bad):
                res = self.run_guard(event=stale, api_run=dict(EVENT["workflow_run"], **bad))
                self.assertEqual(res, "No review signal.")
                self.assertFalse(self.writes)

    def test_live_3087_signal_replay_with_stale_webhook_title(self):
        # Replays signal run 46731237591 shape when webhook omits custom title/path.
        sha = "b8e081ad27b8843a371dd05d20f1d207dcb89337"
        rev = "PRR_kwDOUZQW6s8AAAABbefeEg"
        webhook_run = {
            "id": 46731237591,
            "event": "pull_request_review",
            "conclusion": "success",
            "display_title": "docs: receipt for the queued review guard live check (#2835)",
            "repository": {"full_name": REPO},
            "actor": {"id": ACTOR},
            "run_attempt": 1,
            "pull_requests": [],
            "head_repository": {"id": 9},
            "head_sha": sha,
            "head_branch": "claude/project-thread-yuuq5j",
        }
        api_run = dict(webhook_run, path=".github/workflows/review-submitted.yml", display_title=f"review 3087 {rev} {sha}")
        pr_3087 = {
            "id": "PR_3087",
            "state": "OPEN",
            "baseRefName": "main",
            "headRefOid": sha,
            "mergeQueueEntry": {"id": "MQE_1", "enqueuedAt": "2026-12-01T19:51:56Z"},
            "headRefName": "claude/project-thread-yuuq5j",
            "headRepository": {"databaseId": 9},
            "reviews": {
                "nodes": [
                    {
                        "id": rev,
                        "state": "COMMENTED",
                        "author": {"login": "reviewer", "databaseId": ACTOR},
                        "body": f"ROLE: REVIEWER (Claude)\nCOMMIT: {sha}\nDECISION: BLOCK\n\nBlocked.",
                        "commit": {"oid": sha},
                        "editor": None,
                        "lastEditedAt": None,
                        "authorCanPushToRepository": True,
                        "isMinimized": False,
                        "submittedAt": "2026-12-01T19:52:12Z",
                    }
                ],
                "pageInfo": {"hasPreviousPage": False, "startCursor": "cursor"},
            },
        }
        ev = {
            "action": "completed",
            "repository": {"full_name": REPO},
            "workflow": {"path": ".github/workflows/review-submitted.yml"},
            "workflow_run": webhook_run,
        }
        out = self.run_guard(pr_3087, pr_3087, event=ev, removed="MQE_1", api_run=api_run)
        self.assertEqual(out, f"Dequeued #3087 at {sha}.")
        self.assertEqual(self.writes, [{"id": "PR_3087"}])

        # Ineligible review (same commit but body is a PASS rather than a leading BLOCK) leaves the queue entry intact.
        ineligible = dict(pr_3087)
        ineligible["reviews"] = {
            "nodes": [dict(pr_3087["reviews"]["nodes"][0], body=f"ROLE: REVIEWER (Claude)\nCOMMIT: {sha}\nDECISION: PASS")],
            "pageInfo": {"hasPreviousPage": False, "startCursor": "cursor"},
        }
        self.assertEqual(self.run_guard(ineligible, event=ev, api_run=api_run), "No current queued BLOCK.")
        self.assertFalse(self.writes)

    def test_run_is_bound_to_pr_even_without_associated_pr_list(self):
        empty = dict(
            EVENT["workflow_run"],
            pull_requests=[],
            head_sha=HEAD,
            head_branch="patch",
            head_repository={"id": 9},
        )
        self.run_guard(PR, PR, event=dict(EVENT, workflow_run=empty))
        self.assertEqual(self.writes, [{"id": "pr"}])
        for fields in (
            {"head_sha": OTHER},
            {"head_branch": "other"},
            {"head_repository": {"id": 8}},
            {"pull_requests": [{"number": 6, "head": {"sha": HEAD}}]},
        ):
            self.run_guard(PR, event=dict(EVENT, workflow_run=dict(empty, **fields)))
            self.assertFalse(self.writes)

    def test_queue_replaced_during_pagination(self):
        page = reviews()
        page["reviews"]["pageInfo"] = {"hasPreviousPage": True, "startCursor": "older"}
        replaced = dict(PR, mergeQueueEntry=dict(QUEUE, id="another"))
        self.run_guard(page, replaced, removed="another")
        self.assertFalse(self.writes)

    def test_second_page_and_unknown_mutation_outcome(self):
        page = reviews()
        page["reviews"]["pageInfo"] = {"hasPreviousPage": True, "startCursor": "older"}
        with self.assertRaisesRegex(RuntimeError, "did not confirm"):
            self.run_guard(page, PR, page, PR, removed="different")

    def test_tied_page_ignores_older_block_body(self):
        body = f"ROLE: REVIEWER (Codex)\nCOMMIT: {HEAD}\n\nVERDICT: BLOCK"
        for fields in (
            {"body": f"ROLE: REVIEWER (Codex)\nPASS {HEAD}"},
            {"body": f"```\n{body}\n```"},
            {"body": body.replace("BLOCK", "probably BLOCK")},
            {"body": body.replace(HEAD, "`" + HEAD)},
            {"commit": {"oid": OTHER}},
            {"authorCanPushToRepository": False},
            {"author": {"databaseId": 456}},
            {"editor": {"login": "reviewer"}},
            {"lastEditedAt": BLOCK["submittedAt"]},
        ):
            with self.subTest(fields=fields):
                changed = reviews(BLOCK | {"body": body} | fields)
                self.run_guard(PR, changed)
                self.assertFalse(self.writes)

    def test_edited_pass_cannot_withdraw_block(self):
        passed = dict(
            BLOCK,
            id="later",
            body=f"ROLE: REVIEWER (Codex)\nDECISION: PASS {HEAD}",
            submittedAt="2026-01-01T12:05:00Z",
        )
        self.run_guard(reviews(BLOCK, passed))
        self.assertFalse(self.writes)
        self.run_guard(reviews(BLOCK, dict(passed, lastEditedAt="2026-01-01T12:06:00Z")))
        self.assertEqual(self.writes, [{"id": "pr"}])

    def test_tied_pass_uses_published_review_order(self):
        passed = dict(BLOCK, id="pass", body=f"ROLE: REVIEWER (Codex)\nPASS {HEAD}")
        newer_page = reviews(passed)
        newer_page["reviews"]["pageInfo"] = {"hasPreviousPage": True, "startCursor": "older"}
        for ids, expected in ((["pass", REVIEW], [{"id": "pr"}]), ([REVIEW, "pass"], [])):
            with self.subTest(ids=ids), patch("subprocess.check_output", return_value="\n".join(ids)) as ordered:
                self.run_guard(newer_page, PR, newer_page, PR)
                self.assertEqual(self.writes, expected)
                self.assertTrue(ordered.called)
                self.assertEqual(
                    ordered.call_args.args[0],
                    ["gh", "api", "--paginate", "repos/example/project/pulls/5/reviews?per_page=100", "--jq", ".[] | .node_id"],
                )
        with patch("subprocess.check_output", return_value=REVIEW):
            with self.assertRaisesRegex(RuntimeError, "review order"):
                self.run_guard(newer_page, PR)
            self.assertFalse(self.writes)

    def test_partial_graphql_response_fails_loudly(self):
        reply = {"data": {"repository": {"pullRequest": None}}, "errors": [{"message": "partial data"}]}
        with patch("subprocess.check_output", return_value=json.dumps(reply)) as api:
            with self.assertRaisesRegex(RuntimeError, "GraphQL"):
                guard.handle(EVENT, REPO)
            self.assertEqual(api.call_count, 1)

    def test_workflow_command_with_stubbed_gh(self):
        # Run the actual privileged step for both direct and REST fallback paths.
        script = Path(guard.__file__).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            api_run = EVENT["workflow_run"]
            stale_event = dict(EVENT, workflow_run=dict(api_run, display_title="commit title"))
            (root / "api_run").write_text(json.dumps(api_run))
            (root / "response").write_text(json.dumps({"data": {"repository": {"pullRequest": PR}}}))
            stub = root / "gh"
            stub.write_text(
                f"#!{sys.executable}\n"
                + """import json, sys
from pathlib import Path
if sys.argv[1:] == ["api", "repos/example/project/actions/runs/42"]:
    print(Path("api_run").read_text())
else:
    assert sys.argv[1:] == ["api", "graphql", "--input", "-"], sys.argv
    request = json.load(sys.stdin)
    if request["query"].lstrip().startswith("query("):
        assert request["variables"] == {"owner": "example", "repo": "project", "number": 5, "before": None}
        print(Path("response").read_text())
    else:
        assert "dequeuePullRequest(input: {id: $id})" in request["query"]
        with Path("writes").open("a") as f:
            f.write(json.dumps(request["variables"]) + "\\n")
        print('{"data":{"dequeuePullRequest":{"mergeQueueEntry":{"id":"entry"}}}}')
"""
            )
            stub.chmod(0o700)
            for name, ev in (("direct", EVENT), ("fallback", stale_event)):
                with self.subTest(mode=name):
                    (root / "writes").unlink(missing_ok=True)
                    (root / "event").write_text(json.dumps(ev))
                    run = subprocess.run(
                        [sys.executable, "-I", script],
                        cwd=root,
                        capture_output=True,
                        text=True,
                        env={"PATH": tmp, "GITHUB_EVENT_PATH": str(root / "event"), "GITHUB_REPOSITORY": REPO},
                    )
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertIn("Dequeued #5", run.stdout)
                    self.assertEqual((root / "writes").read_text().splitlines(), ['{"id": "pr"}'])


    def test_guard_job_token_can_remove_a_queue_entry(self):
        # Live run 46926148884 (#3105): every check passed, then the
        # dequeuePullRequest mutation was refused with "Resource not
        # accessible by integration" under pull-requests: write alone.
        workflow = Path(guard.__file__).resolve().parents[1] / ".github/workflows/queued-review.yml"
        lines = workflow.read_text().splitlines()
        start = lines.index("    permissions:")
        granted = {}
        for line in lines[start + 1:]:
            if not line.startswith("      ") or ":" not in line:
                break
            key, value = line.strip().split(":", 1)
            granted[key] = value.strip()
        self.assertEqual(granted.get("contents"), "write")
        self.assertEqual(granted.get("pull-requests"), "write")

if __name__ == "__main__":
    unittest.main()
