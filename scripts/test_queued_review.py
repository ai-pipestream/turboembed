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
EVENT = {
    "action": "requested", "repository": {"full_name": REPO},
    "workflow_run": {
        "event": "pull_request_review", "path": ".github/workflows/review-submitted.yml",
        "display_title": f"review 5 {REVIEW} {HEAD}", "repository": {"full_name": REPO},
        "actor": {"id": ACTOR}, "run_attempt": 1, "pull_requests": [{"number": 5, "head": {"sha": HEAD}}],
    },
}
BLOCK = {
    "id": REVIEW, "state": "COMMENTED", "author": {"login": "reviewer", "databaseId": ACTOR},
    "body": f"ROLE: REVIEWER (Codex)\nCOMMIT: {HEAD}\n\nVERDICT: BLOCK\n\nEvidence.",
    "commit": {"oid": HEAD}, "editor": None, "lastEditedAt": None, "authorCanPushToRepository": True,
    "isMinimized": False, "submittedAt": "2026-01-01T12:00:00Z",
}
QUEUE = {"id": "entry", "enqueuedAt": "2026-01-01T11:00:00Z"}
PR = {
    "id": "pr", "state": "OPEN", "baseRefName": "main", "headRefOid": HEAD, "mergeQueueEntry": QUEUE,
    "headRefName": "patch", "headRepository": {"databaseId": 9},
    "reviews": {"nodes": [BLOCK], "pageInfo": {"hasPreviousPage": False, "startCursor": "cursor"}},
}


def reviews(*rows):
    return dict(PR, reviews=dict(PR["reviews"], nodes=list(rows)))


class GuardTest(unittest.TestCase):
    def run_guard(self, *snapshots, event=EVENT, removed="entry"):
        pages = iter(snapshots)
        self.writes = []

        def graphql(query, **params):
            if query == guard.QUERY:
                self.assertEqual((params["owner"], params["repo"], params["number"]), ("example", "project", 5))
                self.assertTrue(snapshots, "unexpected API read")
                return {"repository": {"pullRequest": next(pages, snapshots[-1])}}
            self.assertEqual(query, guard.DEQUEUE)
            self.writes.append(params)
            return {"dequeuePullRequest": {"mergeQueueEntry": {"id": removed}}}

        with patch.object(guard, "graphql", graphql):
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
        cleared = dict(BLOCK, id="later", body=f"ROLE: REVIEWER (Codex)\nPASS {HEAD}",
                       submittedAt="2026-01-01T12:05:00Z")
        for changed in (
            dict(PR, headRefOid=OTHER), dict(PR, baseRefName="other"), dict(PR, state="MERGED"),
            dict(PR, mergeQueueEntry=None), dict(PR, mergeQueueEntry=dict(QUEUE, id="replacement")),
            reviews(), reviews(dict(BLOCK, state="DISMISSED")), reviews(dict(BLOCK, authorCanPushToRepository=False)),
            reviews(dict(BLOCK, body=BLOCK["body"].replace("BLOCK", "PASS"))), reviews(BLOCK, cleared),
        ):
            with self.subTest(changed=changed):
                self.run_guard(PR, changed)
                self.assertFalse(self.writes)

    def test_initially_ineligible(self):
        for pr in (
            None, dict(PR, headRefOid=OTHER), dict(PR, mergeQueueEntry=None),
            dict(PR, mergeQueueEntry=dict(QUEUE, enqueuedAt="2026-01-02T11:00:00Z")),
            reviews(dict(BLOCK, commit={"oid": OTHER})), reviews(dict(BLOCK, isMinimized=True)),
            reviews(dict(BLOCK, authorCanPushToRepository=False)),
            reviews(dict(BLOCK, editor={"login": "other"})), reviews(dict(BLOCK, author={"databaseId": 456})),
            reviews(dict(BLOCK, body=BLOCK["body"].replace(HEAD, OTHER))),
            reviews(dict(BLOCK, body="A previous review said:\n" + BLOCK["body"])),
            reviews(dict(BLOCK, body="\n".join("    " + line for line in BLOCK["body"].splitlines()))),
            reviews(dict(BLOCK, body=BLOCK["body"].replace("BLOCK", "PASS"))),
        ):
            with self.subTest(pr=pr):
                self.run_guard(pr)
                self.assertFalse(self.writes)

    def test_only_matching_review_signals(self):
        for fields in ({"path": "another.yml"}, {"event": "push"}, {"repository": {"full_name": "other/project"}},
                       {"display_title": "a PR title"}, {"run_attempt": 2}):
            self.run_guard(event=dict(EVENT, workflow_run=dict(EVENT["workflow_run"], **fields)))
            self.assertFalse(self.writes)

    def test_run_is_bound_to_pr_even_without_associated_pr_list(self):
        empty = dict(EVENT["workflow_run"], pull_requests=[], head_sha=HEAD, head_branch="patch", head_repository={"id": 9})
        self.run_guard(PR, PR, event=dict(EVENT, workflow_run=empty))
        self.assertEqual(self.writes, [{"id": "pr"}])
        for fields in ({"head_sha": OTHER}, {"head_branch": "other"}, {"head_repository": {"id": 8}},
                       {"pull_requests": [{"number": 6, "head": {"sha": HEAD}}]}):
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
        self.assertEqual(self.writes, [{"id": "pr"}])

    def test_short_verdict_format(self):
        self.assertEqual(guard.verdict(f"ROLE: REVIEWER (kimi), independent.\n\nBLOCK {HEAD}", HEAD),
                         ("kimi", "BLOCK"))

    def test_leading_verdict_formats(self):
        for label in ("VERDICT", "DECISION"):
            for value in ("BLOCK", "PASS"):
                for line in (f"COMMIT: {HEAD}\n{label}: {value}", f"{label}: {value} {HEAD}",
                             f"{label}: {value} at `{HEAD}`"):
                    with self.subTest(line=line):
                        body = f"ROLE: REVIEWER (Codex)\n{line}"
                        self.assertEqual(guard.verdict(body, HEAD), ("codex", value))
                        self.run_guard(reviews(dict(BLOCK, body=body)))
                        self.assertEqual(self.writes, [{"id": "pr"}] if value == "BLOCK" else [])

    def test_decision_requires_trusted_unedited_exact_head_header(self):
        body = f"ROLE: REVIEWER (Codex)\nDECISION: BLOCK {HEAD}"
        for fields in (
            {"body": body.replace(HEAD, OTHER)}, {"body": body.replace(HEAD, HEAD[:8])},
            {"body": "Evidence:\n" + body}, {"body": "> " + body.replace("\n", "\n> ")},
            {"body": f"```\n{body}\n```"}, {"body": body.replace("BLOCK", "probably BLOCK")},
            {"body": body.replace(HEAD, "`" + HEAD)}, {"commit": {"oid": OTHER}},
            {"authorCanPushToRepository": False}, {"author": {"databaseId": 456}},
            {"editor": {"login": "reviewer"}}, {"lastEditedAt": BLOCK["submittedAt"]},
        ):
            with self.subTest(fields=fields):
                changed = reviews(BLOCK | {"body": body} | fields)
                self.run_guard(PR, changed)
                self.assertFalse(self.writes)

    def test_edited_pass_cannot_withdraw_block(self):
        passed = dict(BLOCK, id="later", body=f"ROLE: REVIEWER (Codex)\nDECISION: PASS {HEAD}",
                      submittedAt="2026-01-01T12:05:00Z")
        self.run_guard(reviews(BLOCK, passed))
        self.assertFalse(self.writes)
        self.run_guard(reviews(BLOCK, dict(passed, lastEditedAt="2026-01-01T12:06:00Z")))
        self.assertEqual(self.writes, [{"id": "pr"}])

    def test_tied_pass_uses_published_review_order(self):
        passed = dict(BLOCK, id="pass", body=f"ROLE: REVIEWER (Codex)\nPASS {HEAD}")
        # The GraphQL snapshot fetches newest pages first; its traversal
        # order must not decide which equal-second review superseded which.
        newer_page = reviews(passed)
        newer_page["reviews"]["pageInfo"] = {"hasPreviousPage": True, "startCursor": "older"}
        for ids, expected in ((["pass", REVIEW], [{"id": "pr"}]), ([REVIEW, "pass"], [])):
            with self.subTest(ids=ids), patch("subprocess.check_output", return_value="\n".join(ids)) as ordered:
                self.run_guard(newer_page, PR, newer_page, PR)
                self.assertEqual(self.writes, expected)
                self.assertTrue(ordered.called)
                self.assertEqual(ordered.call_args.args[0],
                                 ["gh", "api", "--paginate", "repos/example/project/pulls/5/reviews?per_page=100",
                                  "--jq", ".[] | .node_id"])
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
        # Run the actual privileged step, including event-file parsing, gh
        # argv/JSON transport and the final mutation. No network or token.
        script = Path(guard.__file__).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "event").write_text(json.dumps(EVENT))
            (root / "response").write_text(json.dumps({"data": {"repository": {"pullRequest": PR}}}))
            stub = root / "gh"
            stub.write_text(f"#!{sys.executable}\n" + """import json, sys
from pathlib import Path
assert sys.argv[1:] == ["api", "graphql", "--input", "-"]
request = json.load(sys.stdin)
if request["query"].lstrip().startswith("query("):
    assert request["variables"] == {"owner":"example","repo":"project","number":5,"before":None}
    print(Path("response").read_text())
else:
    assert "dequeuePullRequest(input: {id: $id})" in request["query"]
    with Path("writes").open("a") as f:
        f.write(json.dumps(request["variables"]) + "\\n")
    print('{"data":{"dequeuePullRequest":{"mergeQueueEntry":{"id":"entry"}}}}')
""")
            stub.chmod(0o700)
            run = subprocess.run([sys.executable, "-I", script], cwd=root, capture_output=True, text=True,
                                 env={"PATH": tmp, "GITHUB_EVENT_PATH": str(root / "event"), "GITHUB_REPOSITORY": REPO})
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("Dequeued #5", run.stdout)
            self.assertEqual((root / "writes").read_text().splitlines(), ['{"id": "pr"}'])


if __name__ == "__main__":
    unittest.main()
