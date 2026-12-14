#!/usr/bin/env python3
"""Unit tests for .github/scripts/approval_gate.py."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import approval_gate as gate  # noqa: E402

HEAD = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
OLD = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
OTHER = "cccccccccccccccccccccccccccccccccccccccc"
BASE = "dddddddddddddddddddddddddddddddddddddddd"
MG_HEAD = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"


def make_pr(
    number: int = 100,
    head: str = HEAD,
    base: str = "main",
    draft: bool = False,
    body: str = "",
    login: str = "dev",
    branch: str = "feat/x",
    commits_count: int = 1,
    changed_files: int = 1,
) -> dict:
    return {
        "number": number,
        "draft": draft,
        "body": body,
        "commits": commits_count,
        "changed_files": changed_files,
        "user": {"login": login},
        "base": {"ref": base},
        "head": {"sha": head, "ref": branch},
    }


def make_comment(
    body: str,
    created: str = "2026-12-14T10:00:00Z",
    updated: str | None = None,
    assoc: str = "MEMBER",
    login: str = "maintainer",
    user_type: str = "User",
    cid: int = 1,
) -> dict:
    return {
        "id": cid,
        "body": body,
        "created_at": created,
        "updated_at": updated or created,
        "author_association": assoc,
        "user": {"login": login, "type": user_type},
    }


def make_review(
    body: str,
    submitted: str = "2026-12-14T10:00:00Z",
    state: str = "COMMENTED",
    assoc: str = "MEMBER",
    login: str = "maintainer",
    user_type: str = "User",
    rid: int = 1,
) -> dict:
    return {
        "id": rid,
        "body": body,
        "submitted_at": submitted,
        "state": state,
        "author_association": assoc,
        "user": {"login": login, "type": user_type},
    }


def make_commit(sha: str = HEAD, login: str = "dev", name: str = "Dev", email: str = "dev@example.com") -> dict:
    return {
        "sha": sha,
        "author": {"login": login},
        "commit": {"author": {"name": name, "email": email}},
    }


def mock_api(pr, comments=None, reviews=None, commits=None, files=None):
    comments = comments or []
    reviews = reviews or []
    commits = commits if commits is not None else [make_commit()]
    files = files if files is not None else [{"filename": "src/lib.rs"}]
    n = pr["number"]

    def fake_get(path: str):
        if path.endswith(f"/pulls/{n}"):
            return pr
        raise AssertionError(f"unexpected GET {path}")

    def fake_get_all(path: str):
        if path.endswith(f"/issues/{n}/comments"):
            return comments
        if path.endswith(f"/pulls/{n}/reviews"):
            return reviews
        if path.endswith(f"/pulls/{n}/commits"):
            return commits
        if path.endswith(f"/pulls/{n}/files"):
            return files
        raise AssertionError(f"unexpected GET_ALL {path}")

    return mock.patch.multiple(gate, get=fake_get, get_all=fake_get_all)


class ApprovalGateTests(unittest.TestCase):
    def test_two_trusted_passes_approve(self):
        pr = make_pr()
        comments = [
            make_comment(f"ROLE: REVIEWER (alice)\nCOMMIT: {HEAD}\nVERDICT: PASS", cid=1),
            make_comment(
                f"ROLE: REVIEWER (grok-4.7)\nCOMMIT: {HEAD}\nVERDICT: PASS (grok-4.7)",
                assoc="CONTRIBUTOR",
                login="cursor[bot]",
                user_type="Bot",
                cid=2,
            ),
        ]
        with mock_api(pr, comments=comments):
            res = gate.analyze(100)
        self.assertTrue(res["approved"])
        self.assertEqual(len(res["passes"]), 2)

    def test_untrusted_commenter_cannot_approve_or_clear_block(self):
        pr = make_pr()
        comments = [
            make_comment(f"ROLE: REVIEWER (alice)\nCOMMIT: {HEAD}\nVERDICT: BLOCK", created="2026-12-14T10:00:00Z", cid=1),
            make_comment(
                f"ROLE: REVIEWER (alice)\nCOMMIT: {HEAD}\nVERDICT: PASS\n"
                f"ROLE: REVIEWER (bob)\nCOMMIT: {HEAD}\nVERDICT: PASS",
                created="2026-12-14T10:05:00Z",
                assoc="NONE",
                login="stranger",
                cid=2,
            ),
            make_comment(
                f"ROLE: REVIEWER (carol)\nCOMMIT: {HEAD}\nVERDICT: PASS",
                created="2026-12-14T10:06:00Z",
                assoc="CONTRIBUTOR",
                login="random-user",
                cid=3,
            ),
        ]
        with mock_api(pr, comments=comments):
            res = gate.analyze(100)
        self.assertFalse(res["approved"])
        self.assertEqual(res["passes"], [])
        self.assertEqual(res["blocks"], ["alice"])

    def test_pr_body_implementer_cannot_self_pass(self):
        pr = make_pr(body="ROLE: IMPLEMENTER (kimi)\n\nCloses #1")
        comments = [
            make_comment(f"ROLE: REVIEWER (kimi)\nCOMMIT: {HEAD}\nVERDICT: PASS", cid=1),
            make_comment(f"ROLE: REVIEWER (alice)\nCOMMIT: {HEAD}\nVERDICT: PASS", cid=2),
        ]
        with mock_api(pr, comments=comments):
            res = gate.analyze(100)
        self.assertFalse(res["approved"])
        self.assertEqual(res["passes"], ["alice"])
        self.assertEqual(res["self_passes"], ["kimi"])

    def test_later_off_head_verdict_does_not_drop_on_head_block(self):
        pr = make_pr()
        comments = [
            make_comment(f"ROLE: REVIEWER (muse)\nCOMMIT: {HEAD}\nVERDICT: BLOCK", created="2026-12-14T10:00:00Z", cid=1),
            make_comment(f"ROLE: REVIEWER (muse)\nCOMMIT: {OLD}\nVERDICT: PASS", created="2026-12-14T10:05:00Z", cid=2),
            make_comment(f"ROLE: REVIEWER (alice)\nCOMMIT: {HEAD}\nVERDICT: PASS", created="2026-12-14T10:06:00Z", cid=3),
            make_comment(f"ROLE: REVIEWER (bob)\nCOMMIT: {HEAD}\nVERDICT: PASS", created="2026-12-14T10:07:00Z", cid=4),
        ]
        with mock_api(pr, comments=comments):
            res = gate.analyze(100)
        self.assertFalse(res["approved"])
        self.assertEqual(res["blocks"], ["muse"])

    def test_unbound_verdict_does_not_match_head_mention_in_prose(self):
        pr = make_pr()
        comments = [
            make_comment(f"ROLE: REVIEWER (alice)\nVERDICT: PASS\n\nSaw {HEAD} was pushed.", cid=1),
            make_comment(f"ROLE: REVIEWER (bob)\nCOMMIT: {HEAD}\nVERDICT: PASS", cid=2),
        ]
        with mock_api(pr, comments=comments):
            res = gate.analyze(100)
        self.assertFalse(res["approved"])
        self.assertEqual(res["passes"], ["bob"])

    def test_bare_block_verdict_after_role_is_enforced(self):
        pr = make_pr()
        comments = [
            make_comment(f"ROLE: REVIEWER (alice)\nCOMMIT: {HEAD}\nVERDICT: PASS", cid=1),
            make_comment(f"ROLE: REVIEWER (bob)\nCOMMIT: {HEAD}\nVERDICT: PASS", cid=2),
        ]
        reviews = [
            make_review(f"ROLE: REVIEWER (muse)\nBLOCK `{HEAD}`.\n\nDetails.", rid=10),
        ]
        with mock_api(pr, comments=comments, reviews=reviews):
            res = gate.analyze(100)
        self.assertFalse(res["approved"])
        self.assertEqual(res["blocks"], ["muse"])

    def test_quoted_verdicts_are_ignored(self):
        pr = make_pr()
        comments = [
            make_comment(
                f"ROLE: REVIEWER (alice)\nCOMMIT: {HEAD}\nVERDICT: PASS\n\n"
                f"> ROLE: REVIEWER (bob)\n> COMMIT: {HEAD}\n> VERDICT: PASS\n"
                f"```\nROLE: REVIEWER (carol)\nCOMMIT: {HEAD}\nVERDICT: PASS\n```",
                cid=1,
            ),
        ]
        with mock_api(pr, comments=comments):
            res = gate.analyze(100)
        self.assertFalse(res["approved"])
        self.assertEqual(res["passes"], ["alice"])

    def test_third_party_push_mention_does_not_disqualify_reviewer(self):
        pr = make_pr()
        comments = [
            make_comment(
                f"ROLE: REVIEWER (alice)\nCOMMIT: {HEAD}\nVERDICT: PASS\n\n"
                f"The implementer pushed `{HEAD[:9]}` and that comment says it pushed {HEAD[:9]} itself.\n"
                f"> pushed {HEAD[:9]}",
                cid=1,
            ),
            make_comment(f"ROLE: REVIEWER (bob)\nCOMMIT: {HEAD}\nVERDICT: PASS", cid=2),
        ]
        with mock_api(pr, comments=comments):
            res = gate.analyze(100)
        self.assertTrue(res["approved"])
        self.assertEqual(sorted(res["passes"]), ["alice", "bob"])

    def test_push_admission_without_verdict_disqualifies_separate_pass(self):
        pr = make_pr()
        comments = [
            make_comment(
                f"ROLE: REVIEWER FINDINGS (krick fable, no stamp)\nCOMMIT: {HEAD}\n\n"
                f"Merged main and pushed one fix commit `{HEAD[:9]}`.",
                created="2026-12-14T10:00:00Z",
                cid=1,
            ),
            make_comment(
                f"ROLE: REVIEWER (fable)\nCOMMIT: {HEAD}\nVERDICT: PASS",
                created="2026-12-14T10:05:00Z",
                cid=2,
            ),
            make_comment(f"ROLE: REVIEWER (bob)\nCOMMIT: {HEAD}\nVERDICT: PASS", created="2026-12-14T10:06:00Z", cid=3),
        ]
        with mock_api(pr, comments=comments):
            res = gate.analyze(100)
        self.assertFalse(res["approved"])
        self.assertEqual(res["passes"], ["bob"])
        self.assertEqual(res["self_passes"], ["fable"])

    def test_edited_comment_uses_updated_at(self):
        pr = make_pr()
        comments = [
            make_comment(
                f"ROLE: REVIEWER (alice)\nCOMMIT: {HEAD}\nVERDICT: BLOCK",
                created="2026-12-14T10:00:00Z",
                updated="2026-12-14T10:20:00Z",
                cid=1,
            ),
            make_comment(
                f"ROLE: REVIEWER (alice)\nCOMMIT: {HEAD}\nVERDICT: PASS",
                created="2026-12-14T10:10:00Z",
                cid=2,
            ),
            make_comment(f"ROLE: REVIEWER (bob)\nCOMMIT: {HEAD}\nVERDICT: PASS", created="2026-12-14T10:11:00Z", cid=3),
        ]
        with mock_api(pr, comments=comments):
            res = gate.analyze(100)
        self.assertFalse(res["approved"])
        self.assertEqual(res["blocks"], ["alice"])

    def test_dismissed_review_is_ignored(self):
        pr = make_pr()
        comments = [make_comment(f"ROLE: REVIEWER (alice)\nCOMMIT: {HEAD}\nVERDICT: PASS", cid=1)]
        reviews = [
            make_review(f"ROLE: REVIEWER (bob)\nCOMMIT: {HEAD}\nVERDICT: PASS", state="DISMISSED", rid=2),
        ]
        with mock_api(pr, comments=comments, reviews=reviews):
            res = gate.analyze(100)
        self.assertFalse(res["approved"])
        self.assertEqual(res["passes"], ["alice"])

    def test_truncated_pr_commits_fails_closed(self):
        pr = make_pr(commits_count=260)
        comments = [
            make_comment(f"ROLE: REVIEWER (alice)\nCOMMIT: {HEAD}\nVERDICT: PASS", cid=1),
            make_comment(f"ROLE: REVIEWER (bob)\nCOMMIT: {HEAD}\nVERDICT: PASS", cid=2),
        ]
        with mock_api(pr, comments=comments, commits=[make_commit()]):
            res = gate.analyze(100)
        self.assertFalse(res["approved"])
        self.assertTrue(any("only 1 returned" in r for r in res["reasons"]))

    def test_truncated_files_not_dependency_lane(self):
        pr = make_pr(changed_files=5)
        self.assertFalse(gate.is_dependency_pr(pr, ["Cargo.toml", "Cargo.lock"]))

    def test_merge_group_prs_walks_first_parent_chain(self):
        c2 = {
            "sha": MG_HEAD,
            "parents": [{"sha": "1111111111111111111111111111111111111111"}, {"sha": HEAD}],
            "commit": {"message": "Merge pull request #202 from org/b"},
        }
        c1 = {
            "sha": "1111111111111111111111111111111111111111",
            "parents": [{"sha": BASE}, {"sha": OTHER}],
            "commit": {"message": "Merge pull request #201 from org/a"},
        }
        commits_by_sha = {c["sha"]: c for c in (c1, c2)}

        def fake_get(path: str):
            sha = path.rsplit("/", 1)[-1]
            return commits_by_sha[sha]

        event = {"merge_group": {"base_sha": BASE, "head_sha": MG_HEAD, "head_ref": "gh-readonly-queue/main/pr-202-abc"}}
        with mock.patch.object(gate, "get", side_effect=fake_get):
            prs = gate.merge_group_prs(event)
        self.assertEqual(prs, [(201, OTHER), (202, HEAD)])

    def test_failed_event_updates_queued_merge_group_status(self):
        event = {"issue": {"number": 100, "pull_request": {"url": "https://api.github.com/repos/o/r/pulls/100"}}}
        posted = []
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(event, tf)
            event_path = tf.name
        try:
            pr = make_pr()
            comments = [make_comment(f"ROLE: REVIEWER (muse)\nCOMMIT: {HEAD}\nVERDICT: BLOCK", cid=1)]
            with (
                mock.patch.dict(os.environ, {"GITHUB_EVENT_PATH": event_path}, clear=False),
                mock_api(pr, comments=comments),
                mock.patch.object(gate, "post_status", side_effect=lambda sha, ok, text: posted.append((sha, ok))),
                mock.patch.object(gate, "merge_queue_head_sha", return_value=MG_HEAD),
            ):
                rc = gate.main(["--event", "--status"])
        finally:
            os.unlink(event_path)
        self.assertEqual(rc, 1)
        self.assertEqual(posted, [(HEAD, False), (MG_HEAD, False)])

    def test_codex_family_and_dependency_lane(self):
        pr = make_pr(login="renovate[bot]", branch="renovate/serde-1.x")
        comments = [
            make_comment(f"ROLE: REVIEWER (codex-a)\nCOMMIT: {HEAD}\nVERDICT: PASS", cid=1),
            make_comment(f"ROLE: REVIEWER (codex-b)\nCOMMIT: {HEAD}\nVERDICT: PASS", cid=2),
        ]
        with mock_api(pr, comments=comments):
            res = gate.analyze(100)
        self.assertTrue(res["dependency_lane"])
        self.assertTrue(res["approved"])
        self.assertEqual(len(res["passes"]), 1)


if __name__ == "__main__":
    unittest.main()
