#!/usr/bin/env python3
"""Offline tests for scripts/approval_gate.py. No GitHub token or network; the carry tests build small git repositories."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.error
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


def mock_api(pr, comments=None, reviews=None, commits=None, main=BASE, permissions=None, asked=None, open_prs=None):
    """`permissions` maps a login to its repository permission, or to the HTTP
    error code its permission read fails with; a login not in it is unknown
    (404). `asked` collects each login whose permission is read."""
    comments = comments or []
    reviews = reviews or []
    commits = commits if commits is not None else [make_commit()]
    permissions = permissions or {}
    n = pr["number"]

    def fake_get(path: str):
        if path.endswith(f"/pulls/{n}"):
            return pr
        if path.endswith("/commits/heads/main"):
            return {"sha": main}
        if path.endswith("/permission") and "/collaborators/" in path:
            login = path.split("/collaborators/", 1)[1].rsplit("/", 1)[0]
            if asked is not None:
                asked.append(login)
            got = permissions.get(login, 404)
            if isinstance(got, int):
                raise urllib.error.HTTPError(path, got, "refused", None, None)
            return {"permission": got}
        raise AssertionError(f"unexpected GET {path}")

    def fake_get_all(path: str):
        if path == f"repos/{gate.REPO}/pulls?state=open&head=dev%3Afeat%2Fx" and open_prs is not None:
            return open_prs
        if path.endswith(f"/issues/{n}/comments"):
            return comments
        if path.endswith(f"/pulls/{n}/reviews"):
            return reviews
        if path.endswith(f"/pulls/{n}/commits"):
            return commits
        raise AssertionError(f"unexpected GET_ALL {path}")

    return mock.patch.multiple(gate, get=fake_get, get_all=fake_get_all)


def verdict(name: str, kind: str = "PASS", sha: str = HEAD, at: str = "2026-12-14T10:00:00Z", cid: int = 1, **kw) -> dict:
    return make_comment(f"ROLE: REVIEWER ({name})\nCOMMIT: {sha}\nVERDICT: {kind} ({name})", created=at, cid=cid, **kw)


def check(pr=None, comments=None, git=None, **kw) -> dict:
    pr = pr or make_pr()
    with mock_api(pr, comments=comments, **kw):
        return gate.analyze(pr["number"], git=git)


GIT_ENV = dict(
    os.environ,
    GIT_AUTHOR_NAME="Dev", GIT_AUTHOR_EMAIL="dev@example.com", GIT_AUTHOR_DATE="2026-12-14T09:00:00Z",
    GIT_COMMITTER_NAME="Dev", GIT_COMMITTER_EMAIL="dev@example.com", GIT_COMMITTER_DATE="2026-12-14T09:00:00Z",
    GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull,
)


class Repo:
    """A repository with main at `base` and a branch `feature` one commit
    ahead (`first`, which changes src/lib.rs). main has since moved."""

    def __init__(self, test: unittest.TestCase):
        self.dir = tempfile.mkdtemp(prefix="approval-gate-")
        test.addCleanup(shutil.rmtree, self.dir, True)
        self.git("init", "-q", "-b", "main")
        self.write("src/lib.rs", "one\ntwo\nthree\n")
        self.base = self.commit("base")
        self.git("checkout", "-q", "-b", "feature")
        self.write("src/feature.rs", "feature\n")
        self.first = self.commit("feature")
        self.git("checkout", "-q", "main")
        self.write("docs/notes.md", "main moved\n")
        self.commit("main moves")
        self.git("checkout", "-q", "feature")

    def git(self, *args: str) -> str:
        done = subprocess.run(["git", "-C", self.dir, *args], capture_output=True, text=True, env=GIT_ENV)
        if done.returncode != 0:
            raise AssertionError(f"git {args}: {done.stderr}")
        return done.stdout.strip()

    def write(self, path: str, text: str):
        full = Path(self.dir, path)
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(text)

    def commit(self, message: str) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", message)
        return self.git("rev-parse", "HEAD")

    def merge_main(self) -> str:
        self.git("merge", "-q", "--no-ff", "--no-edit", "main")
        return self.git("rev-parse", "HEAD")

    def check(self, comments, head: str, commits: list[str], use_git: bool = True, **kw) -> dict:
        pr = make_pr(head=head, commits_count=len(commits))
        return check(
            pr, comments, git=gate.Git(self.dir if use_git else None),
            commits=[make_commit(sha=c) for c in commits], main=self.git("rev-parse", "main"), **kw,
        )


class RuleTests(unittest.TestCase):
    def test_two_counting_reviewers_approve(self):
        comments = [
            verdict("muse", cid=1),
            make_comment(
                f"ROLE: REVIEWER (grok-4.7)\nCOMMIT: {HEAD}\nVERDICT: PASS (grok-4.7)",
                assoc="CONTRIBUTOR", login="cursor[bot]", user_type="Bot", cid=2,
            ),
        ]
        res = check(comments=comments)
        self.assertTrue(res["approved"], res)
        self.assertEqual(sorted(res["passes"]), ["grok-4.7", "muse"])

    def test_untrusted_commenter_cannot_approve_or_clear_block(self):
        comments = [
            verdict("muse", "BLOCK", cid=1),
            make_comment(
                f"ROLE: REVIEWER (muse)\nCOMMIT: {HEAD}\nVERDICT: PASS\n"
                f"ROLE: REVIEWER (antigravity)\nCOMMIT: {HEAD}\nVERDICT: PASS",
                created="2026-12-14T10:05:00Z", assoc="NONE", login="stranger", cid=2,
            ),
            verdict("merge-mager", at="2026-12-14T10:06:00Z", assoc="CONTRIBUTOR", login="random-user", cid=3),
        ]
        res = check(comments=comments)
        self.assertFalse(res["approved"])
        self.assertEqual(res["passes"], [])
        self.assertEqual(res["blocks"], ["muse"])

    def test_a_member_the_token_reads_as_contributor_counts_by_permission(self):
        # The workflow's token reads a private organisation member as
        # CONTRIBUTOR (or NONE): write permission on the repository makes
        # the comment trusted all the same, asked once for each login.
        comments = [
            verdict("muse", assoc="CONTRIBUTOR", login="Kmember", cid=1),
            verdict("grok-4.7", at="2026-12-14T10:01:00Z", assoc="NONE", login="kmember", cid=2),
            verdict("merge-mager", at="2026-12-14T10:02:00Z", assoc="CONTRIBUTOR", login="admin-user", cid=3),
        ]
        asked: list[str] = []
        res = check(comments=comments, permissions={"kmember": "write", "admin-user": "admin"}, asked=asked)
        self.assertTrue(res["approved"], res)
        self.assertEqual(sorted(res["passes"]), ["grok-4.7", "merge-mager", "muse"])
        self.assertEqual(asked, ["kmember", "admin-user"])

    def test_read_permission_or_a_refused_read_trusts_no_one(self):
        comments = [
            verdict("muse", assoc="CONTRIBUTOR", login="reader", cid=1),
            verdict("grok-4.7", at="2026-12-14T10:01:00Z", assoc="CONTRIBUTOR", login="hidden", cid=2),
            verdict("merge-mager", at="2026-12-14T10:02:00Z", assoc="NONE", login="triager", cid=3),
            verdict("argon", "BLOCK", at="2026-12-14T10:03:00Z", assoc="NONE", login="stranger", cid=4),
        ]
        with mock.patch("sys.stderr"):
            res = check(comments=comments, permissions={"reader": "read", "hidden": 403, "triager": "none"})
        self.assertFalse(res["approved"])
        self.assertEqual(res["passes"], [])
        self.assertEqual(res["blocks"], [])

    def test_a_permission_read_that_fails_otherwise_is_no_answer(self):
        comments = [verdict("muse", assoc="CONTRIBUTOR", login="someone", cid=1)]
        with self.assertRaises(urllib.error.HTTPError):
            check(comments=comments, permissions={"someone": 500})

    def test_an_untrusted_bot_is_not_asked_for_a_permission(self):
        comments = [verdict("muse", assoc="CONTRIBUTOR", login="other[bot]", user_type="Bot", cid=1)]
        asked: list[str] = []
        res = check(comments=comments, permissions={"other[bot]": "write"}, asked=asked)
        self.assertEqual(res["passes"], [])
        self.assertEqual(asked, [])

    def test_short_sha_names_no_head(self):
        comments = [
            make_comment(f"ROLE: REVIEWER (muse)\nCOMMIT: {HEAD[:7]}\nVERDICT: PASS", cid=1),
            make_comment(f"ROLE: REVIEWER (antigravity)\nVERDICT: PASS (antigravity) at {HEAD[:12]}", cid=2),
            verdict("merge-mager", cid=3),
        ]
        res = check(comments=comments)
        self.assertFalse(res["approved"])
        self.assertEqual(res["passes"], ["merge-mager"])

    def test_one_agent_under_two_names_counts_once(self):
        for first, second in [
            ("kimi-4069-second-af2ed1b9", "kimi-4069-independent-2-af2ed1b9"),
            ("kimi-second-4163", "kimi-review-4163"),
            ("krick fable", "fable"),
            ("codex-astra-k14-4320-a", "codex-astra-k14-4320-b"),
            ("codex-a", "codex-b"),
            ("grok-4.7", "grok"),
            ("opus", "claude-opus-5.5"),
        ]:
            res = check(comments=[verdict(first, cid=1), verdict(second, at="2026-12-14T10:01:00Z", cid=2)])
            self.assertFalse(res["approved"], (first, second))
            self.assertEqual(len(res["passes"]), 1, (first, second))

    def test_two_codex_lanes_are_two_reviewers_also_on_a_codex_pull_request(self):
        pr = make_pr(body="ROLE: IMPLEMENTER (Codex)\n\nCloses #1")
        res = check(pr, [verdict("codex-iris", cid=1), verdict("codex-sage-k15-a", cid=2)])
        self.assertTrue(res["approved"], res)
        res = check(pr, [verdict("Iris", cid=1), verdict("astra", cid=2)])
        self.assertTrue(res["approved"], res)

    def test_the_lane_that_wrote_it_cannot_pass_it(self):
        pr = make_pr(body="ROLE: IMPLEMENTER (codex-astra-6.3)\n\nCloses #1")
        res = check(pr, [verdict("codex-astra-k14-4087-a", cid=1), verdict("muse", cid=2)])
        self.assertFalse(res["approved"])
        self.assertEqual(res["passes"], ["muse"])
        self.assertEqual(res["self_passes"], ["codex-astra-k14-4087-a"])

    def test_the_implementer_cannot_pass_under_a_shorter_name(self):
        pr = make_pr(body="ROLE: IMPLEMENTER (claude-opus)\n\nCloses #1")
        res = check(pr, [verdict("opus", cid=1), verdict("muse", cid=2)])
        self.assertEqual((res["approved"], res["passes"], res["self_passes"]), (False, ["muse"], ["opus"]))

    def test_the_branch_names_the_implementer_when_the_text_does_not(self):
        pr = make_pr(branch="merge-mager/approval-gate")
        res = check(pr, [verdict("merge-mager", cid=1), verdict("muse", cid=2)])
        self.assertEqual((res["approved"], res["passes"], res["self_passes"]), (False, ["muse"], ["merge-mager"]))
        res = check(pr, [verdict("grok-4.7", cid=1), verdict("muse", cid=2)])
        self.assertTrue(res["approved"], res)
        res = check(make_pr(branch="fable/fix"), [verdict("krick fable", cid=1), verdict("muse", cid=2)])
        self.assertEqual((res["approved"], sorted(res["passes"])), (True, ["krick fable", "muse"]))
        res = check(make_pr(branch="fable/fix"), [verdict("krick fable", cid=1), verdict("fable", cid=2)])
        self.assertFalse(res["approved"])

    def test_implementer_named_in_a_comment_cannot_pass(self):
        comments = [
            make_comment("ROLE: IMPLEMENTER (claude-opus-4069-main-rebase)\n\nMerged main.", cid=1),
            verdict("opus-4069-second-af2ed1b9", at="2026-12-14T10:01:00Z", cid=2),
            verdict("muse", at="2026-12-14T10:02:00Z", cid=3),
        ]
        res = check(comments=comments)
        self.assertFalse(res["approved"])
        self.assertEqual(res["passes"], ["muse"])
        self.assertEqual(res["self_passes"], ["opus-4069-second-af2ed1b9"])

    def test_a_pass_from_another_reviewer_cannot_withdraw_a_block(self):
        comments = [
            verdict("codex-astra-a", "BLOCK", cid=1),
            verdict("codex-sol-b", at="2026-12-14T10:05:00Z", cid=2),
            verdict("muse", at="2026-12-14T10:06:00Z", cid=3),
        ]
        res = check(comments=comments)
        self.assertFalse(res["approved"])
        self.assertEqual(res["blocks"], ["codex-astra-a"])
        self.assertEqual(sorted(res["passes"]), ["codex-sol-b", "muse"])

    def test_another_instance_of_the_same_agent_cannot_withdraw_a_block(self):
        for blocker, sibling in [
            ("codex-astra-a", "codex-astra-b"),
            ("kimi-4069-first-af2ed1b9", "kimi-4069-second-af2ed1b9"),
            ("krick-1", "fable"),
            ("grok-4.7", "grok"),
        ]:
            comments = [
                verdict(blocker, "BLOCK", cid=1),
                verdict(sibling, at="2026-12-14T10:05:00Z", cid=2),
                verdict("muse", at="2026-12-14T10:06:00Z", cid=3),
                verdict("antigravity", at="2026-12-14T10:07:00Z", cid=4),
            ]
            res = check(comments=comments)
            self.assertEqual((res["approved"], res["blocks"]), (False, [blocker]), (blocker, sibling))

    def test_a_number_that_is_part_of_the_name_makes_another_instance(self):
        # Only the pull request's own number and commit ids are left out
        # of a name. `krick-1` is not `krick`, and a name that cannot add
        # a PASS (`fable-2`) cannot take a BLOCK away either.
        for blocker, sibling in [
            ("krick", "krick-1"),
            ("krick fable", "krick-1 fable"),
            ("muse", "muse-2"),
            ("grok", "grok-2"),
            ("fable", "fable-2"),
            ("kimi-100-first", "kimi-100-first-2"),
            ("kimi-100-first", "kimi-4069-first"),
        ]:
            comments = [
                verdict(blocker, "BLOCK", cid=1),
                verdict(sibling, at="2026-12-14T10:05:00Z", cid=2),
                verdict("antigravity", at="2026-12-14T10:06:00Z", cid=3),
                verdict("argon", at="2026-12-14T10:07:00Z", cid=4),
            ]
            res = check(comments=comments)
            self.assertEqual((res["approved"], res["blocks"]), (False, [blocker]), (blocker, sibling))

    def test_the_same_reviewer_withdraws_its_block_with_a_pass(self):
        for blocker, later in [
            ("grok-4.7", "grok-4.7"),
            ("Krick Fable", "krick fable"),
            ("kimi-100-first-bbbbbbbb", "kimi-100-first-aaaaaaaa"),
            ("kimi-first-100", "kimi-100-first"),
            ("krick-1", "Krick-1"),
            ("grok-2", "grok-2-aaaaaaaa"),
        ]:
            comments = [
                verdict(blocker, "BLOCK", cid=1),
                verdict(later, at="2026-12-14T10:05:00Z", cid=2),
                verdict("muse", at="2026-12-14T10:06:00Z", cid=3),
            ]
            res = check(comments=comments)
            self.assertEqual((res["approved"], res["blocks"]), (True, []), (blocker, later))

    def test_a_block_after_a_pass_from_another_instance_still_blocks(self):
        comments = [
            verdict("kimi-100-first-aaaaaaaa", cid=1),
            verdict("kimi-100-second-aaaaaaaa", "BLOCK", at="2026-12-14T10:05:00Z", cid=2),
            verdict("muse", at="2026-12-14T10:06:00Z", cid=3),
            verdict("antigravity", at="2026-12-14T10:07:00Z", cid=4),
        ]
        res = check(comments=comments)
        self.assertEqual((res["approved"], res["blocks"]), (False, ["kimi-100-second-aaaaaaaa"]))

    def test_a_name_that_is_no_reviewer_cannot_add_a_pass_but_its_block_holds(self):
        res = check(comments=[verdict("TurboEmbed", cid=1), verdict("muse", cid=2)])
        self.assertFalse(res["approved"])
        self.assertEqual((res["passes"], res["unknown"]), (["muse"], ["TurboEmbed"]))
        comments = [verdict("alice", "BLOCK", cid=1), verdict("muse", cid=2), verdict("antigravity", cid=3)]
        res = check(comments=comments)
        self.assertFalse(res["approved"])
        self.assertEqual(res["blocks"], ["alice"])

    def test_there_is_no_one_pass_lane(self):
        pr = make_pr(login="renovate[bot]", branch="deps/serde-1.x")
        res = check(pr, [verdict("muse", cid=1)])
        self.assertFalse(res["approved"])
        self.assertEqual(res["need"], 2)
        self.assertNotIn("dependency_lane", res)

    def test_status_lines_are_no_rule(self):
        pr = make_pr(body="ROLE: IMPLEMENTER (opus)\n\nCloses #1\n\nSTATUS: NEEDS_REVIEW")
        comments = [
            make_comment("STATUS: IN_PROGRESS", cid=1),
            verdict("muse", at="2026-12-14T10:01:00Z", cid=2),
            verdict("antigravity", at="2026-12-14T10:02:00Z", cid=3),
        ]
        self.assertTrue(check(pr, comments)["approved"])

    def test_krick_pass_counts_on_its_own_commits_beside_a_reviewer_with_none(self):
        pr = make_pr(body="ROLE: IMPLEMENTER (fable)\n\nCloses #1")
        res = check(pr, [verdict("krick fable", cid=1), verdict("muse", cid=2)])
        self.assertTrue(res["approved"], res)
        self.assertEqual(sorted(res["passes"]), ["krick fable", "muse"])
        res = check(pr, [verdict("krick fable", cid=1)])
        self.assertFalse(res["approved"])
        self.assertEqual(res["passes"], [])
        # The other PASS must come from a reviewer with no commit on the head.
        both = make_pr(body="ROLE: IMPLEMENTER (fable)\nROLE: IMPLEMENTER (kimi)\n")
        res = check(both, [verdict("krick fable", cid=1), verdict("kimi-1-first", cid=2)])
        self.assertFalse(res["approved"])
        self.assertEqual((res["passes"], res["self_passes"]), ([], ["kimi-1-first"]))

    def test_later_off_head_verdict_does_not_drop_on_head_block(self):
        comments = [
            verdict("muse", "BLOCK", cid=1),
            verdict("muse", sha=OLD, at="2026-12-14T10:05:00Z", cid=2),
            verdict("antigravity", at="2026-12-14T10:06:00Z", cid=3),
            verdict("merge-mager", at="2026-12-14T10:07:00Z", cid=4),
        ]
        res = check(comments=comments)
        self.assertFalse(res["approved"])
        self.assertEqual(res["blocks"], ["muse"])

    def test_unbound_verdict_does_not_match_head_mention_in_prose(self):
        comments = [
            make_comment(f"ROLE: REVIEWER (muse)\nVERDICT: PASS\n\nSaw {HEAD} was pushed.", cid=1),
            verdict("antigravity", cid=2),
        ]
        res = check(comments=comments)
        self.assertFalse(res["approved"])
        self.assertEqual(res["passes"], ["antigravity"])

    def test_bare_block_verdict_after_role_is_enforced(self):
        reviews = [make_review(f"ROLE: REVIEWER (muse)\nBLOCK `{HEAD}`.\n\nDetails.", rid=10)]
        res = check(comments=[verdict("antigravity", cid=1), verdict("merge-mager", cid=2)], reviews=reviews)
        self.assertFalse(res["approved"])
        self.assertEqual(res["blocks"], ["muse"])

    def test_quoted_verdicts_are_ignored(self):
        comments = [
            make_comment(
                f"ROLE: REVIEWER (muse)\nCOMMIT: {HEAD}\nVERDICT: PASS\n\n"
                f"> ROLE: REVIEWER (antigravity)\n> COMMIT: {HEAD}\n> VERDICT: PASS\n"
                f"```\nROLE: REVIEWER (merge-mager)\nCOMMIT: {HEAD}\nVERDICT: PASS\n```",
                cid=1,
            ),
        ]
        res = check(comments=comments)
        self.assertFalse(res["approved"])
        self.assertEqual(res["passes"], ["muse"])

    def test_an_edit_of_an_old_pass_cannot_outrank_a_later_block(self):
        comments = [
            verdict("muse", at="2026-12-14T10:00:00Z", updated="2026-12-14T12:00:00Z", cid=1),
            verdict("muse", "BLOCK", at="2026-12-14T11:00:00Z", cid=2),
            verdict("antigravity", cid=3),
            verdict("merge-mager", cid=4),
        ]
        res = check(comments=comments)
        self.assertFalse(res["approved"])
        self.assertEqual(res["blocks"], ["muse"])

    def test_an_edited_block_is_as_late_as_its_edit(self):
        comments = [
            verdict("muse", "BLOCK", at="2026-12-14T10:00:00Z", updated="2026-12-14T10:20:00Z", cid=1),
            verdict("muse", at="2026-12-14T10:10:00Z", cid=2),
            verdict("antigravity", at="2026-12-14T10:11:00Z", cid=3),
            verdict("merge-mager", at="2026-12-14T10:12:00Z", cid=4),
        ]
        res = check(comments=comments)
        self.assertFalse(res["approved"])
        self.assertEqual(res["blocks"], ["muse"])

    def test_dismissed_review_is_ignored(self):
        reviews = [make_review(f"ROLE: REVIEWER (antigravity)\nCOMMIT: {HEAD}\nVERDICT: PASS", state="DISMISSED", rid=2)]
        res = check(comments=[verdict("muse", cid=1)], reviews=reviews)
        self.assertFalse(res["approved"])
        self.assertEqual(res["passes"], ["muse"])

    def test_truncated_pr_commits_fails_closed(self):
        pr = make_pr(commits_count=260)
        res = check(pr, [verdict("muse", cid=1), verdict("antigravity", cid=2)], commits=[make_commit()])
        self.assertFalse(res["approved"])
        self.assertTrue(any("only 1 returned" in r for r in res["reasons"]))

    def test_draft_and_other_base_are_refused(self):
        comments = [verdict("muse", cid=1), verdict("antigravity", cid=2)]
        self.assertFalse(check(make_pr(draft=True), comments)["approved"])
        self.assertFalse(check(make_pr(base="claude/1-some-stack"), comments)["approved"])

    def test_argon_and_carbon_are_one_reviewer(self):
        names = ["argon", "carbon", "Carbon", "carbon-2", "claude-carbon", "argon-4069"]
        self.assertEqual({gate.reviewer_key(name) for name in names}, {"argon"})
        # Only the name that wrote a BLOCK withdraws it.
        self.assertNotEqual(gate.instance_key("carbon"), gate.instance_key("argon"))


class OwnCommitTests(unittest.TestCase):
    def passes_with(self, sentence: str) -> dict:
        comments = [
            make_comment(f"ROLE: REVIEWER (grok-4.7)\nCOMMIT: {HEAD}\nVERDICT: PASS (grok-4.7)\n\n{sentence}", cid=1),
            verdict("antigravity", cid=2),
        ]
        return check(make_pr(commits_count=2), comments, commits=[make_commit(sha=OTHER), make_commit()])

    def test_saying_you_pushed_a_commit_voids_your_pass(self):
        short = OTHER[:9]
        for sentence in [
            f"I pushed {short}.",
            f"I've pushed `{short}`.",
            f"We’ve pushed {short} for the first finding.",
            f"I had pushed {short} before this review.",
            f"I have just pushed {short}.",
            f"Pushed fix commit `{short}` on the branch.",
            f"Merged main and pushed one fix commit `{short}`.",
            f"Fixed in {short}.",
            f"Fix commit: {short}",
            f"Fixed in: {short}.",
            f"Fixed in:{short}",
            f"Fixed in: `{short}`.",
            f"Fixed in`{short}`.",
            f"Fix commit:{short}",
            f"Fix pushed: {short}",
            f"The first finding stands. Also force-pushed {short}.",
        ]:
            res = self.passes_with(sentence)
            self.assertFalse(res["approved"], sentence)
            self.assertEqual((res["passes"], res["self_passes"]), (["antigravity"], ["grok-4.7"]), sentence)

    def test_a_push_by_someone_else_voids_nothing(self):
        short = OTHER[:9]
        for sentence in [
            f"The implementer pushed `{short}` and that comment says it pushed {short} itself.\n> pushed {short}",
            f"The implementer rebased and pushed {short}.",
            f"codex-astra pushed {short} after my first review.",
            f"kimi-4069-second has since pushed {short}.",
            f"The earlier finding is fixed in {short}.",
            f"Head `{short}` was pushed at 03:42Z.",
            f"I reviewed what antigravity pushed as {short}.",
            f"Fixed indexed search is what {short} adds.",
            f"The earlier finding is fixed in: {short}.",
        ]:
            res = self.passes_with(sentence)
            self.assertTrue(res["approved"], sentence)

    def test_push_admission_without_verdict_disqualifies_separate_pass(self):
        comments = [
            make_comment(
                f"ROLE: REVIEWER FINDINGS (cursor, no stamp)\nCOMMIT: {HEAD}\n\n"
                f"Merged main and pushed one fix commit `{HEAD[:9]}`.",
                cid=1,
            ),
            verdict("cursor", at="2026-12-14T10:05:00Z", cid=2),
            verdict("muse", at="2026-12-14T10:06:00Z", cid=3),
        ]
        res = check(comments=comments)
        self.assertFalse(res["approved"])
        self.assertEqual((res["passes"], res["self_passes"]), (["muse"], ["cursor"]))


class EditorTests(unittest.TestCase):
    """kimi, muse and antigravity are told to fix what they find, so their
    PASS counts on a head that carries their own fix, as one of the two."""

    def edited_by(self, editor: str, pr=None, **kw) -> dict:
        comments = [
            make_comment(f"ROLE: IMPLEMENTER ({editor})\n\nPushed the fix for my finding.", cid=1),
            verdict(editor, at="2026-12-14T10:01:00Z", cid=2),
            verdict("grok-4.7", at="2026-12-14T10:02:00Z", cid=3),
        ]
        return check(pr or make_pr(branch="claude/fix"), comments, **kw)

    def test_an_editor_pass_counts_on_a_head_it_fixed(self):
        for editor in ["muse", "kimi-4069-first", "antigravity", "claude-muse"]:
            res = self.edited_by(editor)
            self.assertTrue(res["approved"], (editor, res))
            self.assertEqual(sorted(res["passes"]), sorted([editor, "grok-4.7"]), editor)
            self.assertEqual(res["self_passes"], [], editor)
        short = OTHER[:9]
        comments = [
            make_comment(f"ROLE: REVIEWER (muse)\nCOMMIT: {HEAD}\nVERDICT: PASS (muse)\n\nI pushed {short}.", cid=1),
            verdict("cursor", cid=2),
        ]
        res = check(make_pr(commits_count=2), comments, commits=[make_commit(sha=OTHER), make_commit()])
        self.assertTrue(res["approved"], res)

    def test_other_reviewers_still_cannot_pass_a_head_they_fixed(self):
        for editor in ["cursor", "opus", "codex-sol", "argon", "carbon", "merge-mager"]:
            res = self.edited_by(editor)
            self.assertFalse(res["approved"], editor)
            self.assertEqual((res["passes"], res["self_passes"]), (["grok-4.7"], [editor]), editor)

    def test_an_editor_pass_needs_a_pass_from_a_reviewer_with_no_commit(self):
        comments = [
            make_comment("ROLE: IMPLEMENTER (muse)\n\nPushed a fix.", cid=1),
            make_comment("ROLE: IMPLEMENTER (kimi-first)\n\nPushed a fix.", cid=2),
            verdict("muse", at="2026-12-14T10:01:00Z", cid=3),
            verdict("kimi-first", at="2026-12-14T10:02:00Z", cid=4),
        ]
        res = check(make_pr(branch="claude/fix"), comments)
        self.assertFalse(res["approved"], res)
        self.assertEqual(res["passes"], [])
        both = make_pr(branch="claude/fix", body="ROLE: IMPLEMENTER (fable)\n\nCloses #1")
        res = check(both, [make_comment("ROLE: IMPLEMENTER (antigravity)\n\nPushed a fix.", cid=1),
                           verdict("krick fable", cid=2), verdict("antigravity", cid=3)])
        self.assertFalse(res["approved"], res)

    def test_an_editor_cannot_pass_its_own_pull_request(self):
        res = self.edited_by("muse", pr=make_pr(branch="muse/fix"))
        self.assertEqual((res["approved"], res["self_passes"]), (False, ["muse"]))
        res = self.edited_by("kimi-2", pr=make_pr(branch="kimi/fix"))
        self.assertEqual((res["approved"], res["self_passes"]), (False, ["kimi-2"]))
        written = make_pr(branch="claude/fix", body="ROLE: IMPLEMENTER (antigravity)\n\nCloses #1")
        res = check(written, [verdict("antigravity", cid=1), verdict("grok-4.7", cid=2)])
        self.assertEqual((res["approved"], res["self_passes"]), (False, ["antigravity"]))


    def test_each_co_author_on_an_implementer_line_is_marked(self):
        written = make_pr(branch="claude/fix", body="ROLE: IMPLEMENTER (fable, muse)\n\nCloses #1")
        res = check(written, [verdict("muse", cid=1), verdict("cursor", cid=2)])
        self.assertEqual((res["approved"], res["self_passes"]), (False, ["muse"]))
        note = make_comment("ROLE: IMPLEMENTER (kimi-first, cursor)\n\nPushed a fix.", cid=1)
        res = check(make_pr(branch="claude/fix"), [note, verdict("cursor", cid=2), verdict("grok-4.7", cid=3)])
        self.assertEqual((res["approved"], res["self_passes"]), (False, ["cursor"]))

    def test_a_fix_claim_on_a_co_authored_line_marks_both(self):
        short = OTHER[:9]
        note = make_comment(f"ROLE: IMPLEMENTER (grok-4.7, cursor)\nCOMMIT: {HEAD}\n\nFixed in {short}.", cid=1)
        res = check(
            make_pr(commits_count=2),
            [note, verdict("grok-4.7", cid=2), verdict("cursor", cid=3), verdict("antigravity", cid=4)],
            commits=[make_commit(sha=OTHER), make_commit()],
        )
        self.assertFalse(res["approved"], res)
        self.assertEqual(res["self_passes"], ["grok-4.7", "cursor"])


class CarryTests(unittest.TestCase):
    """A verdict on an earlier commit holds at the head only across clean
    merges of main and commits that change tests only."""

    def two_passes(self, sha: str) -> list[dict]:
        return [verdict("muse", sha=sha, cid=1), verdict("antigravity", sha=sha, cid=2)]

    def test_a_pass_carries_over_a_clean_merge_of_main(self):
        repo = Repo(self)
        head = repo.merge_main()
        res = repo.check(self.two_passes(repo.first), head, [repo.first, head])
        self.assertTrue(res["approved"], res)
        self.assertEqual(len(res["carried"]), 2)

    def test_a_pass_carries_over_a_commit_that_changes_tests_only(self):
        repo = Repo(self)
        repo.write("analysis/query/tests/rows.rs", "#[test]\nfn row() {}\n")
        repo.write("scripts/test_approval_gate.py", "pass\n")
        repo.write("scripts/device-idle-test.sh", "true\n")
        tests = repo.commit("more rows")
        head = repo.merge_main()
        res = repo.check(self.two_passes(repo.first), head, [repo.first, tests, head])
        self.assertTrue(res["approved"], res)

    def test_nothing_carries_without_a_clone(self):
        repo = Repo(self)
        head = repo.merge_main()
        res = repo.check(self.two_passes(repo.first), head, [repo.first, head], use_git=False)
        self.assertFalse(res["approved"])
        self.assertEqual(res["passes"], [])

    def test_a_pass_does_not_carry_over_a_code_commit(self):
        repo = Repo(self)
        repo.write("analysis/query/tests/rows.rs", "#[test]\nfn row() {}\n")
        repo.write("src/feature.rs", "feature, changed\n")
        head = repo.commit("a fix and its test")
        res = repo.check(self.two_passes(repo.first), head, [repo.first, head])
        self.assertFalse(res["approved"])
        self.assertTrue(any("changes src/feature.rs" in r for r in res["reasons"]), res["reasons"])

    def test_a_pass_does_not_carry_over_a_merge_with_changes_of_its_own(self):
        repo = Repo(self)
        repo.git("merge", "-q", "--no-ff", "--no-commit", "main")
        repo.write("src/feature.rs", "feature, changed in the merge\n")
        head = repo.commit("Merge branch 'main' into feature")
        res = repo.check(self.two_passes(repo.first), head, [repo.first, head])
        self.assertFalse(res["approved"])
        self.assertTrue(any("changes of its own" in r for r in res["reasons"]), res["reasons"])

    def test_a_pass_does_not_carry_over_a_merge_resolved_by_hand(self):
        repo = Repo(self)
        repo.git("checkout", "-q", "main")
        repo.write("src/feature.rs", "main's own feature\n")
        repo.commit("main adds the same file")
        repo.git("checkout", "-q", "feature")
        done = subprocess.run(["git", "-C", repo.dir, "merge", "-q", "--no-ff", "main"], capture_output=True, env=GIT_ENV)
        self.assertNotEqual(done.returncode, 0)
        repo.write("src/feature.rs", "feature\nmain's own feature\n")
        head = repo.commit("Merge branch 'main' into feature")
        res = repo.check(self.two_passes(repo.first), head, [repo.first, head])
        self.assertFalse(res["approved"])
        self.assertTrue(any("resolved by hand" in r for r in res["reasons"]), res["reasons"])

    def test_a_pass_does_not_carry_over_a_merge_of_another_branch(self):
        repo = Repo(self)
        repo.git("checkout", "-q", "-b", "side", repo.base)
        repo.write("src/side.rs", "side\n")
        repo.commit("side work")
        repo.git("checkout", "-q", "feature")
        repo.git("merge", "-q", "--no-ff", "--no-edit", "side")
        head = repo.git("rev-parse", "HEAD")
        res = repo.check(self.two_passes(repo.first), head, [repo.first, head])
        self.assertFalse(res["approved"])
        self.assertTrue(any("not on main" in r for r in res["reasons"]), res["reasons"])

    def test_a_block_carries_like_a_pass(self):
        repo = Repo(self)
        head = repo.merge_main()
        comments = [
            verdict("merge-mager", "BLOCK", sha=repo.first, cid=1),
            verdict("muse", sha=head, cid=2),
            verdict("antigravity", sha=head, cid=3),
        ]
        res = repo.check(comments, head, [repo.first, head])
        self.assertFalse(res["approved"])
        self.assertEqual(res["blocks"], ["merge-mager"])

    def test_a_verdict_on_a_commit_the_clone_cannot_get_does_not_carry(self):
        repo = Repo(self)
        head = repo.merge_main()
        res = repo.check(self.two_passes(OLD), head, [OLD, repo.first, head])
        self.assertFalse(res["approved"])
        self.assertEqual(res["passes"], [])

    def test_merging_main_is_no_commit_of_ones_own(self):
        repo = Repo(self)
        head = repo.merge_main()
        comments = [
            make_comment(
                f"ROLE: REVIEWER (grok-4.7)\nCOMMIT: {head}\nVERDICT: PASS (grok-4.7)\n\nMerged main and pushed `{head[:9]}`.",
                cid=1,
            ),
            verdict("antigravity", sha=head, cid=2),
        ]
        self.assertTrue(repo.check(comments, head, [repo.first, head])["approved"])
        res = repo.check(comments, head, [repo.first, head], use_git=False)
        self.assertEqual((res["approved"], res["self_passes"]), (False, ["grok-4.7"]))

    def test_pushing_tests_only_is_no_commit_of_ones_own(self):
        repo = Repo(self)
        repo.write("analysis/query/tests/rows.rs", "#[test]\nfn row() {}\n")
        head = repo.commit("more rows")
        said = f"ROLE: REVIEWER (grok-4.7)\nCOMMIT: {head}\nVERDICT: PASS (grok-4.7)\n\nI pushed `{head[:9]}`, tests only."
        comments = [make_comment(said, cid=1), verdict("antigravity", sha=repo.first, cid=2)]
        res = repo.check(comments, head, [repo.first, head])
        self.assertTrue(res["approved"], res)
        repo.write("src/feature.rs", "feature\nand a fix\n")
        fix = repo.commit("fix")
        said = f"ROLE: REVIEWER (grok-4.7)\nCOMMIT: {fix}\nVERDICT: PASS (grok-4.7)\n\nI pushed `{fix[:9]}`."
        comments = [make_comment(said, cid=1), verdict("antigravity", sha=fix, cid=2)]
        res = repo.check(comments, fix, [repo.first, head, fix])
        self.assertEqual((res["approved"], res["self_passes"]), (False, ["grok-4.7"]))

    def test_an_implementer_note_for_a_tests_only_commit_voids_no_pass(self):
        repo = Repo(self)
        repo.write("analysis/query/tests/rows.rs", "#[test]\nfn row() {}\n")
        tests = repo.commit("more rows")
        head = repo.merge_main()
        note = make_comment(
            f"ROLE: IMPLEMENTER (grok-4.7)\n\nPushed `{tests[:9]}` (tests only) and merged main as `{head[:9]}`.",
            created="2026-12-14T10:05:00Z", cid=3,
        )
        passes = [verdict("grok-4.7", sha=repo.first, cid=1), verdict("cursor", sha=repo.first, cid=2)]
        res = repo.check(passes + [note], head, [repo.first, tests, head])
        self.assertTrue(res["approved"], res)
        self.assertEqual(len(res["carried"]), 2)
        # A note that names no commit, or one with no clone to read it in, still marks its signer.
        bare = make_comment("ROLE: IMPLEMENTER (grok-4.7)\n\nAdded rows.", created="2026-12-14T10:05:00Z", cid=3)
        res = repo.check(passes + [bare], head, [repo.first, tests, head])
        self.assertEqual((res["approved"], res["self_passes"]), (False, ["grok-4.7"]))
        at_head = [verdict("grok-4.7", sha=head, cid=1), verdict("cursor", sha=head, cid=2)]
        res = repo.check(at_head + [note], head, [repo.first, tests, head], use_git=False)
        self.assertEqual((res["approved"], res["self_passes"]), (False, ["grok-4.7"]))
        # A note that names a code commit marks it too.
        repo.write("src/feature.rs", "feature\nand a fix\n")
        fix = repo.commit("fix")
        note = make_comment(
            f"ROLE: IMPLEMENTER (grok-4.7)\n\nPushed `{tests[:9]}` and `{fix[:9]}`.", created="2026-12-14T10:05:00Z", cid=3,
        )
        fresh = [verdict("grok-4.7", sha=fix, cid=1), verdict("cursor", sha=fix, cid=2)]
        res = repo.check(fresh + [note], fix, [repo.first, tests, head, fix])
        self.assertEqual((res["approved"], res["self_passes"]), (False, ["grok-4.7"]))

    def test_hex_in_a_name_or_a_verdict_line_names_no_commit(self):
        # A code fix, then a clean merge of main as the head. Hex in the
        # fixer's signed name or in a verdict's head line names no commit,
        # so the fixer's note still marks it and its PASS is its own.
        repo = Repo(self)
        repo.write("src/feature.rs", "feature\nand a fix\n")
        fix = repo.commit("fix")
        head = repo.merge_main()
        commits = [repo.first, fix, head]
        muse = verdict("muse", sha=head, at="2026-12-14T10:07:00Z", cid=3)
        name = f"cursor-second-{head[:8]}"
        note = make_comment(f"ROLE: IMPLEMENTER ({name})\n\nFixed the finding.", created="2026-12-14T10:05:00Z", cid=1)
        res = repo.check([note, verdict(name, sha=head, at="2026-12-14T10:06:00Z", cid=2), muse], head, commits)
        self.assertEqual((res["approved"], res["self_passes"]), (False, [name]))
        for line in [f"COMMIT: {head}\nVERDICT: PASS (cursor)", f"VERDICT: PASS (cursor) at {head}", f"PASS {head}"]:
            combined = make_comment(
                f"ROLE: IMPLEMENTER (cursor)\n\nFixed the finding.\n\nROLE: REVIEWER (cursor)\n{line}",
                created="2026-12-14T10:05:00Z", cid=1,
            )
            res = repo.check([combined, muse], head, commits)
            self.assertEqual((res["approved"], res["self_passes"]), (False, ["cursor"]), line)
        # A head line or bare verdict cut short to a prefix names no commit
        # either, so the note still marks its signer.
        for line in [f"COMMIT: {head[:12]}", f"Head: `{head[:8]}`", f"PASS {head[:10]}", f"BLOCK on {head[:7]}."]:
            short = make_comment(
                f"ROLE: IMPLEMENTER (cursor)\n{line}\n\nFixed the finding.", created="2026-12-14T10:05:00Z", cid=1,
            )
            res = repo.check([short, verdict("cursor", sha=head, at="2026-12-14T10:06:00Z", cid=2), muse], head, commits)
            self.assertEqual((res["approved"], res["self_passes"]), (False, ["cursor"]), line)
        # A note that names the merge in its text still leaves the signer
        # unmarked, as one that names a tests-only commit does.
        merged = make_comment(
            f"ROLE: IMPLEMENTER (cursor)\n\nMerged main as `{head[:9]}`.", created="2026-12-14T10:05:00Z", cid=1,
        )
        res = repo.check([merged, verdict("cursor", sha=head, at="2026-12-14T10:06:00Z", cid=2), muse], head, commits)
        self.assertTrue(res["approved"], res)

    def test_test_paths(self):
        for path in ["analysis/query/tests/rows.rs", "core/src/tests.rs", "scripts/test_queued_review.py",
                     "scripts/device-idle-test.sh", "bench/tests/tree/line_limit.rs", "a/b_test.go"]:
            self.assertTrue(gate.is_test_path(path), path)
        for path in ["src/lib.rs", "analysis/query/src/latest.rs", "scripts/approval_gate.py", "docs/testing.md",
                     ".github/workflows/ci.yml", "contest/src/lib.rs"]:
            self.assertFalse(gate.is_test_path(path), path)


class RunTests(unittest.TestCase):
    def run_event(self, event: dict, argv: list[str], **patches):
        posted: list[tuple[str, bool]] = []
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(event, tf)
        self.addCleanup(os.unlink, tf.name)
        patches.setdefault("post_status", lambda sha, ok, text: posted.append((sha, ok)))
        with mock.patch.dict(os.environ, {"GITHUB_EVENT_PATH": tf.name}, clear=False), mock.patch.multiple(gate, **patches):
            return gate.main(argv), posted

    COMMENT_EVENT = {"issue": {"number": 100, "pull_request": {"url": "https://api.github.com/repos/o/r/pulls/100"}}}
    PR_EVENT = {"pull_request": {"number": 100, "head": {"sha": HEAD}}}

    def signal(self, **changes):
        run = {
            "event": "pull_request", "conclusion": "success",
            "path": ".github/workflows/approval-pr.yml",
            "head_repository": {"id": 12, "owner": {"login": "dev"}},
            "head_branch": "feat/x", "head_sha": HEAD,
            "pull_requests": [{"number": 100, "head": {"sha": HEAD, "ref": "feat/x", "repo": {"id": 12}}}],
            "display_title": "PR #999",  # The PR controls the run title.
        }
        run.update(changes)
        return {"action": "completed", "repository": {"full_name": gate.REPO}, "workflow_run": run}

    def test_pr_signal_checks_live_draft_base_and_verdicts(self):
        passes = [verdict("muse"), verdict("antigravity", cid=2)]
        for changes, comments, approved in [
            ({}, passes, True), ({"draft": True}, passes, False), ({"base": "stack"}, passes, False),
            ({}, passes[:1], False), ({}, passes + [verdict("kimi", "BLOCK", cid=3)], False),
        ]:
            pr = make_pr(**changes)
            pr["head"]["repo"] = {"id": 12}
            with self.subTest(changes=changes, comments=len(comments)), mock_api(pr, comments, open_prs=[pr]):
                rc, posted = self.run_event(self.signal(), ["--event", "--status"], merge_queue_head_sha=lambda n: None)
                self.assertEqual((rc, posted), (0, [(HEAD, approved)]))

    def test_lookup_error_fails_only_an_attested_pr_head(self):
        for signal, expected in [
            (self.signal(), [(HEAD, False)]),
            (self.signal(pull_requests=[]), []),
            (self.signal(head_sha=OLD), []),
            (self.signal(head_branch="other"), []),
            (self.signal(head_repository={"id": 13, "owner": {"login": "dev"}}), []),
        ]:
            with self.subTest(signal=signal):
                broken = mock.Mock(side_effect=TimeoutError("lookup failed"))
                self.assertEqual(self.run_event(signal, ["--event", "--status"], get_all=broken), (2, expected))

    def test_fork_signal_without_links_requires_one_exact_source(self):
        pr = make_pr()
        pr["head"]["repo"] = {"id": 12}
        event = self.signal(pull_requests=[], path=None)
        event["workflow"] = {"path": ".github/workflows/approval-pr.yml"}
        for candidates, expected in [
            ([pr], [(HEAD, True)]),
            ([pr, dict(pr, number=101)], []),
            ([], []),
            ([dict(pr, head=dict(pr["head"], repo={"id": 13}))], []),
            ([dict(pr, head=dict(pr["head"], ref="unrelated"))], []),
            ([dict(pr, head=dict(pr["head"], sha=OTHER))], []),
        ]:
            with self.subTest(candidates=candidates), mock_api(
                pr, [verdict("muse"), verdict("antigravity", cid=2)], open_prs=candidates
            ):
                self.assertEqual(self.run_event(event, ["--event", "--status"]), (0, expected))

    def test_wrong_workflow_stale_or_unrelated_pr_does_not_post(self):
        pr = make_pr()
        pr["head"]["repo"] = {"id": 12}
        for event in [
            self.signal(path=".github/workflows/ci.yml"), self.signal(event="push"),
            self.signal(conclusion="failure"), self.signal(head_sha=OLD), self.signal(path=None),
            dict(self.signal(), workflow={"path": ".github/workflows/ci.yml"}),
            self.signal(pull_requests=[{"number": 101, "head": {"sha": HEAD}}]),
            self.signal(pull_requests=[{"number": 100, "head": {"sha": OLD}}]),
            dict(self.signal(), repository={"full_name": "other/repo"}),
            dict(self.signal(), action="requested"),
        ]:
            with self.subTest(event=event), mock_api(pr, open_prs=[pr]):
                self.assertEqual(self.run_event(event, ["--event", "--status"]), (0, []))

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
        event = {"merge_group": {"base_sha": BASE, "head_sha": MG_HEAD, "head_ref": "gh-readonly-queue/main/pr-202-abc"}}
        with mock.patch.object(gate, "get", side_effect=lambda path: commits_by_sha[path.rsplit("/", 1)[-1]]):
            prs = gate.merge_group_prs(event)
        self.assertEqual(prs, [(201, OTHER), (202, HEAD)])

    def test_failed_event_updates_queued_merge_group_status(self):
        with mock_api(make_pr(), comments=[verdict("muse", "BLOCK")]):
            rc, posted = self.run_event(
                self.COMMENT_EVENT, ["--event", "--status"], merge_queue_head_sha=lambda n: MG_HEAD
            )
        self.assertEqual(rc, 0)
        self.assertEqual(posted, [(HEAD, False), (MG_HEAD, False)])

    def test_an_api_error_leaves_a_failure_not_an_old_success(self):
        for error in [
            urllib.error.HTTPError("https://api.github.com/x", 502, "Bad Gateway", None, None),
            RuntimeError("GraphQL error: []"),
            TimeoutError("timed out"),
        ]:
            def broken(n, head=None, git=None, error=error):
                raise error

            rc, posted = self.run_event(self.PR_EVENT, ["--event", "--status"], analyze=broken)
            self.assertEqual((rc, posted), (2, [(HEAD, False)]), error)

    def test_an_error_in_the_queue_leaves_a_failure_on_the_group(self):
        event = {"merge_group": {"base_sha": BASE, "head_sha": MG_HEAD, "head_ref": "refs/heads/other"}}

        def broken(path):
            raise urllib.error.HTTPError(path, 500, "boom", None, None)

        rc, posted = self.run_event(event, ["--merge-group", "--status"], get=broken)
        self.assertEqual((rc, posted), (2, [(MG_HEAD, False)]))

    def test_a_queue_lookup_error_after_a_refusal_is_reported(self):
        def broken(n):
            raise RuntimeError("GraphQL error")

        with mock_api(make_pr(), comments=[verdict("muse", "BLOCK")]):
            rc, posted = self.run_event(self.PR_EVENT, ["--event", "--status"], merge_queue_head_sha=broken)
        self.assertEqual(rc, 2)
        self.assertEqual(posted, [(HEAD, False), (HEAD, False)])

    def test_a_success_is_read_again_after_it_is_posted(self):
        answers = iter([True, False])

        def changing(n, head=None, git=None):
            ok = next(answers)
            return {"number": n, "head": HEAD, "approved": ok, "passes": ["muse", "antigravity"], "carried": [],
                    "reasons": [] if ok else ["open BLOCK from merge-mager"]}

        rc, posted = self.run_event(self.PR_EVENT, ["--event", "--status"], analyze=changing,
                                    merge_queue_head_sha=lambda n: None)
        self.assertEqual((rc, posted), (0, [(HEAD, True), (HEAD, False)]))

    def test_a_recheck_refusal_also_invalidates_the_queue(self):
        answers = iter([True, False])

        def changing(n, head=None, git=None):
            ok = next(answers)
            return {"number": n, "head": HEAD, "approved": ok, "passes": ["muse", "antigravity"], "carried": [],
                    "reasons": [] if ok else ["open BLOCK from muse"]}

        rc, posted = self.run_event(
            self.PR_EVENT, ["--event", "--status"], analyze=changing, merge_queue_head_sha=lambda n: MG_HEAD
        )
        self.assertEqual((rc, posted), (0, [(HEAD, True), (HEAD, False), (MG_HEAD, False)]))

    def test_a_delayed_event_posts_only_on_the_analyzed_head(self):
        comments = [verdict("muse", cid=1), verdict("antigravity", cid=2)]
        event = {"pull_request": {"number": 100, "head": {"sha": OTHER}}}
        with mock_api(make_pr(), comments=comments):
            rc, posted = self.run_event(event, ["--event", "--status"])
        self.assertEqual((rc, posted), (0, [(HEAD, True)]))

    def test_without_status_the_exit_code_is_the_answer(self):
        with mock_api(make_pr(), comments=[verdict("muse", "BLOCK")]):
            self.assertEqual(gate.main(["--pr", "100"]), 1)
        with mock_api(make_pr(), comments=[verdict("muse", cid=1), verdict("antigravity", cid=2)]):
            self.assertEqual(gate.main(["--pr", "100"]), 0)

    def test_a_steady_success_is_posted_once(self):
        comments = [verdict("muse", cid=1), verdict("antigravity", cid=2)]
        with mock_api(make_pr(), comments=comments):
            rc, posted = self.run_event(self.PR_EVENT, ["--event", "--status"])
        self.assertEqual((rc, posted), (0, [(HEAD, True)]))


class WiringTests(unittest.TestCase):
    ROOT = Path(__file__).resolve().parent.parent

    def test_the_workflow_takes_the_gate_from_the_default_branch_only(self):
        text = (self.ROOT / ".github/workflows/approval-gate.yml").read_text()
        refs = [line.strip() for line in text.splitlines() if line.strip().startswith("ref:")]
        self.assertEqual(refs, ["ref: ${{ github.event.repository.default_branch }}"])
        self.assertIn("scripts/approval_gate.py", text)
        self.assertNotIn(".github/scripts", text)
        steps = [line.strip().removeprefix("- ") for line in text.splitlines()]
        uses = [step.removeprefix("uses:").split("#")[0].strip() for step in steps if step.startswith("uses:")]
        self.assertEqual(len(uses), 1)
        for action in uses:
            self.assertRegex(action, r"@[0-9a-f]{40}$")
        self.assertNotIn("pull_request_target:", text)
        self.assertIn("workflow_run:", text)
        self.assertIn("workflows: [Approval PR update]", text)
        self.assertIn("types: [completed]", text)
        self.assertIn("issue_comment:", text)
        self.assertIn("pull_request_review:", text)
        self.assertIn("merge_group:", text)
        self.assertNotIn("\n  pull_request:", text)

    def test_pr_signal_serializes_writers_for_the_same_pr_or_fork_head(self):
        text = (self.ROOT / ".github/workflows/approval-gate.yml").read_text()
        concurrency = text.split("    concurrency:\n", 1)[1].split("    runs-on:", 1)[0]
        self.assertIn("      queue: max\n", concurrency)
        self.assertNotIn("cancel-in-progress: true", concurrency)
        group = " ".join(concurrency.split("group: >-", 1)[-1].split("queue:", 1)[0].split())
        self.assertIn("github.event.pull_request.number || github.event.issue.number", group)
        self.assertIn("github.event.workflow_run.pull_requests[0].number ||", group)
        self.assertIn("github.event.workflow_run.head_repository.id, github.event.workflow_run.head_sha", group)
        self.assertNotIn("workflow_run.id", group)

    def test_only_same_repository_approval_events_use_the_short_job_pool(self):
        workflows = self.ROOT / ".github/workflows"
        head = "github.event.pull_request.head.repo.full_name == github.repository"
        source = "github.event.workflow_run.head_repository.full_name == github.repository"
        pool = "vars.TURBO_CI_PR_GATE && fromJSON(vars.TURBO_CI_PR_GATE) || 'ubuntu-24.04'"
        conditions = {
            "approval-pr.yml": head,
            "approval-gate.yml": (
                f"((github.event_name == 'pull_request_review' && {head}) || "
                f"(github.event_name == 'workflow_run' && {source}))"
            ),
        }
        for name, condition in conditions.items():
            with self.subTest(workflow=name):
                workflow = (workflows / name).read_text()
                runners = [line.strip() for line in workflow.splitlines() if line.strip().startswith("runs-on:")]
                self.assertEqual(runners, ["runs-on: ${{ " + condition + " && " + pool + " }}"])

    def test_pr_signal_has_no_access_or_checkout(self):
        text = (self.ROOT / ".github/workflows/approval-pr.yml").read_text()
        self.assertIn("name: Approval PR update", text)
        self.assertIn("pull_request:", text)
        self.assertIn("types: [opened, synchronize, reopened, ready_for_review, converted_to_draft, edited]", text)
        self.assertIn("permissions: {}", text)
        self.assertNotIn("uses:", text)
        self.assertEqual([line.strip() for line in text.splitlines() if "run:" in line], ["- run: ':'"])

    def test_ci_runs_these_tests(self):
        # ci.yml's lint job runs them through its lane script (docs/ci-shortcuts.md).
        self.assertIn("run: scripts/lane-lint.sh", (self.ROOT / ".github/workflows/ci.yml").read_text())
        self.assertIn("-s scripts -p test_approval_gate.py", (self.ROOT / "scripts/lane-lint.sh").read_text())


if __name__ == "__main__":
    unittest.main()
