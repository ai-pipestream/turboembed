#!/usr/bin/env python3
"""Offline tests for scripts/pr_handoff.py. No GitHub token or network; the
carry tests build small git repositories and read them with the approval
gate's own Git reader."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import approval_gate as gate  # noqa: E402
import pr_handoff as handoff  # noqa: E402

HEAD = "a" * 40
OLD = "b" * 40
OTHER = "c" * 40

GIT_ENV = dict(
    os.environ,
    GIT_AUTHOR_NAME="Dev", GIT_AUTHOR_EMAIL="dev@example.com",
    GIT_COMMITTER_NAME="Dev", GIT_COMMITTER_EMAIL="dev@example.com",
    GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull,
)


def event(body: str, created: str = "2026-12-14T10:00:00Z", cid: int = 1, url: str = "") -> dict:
    return {"created": created, "edited": created, "id": cid, "body": body, "url": url or f"https://x/{cid}"}


def verdict(name: str, kind: str = "PASS", sha: str = HEAD, created: str = "2026-12-14T10:00:00Z", cid: int = 1,
            text: str = "") -> dict:
    return event(f"ROLE: REVIEWER ({name})\nCOMMIT: {sha}\nVERDICT: {kind}\n\n{text}", created, cid)


def record(name: str, kind: str = "PASS", sha: str = HEAD, at: str = "2026-12-14T10:00:00Z", body: str = "") -> dict:
    return {"kind": kind, "raw": name, "sha": sha, "when": at, "body": body, "url": f"https://x/{name}"}


def pr(branch: str = "kimi/1-x", body: str = "", draft: bool = False, base: str = "main",
       mergeable: bool | None = True, head_repo: str | None = gate.REPO) -> dict:
    """`head_repo` None is what GitHub answers once a fork is deleted."""
    return {"number": 7, "draft": draft, "body": body, "created_at": "2026-12-14T08:00:00Z", "mergeable": mergeable,
            "base": {"ref": base, "repo": {"full_name": gate.REPO}},
            "head": {"ref": branch, "sha": HEAD, "repo": {"full_name": head_repo} if head_repo else None}}


FORK = "someone/turboembed"


FINDING = "analysis/query/src/model.rs: `3pm or later appointments` drops the later bound."


class NamesCodeProblemTests(unittest.TestCase):
    def test_a_file_named_is_a_code_problem(self):
        self.assertTrue(handoff.names_code_problem(FINDING))
        self.assertTrue(handoff.names_code_problem("The guard in tail.rs:42 refuses `in two weeks`."))

    def test_a_wrong_result_named_is_a_code_problem(self):
        body = "Input `a las dos buenas personas` returns a clock; expected a count."
        self.assertTrue(handoff.names_code_problem(body))

    def test_the_kinds_agents_md_calls_no_block_are_not(self):
        for body in (
            "CI has not finished: gate-tests still running.",
            "Checks are pending, will look again.",
            "Conflicts with main. Merge main first.",
            "Recusing: I have a commit on this head.",
            "Standing aside on this one.",
        ):
            self.assertFalse(handoff.names_code_problem(body), body)

    def test_a_file_in_a_quote_or_a_code_block_is_not_read(self):
        self.assertFalse(handoff.names_code_problem("> see lib.rs\nCI still running."))
        self.assertFalse(handoff.names_code_problem("```\nlib.rs\n```\nCI still running."))

    def test_a_block_of_no_known_kind_counts_as_a_finding(self):
        self.assertTrue(handoff.names_code_problem("This does not do what the issue asks."))

    def test_a_conflict_in_a_named_file_is_the_authors(self):
        self.assertTrue(handoff.names_code_problem("Conflicts with main in analysis/query/src/model.rs."))

    def test_a_state_that_a_sentence_denies_is_no_such_kind(self):
        # Reviews written to a template say what they checked. None of these
        # gives a conflict as the reason for the BLOCK.
        wrong = "`= 1.5 secs after 5pm` is free text on this head, and main keeps the equality and the clock."
        for said in (
            "The 500 added lines on the merge result contain no en dash, em dash, or conflict marker.",
            "MERGEABLE with zero conflicts against live main.",
            "The prior merge conflict is resolved at this head.",
            "The merge with main has no conflict.",
            "It merges with main without a conflict.",
            "The trial merge is clean of conflicts.",
            # A marker left in a file is a problem in the code.
            "A conflict marker is left in the lexicon table.",
        ):
            self.assertTrue(handoff.names_code_problem(f"{said}\n\n{wrong}"), said)
            # Also where the review says little else.
            self.assertTrue(handoff.names_code_problem(f"{said} `$20 1/2` leaves `1 2` free."), said)

    def test_a_wrong_result_beside_unfinished_ci_is_a_code_problem(self):
        body = ("`$20 1/2` still leaves `1 2` free, where main reads January 2 and keeps the amount. "
                "The hosted `check` job is still queued on this commit.")
        self.assertTrue(handoff.names_code_problem(body))
        # Also when the review says what blocks, and it is not the check.
        self.assertTrue(handoff.names_code_problem(body + " The dropped date still blocks this head."))

    def test_a_long_block_is_of_such_a_kind_only_when_it_says_that_this_blocks(self):
        checked = ("Reviewed again against live main. `git merge-tree --write-tree` against live main still exits 1, "
                   "and the hosted `check` job remains `success` on this commit. ")
        self.assertFalse(handoff.names_code_problem(checked + "The merge conflict still blocks this head."))
        self.assertFalse(handoff.names_code_problem(
            checked + "The block is the hosted `check` job, which has not been created yet."))
        # The same review with no sentence that says what blocks: in doubt, a finding.
        self.assertTrue(handoff.names_code_problem(checked + "A conflict with main is left."))
        # Where two sentences say what blocks and one of them is no such kind, a finding.
        self.assertTrue(handoff.names_code_problem(
            checked + "The dropped date still blocks this head. The merge conflict blocks it too."))

    def test_a_short_block_of_such_a_kind_says_nothing_else(self):
        twelve = "Merge main into the branch first, then ask me to look again."
        self.assertEqual(len(twelve.split()), handoff.SPARE_WORDS)
        self.assertFalse(handoff.names_code_problem("Conflicts with main. " + twelve))
        self.assertTrue(handoff.names_code_problem("Conflicts with main. Now " + twelve))
        # The verdict lines are not counted among what else it says.
        header = "ROLE: REVIEWER (grok-4.7)\nCOMMIT: " + HEAD + "\nVERDICT: BLOCK (grok-4.7)\n\n"
        self.assertFalse(handoff.names_code_problem(header + "Conflicts with main. " + twelve))


class Repo:
    """main at `base`, a branch `feature` one code commit ahead (`first`),
    and main moved on since. Each commit gets its own date."""

    def __init__(self, test: unittest.TestCase):
        self.dir = tempfile.mkdtemp(prefix="pr-handoff-")
        test.addCleanup(shutil.rmtree, self.dir, True)
        self.clock = 0
        self.git("init", "-q", "-b", "main")
        self.write("src/lib.rs", "one\n")
        self.commit("base")
        self.git("checkout", "-q", "-b", "feature")
        self.write("src/feature.rs", "feature\n")
        self.first = self.commit("feature")
        self.git("checkout", "-q", "main")
        self.write("docs/notes.md", "main moved\n")
        self.commit("main moves")
        self.git("checkout", "-q", "feature")

    def date(self) -> str:
        self.clock += 1
        return f"2026-12-14T{self.clock:02d}:00:00+00:00"

    def git(self, *args: str) -> str:
        stamp = self.date()
        env = dict(GIT_ENV, GIT_AUTHOR_DATE=stamp, GIT_COMMITTER_DATE=stamp)
        done = subprocess.run(["git", "-C", self.dir, *args], capture_output=True, text=True, env=env)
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

    def on_main(self, path: str, text: str) -> str:
        """A commit on main that writes `path`, then back to the branch."""
        self.git("checkout", "-q", "main")
        self.write(path, text)
        sha = self.commit(f"main writes {path}")
        self.git("checkout", "-q", "feature")
        return sha

    def date_of(self, sha: str) -> str:
        return self.git("log", "-1", "--format=%cI", sha)

    def touched(self) -> str:
        return handoff.main_touched_at(gate.Git(self.dir), self.git("rev-parse", "HEAD"), self.git("rev-parse", "main"))

    def state(self, events: list[dict], head: str, commits: list[str]) -> tuple[dict, dict]:
        git = gate.Git(self.dir)
        main = self.git("rev-parse", "main")
        return handoff.verdict_state(events, commits, head, lambda sha: git.carried(sha, head, main)[0], 7)


class VerdictStateTests(unittest.TestCase):
    def test_a_verdict_carried_over_a_clean_merge_of_main_still_stands(self):
        repo = Repo(self)
        head = repo.merge_main()
        standing, voided = repo.state([verdict("muse", sha=repo.first), verdict("opus", "BLOCK", repo.first, cid=2)],
                                      head, [repo.first, head])
        self.assertEqual(sorted(standing), ["muse", "opus"])
        self.assertEqual(voided, {})

    def test_a_code_commit_voids_every_earlier_verdict(self):
        repo = Repo(self)
        repo.write("src/feature.rs", "feature, fixed\n")
        head = repo.commit("fix")
        standing, voided = repo.state([verdict("muse", sha=repo.first), verdict("opus", "BLOCK", repo.first, cid=2)],
                                      head, [repo.first, head])
        self.assertEqual(standing, {})
        self.assertEqual({k: v["kind"] for k, v in voided.items()}, {"muse": "PASS", "opus": "BLOCK"})

    def test_a_fresh_verdict_at_the_head_is_not_voided(self):
        repo = Repo(self)
        repo.write("src/feature.rs", "feature, fixed\n")
        head = repo.commit("fix")
        events = [verdict("opus", "BLOCK", repo.first, cid=1),
                  verdict("opus", "PASS", head, created="2026-12-14T11:00:00Z", cid=2),
                  verdict("muse", sha=repo.first, cid=3)]
        standing, voided = repo.state(events, head, [repo.first, head])
        self.assertEqual({k: v["kind"] for k, v in standing.items()}, {"opus": "PASS"})
        self.assertEqual(sorted(voided), ["muse"])

    def test_the_latest_verdict_of_an_instance_wins_whatever_the_order_read(self):
        events = [verdict("opus", "PASS", created="2026-12-14T11:00:00Z", cid=2),
                  verdict("opus", "BLOCK", created="2026-12-14T10:00:00Z", cid=1, text=FINDING)]
        standing, _ = handoff.verdict_state(events, [HEAD], HEAD, lambda sha: False, 7)
        self.assertEqual(standing["opus"]["kind"], "PASS")
        events = [verdict("opus", "BLOCK", created="2026-12-14T12:00:00Z", cid=3, text=FINDING)] + events
        standing, _ = handoff.verdict_state(events, [HEAD], HEAD, lambda sha: False, 7)
        self.assertEqual(standing["opus"]["kind"], "BLOCK")

    def test_a_block_is_as_late_as_its_last_edit_and_a_pass_as_its_writing(self):
        block = verdict("opus", "BLOCK", created="2026-12-14T10:00:00Z", cid=1, text=FINDING)
        block["edited"] = "2026-12-14T13:00:00Z"
        passed = verdict("muse", "PASS", created="2026-12-14T10:30:00Z", cid=2)
        passed["edited"] = "2026-12-14T14:00:00Z"
        standing, _ = handoff.verdict_state([block, passed], [HEAD], HEAD, lambda sha: False, 7)
        self.assertEqual((standing["opus"]["when"], standing["muse"]["when"]),
                         ("2026-12-14T13:00:00Z", "2026-12-14T10:30:00Z"))
        # An edit that comes after a later PASS keeps the BLOCK standing.
        withdrawn = verdict("opus", "PASS", created="2026-12-14T12:00:00Z", cid=3)
        standing, _ = handoff.verdict_state([block, withdrawn], [HEAD], HEAD, lambda sha: False, 7)
        self.assertEqual(standing["opus"]["kind"], "BLOCK")

    def test_a_verdict_on_a_commit_outside_the_pull_request_is_ignored(self):
        standing, voided = handoff.verdict_state([verdict("muse", sha=OTHER)], [HEAD], HEAD, lambda sha: False, 7)
        self.assertEqual((standing, voided), ({}, {}))

    def test_the_pull_requests_own_number_in_a_name_is_the_same_instance(self):
        events = [verdict("kimi-7-first", "BLOCK", OLD, cid=1),
                  verdict("kimi-first", "PASS", HEAD, created="2026-12-14T11:00:00Z", cid=2)]
        standing, voided = handoff.verdict_state(events, [OLD, HEAD], HEAD, lambda sha: False, 7)
        self.assertEqual(list(standing), ["kimi-first"])
        self.assertEqual(voided, {})

    def test_the_newest_code_commit_is_the_wait_start_not_a_later_merge_of_main(self):
        repo = Repo(self)
        repo.write("src/feature.rs", "feature, fixed\n")
        fix = repo.commit("fix")
        head = repo.merge_main()
        fix_date = repo.git("log", "-1", "--format=%cI", fix)
        got = handoff.last_code_commit_at(gate.Git(repo.dir), head, repo.git("rev-parse", "main"), [])
        self.assertEqual(handoff.when(got), handoff.when(fix_date))
        self.assertNotEqual(handoff.when(got), handoff.when(repo.git("log", "-1", "--format=%cI", head)))


class MainTouchedTests(unittest.TestCase):
    def test_a_main_commit_on_another_file_cannot_start_a_conflict(self):
        self.assertEqual(Repo(self).touched(), "")

    def test_the_newest_main_commit_on_a_file_of_the_branch_counts(self):
        repo = Repo(self)
        touch = repo.on_main("src/feature.rs", "main's own\n")
        repo.on_main("docs/later.md", "later\n")
        self.assertEqual(handoff.when(repo.touched()), handoff.when(repo.date_of(touch)))

    def test_a_merge_into_main_counts_when_it_lands(self):
        repo = Repo(self)
        repo.git("checkout", "-q", "-b", "side", "main")
        repo.write("src/feature.rs", "side\n")
        side = repo.commit("side writes the file")
        repo.git("checkout", "-q", "main")
        repo.git("merge", "-q", "--no-ff", "--no-edit", "side")
        merge = repo.git("rev-parse", "HEAD")
        repo.git("checkout", "-q", "feature")
        got = handoff.when(repo.touched())
        self.assertEqual(got, handoff.when(repo.date_of(merge)))
        self.assertNotEqual(got, handoff.when(repo.date_of(side)))

    def test_a_main_commit_the_branch_already_merged_does_not_count(self):
        repo = Repo(self)
        repo.on_main("src/lib.rs", "two\n")
        repo.write("src/lib.rs", "three\n")
        repo.commit("the branch changes the same file")
        repo.git("merge", "-q", "--no-edit", "-X", "ours", "main")
        repo.on_main("docs/later.md", "later\n")
        self.assertEqual(repo.touched(), "")

    def test_without_a_clone_nothing_is_known(self):
        self.assertEqual(handoff.main_touched_at(gate.Git(None), HEAD, OLD), "")

    def test_the_log_is_read_newest_first_by_file(self):
        log = "\x012026-12-14T05:00:00+00:00\0\ndocs/a.md\0\x012026-12-14T04:00:00+00:00\0\nsrc/x.rs\0src/y.rs\0"
        self.assertEqual(handoff.first_touch(log, {"src/y.rs"}), "2026-12-14T04:00:00+00:00")
        self.assertEqual(handoff.first_touch(log, {"docs/a.md", "src/x.rs"}), "2026-12-14T05:00:00+00:00")
        self.assertEqual(handoff.first_touch(log, {"README.md"}), "")
        self.assertEqual(handoff.first_touch("", {"src/x.rs"}), "")


class WritersTests(unittest.TestCase):
    def test_an_agents_branch_names_it(self):
        self.assertEqual(handoff.writers(pr("kimi/4050-joined")), ["kimi"])
        self.assertEqual(handoff.writers(pr("claude/npu-notes")), ["claude"])

    def test_the_implementer_line_names_the_writer_of_any_branch(self):
        self.assertEqual(handoff.writers(pr("krickert-work/x", "ROLE: IMPLEMENTER (claude-opus)")), ["claude-opus"])
        self.assertEqual(handoff.writers(pr("fix/levelzero", "ROLE: IMPLEMENTER (antigravity)")), ["antigravity"])
        self.assertEqual(handoff.writers(pr("fix/x", "ROLE: IMPLEMENTER (muse, kimi)")), ["muse", "kimi"])

    def test_one_agent_is_named_once(self):
        self.assertEqual(handoff.writers(pr("muse/4531-x", "ROLE: IMPLEMENTER (muse)")), ["muse"])

    def test_no_writer_is_found_in_a_plain_branch(self):
        self.assertEqual(handoff.writers(pr("fix/x")), [])


SUCCESS = ("success", "2026-12-14T12:00:00Z")
FAILED = ("failure", "2026-12-14T12:30:00Z")


def party(standing=None, voided=None, approved=False, queued=None, check=None, **kw):
    return handoff.next_party(pr(**kw), standing or {}, voided or {}, approved, queued, check, "2026-12-14T09:00:00Z")


class NextPartyTests(unittest.TestCase):
    def test_a_draft_waits_on_nobody_else(self):
        self.assertIsNone(party(draft=True))

    def test_a_stacked_pull_request_waits_on_its_base(self):
        state = party(base="kimi/1-base")
        self.assertEqual((state["kind"], state["names"]), ("base", ["base kimi/1-base"]))

    def test_a_ready_pull_request_into_develop_waits_on_its_merge_there(self):
        standing = {"opus": record("opus", "BLOCK", at="2026-12-14T12:00:00Z", body=FINDING)}
        state = party(standing, base="develop")
        self.assertEqual((state["kind"], state["names"]), ("develop", ["merge into develop"]))
        self.assertEqual(state["since"], "2026-12-14T09:00:00Z")
        self.assertIsNone(handoff.LABEL_OF.get(state["kind"]))
        self.assertIn(state["kind"], handoff.KIND_TEXT)

    def test_a_fork_into_develop_waits_on_review_before_its_merge_there(self):
        for repo in (FORK, None):
            with self.subTest(head_repo=repo):
                new = party(base="develop", head_repo=repo)
                self.assertEqual((new["kind"], new["names"]), ("review", ["any reviewer"]))
                self.assertEqual(handoff.LABEL_OF[new["kind"]], handoff.REVIEW_LABEL)
                again = party(voided={"opus": record("opus", "BLOCK", OLD)}, base="develop", head_repo=repo)
                self.assertEqual((again["kind"], again["names"]), ("review", ["opus"]))

    def test_a_block_on_a_fork_into_develop_is_its_authors_or_its_reviewers_turn(self):
        finding = {"opus": record("opus", "BLOCK", at="2026-12-14T12:00:00Z", body=FINDING), "muse": record("muse")}
        state = party(finding, base="develop", head_repo=FORK)
        self.assertEqual((state["kind"], state["names"], state["since"]), ("author", ["kimi"], "2026-12-14T12:00:00Z"))
        self.assertEqual([r["raw"] for r in state["blocks"]], ["opus"])
        pending = party({"grok": record("grok", "BLOCK", body="Checks pending.")}, base="develop", head_repo=FORK)
        self.assertEqual((pending["kind"], pending["names"]), ("blocker", ["grok"]))

    def test_a_reviewed_fork_into_develop_waits_on_its_merge_there(self):
        standing = {"muse": record("muse", at="2026-12-14T15:00:00Z"),
                    "opus": record("opus", at="2026-12-14T16:00:00Z")}
        # No `check` runs on a pull request into develop, so none is waited for.
        state = party(standing, approved=True, base="develop", head_repo=FORK)
        self.assertEqual((state["kind"], state["names"]), ("develop", ["merge into develop"]))
        self.assertEqual((state["since"], state["blocks"]), ("2026-12-14T16:00:00Z", []))
        self.assertIsNone(handoff.LABEL_OF.get(state["kind"]))

    def test_a_fork_that_conflicts_with_develop_waits_on_its_author(self):
        standing = {"muse": record("muse"), "opus": record("opus")}
        for approved in (False, True):
            state = party(standing, approved=approved, base="develop", head_repo=FORK, mergeable=False)
            self.assertEqual((state["kind"], state["names"], state["why"]),
                             ("author", ["kimi"], "conflict with develop"))

    def test_a_fork_into_main_or_a_stacked_one_waits_as_any_other(self):
        self.assertEqual(party(head_repo=FORK), party())
        self.assertEqual(party(base="kimi/1-base", head_repo=FORK), party(base="kimi/1-base"))
        self.assertIsNone(party(draft=True, base="develop", head_repo=FORK))

    def test_a_block_with_a_finding_is_the_authors_turn_since_the_first_such_block(self):
        standing = {
            "opus": record("opus", "BLOCK", at="2026-12-14T12:00:00Z", body=FINDING),
            "grok": record("grok", "BLOCK", at="2026-12-14T11:00:00Z", body="CI still running."),
            "muse": record("muse", "BLOCK", at="2026-12-14T13:00:00Z", body=FINDING),
        }
        state = party(standing)
        self.assertEqual((state["kind"], state["names"]), ("author", ["kimi"]))
        self.assertEqual(state["since"], "2026-12-14T12:00:00Z")
        self.assertEqual([r["raw"] for r in state["blocks"]], ["opus", "muse"])

    def test_a_block_with_no_finding_waits_on_its_reviewer(self):
        state = party({"grok": record("grok", "BLOCK", body="Checks pending.")})
        self.assertEqual((state["kind"], state["names"]), ("blocker", ["grok"]))

    def test_voided_verdicts_ask_their_reviewers_again_since_the_code_commit(self):
        voided = {"opus": record("opus", "BLOCK", OLD), "codex-astra": record("codex-astra", "PASS", OLD)}
        state = party(voided=voided)
        self.assertEqual((state["kind"], state["names"]), ("review", ["codex-astra", "opus"]))
        self.assertEqual(state["since"], "2026-12-14T09:00:00Z")

    def test_a_first_review_waits_on_any_reviewer_since_the_pull_request_opened(self):
        state = handoff.next_party(pr(), {}, {}, False, None, None, "2026-12-13T09:00:00Z")
        self.assertEqual((state["kind"], state["names"], state["since"]), ("review", ["any reviewer"],
                                                                           "2026-12-14T08:00:00Z"))

    def test_an_approved_head_waits_on_ci_the_queue_or_the_author(self):
        standing = {"muse": record("muse", at="2026-12-14T15:00:00Z"),
                    "opus": record("opus", at="2026-12-14T16:00:00Z")}
        self.assertEqual(party(standing, approved=True, queued=True, check=SUCCESS)["kind"], "merging")
        self.assertEqual(party(standing, approved=True, check=("pending", ""))["kind"], "ci")
        self.assertEqual(party(standing, approved=True, check=None)["kind"], "ci")
        failed = party(standing, approved=True, check=FAILED)
        self.assertEqual((failed["kind"], failed["names"]), ("author", ["kimi"]))
        ready = party(standing, approved=True, check=SUCCESS)
        self.assertEqual((ready["kind"], ready["since"]), ("queue", "2026-12-14T16:00:00Z"))

    def test_a_conflict_with_main_is_the_authors_turn_whatever_the_verdicts(self):
        standing = {"muse": record("muse"), "opus": record("opus")}
        for state in (party(standing, approved=True, check=SUCCESS, mergeable=False),
                      party(mergeable=False),
                      party({"grok": record("grok", "BLOCK", body="Checks pending.")}, mergeable=False)):
            self.assertEqual((state["kind"], state["names"], state["why"]), ("author", ["kimi"], "conflict with main"))
            self.assertEqual(state["blocks"], [])

    def test_a_conflict_waits_from_main_touching_the_branchs_files_when_that_is_newer(self):
        def since(touched: str, code: str = "2026-12-14T09:00:00Z") -> str:
            return handoff.next_party(pr(mergeable=False), {}, {}, False, None, None, code, touched)["since"]

        self.assertEqual(since("2026-12-15T10:00:00Z"), "2026-12-15T10:00:00Z")
        self.assertEqual(since("2026-12-13T10:00:00Z"), "2026-12-14T09:00:00Z")
        self.assertEqual(since(""), "2026-12-14T09:00:00Z")
        self.assertEqual(since("2026-12-13T10:00:00Z", "2026-12-12T09:00:00Z"), "2026-12-14T08:00:00Z")

    def test_a_mergeable_state_github_has_not_worked_out_says_nothing(self):
        self.assertEqual(party(mergeable=None)["kind"], "review")

    def test_a_failed_check_before_approval_is_the_authors_turn_since_it_failed(self):
        state = party(check=FAILED)
        self.assertEqual((state["kind"], state["since"]), ("author", "2026-12-14T12:30:00Z"))
        self.assertEqual(party(voided={"opus": record("opus", "BLOCK", OLD)}, check=FAILED)["kind"], "author")
        self.assertEqual(party(check=("pending", ""))["kind"], "review")

    def test_a_block_with_a_finding_comes_before_a_conflict_or_a_red_check(self):
        state = party({"opus": record("opus", "BLOCK", body=FINDING)}, mergeable=False, check=FAILED)
        self.assertEqual([r["raw"] for r in state["blocks"]], ["opus"])


class EvaluateTests(unittest.TestCase):
    """`evaluate` on GitHub's own answers, with the approval gate reading the
    verdicts. The gate approves merges into main alone, so a fork into develop
    must not wait on review for ever."""

    def state(self, *verdicts: str, commits: int = 1, repo: Repo | None = None, **kw) -> dict:
        pull = pr(**{"base": "develop", "head_repo": FORK, **kw}) | {"commits": commits}
        head = repo.git("rev-parse", "feature") if repo else HEAD
        pull["head"]["sha"] = head
        comments = [
            {"id": i, "body": f"ROLE: REVIEWER ({who})\nCOMMIT: {head}\nVERDICT: {kind}\n\n{FINDING}",
             "created_at": f"2026-12-14T1{i}:00:00Z", "author_association": "OWNER",
             "user": {"login": "krickert", "type": "User"}}
            for i, (who, kind) in enumerate((v.split() for v in verdicts), 1)
        ]
        commit = {"sha": head, "commit": {"committer": {"date": "2026-12-14T09:00:00Z"}}}
        found = {f"issues/{pull['number']}/comments": comments, f"pulls/{pull['number']}/reviews": [],
                 f"pulls/{pull['number']}/commits": [commit]}

        def get(path: str):
            if path.endswith(f"/pulls/{pull['number']}"):
                return pull
            if path.endswith("check_name=check&per_page=100"):
                return {"check_runs": []}
            if repo and "/commits/heads/" in path:
                return {"sha": repo.git("rev-parse", path.rsplit("/", 1)[1])}
            raise AssertionError(f"unexpected GET {path}")

        def get_all(path: str) -> list:
            return found[path.removeprefix(f"repos/{gate.REPO}/")]

        def merge_queue_head_sha(n: int):
            raise AssertionError("develop has no merge queue")

        with mock.patch.multiple(gate, get=get, get_all=get_all, merge_queue_head_sha=merge_queue_head_sha):
            return handoff.evaluate(pull["number"], gate.Git(repo.dir if repo else None))[1]

    def test_two_passes_hand_a_fork_to_its_merge_into_develop(self):
        self.assertEqual(self.state()["names"], ["any reviewer"])
        self.assertEqual(self.state("muse PASS")["kind"], "review")
        self.assertEqual(self.state("muse PASS", "muse PASS")["kind"], "review")
        self.assertEqual(self.state("muse PASS", "opus PASS")["kind"], "develop")
        self.assertEqual(self.state("muse PASS", "opus PASS", "grok BLOCK")["kind"], "author")

    def test_a_pass_from_the_forks_own_writer_does_not_count(self):
        self.assertEqual(self.state("muse PASS", "opus PASS", branch="opus/1-x")["kind"], "review")

    def test_passes_do_not_count_while_a_commit_is_missing_from_the_answer(self):
        self.assertEqual(self.state("muse PASS", "opus PASS", commits=251)["kind"], "review")

    def test_a_conflict_with_develop_waits_from_develop_touching_the_file(self):
        repo = Repo(self)
        repo.git("checkout", "-q", "-b", "develop", "main")
        repo.write("src/feature.rs", "develop's own\n")
        touch = repo.commit("develop writes the branch's file")
        repo.git("checkout", "-q", "feature")
        repo.on_main("src/feature.rs", "main's own\n")
        state = self.state(repo=repo, mergeable=False)
        self.assertEqual((state["kind"], state["why"]), ("author", "conflict with develop"))
        self.assertEqual(handoff.when(state["since"]), handoff.when(repo.date_of(touch)))

    def test_a_branch_of_this_repository_waits_on_its_merge_with_no_verdict(self):
        self.assertEqual(self.state(head_repo=gate.REPO)["kind"], "develop")
        self.assertEqual(self.state("grok BLOCK", head_repo=gate.REPO)["kind"], "develop")


def handoff_comment(kind: str, created: str, head: str = HEAD, cid: int = 50) -> dict:
    return {"id": cid, "created": created, "kind": kind, "head": head}


class PlanCommentTests(unittest.TestCase):
    def author_state(self, at: str = "2026-12-14T12:00:00Z") -> dict:
        return {"kind": "author", "names": ["kimi"], "blocks": [record("opus", "BLOCK", at=at, body=FINDING)]}

    def review_state(self) -> dict:
        return {"kind": "review", "names": ["opus"], "blocks": [], "voided": [record("opus", "BLOCK", OLD)]}

    def test_a_new_block_is_told_to_the_author(self):
        self.assertEqual(handoff.plan_comment(self.author_state(), HEAD, [], []), ("post", None))

    def test_a_block_already_told_is_not_told_again_at_a_merged_head(self):
        told = [handoff_comment("author", "2026-12-14T12:05:00Z", OLD)]
        self.assertEqual(handoff.plan_comment(self.author_state(), HEAD, told, []), ("", None))

    def test_a_block_newer_than_the_last_telling_is_told(self):
        told = [handoff_comment("author", "2026-12-14T12:05:00Z"), handoff_comment("review", "2026-12-14T13:00:00Z")]
        state = self.author_state("2026-12-14T14:00:00Z")
        self.assertEqual(handoff.plan_comment(state, HEAD, told, []), ("post", None))

    def test_reviewers_are_asked_once_for_each_head(self):
        self.assertEqual(handoff.plan_comment(self.review_state(), HEAD, [], []), ("post", None))
        asked = [handoff_comment("review", "2026-12-14T12:00:00Z")]
        self.assertEqual(handoff.plan_comment(self.review_state(), HEAD, asked, []), ("", None))

    def test_a_new_head_before_any_verdict_moves_the_request(self):
        asked = [handoff_comment("review", "2026-12-14T12:00:00Z", OLD, cid=9)]
        events = [event("a note, no verdict", "2026-12-14T12:30:00Z")]
        self.assertEqual(handoff.plan_comment(self.review_state(), HEAD, asked, events), ("edit", 9))

    def test_a_new_head_after_a_verdict_asks_anew(self):
        asked = [handoff_comment("review", "2026-12-14T12:00:00Z", OLD, cid=9)]
        events = [verdict("opus", "BLOCK", OLD, created="2026-12-14T12:30:00Z", text=FINDING)]
        self.assertEqual(handoff.plan_comment(self.review_state(), HEAD, asked, events), ("post", None))

    def test_nothing_is_said_for_a_first_review_or_any_other_wait(self):
        first = {"kind": "review", "names": ["any reviewer"], "blocks": [], "voided": []}
        self.assertEqual(handoff.plan_comment(first, HEAD, [], []), ("", None))
        for kind in ("blocker", "ci", "queue", "merging", "base"):
            other = {"kind": kind, "names": ["x"], "blocks": []}
            self.assertEqual(handoff.plan_comment(other, HEAD, [], []), ("", None))
        self.assertEqual(handoff.plan_comment(None, HEAD, [], []), ("", None))
        failed = {"kind": "author", "names": ["kimi"], "blocks": []}
        self.assertEqual(handoff.plan_comment(failed, HEAD, [], []), ("", None))


class RenderCommentTests(unittest.TestCase):
    def comments(self) -> list[str]:
        author = {"kind": "author", "names": ["kimi"], "blocks": [record("opus", "BLOCK", HEAD, body=FINDING)]}
        review = {"kind": "review", "names": ["codex-astra", "opus"], "blocks": [],
                  "voided": [record("opus", "BLOCK", OLD), record("codex-astra", "PASS", OLD)]}
        return [handoff.render_comment(author, HEAD), handoff.render_comment(review, HEAD)]

    def test_the_marker_names_the_kind_and_head(self):
        found = [handoff.MARKER_RE.search(text) for text in self.comments()]
        self.assertEqual([(m[1], m[2]) for m in found], [("author", HEAD), ("review", HEAD)])

    def test_the_gate_reads_no_verdict_commit_or_implementer_in_it(self):
        for text in self.comments():
            self.assertEqual(list(gate.parse_verdicts(text)), [], text)
            self.assertEqual(gate.claimed_commits(text, [HEAD, OLD]), [], text)
            self.assertEqual([who for line in text.splitlines() for who in gate.implementers(line)], [], text)

    def test_it_names_agents_without_mentions_or_em_dashes(self):
        for text in self.comments():
            self.assertNotIn("@", text)
            self.assertNotIn("\u2014", text)
            self.assertIn("opus", text)


def api_comment(body: str, login: str = "maintainer", assoc: str = "MEMBER", user_type: str = "User", cid: int = 1,
                created: str = "2026-12-14T10:00:00Z", updated: str | None = None) -> dict:
    return {"id": cid, "body": body, "created_at": created, "updated_at": updated or created,
            "author_association": assoc, "user": {"login": login, "type": user_type}, "html_url": f"https://x/c{cid}"}


def api_review(body: str, state: str = "COMMENTED", rid: int = 100, submitted: str = "2026-12-14T11:00:00Z") -> dict:
    return {"id": rid, "body": body, "state": state, "submitted_at": submitted, "author_association": "MEMBER",
            "user": {"login": "maintainer", "type": "User"}, "html_url": f"https://x/r{rid}"}


# Write permission as the collaborators API answers it, for authors whose
# association does not say.
PUSHES = {"writer": True, "outsider": False}.get


class SplitCommentsTests(unittest.TestCase):
    def test_only_trusted_authors_give_verdicts(self):
        body = f"ROLE: REVIEWER (opus)\nCOMMIT: {HEAD}\nVERDICT: BLOCK\n\n{FINDING}"
        comments = [
            api_comment(body, cid=1),
            api_comment(body, login="outsider", assoc="CONTRIBUTOR", cid=2),
            api_comment(body, login="dependabot[bot]", assoc="NONE", user_type="Bot", cid=3),
            api_comment(body, login="writer", assoc="CONTRIBUTOR", cid=4),
            api_comment("   ", cid=5),
        ]
        events, handoffs = handoff.split_comments(comments, [], PUSHES)
        self.assertEqual([e["id"] for e in events], [1, 4])
        self.assertEqual(handoffs, [])

    def test_its_own_comments_are_handoffs_and_a_copied_marker_is_not(self):
        marker = handoff.MARKER.format(kind="review", head=HEAD)
        comments = [
            api_comment(marker + "\nasked", login=handoff.BOT, assoc="NONE", user_type="Bot", cid=1),
            api_comment(marker + "\ncopied", cid=2),
            api_comment("no marker", login=handoff.BOT, assoc="NONE", user_type="Bot", cid=3),
        ]
        events, handoffs = handoff.split_comments(comments, [], PUSHES)
        self.assertEqual([(h["id"], h["kind"], h["head"]) for h in handoffs], [(1, "review", HEAD)])
        self.assertEqual([e["id"] for e in events], [2])

    def test_reviews_count_once_submitted_and_events_come_oldest_first(self):
        body = f"ROLE: REVIEWER (muse)\nCOMMIT: {HEAD}\nVERDICT: PASS"
        reviews = [api_review(body, rid=101, submitted="2026-12-14T09:00:00Z"),
                   api_review(body, state="DISMISSED", rid=102), api_review(body, state="PENDING", rid=103)]
        comment = api_comment(body, cid=1, created="2026-12-14T10:00:00Z", updated="2026-12-14T12:00:00Z")
        events, _ = handoff.split_comments([comment], reviews, PUSHES)
        self.assertEqual([e["id"] for e in events], [101, 1])
        self.assertEqual((events[1]["created"], events[1]["edited"]), ("2026-12-14T10:00:00Z", "2026-12-14T12:00:00Z"))
        self.assertEqual(events[0]["url"], "https://x/r101")


class LabelChangesTests(unittest.TestCase):
    def test_the_label_follows_the_state_and_the_other_comes_off(self):
        author = {"kind": "author"}
        self.assertEqual(handoff.label_changes({"bug", "waiting:review"}, author),
                         (["waiting:author"], ["waiting:review"]))
        self.assertEqual(handoff.label_changes({"waiting:author"}, author), ([], []))
        self.assertEqual(handoff.label_changes(set(), {"kind": "blocker"}), (["waiting:review"], []))

    def test_a_wait_on_nobody_takes_both_labels_off(self):
        both = {"waiting:author", "waiting:review", "bug"}
        for state in (None, {"kind": "queue"}, {"kind": "ci"}, {"kind": "merging"}, {"kind": "base"}):
            self.assertEqual(handoff.label_changes(both, state), ([], ["waiting:author", "waiting:review"]))


class CheckStateTests(unittest.TestCase):
    def run_of(self, conclusion, status="completed", started="2026-12-14T10:00:00Z", done="2026-12-14T10:20:00Z"):
        return {"status": status, "conclusion": conclusion, "started_at": started, "completed_at": done}

    def test_skipped_passes_and_anything_else_completed_fails(self):
        self.assertEqual(handoff.check_state([self.run_of("success")]), ("success", "2026-12-14T10:20:00Z"))
        self.assertEqual(handoff.check_state([self.run_of("skipped")])[0], "success")
        for conclusion in ("failure", "cancelled", "timed_out"):
            self.assertEqual(handoff.check_state([self.run_of(conclusion)])[0], "failure", conclusion)

    def test_the_latest_run_counts_and_a_running_one_is_pending(self):
        old = self.run_of("failure", started="2026-12-14T09:00:00Z")
        self.assertEqual(handoff.check_state([self.run_of("success"), old])[0], "success")
        self.assertEqual(handoff.check_state([old, self.run_of(None, "in_progress", done=None)]), ("pending", ""))
        self.assertIsNone(handoff.check_state([]))


class DailyWritesTests(unittest.TestCase):
    def issue(self, number: int, signed: bool = True, is_pr: bool = False) -> dict:
        item = {"number": number, "body": "list\n\n" + (handoff.DAILY_SIGNATURE if signed else "someone else's")}
        if is_pr:
            item["pull_request"] = {}
        return item

    def test_nothing_to_list_closes_every_issue_of_its_own(self):
        writes = handoff.daily_writes([self.issue(1), self.issue(2), self.issue(3, signed=False)], "none", 0, 6)
        issues = f"repos/{gate.REPO}/issues"
        self.assertEqual([(m, p, b["state"]) for m, p, b, _ in writes],
                         [("PATCH", f"{issues}/1", "closed"), ("PATCH", f"{issues}/2", "closed")])

    def test_a_list_rewrites_its_issue_or_opens_one(self):
        listed = [self.issue(3, signed=False), self.issue(4, is_pr=True), self.issue(5)]
        writes = handoff.daily_writes(listed, "rows", 2, 6)
        self.assertEqual([(m, p, b["body"]) for m, p, b, _ in writes],
                         [("PATCH", f"repos/{gate.REPO}/issues/5", "rows")])
        self.assertEqual(writes[0][2]["title"], "Pull requests waiting more than 6 hours on one party")
        writes = handoff.daily_writes([self.issue(3, signed=False)], "rows", 2, 6)
        self.assertEqual([(m, p) for m, p, _, _ in writes], [("POST", f"repos/{gate.REPO}/issues")])

    def test_only_a_wait_longer_than_the_limit_is_listed(self):
        now = datetime(2026, 12, 14, 18, 0, tzinfo=timezone.utc)
        self.assertEqual(handoff.hours_since("2026-12-14T12:00:00Z", now), 6.0)
        self.assertFalse(handoff.overdue(handoff.hours_since("2026-12-14T12:00:00Z", now), 6))
        self.assertTrue(handoff.overdue(handoff.hours_since("2026-12-14T11:59:00Z", now), 6))
        self.assertFalse(handoff.overdue(0.5, 6))


class RenderDailyTests(unittest.TestCase):
    def test_parties_come_by_count_and_rows_by_wait(self):
        rows = [
            (1, {"kind": "author", "names": ["kimi"], "why": "BLOCK from opus at 1234"}, 30.0),
            (2, {"kind": "review", "names": ["opus", "grok"], "why": "a code commit voided verdicts"}, 8.0),
            (3, {"kind": "author", "names": ["kimi"], "why": "BLOCK from muse at 5678"}, 12.0),
        ]
        body = handoff.render_daily(rows, 6, datetime(2026, 12, 24, 11, 41, tzinfo=timezone.utc))
        self.assertIn("as of 2026-12-24 11:41 UTC: 3.", body)
        self.assertIn("| kimi (author) | #1 (30 h), #3 (12 h) |", body)
        self.assertLess(body.index("| kimi (author)"), body.index("| grok (review)"))
        self.assertLess(body.index("| #1 |"), body.index("| #3 |"))
        self.assertLess(body.index("| #3 |"), body.index("| #2 |"))
        self.assertTrue(body.rstrip().endswith(handoff.DAILY_SIGNATURE))

    def test_times_from_github_and_git_read_alike(self):
        self.assertEqual(handoff.when("2026-12-14T09:00:00Z"), handoff.when("2026-12-14T10:00:00+01:00"))


class NewlyConflictingTests(unittest.TestCase):
    def open_pr(self, number: int, mergeable, labels=(), draft=False, state="open") -> dict:
        return {"number": number, "state": state, "draft": draft, "mergeable": mergeable,
                "labels": [{"name": name} for name in labels]}

    def test_only_a_conflict_not_yet_labelled_for_its_author_is_handed_off(self):
        prs = [
            self.open_pr(5, False),
            self.open_pr(3, False, ["queue:hold", handoff.REVIEW_LABEL]),
            self.open_pr(4, False, [handoff.AUTHOR_LABEL]),
            self.open_pr(6, True),
            self.open_pr(7, None),
            self.open_pr(8, False, draft=True),
            self.open_pr(9, False, state="closed"),
        ]
        self.assertEqual(handoff.newly_conflicting(prs), [3, 5])


def ci_run(conclusion: str = "failure", event_name: str = "pull_request", links=(12,),
           path: str = handoff.CI_PATH) -> dict:
    return {"action": "completed", "workflow_run": {
        "path": path, "event": event_name, "conclusion": conclusion, "head_sha": HEAD,
        "pull_requests": [{"number": n} for n in links]}}


class EventPrsTests(unittest.TestCase):
    def test_the_end_of_a_pull_requests_ci_run_names_its_pull_requests(self):
        self.assertEqual(handoff.event_prs(ci_run("failure")), [12])
        self.assertEqual(handoff.event_prs(ci_run("success", links=(14, 12))), [12, 14])

    def test_a_cancelled_ci_run_or_one_off_a_pull_request_names_none(self):
        self.assertEqual(handoff.event_prs(ci_run("cancelled")), [])
        self.assertEqual(handoff.event_prs(ci_run("failure", "merge_group")), [])
        self.assertEqual(handoff.event_prs(ci_run("success", "schedule")), [])

    def test_a_failed_pull_request_update_names_none(self):
        self.assertEqual(handoff.event_prs(ci_run("failure", path=gate.SIGNAL_PATH)), [])

    def test_a_comment_or_review_names_its_pull_request(self):
        self.assertEqual(handoff.event_prs({"issue": {"number": 9, "pull_request": {}}}), [9])
        self.assertEqual(handoff.event_prs({"issue": {"number": 9}}), [])
        self.assertEqual(handoff.event_prs({"pull_request": {"number": 11}, "review": {}}), [11])


class VerdictNameTests(unittest.TestCase):
    def test_a_bracket_that_names_no_reviewer_gives_way_to_the_role_line(self):
        body = f"ROLE: REVIEWER (kimi)\nCOMMIT: {HEAD}\nVERDICT: BLOCK (FAIL)"
        self.assertEqual(list(gate.parse_verdicts(body)), [("BLOCK", "kimi", HEAD)])

    def test_a_qualified_pass_or_one_under_another_name_is_not_the_role_lines(self):
        for bracket in ("pending CI", "conditional", "withdrawn", "nemotron"):
            body = f"ROLE: REVIEWER (kimi)\nCOMMIT: {HEAD}\nVERDICT: PASS ({bracket})"
            self.assertEqual(list(gate.parse_verdicts(body)), [("PASS", bracket, HEAD)], bracket)
            self.assertFalse(gate.counts_as_reviewer(gate.reviewer_key(bracket)), bracket)

    def test_a_bracket_that_names_a_reviewer_or_stands_alone_is_kept(self):
        for bracket in ("krick fable", "codex-astra", "kimi-4069-first"):
            body = f"ROLE: REVIEWER (opus)\nCOMMIT: {HEAD}\nVERDICT: PASS ({bracket})"
            self.assertEqual(list(gate.parse_verdicts(body)), [("PASS", bracket, HEAD)], bracket)
        self.assertEqual(list(gate.parse_verdicts(f"VERDICT: BLOCK (FAIL) {HEAD}")), [("BLOCK", "FAIL", HEAD)])


class WorkflowTests(unittest.TestCase):
    TEXT = (Path(__file__).resolve().parent.parent / ".github/workflows/pr-handoff.yml").read_text()

    def test_a_red_check_and_a_new_conflict_start_a_run(self):
        self.assertIn("workflows: [Approval PR update, ci]", self.TEXT)
        self.assertIn("github.event.workflow_run.name == 'ci' && github.event.workflow_run.conclusion == 'failure'",
                      self.TEXT)
        self.assertIn("  push:\n    branches: [main]\n", self.TEXT)
        self.assertIn("if: github.event_name == 'push'", self.TEXT)
        self.assertIn("run: python3 -I scripts/pr_handoff.py --conflicts --git-dir .", self.TEXT)

    def test_the_job_on_a_pull_request_head_keeps_the_name_auto_queue_ignores(self):
        self.assertIn("  handoff:\n    name: pr-handoff\n", self.TEXT)


if __name__ == "__main__":
    unittest.main()
