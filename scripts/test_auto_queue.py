#!/usr/bin/env python3
"""Tests for scripts/auto_queue.py. GitHub is a stand-in server on the loopback
interface that answers the REST and GraphQL calls the script makes, shaped as
GitHub's answers are; no token or network. The carry tests build small git
repositories."""
from __future__ import annotations

import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import approval_gate as gate  # noqa: E402
import auto_queue as aq  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPO = "ai-pipestream/turboembed"
HEAD = "a" * 40
OLD = "b" * 40
BASE = "d" * 40
READ_TOKEN = "read-token"
QUEUE_TOKEN = "queue-token"
GIT_ENV = dict(
    os.environ,
    GIT_AUTHOR_NAME="Test", GIT_AUTHOR_EMAIL="test@example.com",
    GIT_COMMITTER_NAME="Test", GIT_COMMITTER_EMAIL="test@example.com",
    GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
)


class StandIn(http.server.ThreadingHTTPServer):
    """Answers GET paths from `routes` (the path without its query) and the
    two GraphQL calls: the queue state of `queued` pull requests, and a
    queueing call, which it records."""

    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.reset()

    def reset(self):
        self.routes: dict[str, object] = {}
        self.queued: set[int] = set()
        self.calls: list[tuple[str, str, str, dict | None]] = []
        self.refuse: str = ""

    def enqueued(self) -> list[tuple[str, dict]]:
        return [(auth, body["variables"]) for method, _path, auth, body in self.calls
                if method == "POST" and "enqueuePullRequest" in body["query"]]


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.answer("GET", None)

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        self.answer("POST", json.loads(self.rfile.read(size) or b"{}"))

    def answer(self, method: str, body: dict | None):
        srv: StandIn = self.server  # type: ignore[assignment]
        srv.calls.append((method, self.path, self.headers.get("Authorization") or "", body))
        status, payload = 200, None
        if method == "POST" and self.path == "/graphql":
            query = body["query"]
            if "enqueuePullRequest" in query:
                if srv.refuse:
                    payload = {"data": None, "errors": [{"message": srv.refuse}]}
                else:
                    payload = {"data": {"enqueuePullRequest": {"mergeQueueEntry": {"position": 1}}}}
            else:
                n = body["variables"]["number"]
                entry = {"id": f"MQE_{n}"} if n in srv.queued else None
                payload = {"data": {"repository": {"pullRequest": {"mergeQueueEntry": entry}}}}
        else:
            path = self.path.split("?", 1)[0]
            if path in srv.routes:
                payload = srv.routes[path]
            else:
                status, payload = 404, {"message": "Not Found"}
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


SERVER: StandIn | None = None
SAVED: dict = {}


def setUpModule():
    global SERVER
    SERVER = StandIn()
    threading.Thread(target=SERVER.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{SERVER.server_address[1]}"
    SAVED.update(api=gate.API, repo=gate.REPO, env={k: os.environ.get(k) for k in (
        "GITHUB_TOKEN", "GH_TOKEN", "TURBO_QUEUE_TOKEN", "TURBO_QUEUE_HOLD", "GITHUB_STEP_SUMMARY",
        "GITHUB_EVENT_PATH", "GITHUB_EVENT_NAME",
    )})
    gate.API, gate.REPO = url, REPO
    for k in SAVED["env"]:
        os.environ.pop(k, None)
    os.environ["GITHUB_TOKEN"] = READ_TOKEN


def tearDownModule():
    SERVER.shutdown()
    SERVER.server_close()
    gate.API, gate.REPO = SAVED["api"], SAVED["repo"]
    for k, v in SAVED["env"].items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def comment(body: str, cid: int, at: str = "", assoc: str = "MEMBER", login: str = "krickert", edited: str = "") -> dict:
    at = at or f"2026-12-14T10:{cid:02d}:00Z"
    return {"id": cid, "body": body, "created_at": at, "updated_at": edited or at, "author_association": assoc,
            "user": {"login": login, "type": "User"}}


def verdict(name: str, cid: int, sha: str = HEAD, kind: str = "PASS") -> dict:
    return comment(f"ROLE: REVIEWER ({name})\nCOMMIT: {sha}\nVERDICT: {kind} ({name})", cid)


def device_run(device: str, cid: int, sha: str = HEAD, kind: str = "PASS", speed: bool = True, **kw) -> dict:
    lines = [f"DEVICE RUN: {kind} ({device})", f"COMMIT: {sha}"]
    if speed:
        lines.append("SPEED: ratios 0.998 to 1.012 against main, no slowdown")
    return comment("\n".join(lines) + "\n\nFull device suite on the device's machine.", cid, **kw)


def check_run(name: str, conclusion: str | None = "success", status: str = "completed", rid: int = 1) -> dict:
    return {"id": rid, "name": name, "status": status, "conclusion": conclusion,
            "started_at": f"2026-12-14T09:{rid:02d}:00Z", "app": {"slug": "github-actions"}}


def committed(sha: str) -> dict:
    return {"event": "committed", "sha": sha}


def queue_event(kind: str, login: str, at: str, user_type: str = "User") -> dict:
    return {"event": f"{kind}_merge_queue", "created_at": at, "actor": {"login": login, "type": user_type}}


def added(at: str, login: str = "krickert") -> dict:
    return queue_event("added_to", login, at)


def removed(at: str, login: str = "krickert", user_type: str = "User") -> dict:
    return queue_event("removed_from", login, at, user_type)


def dropped(at: str) -> dict:
    return removed(at, "github-merge-queue[bot]", "Bot")


GREEN = [check_run("check", rid=1), check_run("lint", rid=2), check_run("windows-lint", "skipped", rid=3)]


def serve_pr(n: int = 100, head: str = HEAD, files=("analysis/time/src/lib.rs",), comments=(), checks=None,
             commits=None, main: str = BASE, timeline=None, **fields) -> dict:
    """Routes for one pull request; `fields` override the pull request's own."""
    pr = {
        "number": n, "node_id": f"PR_node_{n}", "state": "open", "draft": False, "body": "ROLE: IMPLEMENTER (opus)",
        "base": {"ref": "main"}, "head": {"sha": head, "ref": "claude/work"}, "labels": [], "auto_merge": None,
        "mergeable_state": "clean", "changed_files": len(files), "commits": len(commits or [head]),
        "user": {"login": "krickert"},
    }
    pr.update(fields)
    commits = commits or [head]
    runs = GREEN if checks is None else checks
    routes = {
        f"/repos/{REPO}/pulls/{n}": pr,
        f"/repos/{REPO}/pulls/{n}/files": [{"filename": f} for f in files],
        f"/repos/{REPO}/pulls/{n}/commits": [
            {"sha": c, "author": {"login": "krickert"}, "commit": {"author": {"name": "Kristian Rickert", "email": "k@example.com"}}}
            for c in commits
        ],
        f"/repos/{REPO}/pulls/{n}/reviews": [],
        f"/repos/{REPO}/issues/{n}/comments": list(comments),
        f"/repos/{REPO}/commits/{head}/check-runs": {"total_count": len(runs), "check_runs": runs},
        f"/repos/{REPO}/commits/heads/main": {"sha": main},
        f"/repos/{REPO}/issues/{n}/timeline": [committed(c) for c in commits] if timeline is None else timeline,
    }
    SERVER.routes.update(routes)
    return pr


TWO_PASSES = [verdict("muse", 1), verdict("cursor", 2)]


class Base(unittest.TestCase):
    def setUp(self):
        SERVER.reset()
        self.devices = aq.load_devices()

    def evaluate(self, n: int = 100, git: gate.Git | None = None, hold: set[int] | None = None) -> dict:
        return aq.evaluate(n, git or gate.Git(), hold or set(), self.devices)

    def env(self, **values: str):
        for k, v in values.items():
            os.environ[k] = v
            self.addCleanup(os.environ.pop, k, None)

    def write_event(self, name: str, event: dict):
        fd, path = tempfile.mkstemp(prefix="auto-queue-event-", suffix=".json")
        with os.fdopen(fd, "w") as f:
            json.dump(event, f)
        self.addCleanup(os.remove, path)
        self.env(GITHUB_EVENT_PATH=path, GITHUB_EVENT_NAME=name)


class RuleTests(Base):
    def test_two_passes_and_a_green_check_queue_the_exact_head(self):
        serve_pr(comments=TWO_PASSES)
        self.env(TURBO_QUEUE_TOKEN=QUEUE_TOKEN)
        self.assertEqual(aq.run(["--pr", "100"]), 0)
        self.assertEqual(SERVER.enqueued(), [(f"Bearer {QUEUE_TOKEN}", {"id": "PR_node_100", "head": HEAD})])
        reads = [auth for method, _p, auth, body in SERVER.calls if not (body and "enqueuePullRequest" in body["query"])]
        self.assertEqual(set(reads), {f"Bearer {READ_TOKEN}"})

    def test_without_the_queue_token_nothing_is_queued(self):
        serve_pr(comments=TWO_PASSES)
        self.assertEqual(aq.run(["--pr", "100"]), 0)
        self.assertEqual(SERVER.enqueued(), [])
        self.env(TURBO_QUEUE_TOKEN=QUEUE_TOKEN)
        self.assertEqual(aq.run(["--pr", "100", "--dry-run"]), 0)
        self.assertEqual(SERVER.enqueued(), [])

    def test_one_pass_is_not_enough(self):
        serve_pr(comments=[verdict("muse", 1)])
        r = self.evaluate()
        self.assertFalse(r["ready"])
        self.assertIn("1 counted PASS", "; ".join(r["reasons"]))

    def test_argon_and_carbon_together_are_one_pass(self):
        serve_pr(comments=[verdict("argon", 1), verdict("carbon", 2)])
        r = self.evaluate()
        self.assertFalse(r["ready"], r)
        self.assertIn("1 counted PASS", "; ".join(r["reasons"]))
        serve_pr(comments=[verdict("argon", 1), verdict("carbon", 2), verdict("cursor", 3)])
        self.assertTrue(self.evaluate()["ready"])

    def test_an_open_block_keeps_it_out(self):
        serve_pr(comments=TWO_PASSES + [verdict("opus", 3, kind="BLOCK")])
        r = self.evaluate()
        self.assertFalse(r["ready"])
        self.assertIn("open BLOCK from opus", r["reasons"])

    def test_the_hold_label_and_the_hold_list_keep_it_out(self):
        serve_pr(comments=TWO_PASSES, labels=[{"name": "Queue:Hold"}])
        self.assertEqual(self.evaluate()["reasons"], ["labelled queue:hold"])
        serve_pr(comments=TWO_PASSES)
        self.assertEqual(self.evaluate(hold={7, 100})["reasons"], ["listed in TURBO_QUEUE_HOLD"])
        self.assertEqual(aq.hold_list("4877, 12 #99"), {4877, 12, 99})
        self.env(TURBO_QUEUE_TOKEN=QUEUE_TOKEN, TURBO_QUEUE_HOLD="100")
        aq.run(["--pr", "100"])
        self.assertEqual(SERVER.enqueued(), [])

    def test_drafts_other_bases_conflicts_and_auto_merge_stay_out(self):
        cases = {
            "draft": {"draft": True},
            "base is develop, not main": {"base": {"ref": "develop"}},
            "conflicts with main": {"mergeable_state": "dirty"},
            "auto-merge is already set": {"auto_merge": {"merge_method": "merge"}},
            "is closed": {"state": "closed"},
        }
        for why, fields in cases.items():
            with self.subTest(why=why):
                serve_pr(comments=TWO_PASSES, **fields)
                self.assertEqual(self.evaluate()["reasons"], [why])

    def test_check_must_have_passed(self):
        cases = {
            "no check run on the head yet": [check_run("lint")],
            "check is in_progress": [check_run("check", None, "in_progress")],
            "check is failure": [check_run("check", "failure")],
            "check is cancelled": [check_run("check", "cancelled")],
        }
        for why, runs in cases.items():
            with self.subTest(why=why):
                serve_pr(comments=TWO_PASSES, checks=runs)
                self.assertEqual(self.evaluate()["reasons"], [why])

    def test_the_latest_check_run_decides(self):
        serve_pr(comments=TWO_PASSES, checks=[check_run("check", "failure", rid=1), check_run("check", rid=2)])
        self.assertTrue(self.evaluate()["ready"])
        serve_pr(comments=TWO_PASSES, checks=[check_run("check", rid=1), check_run("check", "failure", rid=2)])
        self.assertEqual(self.evaluate()["reasons"], ["check is failure"])

    def test_any_other_failed_run_keeps_it_out_except_the_gate_and_this_job(self):
        serve_pr(comments=TWO_PASSES, checks=GREEN + [check_run("java-jni", "failure", rid=4)])
        self.assertEqual(self.evaluate()["reasons"], ["failed on the head: java-jni"])
        own = [check_run("approval-gate-evaluate", "failure", rid=4), check_run("auto-queue", "failure", rid=5)]
        serve_pr(comments=TWO_PASSES, checks=GREEN + own)
        self.assertTrue(self.evaluate()["ready"])
        serve_pr(comments=TWO_PASSES, checks=GREEN + [check_run("signal", None, "queued", rid=6)])
        self.assertTrue(self.evaluate()["ready"])

    def test_a_cancelled_run_gives_way_to_a_later_attempt_of_its_lane_that_passed(self):
        # No runner took the macOS build, so the workflow asked for it again
        # (scripts/ci-runner-abandoned.sh): the first attempt checked nothing.
        first = [check_run("macos-arm64", "cancelled", rid=4), check_run("macos-arm64-abandoned", rid=5)]
        serve_pr(comments=TWO_PASSES, checks=GREEN + first + [check_run("macos-arm64-retry", rid=6)])
        self.assertTrue(self.evaluate()["ready"])
        # Two attempts that no runner took, then one that built.
        second = [check_run("macos-arm64-retry", "cancelled", rid=6), check_run("macos-arm64-retry-abandoned", rid=7)]
        serve_pr(comments=TWO_PASSES, checks=GREEN + first + second + [check_run("macos-arm64-retry-2", rid=8)])
        self.assertTrue(self.evaluate()["ready"])

    def test_a_cancelled_run_stands_without_a_later_attempt_that_passed(self):
        cancelled = check_run("macos-arm64", "cancelled", rid=5)
        cases = {
            "no later attempt": ([], "macos-arm64"),
            "the later attempt was skipped, as after a run a runner took": (
                [check_run("macos-arm64-retry", "skipped", rid=6)], "macos-arm64"),
            "the later attempt failed": (
                [check_run("macos-arm64-retry", "failure", rid=6)], "macos-arm64, macos-arm64-retry"),
            "the later attempt was cancelled too": (
                [check_run("macos-arm64-retry", "cancelled", rid=6)], "macos-arm64, macos-arm64-retry"),
            "the later attempt is still running": (
                [check_run("macos-arm64-retry", None, "in_progress", rid=6)], "macos-arm64"),
            "the attempt that passed started first": ([check_run("macos-arm64-retry", rid=4)], "macos-arm64"),
            "another lane's attempt passed": ([check_run("windows-x86_64-retry", rid=6)], "macos-arm64"),
            "the lane's gate is no attempt": ([check_run("macos-arm64-check", rid=6)], "macos-arm64"),
            "another app's run is no attempt": (
                [dict(check_run("macos-arm64-retry", rid=6), app={"slug": "another-app"})], "macos-arm64"),
        }
        for what, (others, failed) in cases.items():
            with self.subTest(what=what):
                serve_pr(comments=TWO_PASSES, checks=GREEN + [cancelled] + others)
                self.assertEqual(self.evaluate()["reasons"], [f"failed on the head: {failed}"])
        # A run that failed keeps its result, whatever followed it.
        ran = [check_run("macos-arm64", "failure", rid=5), check_run("macos-arm64-retry", rid=6)]
        serve_pr(comments=TWO_PASSES, checks=GREEN + ran)
        self.assertEqual(self.evaluate()["reasons"], ["failed on the head: macos-arm64"])
        # `check` itself has to pass: no other run stands for it.
        again = [check_run("check", "cancelled", rid=1), check_run("check-retry", rid=2)]
        serve_pr(comments=TWO_PASSES, checks=again)
        self.assertEqual(self.evaluate()["reasons"], ["check is cancelled"])

    def test_the_queue_token_is_out_of_the_environment_while_a_run_reads(self):
        # The git processes a run starts get its environment; only the
        # queueing call needs the queue token.
        serve_pr(comments=TWO_PASSES)
        self.env(TURBO_QUEUE_TOKEN=QUEUE_TOKEN)
        seen, evaluate = [], aq.evaluate

        def reading(*args):
            seen.append(os.environ.get("TURBO_QUEUE_TOKEN"))
            return evaluate(*args)

        aq.evaluate = reading
        self.addCleanup(setattr, aq, "evaluate", evaluate)
        self.assertEqual(aq.run(["--pr", "100"]), 0)
        self.assertEqual(seen, [None])
        self.assertEqual(SERVER.enqueued(), [(f"Bearer {QUEUE_TOKEN}", {"id": "PR_node_100", "head": HEAD})])

    def test_a_queued_pull_request_is_not_queued_again(self):
        serve_pr(comments=TWO_PASSES)
        SERVER.queued.add(100)
        self.env(TURBO_QUEUE_TOKEN=QUEUE_TOKEN)
        aq.run(["--pr", "100"])
        self.assertEqual(SERVER.enqueued(), [])

    def test_a_refused_queueing_is_reported_as_undecided(self):
        serve_pr(comments=TWO_PASSES)
        SERVER.refuse = "Pull request is not in a mergeable state"
        self.env(TURBO_QUEUE_TOKEN=QUEUE_TOKEN)
        self.assertEqual(aq.run(["--pr", "100"]), 2)

    def test_an_unlisted_file_leaves_the_devices_unknown(self):
        serve_pr(comments=TWO_PASSES, changed_files=3001)
        self.assertIn("cannot tell which devices", self.evaluate()["reasons"][0])

    def test_an_unreadable_pull_request_fails_the_run(self):
        self.assertEqual(aq.run(["--pr", "404"]), 2)


class DeviceTests(Base):
    LZ = ("core/src/levelzero/lstm.rs",)

    def test_device_paths_name_the_devices(self):
        self.assertEqual(aq.needed_devices(["core/src/levelzero/lstm.rs", "docs/x.md"], self.devices), ["levelzero"])
        self.assertEqual(aq.needed_devices(["core/src/ze/common.rs"], self.devices), ["levelzero", "npu"])
        self.assertEqual(aq.needed_devices(["core/src/device/cuda_lstm.rs"], self.devices), ["cuda"])
        self.assertEqual(aq.needed_devices(["core/tests/hailo_host/x.rs", "bundle/hailo/a.py"], self.devices), ["hailo"])
        self.assertEqual(aq.needed_devices(["core/src/device/gliner.rs", "core/src/runtime.rs"], self.devices), [])

    def test_a_device_path_needs_a_device_run(self):
        serve_pr(files=self.LZ, comments=TWO_PASSES)
        r = self.evaluate()
        self.assertEqual((r["ready"], r["devices"]), (False, ["levelzero"]))
        self.assertEqual(r["reasons"], [f"no levelzero device run holds at {HEAD[:9]}"])
        serve_pr(files=self.LZ, comments=TWO_PASSES + [device_run("Level Zero", 3)])
        self.assertTrue(self.evaluate()["ready"])

    def test_a_renamed_device_file_counts_under_its_old_path(self):
        serve_pr(comments=TWO_PASSES)
        SERVER.routes[f"/repos/{REPO}/pulls/100/files"] = [
            {"filename": "core/src/gone.rs", "previous_filename": "core/src/npu/ir.rs"}]
        self.assertEqual(self.evaluate()["devices"], ["npu"])

    def test_each_device_needs_its_own_run(self):
        serve_pr(files=("core/src/ze/common.rs",), comments=TWO_PASSES + [device_run("levelzero", 3)])
        self.assertEqual(self.evaluate()["reasons"], [f"no npu device run holds at {HEAD[:9]}"])
        both = comment(f"DEVICE RUN: PASS (levelzero)\nDEVICE RUN: PASS (npu)\nCOMMIT: {HEAD}\nSPEED: unchanged", 3)
        serve_pr(files=("core/src/ze/common.rs",), comments=TWO_PASSES + [both])
        self.assertTrue(self.evaluate()["ready"])

    def test_a_pass_without_speed_does_not_count(self):
        serve_pr(files=self.LZ, comments=TWO_PASSES + [device_run("levelzero", 3, speed=False)])
        self.assertFalse(self.evaluate()["ready"])

    def test_the_latest_device_run_decides(self):
        late_fail = [device_run("levelzero", 3), device_run("levelzero", 4, kind="FAIL", speed=False)]
        serve_pr(files=self.LZ, comments=TWO_PASSES + late_fail)
        self.assertEqual(self.evaluate()["reasons"], [f"levelzero device run failed at {HEAD[:9]}"])
        late_pass = [device_run("levelzero", 3, kind="FAIL"), device_run("levelzero", 4)]
        serve_pr(files=self.LZ, comments=TWO_PASSES + late_pass)
        self.assertTrue(self.evaluate()["ready"])

    def test_a_report_edited_to_fail_after_a_newer_pass_keeps_it_out(self):
        reports = [
            device_run("cuda", 3, kind="FAIL", speed=False, at="2026-12-14T10:00:00Z", edited="2026-12-14T12:00:00Z"),
            device_run("cuda", 4, at="2026-12-14T11:00:00Z"),
        ]
        serve_pr(files=("core/cuda/kernels.cu",), comments=TWO_PASSES + reports)
        self.assertEqual(self.evaluate()["reasons"], [f"cuda device run failed at {HEAD[:9]}"])
        # The same FAIL posted as a new comment at the time of the edit.
        reports = [device_run("cuda", 3, at="2026-12-14T10:00:00Z"), device_run("cuda", 4, at="2026-12-14T11:00:00Z"),
                   device_run("cuda", 5, kind="FAIL", speed=False, at="2026-12-14T12:00:00Z")]
        serve_pr(files=("core/cuda/kernels.cu",), comments=TWO_PASSES + reports)
        self.assertEqual(self.evaluate()["reasons"], [f"cuda device run failed at {HEAD[:9]}"])

    def test_an_old_pass_edited_after_a_newer_fail_does_not_pass_it(self):
        reports = [
            device_run("cuda", 3, at="2026-12-14T10:00:00Z", edited="2026-12-14T12:00:00Z"),
            device_run("cuda", 4, kind="FAIL", speed=False, at="2026-12-14T11:00:00Z"),
        ]
        serve_pr(files=("core/cuda/kernels.cu",), comments=TWO_PASSES + reports)
        self.assertEqual(self.evaluate()["reasons"], [f"cuda device run failed at {HEAD[:9]}"])
        # A PASS posted after the FAIL still withdraws it.
        serve_pr(files=("core/cuda/kernels.cu",), comments=TWO_PASSES + reports + [
            device_run("cuda", 5, at="2026-12-14T13:00:00Z")])
        self.assertTrue(self.evaluate()["ready"])

    def test_a_device_run_on_another_head_or_from_outside_does_not_count(self):
        others = [
            device_run("levelzero", 3, sha=OLD),
            device_run("levelzero", 4, assoc="NONE", login="stranger"),
            comment(f"> DEVICE RUN: PASS (levelzero)\n> COMMIT: {HEAD}\n> SPEED: same", 5),
            comment(f"```\nDEVICE RUN: PASS (levelzero)\nCOMMIT: {HEAD}\nSPEED: same\n```", 6),
            device_run("cuda", 7),
        ]
        serve_pr(files=self.LZ, comments=TWO_PASSES + others)
        self.assertFalse(self.evaluate()["ready"])

    def test_a_device_run_may_name_its_commit_on_its_own_line(self):
        serve_pr(files=self.LZ, comments=TWO_PASSES + [comment(f"DEVICE RUN: PASS (levelzero) at `{HEAD}`\nSPEED: same", 3)])
        self.assertTrue(self.evaluate()["ready"])

    def test_device_runs_are_checked_before_the_approval(self):
        serve_pr(files=self.LZ, comments=[verdict("muse", 1)])
        r = self.evaluate()
        self.assertEqual(r["reasons"], [f"no levelzero device run holds at {HEAD[:9]}"])


class QueueHistoryTests(Base):
    def reason(self, timeline: list[dict], head: str = HEAD, comments=TWO_PASSES) -> list[str]:
        serve_pr(head=head, comments=comments, timeline=timeline, commits=[OLD, head])
        return self.evaluate()["reasons"]

    def test_taken_out_by_a_person_stays_out_at_the_same_head(self):
        timeline = [committed(HEAD), added("2026-12-23T08:48:46Z"), removed("2026-12-23T09:42:36Z")]
        self.assertEqual(self.reason(timeline), [
            "krickert took it out of the merge queue at 2026-12-23T09:42:36Z; out until the head moves or someone queues it again"])
        # Run after run, it is never queued again.
        for _ in range(4):
            self.env(TURBO_QUEUE_TOKEN=QUEUE_TOKEN)
            self.assertEqual(aq.run(["--pr", "100"]), 0)
        self.assertEqual(SERVER.enqueued(), [])

    def test_taken_out_by_a_person_comes_back_when_the_head_moves(self):
        timeline = [committed(OLD), added("2026-12-23T08:48:46Z"), removed("2026-12-23T09:42:36Z"), committed(HEAD)]
        self.assertEqual(self.reason(timeline), [])

    def test_taken_out_by_a_person_comes_back_when_someone_queues_it_again(self):
        timeline = [committed(HEAD), added("2026-12-23T08:48:46Z"), removed("2026-12-23T09:42:36Z"),
                    added("2026-12-23T17:14:03Z")]
        self.assertEqual(self.reason(timeline), [])

    def test_a_head_the_timeline_does_not_list_counts_as_not_moved(self):
        timeline = [added("2026-12-23T08:48:46Z"), removed("2026-12-23T09:42:36Z")]
        self.assertIn("took it out of the merge queue", self.reason(timeline)[0])

    def test_one_drop_by_the_merge_queue_gets_one_more_try(self):
        timeline = [committed(HEAD), added("2026-12-15T13:31:32Z"), dropped("2026-12-15T13:44:37Z")]
        self.assertEqual(self.reason(timeline), [])
        self.env(TURBO_QUEUE_TOKEN=QUEUE_TOKEN)
        aq.run(["--pr", "100"])
        self.assertEqual(len(SERVER.enqueued()), 1)

    def test_a_second_drop_at_the_same_head_keeps_it_out(self):
        timeline = [committed(HEAD), added("2026-12-15T13:31:32Z"), dropped("2026-12-15T13:44:37Z"),
                    added("2026-12-15T13:50:00Z"), dropped("2026-12-15T14:05:00Z")]
        self.assertEqual(self.reason(timeline), [
            "the merge queue dropped it 2 times at this head, last at 2026-12-15T14:05:00Z; "
            "out until the head moves or someone queues it"])

    def test_drops_before_the_head_moved_do_not_count(self):
        timeline = [committed(OLD), added("2026-12-15T13:31:32Z"), dropped("2026-12-15T13:44:37Z"),
                    committed(HEAD), added("2026-12-16T01:00:00Z"), dropped("2026-12-16T01:20:00Z")]
        self.assertEqual(self.reason(timeline), [])

    def test_a_removal_by_the_queued_review_workflow_leaves_it_to_the_block(self):
        timeline = [committed(HEAD), added("2026-12-15T13:31:32Z"),
                    removed("2026-12-15T13:40:00Z", "github-actions[bot]", "Bot")]
        block = TWO_PASSES + [verdict("opus", 3, kind="BLOCK")]
        self.assertIn("open BLOCK from opus", self.reason(timeline, comments=block))
        withdrawn = block + [verdict("opus", 4)]
        self.assertEqual(self.reason(timeline, comments=withdrawn), [])


class Repo:
    """main at `base`; the branch adds a Level Zero file (`first`); main then
    moves."""

    def __init__(self, test: unittest.TestCase):
        self.dir = tempfile.mkdtemp(prefix="auto-queue-")
        test.addCleanup(shutil.rmtree, self.dir, True)
        self.git("init", "-q", "-b", "main")
        self.write("src/lib.rs", "one\n")
        self.base = self.commit("base")
        self.git("checkout", "-q", "-b", "feature")
        self.write("core/src/levelzero/lstm.rs", "kernel\n")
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
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD")

    def merge_main(self) -> str:
        self.git("merge", "-q", "--no-ff", "--no-edit", "main")
        return self.git("rev-parse", "HEAD")


class CarryTests(Base):
    def serve(self, repo: Repo, head: str, commits: list[str], runs_at: str):
        comments = [verdict("muse", 1, sha=head), verdict("cursor", 2, sha=head), device_run("levelzero", 3, sha=runs_at)]
        serve_pr(head=head, files=("core/src/levelzero/lstm.rs",), comments=comments, commits=commits,
                 main=repo.git("rev-parse", "main"))

    def test_a_device_run_holds_across_a_clean_merge_of_main(self):
        repo = Repo(self)
        head = repo.merge_main()
        self.serve(repo, head, [repo.first, head], repo.first)
        self.assertTrue(self.evaluate(git=gate.Git(repo.dir))["ready"])
        # Without a clone nothing carries.
        self.assertFalse(self.evaluate(git=gate.Git())["ready"])

    def test_a_commit_that_changes_only_tests_needs_a_new_device_run(self):
        repo = Repo(self)
        repo.write("core/tests/levelzero_lstm.rs", "test\n")
        head = repo.commit("test only")
        self.serve(repo, head, [repo.first, head], repo.first)
        r = self.evaluate(git=gate.Git(repo.dir))
        self.assertEqual(r["reasons"], [f"no levelzero device run holds at {head[:9]}"])

    def test_a_merge_with_changes_of_its_own_needs_a_new_device_run(self):
        repo = Repo(self)
        repo.git("merge", "-q", "--no-ff", "--no-commit", "main")
        repo.write("core/src/levelzero/lstm.rs", "kernel changed in the merge\n")
        head = repo.commit("merge main with a change")
        self.serve(repo, head, [repo.first, head], repo.first)
        self.assertFalse(self.evaluate(git=gate.Git(repo.dir))["ready"])


class EventTests(Base):
    def test_a_comment_on_a_pull_request_names_it(self):
        self.assertEqual(aq.event_prs({"issue": {"number": 5, "pull_request": {"url": "x"}}}, "issue_comment"), [5])
        self.assertEqual(aq.event_prs({"issue": {"number": 5}}, "issue_comment"), [])

    def test_a_schedule_checks_every_open_pull_request_and_a_start_by_hand_one(self):
        self.assertIsNone(aq.event_prs({}, "schedule"))
        self.assertIsNone(aq.event_prs({"inputs": {"pr": ""}}, "workflow_dispatch"))
        self.assertEqual(aq.event_prs({"inputs": {"pr": "#42"}}, "workflow_dispatch"), [42])

    def test_a_completed_run_names_its_linked_pull_requests(self):
        run = {"conclusion": "success", "event": "pull_request", "path": ".github/workflows/ci.yml",
               "head_sha": HEAD, "pull_requests": [{"number": 9}, {"number": 3}]}
        self.assertEqual(aq.event_prs({"workflow_run": run}, "workflow_run"), [3, 9])
        for change in ({"conclusion": "failure"}, {"event": "issue_comment"}, {"event": "merge_group"}):
            self.assertEqual(aq.event_prs({"workflow_run": {**run, **change}}, "workflow_run"), [])

    def test_a_run_without_links_finds_the_open_pull_request_at_its_head(self):
        SERVER.routes[f"/repos/{REPO}/commits/{HEAD}/pulls"] = [
            {"number": 1, "state": "closed", "head": {"sha": HEAD}},
            {"number": 2, "state": "open", "head": {"sha": OLD}},
            {"number": 3, "state": "open", "head": {"sha": HEAD}},
        ]
        run = {"conclusion": "success", "event": "pull_request_review", "path": ".github/workflows/approval-gate.yml",
               "head_sha": HEAD, "pull_requests": []}
        self.assertEqual(aq.event_prs({"workflow_run": run}, "workflow_run"), [3])

    def test_a_pull_request_update_resolves_as_the_gate_resolves_it(self):
        source = {"id": 11, "owner": {"login": "ai-pipestream"}}
        event = {
            "action": "completed", "repository": {"full_name": REPO}, "workflow": {"path": gate.SIGNAL_PATH},
            "workflow_run": {"conclusion": "success", "event": "pull_request", "path": gate.SIGNAL_PATH,
                             "head_repository": source, "head_branch": "claude/work", "head_sha": HEAD,
                             "pull_requests": [{"number": 100, "head": {"sha": HEAD}}]},
        }
        SERVER.routes[f"/repos/{REPO}/pulls"] = [
            {"number": 100, "head": {"repo": {"id": 11}, "ref": "claude/work", "sha": HEAD}}]
        self.assertEqual(aq.event_prs(event, "workflow_run"), [100])
        SERVER.routes[f"/repos/{REPO}/pulls"] = [
            {"number": 100, "head": {"repo": {"id": 11}, "ref": "claude/work", "sha": OLD}}]
        self.assertEqual(aq.event_prs(event, "workflow_run"), [])

    def test_a_comment_event_queues_through_the_whole_run(self):
        serve_pr(comments=TWO_PASSES)
        self.write_event("issue_comment", {"issue": {"number": 100, "pull_request": {}}})
        self.env(TURBO_QUEUE_TOKEN=QUEUE_TOKEN)
        self.assertEqual(aq.run(["--event"]), 0)
        self.assertEqual(len(SERVER.enqueued()), 1)

    def test_a_sweep_skips_drafts_held_and_auto_merge_pull_requests_before_reading_them(self):
        SERVER.routes[f"/repos/{REPO}/pulls"] = [
            {"number": 4, "draft": True, "labels": []},
            {"number": 5, "draft": False, "labels": [{"name": "queue:hold"}]},
            {"number": 6, "draft": False, "labels": [], "auto_merge": {"merge_method": "merge"}},
            {"number": 8, "draft": False, "labels": []},
            {"number": 7, "draft": False, "labels": []},
        ]
        self.assertEqual(aq.open_prs(), [7, 8])


class WiringTests(unittest.TestCase):
    TEXT = (ROOT / ".github/workflows/auto-queue.yml").read_text()

    def test_the_workflow_takes_the_script_from_the_default_branch_only(self):
        refs = [line.strip() for line in self.TEXT.splitlines() if line.strip().startswith("ref:")]
        self.assertEqual(refs, ["ref: ${{ github.event.repository.default_branch }}"])
        uses = [line.split("uses:", 1)[1].split("#")[0].strip() for line in self.TEXT.splitlines() if "uses:" in line]
        self.assertEqual(len(uses), 1)
        self.assertRegex(uses[0], r"@[0-9a-f]{40}$")
        for trigger in ("pull_request_target:", "\n  pull_request:", "pull_request_review:", "merge_group:"):
            self.assertNotIn(trigger, self.TEXT)
        self.assertIn("workflows: [ci, approval-gate, Approval PR update]", self.TEXT)
        self.assertIn("run: python3 -I scripts/auto_queue.py --event --git-dir .", self.TEXT)

    def test_the_workflow_token_only_reads_and_the_queue_token_goes_to_one_step(self):
        perms = self.TEXT.split("\npermissions:\n", 1)[1].split("\n\n", 1)[0]
        self.assertNotIn("write", perms)
        self.assertEqual(self.TEXT.count("secrets."), 1)
        self.assertIn("TURBO_QUEUE_TOKEN: ${{ secrets.TURBO_QUEUE_TOKEN }}", self.TEXT)
        self.assertIn("persist-credentials: false", self.TEXT)

    def test_the_queue_token_comes_from_the_environment_that_only_main_may_use(self):
        """A workflow on any branch can read a repository secret. The branch
        rule itself is a setting of the environment, not of this file."""
        job = self.TEXT.split("\n  auto-queue:\n", 1)[1]
        self.assertIn("\n    environment:\n      name: merge-queue\n      deployment: false\n", job)
        named = re.compile(r"(?m)^\s*(?:environment|name):\s*['\"]?merge-queue(?:['\"]|\s|$)")
        for declaration in ["environment: merge-queue", "environment: \"merge-queue\"", "name: 'merge-queue'"]:
            self.assertIsNotNone(named.search(declaration), declaration)
        self.assertIsNone(named.search("# environment: merge-queue"))
        self.assertIsNone(named.search("environment: merge-queue-extra"))
        others = [p for p in (ROOT / ".github/workflows").glob("*")
                  if p.suffix in {".yml", ".yaml"} and p.name != "auto-queue.yml"]
        self.assertTrue(others)
        for path in others:
            with self.subTest(path=path.name):
                text = path.read_text()
                self.assertNotIn("TURBO_QUEUE_TOKEN", text)
                self.assertIsNone(named.search(text), path.name)

    def test_the_trusted_job_names_match_the_jobs(self):
        self.assertIn("    name: auto-queue\n", self.TEXT)
        gate_text = (ROOT / ".github/workflows/approval-gate.yml").read_text()
        self.assertIn("    name: approval-gate-evaluate\n", gate_text)
        handoff_text = (ROOT / ".github/workflows/pr-handoff.yml").read_text()
        self.assertIn("    name: pr-handoff\n", handoff_text)
        self.assertEqual(aq.OWN_JOBS, {"auto-queue", "approval-gate-evaluate", "pr-handoff"})

    def test_every_device_path_names_a_tracked_file(self):
        tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True, check=True)
        files = tracked.stdout.splitlines()
        for device, prefixes in aq.load_devices().items():
            for prefix in prefixes:
                with self.subTest(device=device, prefix=prefix):
                    self.assertTrue(any(f.startswith(prefix) for f in files), f"{prefix} matches no tracked file")

    def test_ci_runs_these_tests(self):
        # ci.yml's lint job runs them through its lane script (docs/ci-shortcuts.md).
        self.assertIn("run: scripts/lane-lint.sh", (ROOT / ".github/workflows/ci.yml").read_text())
        self.assertIn("-s scripts -p test_auto_queue.py", (ROOT / "scripts/lane-lint.sh").read_text())


if __name__ == "__main__":
    unittest.main()
