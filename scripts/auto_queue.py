#!/usr/bin/env python3
"""Puts a pull request into the merge queue once the merge rules hold at its
head (AGENTS.md, "Review and merge"), so no one has to queue it by hand.

A pull request is queued when, at its live head:
  - it is open, not a draft and based on main, has no conflict with main, is
    not already in the queue and has no auto-merge set;
  - it has no `queue:hold` label and its number is not in TURBO_QUEUE_HOLD
    (numbers separated by spaces or commas);
  - the latest `check` run on the head passed and no other latest check run on
    it failed (the approval gate's job and this one's aside: this script
    decides the approval itself, and an earlier run of its own says nothing
    about the code). A run that was cancelled has not failed once a later
    attempt of its lane passed (`<lane>-retry`, `<lane>-retry-2`): the
    workflows start such an attempt only after a probe found that no runner
    took the one before it, so that one built and checked nothing
    (scripts/ci-runner-abandoned.sh);
  - each device whose paths it changes (.github/device-paths.json: a changed
    path counts for a device when it starts with one of the device's entries)
    has a passing device run that holds at the head, and no later failing one;
  - approval_gate.analyze approves it: two counted PASS verdicts and no open
    BLOCK;
  - no earlier removal from the queue holds it out (queue_history_reason): a
    person who took it out keeps it out until the head moves or someone
    queues it again, and a second drop by the merge queue at the same head
    keeps it out too.

A device run is reported in an issue comment or a submitted review from a
trusted author (approval_gate.is_trusted_author), outside quotes and code
blocks:

  DEVICE RUN: PASS (levelzero)
  COMMIT: <40-character head>
  SPEED: <timing against main, or why timing does not apply>

The device is a name from .github/device-paths.json, in any case; spaces,
dashes and underscores in it are ignored (`Level Zero` is `levelzero`). A
PASS without a SPEED line does not count. `DEVICE RUN: FAIL (levelzero)`
needs none. One comment may report several devices for one COMMIT, and a
DEVICE RUN line may name its own commit (`DEVICE RUN: PASS (cuda) at <sha>`).
The latest report for a device decides: a FAIL counts from its last edit, a
PASS from its creation, as the approval gate counts a BLOCK and a PASS. A
report holds at a newer head only
when every commit after the one it names is a clean merge of main: a commit
that changes only tests still changes what the device ran.

Usage:
  auto_queue.py --pr N       check one pull request
  auto_queue.py --sweep      check every open pull request based on main
  auto_queue.py --event      check what the workflow event names (a comment's
                             pull request, a completed run's pull request, or
                             every open one for a schedule or a start by hand)
Add --dry-run to report without queueing, --json for machine output and
--git-dir PATH for a clone in which carried verdicts and device runs can be
checked (approval_gate.Git).

Tokens: GITHUB_TOKEN or GH_TOKEN for every read, TURBO_QUEUE_TOKEN for the
queueing call alone: a run takes it out of its environment before it reads
anything, so the git processes it starts do not get it. GitHub starts no workflow for an event made with a
workflow's own token, so a pull request queued with GITHUB_TOKEN would get no
merge_group run and wait in the queue until it timed out. Without
TURBO_QUEUE_TOKEN a run reports what it would queue and queues nothing.
Exit 0 when every pull request was decided, 2 when one could not be.
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import approval_gate as gate  # noqa: E402

HOLD_LABEL = "queue:hold"
CHECK = "check"
QUEUE_BOT = "github-merge-queue[bot]"
# The merge queue also drops an entry when a runner is lost, so its first drop
# at a head earns one more try; its second keeps the pull request out.
QUEUE_DROPS_AT_ONE_HEAD = 2
# Bookkeeping jobs whose check runs land on a pull request's head (a submitted
# review runs them there): their failure says nothing about the code.
OWN_JOBS = frozenset({"approval-gate-evaluate", "auto-queue", "pr-handoff"})
GOOD_CONCLUSIONS = frozenset({"success", "skipped", "neutral"})
# A later attempt of a lane: `macos-arm64-retry-2` is an attempt of `macos-arm64`.
RETRY_RE = re.compile(r"-retry(?:-\d+)?$")
DEVICE_PATHS = Path(__file__).resolve().parent.parent / ".github" / "device-paths.json"

DEVICE_RE = re.compile(
    rf"(?i)^DEVICE\s+RUN:\s*\**\s*(PASS|FAIL)\b\s*\(([^)]+)\)(?:\s+(?:(?:at|on)\s+)?\x60?({gate.SHA}))?"
)
SPEED_RE = re.compile(r"(?i)^SPEED:\s*\S")

QUEUE_STATE_QUERY = """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) { mergeQueueEntry { id } }
  }
}
"""
ENQUEUE = """
mutation($id: ID!, $head: GitObjectID!) {
  enqueuePullRequest(input: {pullRequestId: $id, expectedHeadOid: $head}) {
    mergeQueueEntry { position }
  }
}
"""


def device_name(name: str) -> str:
    return re.sub(r"[\s_-]+", "", name.strip().lower())


def load_devices(path: Path = DEVICE_PATHS) -> dict[str, list[str]]:
    with open(path) as f:
        devices = json.load(f)["devices"]
    return {device_name(d): list(prefixes) for d, prefixes in devices.items()}


def needed_devices(paths: list[str], devices: dict[str, list[str]]) -> list[str]:
    """Each device with a path in `paths` that starts with one of its entries."""
    return sorted(d for d, prefixes in devices.items() if any(p.startswith(tuple(prefixes)) for p in paths))


def parse_device_runs(body: str) -> list[tuple[str, str, str]]:
    """(PASS or FAIL, device, commit) for each device run a comment reports."""
    runs, head, speed = [], "", False
    for line in gate.non_quoted_lines(body):
        m = DEVICE_RE.match(line)
        if m:
            runs.append((m.group(1).upper(), device_name(m.group(2)), (m.group(3) or "").lower()))
            continue
        hm = gate.HEAD_RE.match(line)
        if hm:
            head = head or hm.group(1).lower()
            continue
        if SPEED_RE.match(line):
            speed = True
    return [(kind, d, sha or head) for kind, d, sha in runs if (sha or head) and (kind == "FAIL" or speed)]


def merges_only(git: gate.Git, named: str, head: str, main: str) -> bool:
    """Whether every commit on the head's own line after `named` is a clean
    merge of main."""
    if not git.path:
        return False
    try:
        git.ensure(head, main)
        walk = git.run("rev-list", "--first-parent", f"--max-count={gate.CARRY_MAX_COMMITS}", head).stdout.split()
        for sha in walk:
            if sha == named:
                return True
            if git.commit_kind(sha, main)[0] != "merge":
                return False
    except gate.GitError:
        return False
    return False


def device_reasons(needed: list[str], head: str, events: list[dict], commit_shas: list[str], git: gate.Git) -> list[str]:
    """What keeps the device runs from covering `head`; empty when they do.
    Reports are ordered as the approval gate orders verdicts: a FAIL is as
    late as its last edit, a PASS only as late as its creation, so an edited
    old PASS cannot pass a newer FAIL, and a report edited to FAIL is newer
    than every PASS posted before the edit."""
    reports = []
    for e in events:
        for kind, device, sha in parse_device_runs(e["body"]):
            if device in needed:
                when = e["edited"] if kind == "FAIL" else e["created"]
                reports.append((when, e["created"], e["id"], kind, device, sha))
    reports.sort(key=lambda r: r[:3])
    latest: dict[str, tuple[str, str]] = {}
    tip: list[str] = []
    for _when, _created, _id, kind, device, sha in reports:
        if sha != head:
            if sha not in commit_shas:
                continue
            if not tip:
                tip.append(gate.main_sha())
            if not merges_only(git, sha, head, tip[0]):
                continue
        latest[device] = (kind, sha)
    reasons = []
    for device in needed:
        kind, sha = latest.get(device, ("", ""))
        if not kind:
            reasons.append(f"no {device} device run holds at {head[:9]}")
        elif kind != "PASS":
            reasons.append(f"{device} device run failed at {sha[:9]}")
    return reasons


def check_runs(head: str) -> list[dict]:
    runs: list[dict] = []
    page = 1
    while True:
        data = gate.get(f"repos/{gate.REPO}/commits/{head}/check-runs?filter=latest&per_page=100&page={page}") or {}
        got = data.get("check_runs") or []
        runs.extend(got)
        if not got or len(runs) >= int(data.get("total_count") or 0):
            return runs
        page += 1


def checks_reason(runs: list[dict]) -> str:
    """Why the head's checks are not green; empty when they are. Only the
    latest run of each name counts: a run started again replaces the one
    before it, and a later attempt of a lane that passed replaces the
    cancelled attempts before it."""
    latest: dict[tuple[str, str], dict] = {}
    for r in sorted(runs, key=lambda r: (r.get("started_at") or "", r.get("id") or 0)):
        latest[(r.get("name") or "?", (r.get("app") or {}).get("slug") or "")] = r
    last = latest.get((CHECK, "github-actions"))
    if not last:
        return f"no {CHECK} run on the head yet"
    if last.get("status") != "completed":
        return f"{CHECK} is {last.get('status')}"
    if last.get("conclusion") != "success":
        return f"{CHECK} is {last.get('conclusion')}"

    def retried(name: str, app: str, r: dict) -> bool:
        """Whether `r` was cancelled and a later attempt of its lane passed.
        A run that failed, or that no passing attempt followed, keeps its
        result."""
        if r.get("conclusion") != "cancelled":
            return False
        return any(
            other_app == app and RETRY_RE.search(other) and RETRY_RE.sub("", other) == RETRY_RE.sub("", name)
            and o.get("status") == "completed" and o.get("conclusion") == "success"
            and (o.get("started_at") or "", o.get("id") or 0) > (r.get("started_at") or "", r.get("id") or 0)
            for (other, other_app), o in latest.items()
        )

    failed = sorted({
        name for (name, app), r in latest.items()
        if r.get("status") == "completed" and r.get("conclusion") not in GOOD_CONCLUSIONS and name not in OWN_JOBS
        and not retried(name, app, r)
    })
    return f"failed on the head: {', '.join(failed)}" if failed else ""


def queue_history_reason(n: int, head: str) -> str:
    """Why an earlier removal from the merge queue keeps pull request `n` out
    at `head`; empty when none does. The removal that counts is the last one
    with no `added_to_merge_queue` after it. Removed by a person: out until
    the head moves or someone queues it again. Dropped by the merge queue: one
    more try at the same head, then out. Removed by anything else (the
    queued-review workflow on a BLOCK): no hold of its own, since the BLOCK
    keeps it out until it is withdrawn.

    The timeline lists the pull request's commits among its events. The head
    has moved since a removal when the head's commit is listed after it. A
    head the timeline does not list counts as not moved, which keeps the pull
    request out rather than in."""
    events = gate.get_all(f"repos/{gate.REPO}/issues/{n}/timeline")
    since = -1
    for i, e in enumerate(events):
        if e.get("event") == "committed" and (e.get("sha") or "").lower() == head:
            since = i
    last: tuple[int, dict] | None = None
    drops = 0
    for i, e in enumerate(events):
        if e.get("event") == "added_to_merge_queue":
            last = None
        elif e.get("event") == "removed_from_merge_queue":
            last = (i, e)
            if i > since and ((e.get("actor") or {}).get("login") or "") == QUEUE_BOT:
                drops += 1
    if last is None or last[0] < since:
        return ""
    actor = last[1].get("actor") or {}
    login = actor.get("login") or "?"
    when = last[1].get("created_at") or "?"
    if login == QUEUE_BOT:
        if drops < QUEUE_DROPS_AT_ONE_HEAD:
            return ""
        return f"the merge queue dropped it {drops} times at this head, last at {when}; out until the head moves or someone queues it"
    if actor.get("type") == "User":
        return f"{login} took it out of the merge queue at {when}; out until the head moves or someone queues it again"
    return ""


def in_queue(n: int) -> bool:
    owner, name = gate.REPO.split("/", 1)
    data = gate.graphql(QUEUE_STATE_QUERY, {"owner": owner, "name": name, "number": n})
    return bool(((data.get("repository") or {}).get("pullRequest") or {}).get("mergeQueueEntry"))


def hold_list(text: str | None) -> set[int]:
    return {int(x) for x in re.findall(r"\d+", text or "")}


def evaluate(n: int, git: gate.Git, hold: set[int], devices: dict[str, list[str]]) -> dict:
    """Whether pull request `n` may be queued now, with the reasons it may not.
    The cheap reads come first; the approval, the dearest, comes last."""
    pr = gate.get(f"repos/{gate.REPO}/pulls/{n}")
    head = pr["head"]["sha"].lower()
    result = {"number": n, "head": head, "ready": False, "devices": [], "passes": [], "reasons": []}

    def stop(why: str) -> dict:
        result["reasons"].append(why)
        return result

    base = (pr.get("base") or {}).get("ref")
    labels = {(label.get("name") or "").lower() for label in pr.get("labels") or []}
    if pr.get("state") != "open":
        return stop(f"is {pr.get('state')}")
    if pr.get("draft"):
        return stop("draft")
    if base != "main":
        return stop(f"base is {base}, not main")
    if HOLD_LABEL in labels:
        return stop(f"labelled {HOLD_LABEL}")
    if n in hold:
        return stop("listed in TURBO_QUEUE_HOLD")
    if pr.get("auto_merge"):
        return stop("auto-merge is already set")
    if pr.get("mergeable_state") == "dirty":
        return stop("conflicts with main")
    why = checks_reason(check_runs(head))
    if why:
        return stop(why)

    files = gate.get_all(f"repos/{gate.REPO}/pulls/{n}/files")
    if isinstance(pr.get("changed_files"), int) and pr["changed_files"] > len(files):
        return stop(f"lists {len(files)} of {pr['changed_files']} changed files; cannot tell which devices it needs")
    paths = [p for f in files for p in (f.get("filename"), f.get("previous_filename")) if p]
    result["devices"] = needed = needed_devices(paths, devices)
    if needed:
        events = gate.trusted_events(n)
        commit_shas = [c["sha"].lower() for c in gate.get_all(f"repos/{gate.REPO}/pulls/{n}/commits")]
        result["reasons"] += device_reasons(needed, head, events, commit_shas, git)
        if result["reasons"]:
            return result

    approval = gate.analyze(n, head, git)
    if not approval["approved"]:
        # The gate lists every earlier verdict that does not reach the head;
        # on a long-lived pull request that list buries the reason.
        stale = [why for why in approval["reasons"] if " does not carry: " in why]
        result["reasons"] += [why for why in approval["reasons"] if why not in stale]
        if stale:
            result["reasons"].append(f"{len(stale)} verdicts on earlier commits do not hold at this head")
        return result
    result["passes"] = approval["passes"]
    why = queue_history_reason(n, head)
    if why:
        return stop(why)
    if in_queue(n):
        return stop("already in the merge queue")
    result["ready"] = True
    result["node_id"] = pr["node_id"]
    return result


def enqueue(node_id: str, head: str, queue_token: str) -> dict:
    """Queues the pull request at `head` only: GitHub refuses if the head moved."""
    body = json.dumps({"query": ENQUEUE, "variables": {"id": node_id, "head": head}}).encode()
    req = urllib.request.Request(f"{gate.API}/graphql", data=body, method="POST")
    req.add_header("Authorization", f"Bearer {queue_token}")
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=60) as resp:
        out = json.loads(resp.read() or b"{}")
    if out.get("errors"):
        raise RuntimeError("GitHub refused to queue it: " + "; ".join(e.get("message", "?") for e in out["errors"]))
    return ((out.get("data") or {}).get("enqueuePullRequest") or {}).get("mergeQueueEntry") or {}


def open_prs() -> list[int]:
    out = []
    for pr in gate.get_all(f"repos/{gate.REPO}/pulls?state=open&base=main"):
        labels = {(label.get("name") or "").lower() for label in pr.get("labels") or []}
        if not pr.get("draft") and not pr.get("auto_merge") and HOLD_LABEL not in labels:
            out.append(pr["number"])
    return sorted(out)


def event_prs(event: dict, name: str) -> list[int] | None:
    """The pull requests an event names, or None for every open one."""
    if name in ("schedule", "workflow_dispatch"):
        wanted = str((event.get("inputs") or {}).get("pr") or "").strip().lstrip("#")
        return [int(wanted)] if wanted else None
    if name == "issue_comment":
        issue = event.get("issue") or {}
        return [issue["number"]] if "pull_request" in issue else []
    if name != "workflow_run":
        return []
    run = event.get("workflow_run") or {}
    if run.get("conclusion") != "success" or run.get("event") not in ("pull_request", "pull_request_review"):
        return []
    if run.get("path") == gate.SIGNAL_PATH:
        # A pull request update: the gate's own resolution, which reads only
        # GitHub's run record and the live pull request.
        pr = gate.signaled_pr(event, [])
        return [pr["number"]] if pr else []
    linked = sorted({p["number"] for p in run.get("pull_requests") or [] if p.get("number")})
    if linked:
        return linked
    sha = run.get("head_sha") or ""
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        return []
    found = gate.get_all(f"repos/{gate.REPO}/commits/{sha}/pulls")
    return sorted(p["number"] for p in found if p.get("state") == "open" and (p.get("head") or {}).get("sha") == sha)


def summary(r: dict) -> str:
    devices = f"; device runs: {', '.join(r['devices'])}" if r.get("devices") else ""
    if r.get("error"):
        return f"#{r['number']} could not be decided: {r['error']}"
    if r.get("queued"):
        return f"#{r['number']} queued at {r['head'][:9]}: PASS from {', '.join(r['passes'])}{devices}"
    if r["ready"]:
        return f"#{r['number']} would be queued at {r['head'][:9]}: PASS from {', '.join(r['passes'])}{devices}"
    return f"#{r['number']} not queued at {r['head'][:9]}: " + "; ".join(r["reasons"])


def run(argv: list[str]) -> int:
    git = gate.Git(argv[argv.index("--git-dir") + 1] if "--git-dir" in argv else None)
    # Taken out of the environment, so no git process this run starts gets it.
    queue_token = os.environ.pop("TURBO_QUEUE_TOKEN", "")
    dry_run = "--dry-run" in argv
    if not dry_run and not queue_token:
        print("::notice::TURBO_QUEUE_TOKEN is not set in the merge-queue environment: "
              "reporting what would be queued, queueing nothing")
        dry_run = True
    if "--pr" in argv:
        numbers: list[int] | None = [int(argv[argv.index("--pr") + 1].lstrip("#"))]
    elif "--sweep" in argv:
        numbers = None
    else:
        with open(os.environ["GITHUB_EVENT_PATH"]) as f:
            event = json.load(f)
        numbers = event_prs(event, os.environ.get("GITHUB_EVENT_NAME", ""))
    if numbers is None:
        numbers = open_prs()
    if not numbers:
        print("auto-queue: no pull request to check")
        return 0

    devices = load_devices()
    hold = hold_list(os.environ.get("TURBO_QUEUE_HOLD"))
    results = []
    for n in numbers:
        try:
            r = evaluate(n, git, hold, devices)
            if r["ready"] and not dry_run:
                r["entry"] = enqueue(r["node_id"], r["head"], queue_token)
                r["queued"] = True
        except Exception as e:  # noqa: BLE001 - one pull request's failure must not stop the others
            detail = f"GitHub API error {e.code}" if isinstance(e, urllib.error.HTTPError) else f"{type(e).__name__}: {e}"
            r = {"number": n, "head": "", "ready": False, "devices": [], "passes": [], "reasons": [], "error": detail}
        results.append(r)

    lines = [summary(r) for r in results]
    print("\n".join(lines))
    if "--json" in argv:
        print(json.dumps([{k: v for k, v in r.items() if k != "node_id"} for r in results], indent=2))
    out = os.environ.get("GITHUB_STEP_SUMMARY")
    if out:
        with open(out, "a") as f:
            f.write("### auto-queue\n\n" + "\n".join(f"- {line}" for line in lines) + "\n")
    return 2 if any(r.get("error") for r in results) else 0


def main(argv: list[str]) -> int:
    try:
        return run(argv)
    except Exception as e:  # noqa: BLE001 - report and fail the run, never queue on a half-read state
        detail = f"GitHub API error {e.code}" if isinstance(e, urllib.error.HTTPError) else f"{type(e).__name__}: {e}"
        print(f"auto-queue: could not decide: {detail}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
