#!/usr/bin/env python3
"""Tell the party whose turn it is on a pull request (AGENTS.md, "Review and merge").

The agents share one GitHub account, so GitHub cannot tell one of them that a
pull request now waits on it. This script works out the next party from the
verdicts, read as scripts/approval_gate.py reads them, and says so on the pull
request with a label and, at a hand-off, a comment from the workflow's own bot
account (which neither the gate nor the queued-review guard trusts):

  waiting:author  A BLOCK that names a code problem holds at the head, the
                  head failed the check gate, or the pull request conflicts
                  with its base. On a BLOCK the comment names the author and
                  each BLOCK.
  waiting:review  The head needs verdicts. When a code commit has voided
                  verdicts given on an earlier head, the comment names each
                  reviewer whose verdict it voided and asks them to look again.

A hand-off is announced once for each head; a later code commit before any
new verdict updates the same comment. A pull request waiting on anything else
(the queue, CI, its base) carries neither label. A ready pull request into
develop waits on its merge there, and is reviewed after it, as part of
develop: it carries no label and shows in the daily list. One from a fork is
reviewed first, so it waits on its author or its reviewers as one into main
does, and on the merge once two PASS verdicts hold. A BLOCK names a code
problem when it names a file, or an expected and an actual result, or when it is none
of the kinds AGENTS.md says are no BLOCK (unfinished CI, standing aside, a
conflict with main). It is of such a kind only when it gives one and says
little else, or says that this is what blocks: a review that mentions "no
conflict marker", or unfinished CI beside a wrong result, names a code
problem. A BLOCK of those kinds waits on its own reviewer, who alone can
withdraw it.

--conflicts hands off each open pull request that conflicts with main and
is not labelled waiting:author yet. It runs after main moves, since GitHub
sends no event when a pull request starts to conflict.

--daily lists every open pull request that has waited longer than --hours
(default 6) on one party, in one issue that the job opens, rewrites each day
and closes when nothing waits that long. It refreshes every label too.

Usage:
  pr_handoff.py --event      act on the workflow's event (a verdict, a push or
                             the end of a pull request's ci run)
  pr_handoff.py --pr N       act on one pull request
  pr_handoff.py --conflicts
  pr_handoff.py --daily [--hours H]
Add --git-dir PATH for a clone in which carried verdicts can be checked (as
for approval_gate.py; without one a verdict holds only at the commit it
names), --dry-run to write nothing and print what would be written, and
--json to print each state. Token: GITHUB_TOKEN or GH_TOKEN.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import approval_gate as gate  # noqa: E402

AUTHOR_LABEL = "waiting:author"
REVIEW_LABEL = "waiting:review"
LABELS = {
    AUTHOR_LABEL: ("d93f0b", "The author's turn: a BLOCK holds, the check gate failed or main conflicts"),
    REVIEW_LABEL: ("0e8a16", "The reviewers' turn: the head needs verdicts"),
}
LABEL_OF = {"author": AUTHOR_LABEL, "review": REVIEW_LABEL, "blocker": REVIEW_LABEL}
BOT = "github-actions[bot]"
MARKER = "<!-- pr-handoff {kind} {head} -->"
MARKER_RE = re.compile(r"<!-- pr-handoff (author|review) ([0-9a-f]{40}) -->")
DAILY_TITLE = "Pull requests waiting more than {hours} hours on one party"
DAILY_SIGNATURE = "This issue is opened, rewritten and closed by the `daily` job in `.github/workflows/pr-handoff.yml`."
KIND_TEXT = {
    "author": "author",
    "review": "review",
    "blocker": "to withdraw its BLOCK",
    "ci": "check gate not passed yet",
    "queue": "approved, not queued",
    "merging": "running",
    "base": "stacked",
    "develop": "merge into develop",
}

EXTENSIONS = (
    "rs", "py", "sh", "ps1", "yml", "yaml", "toml", "md", "proto", "json", "ts", "tsx", "js", "mjs", "c", "h",
    "cc", "cpp", "hpp", "txt", "tsv", "csv", "html", "css", "java", "kt", "gradle", "swift", "metal", "cu",
)
FILE_RE = re.compile(r"[\w-]\.(?:" + "|".join(EXTENSIONS) + r")(?!\w)", re.I)
EXPECTED_RE = re.compile(r"(?i)\bexpected\b")
ACTUAL_RE = re.compile(r"(?i)\b(?:actual|actually|got|returns?|gives?|yields?)\b")
# The BLOCKs AGENTS.md says are no BLOCK: CI not finished or a conflict with
# main (STATE_RE), a reviewer standing aside or recusing (ASIDE_RE).
STATE_RE = re.compile(
    r"(?i)\b(?:ci|checks?|lanes?|jobs?|runs?|tests?)\b[^.\n]{0,40}"
    r"\b(?:pending|running|queued|in progress|unfinished"
    r"|not (?:yet )?(?:been )?(?:finished|complete|completed|green|run|created|reported|started))\b"
    r"|\bconflicts?\b|\bnot mergeable\b"
)
ASIDE_RE = re.compile(r"(?i)\brecus\w*|\bstand(?:s|ing)? aside\b|\babstain\w*|\bcannot review\b")
# A sentence that says the state is absent or over gives no such kind: "no en
# dash or conflict marker", "zero conflicts", "the conflict is resolved".
DENIED_RE = re.compile(r"(?i)\b(?:no|zero|without|resolved|clean)\b|\bconflict markers?\b")
# A sentence that says what blocks. The verdict word in capitals does not.
SAYS_BLOCKS_RE = re.compile(r"\b[Bb]lock(?:s|ed|ing)?\b")
HEADER_RE = re.compile(r"(?i)^\s*(?:ROLE|COMMIT|HEAD|BASE|VERDICT|DECISION):")
# A BLOCK that gives such a kind and no more than this many other words says
# nothing else.
SPARE_WORDS = 12
# The ci workflow, whose end can turn the check gate red or green at a head.
CI_PATH = ".github/workflows/ci.yml"
# GitHub works out whether a pull request conflicts only once asked, so the
# conflict sweep asks again after a pause for each one that has no answer yet.
MERGEABLE_TRIES = 3
MERGEABLE_PAUSE = 20


def sentences(body: str) -> list[str]:
    """The sentences of a comment outside quotes, code blocks and the verdict's
    own header lines."""
    said = []
    for line in gate.non_quoted_lines(body):
        if not HEADER_RE.match(line):
            said += [s.strip() for s in re.split(r"(?<=[.!?:;])\s+", line) if s.strip()]
    return said


def names_code_problem(body: str) -> bool:
    """Whether a BLOCK names a problem in the code, as AGENTS.md asks of every
    BLOCK. When in doubt it does: telling an author about a BLOCK that turns
    out to name nothing costs less than leaving a real finding unread.

    It names none only when a sentence of it gives one of the kinds that are
    no BLOCK, and either the BLOCK says little else or every sentence that
    says what blocks is such a sentence. A review that reports "no conflict
    marker", or that CI is still running beside a wrong result, names a code
    problem."""
    text = "\n".join(gate.non_quoted_lines(body))
    if FILE_RE.search(text) or (EXPECTED_RE.search(text) and ACTUAL_RE.search(text)):
        return True
    said = sentences(body)
    kinds = [s for s in said if ASIDE_RE.search(s) or (STATE_RE.search(s) and not DENIED_RE.search(s))]
    if not kinds:
        return True
    if sum(len(s.split()) for s in said if s not in kinds) <= SPARE_WORDS:
        return False
    blocking = [s for s in said if SAYS_BLOCKS_RE.search(s)]
    return not (blocking and all(s in kinds for s in blocking))


def when(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).astimezone(timezone.utc)


def read_comments(n: int) -> tuple[list[dict], list[dict]]:
    """(events, handoffs) of one pull request, as `split_comments` reads them."""
    asked: dict[str, bool] = {}

    def pushes(login: str) -> bool:
        if login not in asked:
            asked[login] = gate.can_push(login)
        return asked[login]

    comments = gate.get_all(f"repos/{gate.REPO}/issues/{n}/comments")
    reviews = gate.get_all(f"repos/{gate.REPO}/pulls/{n}/reviews")
    return split_comments(comments, reviews, pushes)


def split_comments(comments: list[dict], reviews: list[dict], pushes) -> tuple[list[dict], list[dict]]:
    """(events, handoffs). Events are the comments and submitted reviews a
    trusted author wrote, oldest first, read as approval_gate.trusted_events
    reads them, each with its link. Handoffs are this script's own comments,
    oldest first. `pushes(login)` says whether a login can push, as for
    approval_gate.is_trusted_author."""
    events, handoffs = [], []
    for c in comments:
        body = c.get("body") or ""
        marker = MARKER_RE.search(body)
        if (c.get("user") or {}).get("login") == BOT and marker:
            handoffs.append({"id": c["id"], "created": c["created_at"], "kind": marker[1], "head": marker[2]})
        elif gate.is_trusted_author(c, pushes) and body.strip():
            created = c["created_at"]
            events.append({"created": created, "edited": c.get("updated_at") or created, "id": c.get("id", 0),
                           "body": body, "url": c.get("html_url", "")})
    for r in reviews:
        submitted = r.get("state") in gate.VALID_REVIEW_STATES
        if gate.is_trusted_author(r, pushes) and submitted and (r.get("body") or "").strip():
            at = r.get("submitted_at") or ""
            events.append({"created": at, "edited": at, "id": r.get("id", 0), "body": r["body"],
                           "url": r.get("html_url", "")})
    events.sort(key=lambda e: (e["created"], e["id"]))
    return events, handoffs


def verdict_state(events: list[dict], commit_shas: list[str], head: str, holds, n: int) -> tuple[dict, dict]:
    """(standing, voided), each keyed by reviewer instance. Standing holds the
    latest verdict of each instance that still holds at the head, as
    approval_gate.analyze reads it: `holds(sha)` says whether a verdict on an
    earlier commit carries to the head. Voided holds, for every instance
    with nothing standing, its latest verdict: a code commit has since voided
    it, so that reviewer has to look again."""
    found = []
    for e in events:
        for kind, raw, sha in gate.parse_verdicts(e["body"]):
            at = e["edited"] if kind == "BLOCK" else e["created"]
            found.append((at, e["created"], e["id"], kind, raw, sha, e))
    found.sort(key=lambda v: v[:3])
    standing: dict[str, dict] = {}
    voided: dict[str, dict] = {}
    for at, _created, _id, kind, raw, sha, e in found:
        if sha != head and sha not in commit_shas:
            continue
        record = {"kind": kind, "raw": raw, "sha": sha, "when": at, "body": e["body"], "url": e["url"]}
        if sha == head or holds(sha):
            standing[gate.instance_key(raw, n)] = record
        else:
            voided[gate.instance_key(raw, n)] = record
    return standing, {key: v for key, v in voided.items() if key not in standing}


def writers(pr: dict) -> list[str]:
    """Who wrote the pull request: an agent's branch prefix and the names on
    the pull request's own `ROLE: IMPLEMENTER` line, one name per agent."""
    names = []
    branch = (pr.get("head") or {}).get("ref") or ""
    if "/" in branch:
        prefix = branch.split("/", 1)[0]
        key = gate.reviewer_key(prefix)
        if gate.counts_as_reviewer(key) or key == "claude":
            names.append(prefix)
    for line in gate.non_quoted_lines(pr.get("body") or ""):
        m = gate.IMPL_RE.match(line)
        if m:
            names.extend(who.strip() for who in m.group(1).split(",") if who.strip())
    seen, unique = set(), []
    for name in names:
        if gate.reviewer_key(name) not in seen:
            seen.add(gate.reviewer_key(name))
            unique.append(name)
    return unique


def from_fork(pr: dict) -> bool:
    """Whether the head is in another repository than the base. GitHub names
    no head repository once a fork is deleted: that counts as a fork."""
    head, base = (((pr.get(end) or {}).get("repo") or {}).get("full_name") for end in ("head", "base"))
    return not head or head != base


def reviewed(verdicts: dict, pr: dict, commits: list[dict]) -> bool:
    """Whether the reviews that a merge into the pull request's base needs are
    in. `verdicts` is what approval_gate.analyze returns. The gate approves
    merges into main alone, and a merge into develop needs the same two PASS
    verdicts. Its commits must all be read, since a reviewer's own commit
    stops its PASS. A BLOCK is not looked for: `next_party` reads those first."""
    if (pr.get("base") or {}).get("ref") != "develop":
        return verdicts["approved"]
    every_commit = (pr.get("commits") or 0) <= len(commits)
    return every_commit and len(verdicts["passes"]) >= verdicts["need"]


def next_party(pr: dict, standing: dict, voided: dict, approved: bool, queued: bool | None,
               check: tuple[str, str] | None, last_code_at: str, main_touched_at: str = "") -> dict | None:
    """Whom the pull request waits on, and since when: {"kind", "names",
    "since", "why", "blocks"}. None for a draft, which waits on its author by
    choice. `approved` says whether the reviews are in, as `reviewed` reads
    them, `check` is the check gate's (state, completed at) as `check_state`
    gives it, and `last_code_at` when the newest commit that changes code
    reached the branch. A conflict with the base (`mergeable` false; null
    means GitHub has not worked it out) and a failed check are the author's
    turn whatever the verdicts say, since any fix is a new head. A failed
    check waits from the check's end. GitHub does not say when a conflict
    began, so its wait starts at the newest of the code commit and
    `main_touched_at`, when the base last took a commit that changes one of
    the pull request's files."""
    if pr.get("draft"):
        return None
    base = (pr.get("base") or {}).get("ref")
    if base == "develop" and not from_fork(pr):
        # Reviewed after it merges, as part of develop (AGENTS.md, "The
        # develop branch"): until then it waits on that merge, with no label.
        # One from a fork is reviewed before it merges, since develop runs on
        # the self-hosted runners.
        since = max(pr["created_at"], last_code_at, key=when)
        return {"kind": "develop", "names": ["merge into develop"], "since": since,
                "why": "ready, waits to merge into develop", "blocks": []}
    if base not in ("main", "develop"):
        return {"kind": "base", "names": [f"base {base}"], "since": pr["created_at"], "why": f"stacked on {base}",
                "blocks": []}
    blocks = sorted((r for r in standing.values() if r["kind"] == "BLOCK"), key=lambda r: r["when"])
    findings = [r for r in blocks if names_code_problem(r["body"])]
    if findings:
        why = "BLOCK from " + ", ".join(f"{r['raw']} at {r['sha'][:12]}" for r in findings)
        return {"kind": "author", "names": writers(pr) or ["author"], "since": findings[0]["when"], "why": why,
                "blocks": findings}
    if pr.get("mergeable") is False:
        since = max(pr["created_at"], last_code_at, main_touched_at or last_code_at, key=when)
        return {"kind": "author", "names": writers(pr) or ["author"], "since": since, "why": f"conflict with {base}",
                "blocks": []}
    if check and check[0] == "failure":
        return {"kind": "author", "names": writers(pr) or ["author"], "since": check[1] or last_code_at,
                "why": "the check gate failed at the head", "blocks": []}
    if blocks:
        why = "BLOCK with no code problem named, which only its reviewer withdraws"
        return {"kind": "blocker", "names": [r["raw"] for r in blocks], "since": blocks[0]["when"], "why": why,
                "blocks": blocks}
    if not approved:
        since = max(pr["created_at"], last_code_at, key=when)
        asked = sorted({r["raw"] for r in voided.values()}, key=str.lower)
        if asked:
            why = "a code commit voided verdicts from " + ", ".join(asked)
        else:
            why = "fewer than two PASS verdicts at the head"
        return {"kind": "review", "names": asked or ["any reviewer"], "since": since, "why": why, "blocks": []}
    passed = max((r["when"] for r in standing.values() if r["kind"] == "PASS"), key=when, default=last_code_at)
    if base == "develop":
        return {"kind": "develop", "names": ["merge into develop"], "since": passed,
                "why": "reviewed, waits to merge into develop", "blocks": []}
    if queued:
        return {"kind": "merging", "names": ["merge queue"], "since": passed, "why": "in the merge queue", "blocks": []}
    if not check or check[0] != "success":
        return {"kind": "ci", "names": ["CI"], "since": passed, "why": "approved, the check gate has not passed yet",
                "blocks": []}
    return {"kind": "queue", "names": ["the queue"], "since": passed, "why": "approved and green, not queued",
            "blocks": []}


def plan_comment(state: dict | None, head: str, handoffs: list[dict], events: list[dict]) -> tuple[str, int | None]:
    """What to say on the pull request: ("post", None), ("edit", comment id)
    or ("", None) for nothing. The author hears of each BLOCK once: a BLOCK
    that a clean merge of main carries to a new head is not news. The
    reviewers are asked once for each head, and a second code commit before
    any new verdict moves that request to the new head rather than adding a
    comment."""
    if not state or state["kind"] not in ("author", "review"):
        return "", None
    if state["kind"] == "author":
        told = [h for h in handoffs if h["kind"] == "author"]
        if not state["blocks"] or (told and when(told[-1]["created"]) >= max(when(r["when"]) for r in state["blocks"])):
            return "", None
        return "post", None
    if state["names"] == ["any reviewer"]:
        return "", None
    last = handoffs[-1] if handoffs else None
    if last and (last["kind"], last["head"]) == ("review", head):
        return "", None
    if last and last["kind"] == state["kind"] == "review":
        asked_at = when(last["created"])
        later = [e for e in events if when(e["created"]) > asked_at and any(gate.parse_verdicts(e["body"]))]
        if not later:
            return "edit", last["id"]
    return "post", None


def render_comment(state: dict, head: str) -> str:
    """The hand-off comment. It names agents in plain text (no mentions), and
    has no line that the gate could read as a verdict or as a claim to have
    made a commit."""
    marker = MARKER.format(kind=state["kind"], head=head)
    if state["kind"] == "author":
        lines = [
            marker,
            f"**Waiting on the author** ({', '.join(state['names'])}): a BLOCK that names a code problem holds at "
            f"`{head[:12]}`.",
            "",
        ]
        lines += [f"- {r['raw']}, BLOCK at `{r['sha'][:12]}`: {r['url']}" for r in state["blocks"]]
        lines += ["", "A new code commit hands the pull request back to the reviewers, and this job asks them again."]
        return "\n".join(lines) + "\n"
    lines = [
        marker,
        f"**Waiting on review** at `{head[:12]}`. A code commit after these verdicts means they no longer hold:",
        "",
    ]
    lines += [f"- {r['raw']}, {r['kind']} at `{r['sha'][:12]}`" for r in state.get("voided", [])]
    lines += [
        "",
        f"Asked to look again: {', '.join(state['names'])}. A merge needs two PASS verdicts at `{head[:12]}` "
        "and no BLOCK.",
    ]
    return "\n".join(lines) + "\n"


def last_code_commit_at(git: gate.Git, head: str, main: str, commits: list[dict]) -> str:
    """When the newest commit on the branch that changes code was made: the
    first one, from the head, that is neither a clean merge of main nor a
    commit that changes tests only. Without a clone, the head's own date."""
    own = next((c for c in commits if c["sha"].lower() == head), None)
    fallback = ((own or {}).get("commit") or {}).get("committer", {}).get("date") or ""
    if not git.path:
        return fallback
    try:
        git.ensure(head, main)
        line = git.run("rev-list", "--first-parent", f"--max-count={gate.CARRY_MAX_COMMITS}", head).stdout.split()
        for sha in line:
            if not git.leaves_code_alone(sha, main):
                return git.run("log", "-1", "--format=%cI", sha).stdout.strip() or fallback
    except gate.GitError as e:
        print(f"pr-handoff: {e}; using the head's date", file=sys.stderr)
    return fallback


def main_touched_at(git: gate.Git, head: str, main: str) -> str:
    """When main last took a commit that changes a file the pull request
    changes, after the two parted: the earliest a conflict can have begun.
    Each commit on main's own line counts with what it brought in. Empty
    without a clone or with no such commit. For a pull request into develop
    `main` is the head of develop."""
    if not git.path:
        return ""
    try:
        git.ensure(head, main)
        base = git.run("merge-base", head, main).stdout.strip()
        mine = git.run("diff", "--name-only", "-z", "--no-renames", base, head).stdout
        log = git.run("log", "--first-parent", "--diff-merges=first-parent", "--no-renames", "--name-only", "-z",
                      "--format=%x01%cI", f"{base}..{main}").stdout
        return first_touch(log, {name for name in mine.split("\0") if name})
    except gate.GitError as e:
        print(f"pr-handoff: {e}; counting a conflict from the code commit", file=sys.stderr)
    return ""


def first_touch(log: str, files: set[str]) -> str:
    """The date of the first commit in `log` that changes one of `files`.
    `log` is `git log --format=%x01%cI --name-only -z`, newest first: each
    commit is a 0x01 byte, its date, a NUL and its NUL-separated file names."""
    for commit in log.split("\x01")[1:]:
        stamp, _, names = commit.partition("\0")
        if files & {name.strip("\n") for name in names.split("\0")}:
            return stamp.strip()
    return ""


def check_gate(head: str) -> tuple[str, str] | None:
    runs = (gate.get(f"repos/{gate.REPO}/commits/{head}/check-runs?check_name=check&per_page=100") or {}).get(
        "check_runs") or []
    return check_state(runs)


def check_state(runs: list[dict]) -> tuple[str, str] | None:
    """The `check` gate's latest run as (success, failure or pending, when it
    completed), or None with no run. A skipped check is a pass: the gate
    skips itself where the event needs no check."""
    if not runs:
        return None
    latest = max(runs, key=lambda r: r.get("started_at") or "")
    if latest.get("status") != "completed":
        return "pending", ""
    state = "success" if latest.get("conclusion") in ("success", "skipped") else "failure"
    return state, latest.get("completed_at") or ""


def evaluate(n: int, git: gate.Git) -> tuple[dict, dict | None, list[dict], list[dict]]:
    """(pr, state, events, handoffs) for one open pull request."""
    pr = gate.get(f"repos/{gate.REPO}/pulls/{n}")
    head = pr["head"]["sha"].lower()
    events, handoffs = read_comments(n)
    commits = gate.get_all(f"repos/{gate.REPO}/pulls/{n}/commits")
    shas = [c["sha"].lower() for c in commits]
    main = gate.main_sha() if git.path else ""

    def holds(sha: str) -> bool:
        return bool(git.path) and git.carried(sha, head, main)[0]

    standing, voided = verdict_state(events, shas, head, holds, n)
    approved = reviewed(gate.analyze(n, head, git), pr, commits) if not pr.get("draft") else False
    base = pr["base"]["ref"]
    queued = None
    check = check_gate(head) if not pr.get("draft") else None
    if approved and base == "main":
        try:
            queued = gate.merge_queue_head_sha(n) is not None
        except (RuntimeError, urllib.error.HTTPError) as e:
            print(f"pr-handoff: #{n}: could not read the merge queue: {e}", file=sys.stderr)
    last_code_at = last_code_commit_at(git, head, main, commits) or pr["created_at"]
    touched = ""
    if git.path and pr.get("mergeable") is False and base in ("main", "develop"):
        tip = main if base == "main" else gate.get(f"repos/{gate.REPO}/commits/heads/{base}")["sha"]
        touched = main_touched_at(git, head, tip)
    state = next_party(pr, standing, voided, approved, queued, check, last_code_at, touched)
    if state and state["kind"] == "review":
        state["voided"] = sorted(voided.values(), key=lambda r: when(r["when"]))
    return pr, state, events, handoffs


def label_changes(have: set[str], state: dict | None) -> tuple[list[str], list[str]]:
    """(labels to add, labels to take off) so that the pull request carries
    the one label of its state, or neither. Other labels are left alone."""
    want = LABEL_OF.get(state["kind"]) if state else None
    add = [name for name in LABELS if name == want and name not in have]
    remove = [name for name in LABELS if name != want and name in have]
    return add, remove


class Writer:
    """Every write this script makes, or with dry_run, a line saying it."""

    def __init__(self, dry_run: bool):
        self.dry_run = dry_run
        self.made_labels = False

    def call(self, method: str, path: str, body=None, what: str = ""):
        if self.dry_run:
            print(f"pr-handoff: would {what or method + ' ' + path}")
            return None
        return gate.request(method, path, body)[0]

    def ensure_labels(self):
        if self.made_labels or self.dry_run:
            return
        for name, (color, description) in LABELS.items():
            try:
                gate.request("POST", f"repos/{gate.REPO}/labels",
                             {"name": name, "color": color, "description": description})
            except urllib.error.HTTPError as e:
                if e.code != 422:  # 422: the label is already there
                    raise
        self.made_labels = True

    def labels(self, pr: dict, state: dict | None):
        add, remove = label_changes({label["name"] for label in pr.get("labels") or []}, state)
        n = pr["number"]
        for name in add:
            self.ensure_labels()
            self.call("POST", f"repos/{gate.REPO}/issues/{n}/labels", {"labels": [name]}, f"label #{n} {name}")
        for name in remove:
            quoted = urllib.parse.quote(name, safe="")
            try:
                self.call("DELETE", f"repos/{gate.REPO}/issues/{n}/labels/{quoted}", what=f"unlabel #{n} {name}")
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    raise

    def comment(self, pr: dict, state: dict, events: list[dict], handoffs: list[dict]):
        head = pr["head"]["sha"].lower()
        action, cid = plan_comment(state, head, handoffs, events)
        n = pr["number"]
        if action == "post":
            self.call("POST", f"repos/{gate.REPO}/issues/{n}/comments", {"body": render_comment(state, head)},
                      f"comment on #{n}:\n{render_comment(state, head)}")
        elif action == "edit":
            self.call("PATCH", f"repos/{gate.REPO}/issues/comments/{cid}", {"body": render_comment(state, head)},
                      f"edit comment {cid} on #{n}:\n{render_comment(state, head)}")


def hand_off(n: int, git: gate.Git, writer: Writer, as_json: bool) -> dict | None:
    pr, state, events, handoffs = evaluate(n, git)
    if pr.get("state") != "open":
        print(f"pr-handoff: #{n} is {pr.get('state')}")
        return None
    if state:
        print(f"#{n}: waiting on {', '.join(state['names'])} ({state['kind']}): {state['why']}")
    else:
        print(f"#{n}: draft")
    if as_json:
        print(json.dumps({k: v for k, v in (state or {}).items() if k not in ("blocks", "voided")}, indent=2))
    writer.labels(pr, state)
    if state:
        writer.comment(pr, state, events, handoffs)
    return state


def newly_conflicting(prs: list[dict]) -> list[int]:
    """The pull requests to hand off after main moved: open, not drafts,
    conflicting with main, and not labelled waiting:author yet. One that is
    labelled already, or that GitHub has not worked out (`mergeable` null),
    is left alone."""
    return sorted(
        pr["number"] for pr in prs
        if pr.get("state") == "open" and not pr.get("draft") and pr.get("mergeable") is False
        and AUTHOR_LABEL not in {label["name"] for label in pr.get("labels") or []}
    )


def conflicts(git: gate.Git, writer: Writer, as_json: bool, pause: float = MERGEABLE_PAUSE):
    """Hands off each open pull request that main's last move made conflict."""
    waiting = [item["number"] for item in gate.get_all(f"repos/{gate.REPO}/pulls?state=open") if not item.get("draft")]
    known: list[dict] = []
    for attempt in range(MERGEABLE_TRIES):
        if attempt:
            time.sleep(pause)
        read = [gate.get(f"repos/{gate.REPO}/pulls/{n}") for n in waiting]
        known += [pr for pr in read if pr.get("mergeable") is not None]
        waiting = [pr["number"] for pr in read if pr.get("mergeable") is None]
        if not waiting:
            break
    if waiting:
        print(f"pr-handoff: GitHub has not worked out whether these conflict: {', '.join(f'#{n}' for n in waiting)}")
    found = newly_conflicting(known)
    listed = ", ".join(f"#{n}" for n in found) or "none"
    print(f"pr-handoff: {len(known)} pull requests read, now conflicting: {listed}")
    for n in found:
        hand_off(n, git, writer, as_json)


def hours_since(stamp: str, now: datetime) -> float:
    return (now - when(stamp)).total_seconds() / 3600


def overdue(waited: float, hours: int) -> bool:
    """Whether a wait goes on the daily list: longer than `hours`."""
    return waited > hours


def render_daily(rows: list[tuple[int, dict, float]], hours: int, now: datetime) -> str:
    """The daily list: (number, state, hours waited) for each pull request
    that waited longer than `hours`, by party and then one row each."""
    lines = [
        f"Open pull requests that have waited more than {hours} hours on one party, as of "
        f"{now:%Y-%m-%d %H:%M} UTC: {len(rows)}.",
        "",
    ]
    parties: dict[tuple[str, str], list[tuple[int, float]]] = {}
    for number, state, waited in rows:
        for name in state["names"]:
            parties.setdefault((name, state["kind"]), []).append((number, waited))
    lines += ["| Waiting on | Pull requests |", "| --- | --- |"]
    for (name, kind), prs in sorted(parties.items(), key=lambda p: (-len(p[1]), p[0][0].lower())):
        listed = ", ".join(f"#{number} ({waited:.0f} h)" for number, waited in sorted(prs, key=lambda p: -p[1]))
        lines.append(f"| {name} ({KIND_TEXT[kind]}) | {listed} |")
    lines += ["", "| Pull request | Waiting on | For | Why |", "| --- | --- | --- | --- |"]
    for number, state, waited in sorted(rows, key=lambda r: -r[2]):
        lines.append(f"| #{number} | {', '.join(state['names'])} ({KIND_TEXT[state['kind']]}) | {waited:.0f} h | "
                     f"{state['why']} |")
    lines += ["", DAILY_SIGNATURE, ""]
    return "\n".join(lines)


def publish_daily(body: str, rows: int, hours: int, writer: Writer):
    issues = gate.get_all(f"repos/{gate.REPO}/issues?state=open&creator={urllib.parse.quote(BOT)}")
    for method, path, payload, what in daily_writes(issues, body, rows, hours):
        writer.call(method, path, payload, what)


def daily_writes(open_issues: list[dict], body: str, rows: int, hours: int) -> list[tuple[str, str, dict, str]]:
    """The writes that publish the daily list: (method, path, payload, what).
    The issue is this job's own, found by its signature; with nothing to list
    every such issue is closed, else the first is rewritten or one opened."""
    tracked = [i for i in open_issues if "pull_request" not in i and DAILY_SIGNATURE in (i.get("body") or "")]
    if not rows:
        return [("PATCH", f"repos/{gate.REPO}/issues/{i['number']}",
                 {"body": body, "state": "closed", "state_reason": "completed"}, f"close #{i['number']}")
                for i in tracked]
    title = DAILY_TITLE.format(hours=hours)
    if tracked:
        number = tracked[0]["number"]
        return [("PATCH", f"repos/{gate.REPO}/issues/{number}", {"title": title, "body": body},
                 f"rewrite #{number}:\n{body}")]
    return [("POST", f"repos/{gate.REPO}/issues", {"title": title, "body": body}, f"open an issue:\n{body}")]


def daily(hours: int, git: gate.Git, writer: Writer, as_json: bool):
    now = datetime.now(timezone.utc)
    rows = []
    for item in gate.get_all(f"repos/{gate.REPO}/pulls?state=open"):
        n = item["number"]
        pr, state, _events, _handoffs = evaluate(n, git)
        writer.labels(pr, state)
        if not state:
            continue
        waited = hours_since(state["since"], now)
        print(f"#{n}: waiting on {', '.join(state['names'])} ({state['kind']}) for {waited:.1f} h: {state['why']}")
        if overdue(waited, hours):
            rows.append((n, state, waited))
    body = render_daily(rows, hours, now)
    if as_json:
        print(json.dumps([{"number": n, "kind": s["kind"], "names": s["names"], "hours": round(w, 1)}
                          for n, s, w in rows], indent=2))
    out = os.environ.get("GITHUB_STEP_SUMMARY")
    if out:
        with open(out, "a") as f:
            f.write("### Pull requests waiting on one party\n\n" + body)
    publish_daily(body, len(rows), hours, writer)


def event_prs(event: dict) -> list[int]:
    """The pull requests the workflow's event is about. A pull request update
    is read as the approval gate reads it, from GitHub's run record and the
    live pull request. The end of a pull request's ci run, passed or failed,
    names the pull requests GitHub links to the run, or else the open ones
    whose head is the run's commit."""
    if "workflow_run" in event:
        run = event["workflow_run"]
        if run.get("path") != CI_PATH:
            pr = gate.signaled_pr(event, [])
            return [pr["number"]] if pr else []
        if run.get("event") != "pull_request" or run.get("conclusion") not in ("success", "failure"):
            return []
        linked = sorted({p["number"] for p in run.get("pull_requests") or [] if p.get("number")})
        if linked:
            return linked
        sha = run.get("head_sha") or ""
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            return []
        found = gate.get_all(f"repos/{gate.REPO}/commits/{sha}/pulls")
        return sorted(p["number"] for p in found
                      if p.get("state") == "open" and (p.get("head") or {}).get("sha") == sha)
    if event.get("pull_request"):
        return [event["pull_request"]["number"]]
    issue = event.get("issue") or {}
    return [issue["number"]] if "pull_request" in issue else []


def main(argv: list[str]) -> int:
    git = gate.Git(argv[argv.index("--git-dir") + 1] if "--git-dir" in argv else None)
    writer = Writer("--dry-run" in argv)
    as_json = "--json" in argv
    try:
        if "--daily" in argv:
            hours = int(argv[argv.index("--hours") + 1]) if "--hours" in argv else 6
            daily(hours, git, writer, as_json)
            return 0
        if "--conflicts" in argv:
            conflicts(git, writer, as_json)
            return 0
        if "--pr" in argv:
            numbers = [int(argv[argv.index("--pr") + 1])]
        else:
            with open(os.environ["GITHUB_EVENT_PATH"]) as f:
                numbers = event_prs(json.load(f))
        if not numbers:
            print("pr-handoff: not a pull request event, nothing to do")
        for n in numbers:
            hand_off(n, git, writer, as_json)
        return 0
    except Exception as e:  # noqa: BLE001 - report the failure and fail the run
        detail = f"GitHub API error {e.code}" if isinstance(e, urllib.error.HTTPError) else f"{type(e).__name__}: {e}"
        print(f"pr-handoff: could not finish: {detail}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
