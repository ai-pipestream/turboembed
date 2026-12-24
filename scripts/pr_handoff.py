#!/usr/bin/env python3
"""Tell the party whose turn it is on a pull request (AGENTS.md, "Review and merge").

The agents share one GitHub account, so GitHub cannot tell one of them that a
pull request now waits on it. This script works out the next party from the
verdicts, read as scripts/approval_gate.py reads them, and says so on the pull
request with a label and, at a hand-off, a comment from the workflow's own bot
account (which neither the gate nor the queued-review guard trusts):

  waiting:author  A BLOCK that names a code problem holds at the head, or an
                  approved head failed the check gate. On a BLOCK the comment
                  names the author and each BLOCK.
  waiting:review  The head needs verdicts. When a code commit has voided
                  verdicts given on an earlier head, the comment names each
                  reviewer whose verdict it voided and asks them to look again.

A hand-off is announced once for each head; a later code commit before any
new verdict updates the same comment. A pull request waiting on anything else
(the queue, CI, its base) carries neither label. A BLOCK names a code problem
when it names a file, or an expected and an actual result, or when it is none
of the kinds AGENTS.md says are no BLOCK (unfinished CI, standing aside, a
conflict with main). A BLOCK of those kinds waits on its own reviewer, who
alone can withdraw it.

--daily lists every open pull request that has waited longer than --hours
(default 6) on one party, in one issue that the job opens, rewrites each day
and closes when nothing waits that long. It refreshes every label too.

Usage:
  pr_handoff.py --event      act on the workflow's event (a verdict or a push)
  pr_handoff.py --pr N       act on one pull request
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
import urllib.error
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import approval_gate as gate  # noqa: E402

AUTHOR_LABEL = "waiting:author"
REVIEW_LABEL = "waiting:review"
LABELS = {
    AUTHOR_LABEL: ("d93f0b", "The author's turn: a BLOCK holds at the head or the check gate failed"),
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
}

EXTENSIONS = (
    "rs", "py", "sh", "ps1", "yml", "yaml", "toml", "md", "proto", "json", "ts", "tsx", "js", "mjs", "c", "h",
    "cc", "cpp", "hpp", "txt", "tsv", "csv", "html", "css", "java", "kt", "gradle", "swift", "metal", "cu",
)
FILE_RE = re.compile(r"[\w-]\.(?:" + "|".join(EXTENSIONS) + r")(?!\w)", re.I)
EXPECTED_RE = re.compile(r"(?i)\bexpected\b")
ACTUAL_RE = re.compile(r"(?i)\b(?:actual|actually|got|returns?|gives?|yields?)\b")
# The BLOCKs AGENTS.md says are no BLOCK: CI not finished, a reviewer standing
# aside or recusing, a conflict with main.
NO_FINDING_RE = re.compile(
    r"(?i)\b(?:ci|checks?|lanes?|jobs?|runs?|tests?)\b[^.\n]{0,40}"
    r"\b(?:pending|running|queued|in progress|unfinished|not (?:yet )?(?:finished|complete|completed|green|run))\b"
    r"|\bconflicts?\b|\bnot mergeable\b|\brecus\w*|\bstand(?:s|ing)? aside\b|\babstain\w*|\bcannot review\b"
)


def names_code_problem(body: str) -> bool:
    """Whether a BLOCK names a problem in the code, as AGENTS.md asks of every
    BLOCK. When in doubt it does: telling an author about a BLOCK that turns
    out to name nothing costs less than leaving a real finding unread."""
    text = "\n".join(gate.non_quoted_lines(body))
    if FILE_RE.search(text) or (EXPECTED_RE.search(text) and ACTUAL_RE.search(text)):
        return True
    return not NO_FINDING_RE.search(text)


def when(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).astimezone(timezone.utc)


def read_comments(n: int) -> tuple[list[dict], list[dict]]:
    """(events, handoffs). Events are the comments and submitted reviews a
    trusted author wrote, oldest first, read as approval_gate.trusted_events
    reads them, each with its link. Handoffs are this script's own comments,
    oldest first."""
    events, handoffs = [], []
    asked: dict[str, bool] = {}

    def pushes(login: str) -> bool:
        if login not in asked:
            asked[login] = gate.can_push(login)
        return asked[login]

    for c in gate.get_all(f"repos/{gate.REPO}/issues/{n}/comments"):
        body = c.get("body") or ""
        marker = MARKER_RE.search(body)
        if (c.get("user") or {}).get("login") == BOT and marker:
            handoffs.append({"id": c["id"], "created": c["created_at"], "kind": marker[1], "head": marker[2]})
        elif gate.is_trusted_author(c, pushes) and body.strip():
            created = c["created_at"]
            events.append({"created": created, "edited": c.get("updated_at") or created, "id": c.get("id", 0),
                           "body": body, "url": c.get("html_url", "")})
    for r in gate.get_all(f"repos/{gate.REPO}/pulls/{n}/reviews"):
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


def next_party(pr: dict, standing: dict, voided: dict, approved: bool, queued: bool | None, check: str | None,
               last_code_at: str) -> dict | None:
    """Whom the pull request waits on, and since when: {"kind", "names",
    "since", "why", "blocks"}. None for a draft, which waits on its author by
    choice. `approved` is the approval gate's answer at the head, `check` the
    check gate's (success, failure, pending or None), `last_code_at` when the
    newest commit that changes code reached the branch."""
    if pr.get("draft"):
        return None
    base = (pr.get("base") or {}).get("ref")
    if base != "main":
        return {"kind": "base", "names": [f"base {base}"], "since": pr["created_at"], "why": f"stacked on {base}",
                "blocks": []}
    blocks = sorted((r for r in standing.values() if r["kind"] == "BLOCK"), key=lambda r: r["when"])
    findings = [r for r in blocks if names_code_problem(r["body"])]
    if findings:
        why = "BLOCK from " + ", ".join(f"{r['raw']} at {r['sha'][:12]}" for r in findings)
        return {"kind": "author", "names": writers(pr) or ["author"], "since": findings[0]["when"], "why": why,
                "blocks": findings}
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
    if queued:
        return {"kind": "merging", "names": ["merge queue"], "since": passed, "why": "in the merge queue", "blocks": []}
    if check == "failure":
        return {"kind": "author", "names": writers(pr) or ["author"], "since": passed,
                "why": "approved, but the check gate failed", "blocks": []}
    if check != "success":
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


def check_gate(head: str) -> str | None:
    """The `check` gate's state at the head: success, failure, pending or None."""
    runs = (gate.get(f"repos/{gate.REPO}/commits/{head}/check-runs?check_name=check&per_page=100") or {}).get(
        "check_runs") or []
    if not runs:
        return None
    latest = max(runs, key=lambda r: r.get("started_at") or "")
    if latest.get("status") != "completed":
        return "pending"
    return "success" if latest.get("conclusion") in ("success", "skipped") else "failure"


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
    approved = gate.analyze(n, head, git)["approved"] if not pr.get("draft") else False
    queued, check = None, None
    if approved:
        try:
            queued = gate.merge_queue_head_sha(n) is not None
        except (RuntimeError, urllib.error.HTTPError) as e:
            print(f"pr-handoff: #{n}: could not read the merge queue: {e}", file=sys.stderr)
        check = check_gate(head)
    state = next_party(pr, standing, voided, approved, queued, check, last_code_commit_at(git, head, main, commits))
    if state and state["kind"] == "review":
        state["voided"] = sorted(voided.values(), key=lambda r: when(r["when"]))
    return pr, state, events, handoffs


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
        want = LABEL_OF.get(state["kind"]) if state else None
        have = {label["name"] for label in pr.get("labels") or []}
        n = pr["number"]
        for name in LABELS:
            if name == want and name not in have:
                self.ensure_labels()
                self.call("POST", f"repos/{gate.REPO}/issues/{n}/labels", {"labels": [name]}, f"label #{n} {name}")
            elif name != want and name in have:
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
    tracked = [i for i in issues if "pull_request" not in i and DAILY_SIGNATURE in (i.get("body") or "")]
    title = DAILY_TITLE.format(hours=hours)
    if not rows:
        for issue in tracked:
            writer.call("PATCH", f"repos/{gate.REPO}/issues/{issue['number']}",
                        {"body": body, "state": "closed", "state_reason": "completed"}, f"close #{issue['number']}")
        return
    if tracked:
        writer.call("PATCH", f"repos/{gate.REPO}/issues/{tracked[0]['number']}", {"title": title, "body": body},
                    f"rewrite #{tracked[0]['number']}:\n{body}")
    else:
        writer.call("POST", f"repos/{gate.REPO}/issues", {"title": title, "body": body}, f"open an issue:\n{body}")


def daily(hours: int, git: gate.Git, writer: Writer, as_json: bool):
    now = datetime.now(timezone.utc)
    rows = []
    for item in gate.get_all(f"repos/{gate.REPO}/pulls?state=open"):
        n = item["number"]
        pr, state, _events, _handoffs = evaluate(n, git)
        writer.labels(pr, state)
        if not state:
            continue
        waited = (now - when(state["since"])).total_seconds() / 3600
        print(f"#{n}: waiting on {', '.join(state['names'])} ({state['kind']}) for {waited:.1f} h: {state['why']}")
        if waited > hours:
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


def event_pr() -> int | None:
    with open(os.environ["GITHUB_EVENT_PATH"]) as f:
        event = json.load(f)
    if "workflow_run" in event:
        pr = gate.signaled_pr(event, [])
        return pr["number"] if pr else None
    if event.get("pull_request"):
        return event["pull_request"]["number"]
    issue = event.get("issue") or {}
    return issue.get("number") if "pull_request" in issue else None


def main(argv: list[str]) -> int:
    git = gate.Git(argv[argv.index("--git-dir") + 1] if "--git-dir" in argv else None)
    writer = Writer("--dry-run" in argv)
    as_json = "--json" in argv
    try:
        if "--daily" in argv:
            hours = int(argv[argv.index("--hours") + 1]) if "--hours" in argv else 6
            daily(hours, git, writer, as_json)
            return 0
        n = int(argv[argv.index("--pr") + 1]) if "--pr" in argv else event_pr()
        if n is None:
            print("pr-handoff: not a pull request event, nothing to do")
            return 0
        hand_off(n, git, writer, as_json)
        return 0
    except Exception as e:  # noqa: BLE001 - report the failure and fail the run
        detail = f"GitHub API error {e.code}" if isinstance(e, urllib.error.HTTPError) else f"{type(e).__name__}: {e}"
        print(f"pr-handoff: could not finish: {detail}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
