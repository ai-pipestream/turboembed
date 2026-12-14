#!/usr/bin/env python3
"""Approval gate for the TurboEmbed merge queue.

A pull request may merge only when, at its current head:
  - base is main and it is not a draft
  - 2+ distinct reviewers posted VERDICT: PASS (or DECISION: PASS) naming
    that head (dependency fast lane: 1), from issue comments or reviews
  - no reviewer's latest verdict on that head is BLOCK
  - no counted reviewer authored a commit on the PR (commit author name,
    login or email; ROLE: IMPLEMENTER (x) comments; a verdict that says it
    pushed one of the PR's commits)
  - the latest STATUS: line is not IN_PROGRESS or NEEDS_REVIEW
Aliases count as one reviewer: every codex-* label is one reviewer
(codex), and fable / krick / krick-1 are one reviewer.

Dependency fast lane: Renovate or Dependabot author, a deps/*, renovate/*
or dependabot/* branch, or a diff that touches only manifests and
lockfiles. It needs 1 PASS at head and the same no-BLOCK and STATUS rules.

Verdict formats (same as the merge-mager approved.py):
  ROLE: REVIEWER (name), then Head: <sha> or COMMIT: <sha>, then VERDICT: PASS
  VERDICT: PASS (name) at <sha>

Usage:
  approval_gate.py --pr N [--head SHA]     check one PR (exit 0 approved, 1 not)
  approval_gate.py --merge-group           check the PRs in a merge_group event
  approval_gate.py --event                 check a pull_request, issue_comment or
                                           pull_request_review event
Add --status to post commit status "approval-gate" on the checked sha
(needs statuses: write), --json for machine output. Token: GITHUB_TOKEN or GH_TOKEN.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

REPO = os.environ.get("GITHUB_REPOSITORY", "ai-pipestream/turboembed")
API = os.environ.get("GITHUB_API_URL", "https://api.github.com")
CONTEXT = "approval-gate"

ROLE_RE = re.compile(r"(?im)^ROLE:\s*REVIEWER\s*\(([^)]+)\)")
IMPL_RE = re.compile(r"(?im)^ROLE:\s*IMPLEMENTER\s*\(([^)]+)\)")
HEAD_RE = re.compile(r"(?im)^(?:Head|COMMIT):\s*\x60?([0-9a-f]{7,40})\x60?")
VERDICT_LINE_RE = re.compile(
    r"(?im)^(?:VERDICT|DECISION):\s*\**\s*(PASS|BLOCK)\b(?:\s*\(([^)]+)\))?(?:\s+(?:at|on)\s+\x60?([0-9a-f]{7,40})\x60?)?"
)
STATUS_RE = re.compile(r"(?im)^STATUS:\s*([A-Z_]+)")
SHA_RE = re.compile(r"\b([0-9a-f]{7,40})\b")
PUSHED_RE = re.compile(r"(?i)\bpushed\b[^\n]{0,80}?\x60?\b([0-9a-f]{7,40})\b")
QUEUE_REF_RE = re.compile(r"gh-readonly-queue/[^/]+/pr-(\d+)-[0-9a-f]+$")

ALIASES = {
    "fable": "krick",
    "krick": "krick",
    "krick-1": "krick",
    "krick fable": "krick",
    "krick-1 fable": "krick",
}
FAMILY_PREFIXES = ("codex",)  # codex-review-a, codex-astra-j14-3884-b, ... are one reviewer

DEP_AUTHORS = {"renovate[bot]", "dependabot[bot]", "renovate", "dependabot", "app/renovate", "app/dependabot"}
DEP_BRANCH_PREFIXES = ("deps/", "renovate/", "dependabot/")
MANIFESTS = {
    "Cargo.toml", "Cargo.lock", "package.json", "package-lock.json", "pnpm-lock.yaml", "yarn.lock",
    "go.mod", "go.sum", "pyproject.toml", "poetry.lock", "uv.lock", "Pipfile", "Pipfile.lock",
    "pom.xml", "build.gradle", "build.gradle.kts", "gradle.lockfile", "Gemfile", "Gemfile.lock",
}
MANIFEST_RE = re.compile(r"^requirements[\w.-]*\.txt$")


def token() -> str:
    t = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not t:
        sys.exit("approval_gate: set GITHUB_TOKEN or GH_TOKEN")
    return t


def request(method: str, path: str, body=None):
    url = path if path.startswith("http") else f"{API}/{path.lstrip('/')}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {token()}")
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("X-GitHub-Api-Version", "2022-11-28")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()
                link = resp.headers.get("Link", "")
            return (json.loads(raw) if raw else None), link
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == 3:
                raise
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if attempt == 3:
                raise
        time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def get(path: str):
    return request("GET", path)[0]


def get_all(path: str) -> list:
    sep = "&" if "?" in path else "?"
    url = f"{path}{sep}per_page=100"
    out: list = []
    while url:
        page, link = request("GET", url)
        out.extend(page or [])
        m = re.search(r'<([^>]+)>;\s*rel="next"', link or "")
        url = m.group(1) if m else None
    return out


def normalize_reviewer(name: str) -> str:
    n = " ".join(name.strip().lower().split())
    if n in ALIASES:
        return ALIASES[n]
    for p in FAMILY_PREFIXES:
        if n == p or n.startswith(p + "-") or n.startswith(p + " "):
            return p
    return n


def sha_matches(head: str, candidate: str | None) -> bool:
    if not candidate or len(candidate) < 7:
        return False
    return head.lower().startswith(candidate.lower())


def body_mentions_head(head: str, body: str) -> bool:
    return any(sha_matches(head, s) for s in SHA_RE.findall(body))


def parse_verdicts(body: str):
    role = None
    head_sha = None
    for line in body.splitlines():
        rm = ROLE_RE.match(line)
        if rm:
            role = rm.group(1).strip()
            continue
        hm = HEAD_RE.match(line)
        if hm:
            head_sha = hm.group(1)
            continue
        vm = VERDICT_LINE_RE.match(line)
        if not vm:
            continue
        rev = (vm.group(2) or role or "").strip()
        if rev:
            yield vm.group(1).upper(), rev, vm.group(3) or head_sha


def is_dependency_pr(pr: dict, files: list[str]) -> bool:
    login = ((pr.get("user") or {}).get("login") or "").lower()
    branch = (pr.get("head") or {}).get("ref") or ""
    if login in DEP_AUTHORS or branch.startswith(DEP_BRANCH_PREFIXES):
        return True
    return bool(files) and all(
        os.path.basename(f) in MANIFESTS or MANIFEST_RE.match(os.path.basename(f)) for f in files
    )


def analyze(n: int, head: str | None = None) -> dict:
    pr = get(f"repos/{REPO}/pulls/{n}")
    live_head = pr["head"]["sha"]
    head = (head or live_head).lower()
    if len(head) >= 7 and live_head.startswith(head):
        head = live_head
    events = []
    for c in get_all(f"repos/{REPO}/issues/{n}/comments"):
        events.append((c["created_at"], c.get("body") or ""))
    for r in get_all(f"repos/{REPO}/pulls/{n}/reviews"):
        if (r.get("body") or "").strip():
            events.append((r["submitted_at"], r["body"]))
    events.sort(key=lambda e: e[0])

    commits = get_all(f"repos/{REPO}/pulls/{n}/commits")
    commit_shas = [c["sha"] for c in commits]
    authors: set[str] = set()
    for c in commits:
        ca = (c.get("commit") or {}).get("author") or {}
        for who in ((c.get("author") or {}).get("login"), ca.get("name"), ca.get("email")):
            if who:
                authors.add(normalize_reviewer(who))
    files = [f["filename"] for f in get_all(f"repos/{REPO}/pulls/{n}/files")]

    latest: dict[str, tuple] = {}
    last_status = ""
    for created, body in events:
        for sm in STATUS_RE.finditer(body):
            last_status = sm.group(1).upper()
        for im in IMPL_RE.finditer(body):
            authors.add(normalize_reviewer(im.group(1)))
        for kind, raw, sha in parse_verdicts(body):
            on_head = sha_matches(head, sha) if sha else body_mentions_head(head, body)
            rev = normalize_reviewer(raw)
            latest[rev] = (kind, on_head, created, raw)
            # A reviewer that says it pushed one of this PR's commits authored it.
            for pm in PUSHED_RE.finditer(body):
                if any(sha_matches(s, pm.group(1)) for s in commit_shas):
                    authors.add(rev)

    passes, blocks, self_passes = [], [], []
    for rev, (kind, on_head, _t, raw) in latest.items():
        if not on_head:
            continue
        if kind == "BLOCK":
            blocks.append(raw)
        elif rev in authors:
            self_passes.append(raw)
        else:
            passes.append(raw)

    dep = is_dependency_pr(pr, files)
    need = 1 if dep else 2
    base = (pr.get("base") or {}).get("ref")
    reasons = []
    if head != live_head:
        reasons.append(f"head {head[:9]} is not the PR's live head {live_head[:9]}")
    if pr.get("draft"):
        reasons.append("draft")
    if base != "main":
        reasons.append(f"base is {base}, not main")
    if len(passes) < need:
        reasons.append(f"{len(passes)} counted PASS at {head[:9]}, need {need}")
    if blocks:
        reasons.append(f"open BLOCK at head from {', '.join(blocks)}")
    if last_status in ("IN_PROGRESS", "NEEDS_REVIEW"):
        reasons.append(f"latest STATUS is {last_status}")
    approved = not reasons
    if self_passes:
        reasons.append(f"not counted, authored commits: {', '.join(self_passes)}")
    return {
        "number": n, "head": head, "approved": approved, "dependency_lane": dep, "need": need,
        "passes": passes, "blocks": blocks, "self_passes": self_passes, "last_status": last_status,
        "reasons": reasons,
    }


def summary(r: dict) -> str:
    lane = "dependency lane, 1 PASS" if r["dependency_lane"] else "2 PASS"
    if r["approved"]:
        return f"#{r['number']} approved at {r['head'][:9]} ({lane}): PASS from {', '.join(r['passes'])}"
    return f"#{r['number']} NOT approved at {r['head'][:9]} ({lane}): " + "; ".join(r["reasons"])


def post_status(sha: str, ok: bool, text: str):
    body = {"state": "success" if ok else "failure", "context": CONTEXT, "description": text[:139]}
    if os.environ.get("GITHUB_RUN_ID"):
        server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
        body["target_url"] = f"{server}/{REPO}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    request("POST", f"repos/{REPO}/statuses/{sha}", body)


def merge_group_prs(event: dict) -> list[tuple[int, str]]:
    """(PR number, PR head sha) for every PR stacked in a merge group."""
    mg = event["merge_group"]
    found: list[tuple[int, str]] = []
    cmp = get(f"repos/{REPO}/compare/{mg['base_sha']}...{mg['head_sha']}")
    for c in cmp.get("commits") or []:
        parents = c.get("parents") or []
        m = re.match(r"Merge pull request #(\d+) ", (c.get("commit") or {}).get("message") or "")
        if m and len(parents) == 2:
            found.append((int(m.group(1)), parents[1]["sha"]))
    if not found:
        m = QUEUE_REF_RE.search(mg.get("head_ref") or "")
        if m:
            n = int(m.group(1))
            found.append((n, get(f"repos/{REPO}/pulls/{n}")["head"]["sha"]))
    return found


def main(argv: list[str]) -> int:
    want_status = "--status" in argv
    checks: list[tuple[int, str | None]] = []
    status_sha = None
    if "--pr" in argv:
        n = int(argv[argv.index("--pr") + 1])
        head = argv[argv.index("--head") + 1] if "--head" in argv else None
        checks.append((n, head))
    else:
        with open(os.environ["GITHUB_EVENT_PATH"]) as f:
            event = json.load(f)
        if "--merge-group" in argv:
            status_sha = event["merge_group"]["head_sha"]
            checks = merge_group_prs(event)
            if not checks:
                print("approval-gate: the merge group maps to no pull request", file=sys.stderr)
                if want_status:
                    post_status(status_sha, False, "merge group maps to no pull request")
                return 1
        else:
            pr = event.get("pull_request") or {}
            if not pr and "pull_request" in (event.get("issue") or {}):
                pr = get(f"repos/{REPO}/pulls/{event['issue']['number']}")
            if not pr:
                print("approval-gate: not a pull request event, nothing to check")
                return 0
            checks.append((pr["number"], None))
    results = [analyze(n, h) for n, h in checks]
    ok = all(r["approved"] for r in results)
    lines = [summary(r) for r in results]
    print("\n".join(lines))
    if "--json" in argv:
        print(json.dumps(results, indent=2))
    out = os.environ.get("GITHUB_STEP_SUMMARY")
    if out:
        with open(out, "a") as f:
            f.write("### approval-gate\n\n" + "\n".join(f"- {line}" for line in lines) + "\n")
    if want_status:
        post_status(status_sha or results[0]["head"], ok, "; ".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except urllib.error.HTTPError as e:
        print(f"approval-gate: GitHub API error {e.code}: {e.read()[:300]!r}", file=sys.stderr)
        sys.exit(2)
