#!/usr/bin/env python3
"""Approval gate for the TurboEmbed merge queue.

A pull request may merge only when, at its current head:
  - base is main and it is not a draft
  - 2+ distinct trusted reviewers posted VERDICT: PASS (or DECISION: PASS, or
    bare PASS <sha> after ROLE: REVIEWER) naming that head (dependency fast
    lane: 1), from issue comments or non-dismissed reviews
  - no reviewer's latest verdict on that head is BLOCK
  - no counted reviewer authored a commit on the PR (commit author name,
    login or email; ROLE: IMPLEMENTER (x) in the PR body, comments or reviews;
    a reviewer comment that says it pushed one of the PR's commits)
  - the latest STATUS: line is not IN_PROGRESS or NEEDS_REVIEW
Aliases count as one reviewer: every codex-* label is one reviewer
(codex), and fable / krick / krick-1 are one reviewer.

Dependency fast lane: Renovate or Dependabot author, a deps/*, renovate/*
or dependabot/* branch, or a diff that touches only manifests and
lockfiles. It needs 1 PASS at head and the same no-BLOCK and STATUS rules.

Verdict formats:
  ROLE: REVIEWER (name), then Head: <sha> or COMMIT: <sha>, then VERDICT: PASS
  ROLE: REVIEWER (name), then BLOCK <sha> (or BLOCK at <sha>)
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
REVIEWER_HEADER_RE = re.compile(r"(?im)^ROLE:\s*REVIEWER(?:\s+FINDINGS)?\s*\(([^,)]+)")
IMPL_RE = re.compile(r"(?im)^ROLE:\s*IMPLEMENTER\s*\(([^)]+)\)")
HEAD_RE = re.compile(r"(?im)^(?:Head|COMMIT):\s*\x60?([0-9a-f]{7,40})\x60?")
VERDICT_LINE_RE = re.compile(
    r"(?im)^(?:VERDICT|DECISION):\s*\**\s*(PASS|BLOCK)\b(?:\s*\(([^)]+)\))?(?:\s+(?:(?:at|on)\s+)?\x60?([0-9a-f]{7,40})\x60?)?"
)
BARE_VERDICT_RE = re.compile(
    r"(?im)^(PASS|BLOCK)\s+(?:(?:at|on)\s+)?\x60?([0-9a-f]{7,40})\x60?\.?\s*$"
)
STATUS_RE = re.compile(r"(?im)^STATUS:\s*([A-Z_]+)")
SELF_PUSH_RE = re.compile(
    r"(?i)(?:^|[.,;:]\s*|\b(?:i|we|and|then)\s+(?:have\s+|just\s+|also\s+)?)pushed\b[^\n]{0,80}?\x60?\b([0-9a-f]{7,40})\b"
)
QUEUE_REF_RE = re.compile(r"gh-readonly-queue/[^/]+/pr-(\d+)-[0-9a-f]+$")

TRUSTED_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
TRUSTED_BOTS = frozenset({"cursor[bot]"})
VALID_REVIEW_STATES = frozenset({"APPROVED", "COMMENTED", "CHANGES_REQUESTED"})
MERGE_GROUP_MAX_DEPTH = 100

MERGE_QUEUE_HEAD_QUERY = """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      mergeQueueEntry {
        headCommit { oid }
      }
    }
  }
}
"""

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


def graphql(query: str, variables: dict) -> dict:
    resp, _ = request("POST", "graphql", {"query": query, "variables": variables})
    if not isinstance(resp, dict) or resp.get("errors"):
        raise RuntimeError(f"GraphQL error: {(resp or {}).get('errors')}")
    return resp.get("data") or {}


def is_trusted_author(item: dict) -> bool:
    assoc = (item.get("author_association") or "").upper()
    if assoc in TRUSTED_ASSOCIATIONS:
        return True
    user = item.get("user") or {}
    return user.get("type") == "Bot" and (user.get("login") or "").lower() in TRUSTED_BOTS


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


def non_quoted_lines(body: str):
    in_fence = False
    for line in body.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            continue
        if in_fence or stripped.startswith(">"):
            continue
        yield line


def parse_verdicts(body: str):
    role = None
    head_sha = None
    for line in non_quoted_lines(body):
        rm = ROLE_RE.match(line)
        if rm:
            role = rm.group(1).strip()
            continue
        hm = HEAD_RE.match(line)
        if hm:
            head_sha = hm.group(1)
            continue
        vm = VERDICT_LINE_RE.match(line)
        if vm:
            rev = (vm.group(2) or role or "").strip()
            if rev:
                yield vm.group(1).upper(), rev, vm.group(3) or head_sha
            continue
        if role:
            bm = BARE_VERDICT_RE.match(line)
            if bm:
                yield bm.group(1).upper(), role, bm.group(2)


def claimed_pushed_commit(body: str, commit_shas: list[str]) -> bool:
    for line in non_quoted_lines(body):
        for pm in SELF_PUSH_RE.finditer(line):
            if any(sha_matches(s, pm.group(1)) for s in commit_shas):
                return True
    return False


def is_dependency_pr(pr: dict, files: list[str]) -> bool:
    login = ((pr.get("user") or {}).get("login") or "").lower()
    branch = (pr.get("head") or {}).get("ref") or ""
    if login in DEP_AUTHORS or branch.startswith(DEP_BRANCH_PREFIXES):
        return True
    changed = pr.get("changed_files")
    if isinstance(changed, int) and changed > len(files):
        return False
    return bool(files) and all(
        os.path.basename(f) in MANIFESTS or MANIFEST_RE.match(os.path.basename(f)) for f in files
    )


def merge_queue_head_sha(n: int) -> str | None:
    owner, name = REPO.split("/", 1)
    data = graphql(MERGE_QUEUE_HEAD_QUERY, {"owner": owner, "name": name, "number": n})
    entry = ((data.get("repository") or {}).get("pullRequest") or {}).get("mergeQueueEntry")
    return ((entry or {}).get("headCommit") or {}).get("oid")


def analyze(n: int, head: str | None = None) -> dict:
    pr = get(f"repos/{REPO}/pulls/{n}")
    live_head = pr["head"]["sha"]
    head = (head or live_head).lower()
    if len(head) >= 7 and live_head.startswith(head):
        head = live_head

    events = []
    for c in get_all(f"repos/{REPO}/issues/{n}/comments"):
        if not is_trusted_author(c):
            continue
        body = c.get("body") or ""
        if body.strip():
            sort_ts = c.get("updated_at") or c["created_at"]
            events.append((sort_ts, c["created_at"], c.get("id", 0), body))
    for r in get_all(f"repos/{REPO}/pulls/{n}/reviews"):
        if not is_trusted_author(r):
            continue
        if r.get("state") not in VALID_REVIEW_STATES:
            continue
        body = r.get("body") or ""
        if body.strip():
            submitted = r.get("submitted_at") or ""
            events.append((submitted, submitted, r.get("id", 0), body))
    events.sort(key=lambda e: (e[0], e[1], e[2]))

    commits = get_all(f"repos/{REPO}/pulls/{n}/commits")
    commit_shas = [c["sha"] for c in commits]
    authors: set[str] = set()
    for c in commits:
        ca = (c.get("commit") or {}).get("author") or {}
        for who in ((c.get("author") or {}).get("login"), ca.get("name"), ca.get("email")):
            if who:
                authors.add(normalize_reviewer(who))
    for line in non_quoted_lines(pr.get("body") or ""):
        im = IMPL_RE.match(line)
        if im:
            authors.add(normalize_reviewer(im.group(1)))

    files = [f["filename"] for f in get_all(f"repos/{REPO}/pulls/{n}/files")]

    latest: dict[str, tuple] = {}
    last_status = ""
    for sort_ts, _created, _eid, body in events:
        for line in non_quoted_lines(body):
            sm = STATUS_RE.match(line)
            if sm:
                last_status = sm.group(1).upper()
            im = IMPL_RE.match(line)
            if im:
                authors.add(normalize_reviewer(im.group(1)))

        verdicts = list(parse_verdicts(body))
        for kind, raw, sha in verdicts:
            if not sha_matches(head, sha):
                continue
            rev = normalize_reviewer(raw)
            latest[rev] = (kind, sort_ts, raw)

        if claimed_pushed_commit(body, commit_shas):
            for line in non_quoted_lines(body):
                hm = REVIEWER_HEADER_RE.match(line)
                if hm:
                    authors.add(normalize_reviewer(hm.group(1)))
            for _kind, raw, _sha in verdicts:
                authors.add(normalize_reviewer(raw))

    passes, blocks, self_passes = [], [], []
    for rev, (kind, _t, raw) in latest.items():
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
    expected_commits = pr.get("commits")
    if isinstance(expected_commits, int) and expected_commits > len(commits):
        reasons.append(
            f"PR has {expected_commits} commits, only {len(commits)} returned; cannot verify commit authors"
        )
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
    base_sha = mg["base_sha"]
    cur = mg["head_sha"]
    found: list[tuple[int, str]] = []
    seen: set[str] = set()
    for _ in range(MERGE_GROUP_MAX_DEPTH):
        if not cur or cur == base_sha or cur in seen:
            break
        seen.add(cur)
        c = get(f"repos/{REPO}/commits/{cur}")
        parents = c.get("parents") or []
        m = re.match(r"Merge pull request #(\d+) ", (c.get("commit") or {}).get("message") or "")
        if m and len(parents) == 2:
            found.append((int(m.group(1)), parents[1]["sha"]))
        cur = parents[0]["sha"] if parents else ""
    else:
        raise RuntimeError(
            f"merge group first-parent chain exceeded {MERGE_GROUP_MAX_DEPTH} commits before base {base_sha[:9]}"
        )
    found.reverse()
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
            try:
                checks = merge_group_prs(event)
            except RuntimeError as e:
                print(f"approval-gate: {e}", file=sys.stderr)
                if want_status:
                    post_status(status_sha, False, str(e))
                return 1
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
        text = "; ".join(lines)
        target_sha = status_sha or results[0]["head"]
        post_status(target_sha, ok, text)
        if not ok and status_sha is None:
            queue_sha = merge_queue_head_sha(results[0]["number"])
            if queue_sha and queue_sha != target_sha:
                post_status(queue_sha, False, text)
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except urllib.error.HTTPError as e:
        print(f"approval-gate: GitHub API error {e.code}: {e.read()[:300]!r}", file=sys.stderr)
        sys.exit(2)
