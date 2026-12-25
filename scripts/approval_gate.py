#!/usr/bin/env python3
"""Approval gate for the TurboEmbed merge queue (AGENTS.md, "Review and merge").

A pull request may merge only when, at its current head:
  - its base is main and it is not a draft
  - two different counting reviewers have PASS as their latest verdict
  - no reviewer has BLOCK as its latest verdict

A verdict names one exact 40-character commit. It holds at the head when it
names the head, or when every commit after the one it names is a clean merge
of main or changes test files only (`Git.carried`). A BLOCK carries the same
way as a PASS. Without a clone to check that in, only verdicts that name the
head hold.

One agent is one reviewer, whatever it signs as (`reviewer_key`): every
kimi-* name is kimi, fable / krick / krick-1 are krick, claude-opus is opus,
argon and carbon are one reviewer, and a Codex lane (codex-astra-...,
codex-iris, sage) is one reviewer per lane.
Only the reviewers in REVIEWERS can add a PASS, one for each agent. A BLOCK
from any trusted author holds until a later PASS under the same name
withdraws it (`instance_key`): another instance of the same agent cannot.
A trusted author is a member or collaborator by the comment's association,
cursor[bot], or a person with write permission on the repository (the
workflow's token reads a private organisation member as CONTRIBUTOR).

A reviewer with a commit on the head cannot PASS it: a `ROLE: IMPLEMENTER (x)`
line in the pull request or a comment, a branch named `x/...`, a commit author
of that name, or a signed comment that says it pushed one of the pull
request's commits. A clean merge of main and a commit that changes test files
only are no commit of one's own, so an IMPLEMENTER comment that names only
such commits marks none. The exceptions are krick, and kimi, muse and
antigravity on a pull request they did not write (their branch or the pull
request's own IMPLEMENTER line): such a PASS counts as one of the two, and the
other must then come from a reviewer with no commit on the head.

Verdict formats, in an issue comment or a submitted review:
  ROLE: REVIEWER (name), then Head: <sha> or COMMIT: <sha>, then VERDICT: PASS
  ROLE: REVIEWER (name), then BLOCK <sha> (or BLOCK at <sha>)
  VERDICT: PASS (name) at <sha>

Usage:
  approval_gate.py --pr N [--head SHA]     check one PR (exit 0 approved, 1 not)
  approval_gate.py --merge-group           check the PRs in a merge_group event
  approval_gate.py --event                 check a PR signal, comment or review event
Add --status to post commit status "approval-gate" on the checked sha (needs
statuses: write; the exit is then 0 once the status is posted, whatever it
says), --json for machine output and --git-dir PATH for a clone in which
carried verdicts can be checked (it fetches the commits it lacks from
origin). Token: GITHUB_TOKEN or GH_TOKEN. Exit 2: the gate could not decide.
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

REPO = os.environ.get("GITHUB_REPOSITORY", "ai-pipestream/turboembed")
API = os.environ.get("GITHUB_API_URL", "https://api.github.com")
CONTEXT = "approval-gate"
SIGNAL_PATH = ".github/workflows/approval-pr.yml"
NEED = 2

SHA = r"[0-9a-f]{40}(?![0-9a-f])"
ROLE_RE = re.compile(r"(?i)^ROLE:\s*REVIEWER\s*\(([^)]+)\)")
SIGNER_RE = re.compile(r"(?i)^ROLE:\s*(?:REVIEWER|IMPLEMENTER)\b[^(\n]*\(([^,)]+)")
IMPL_RE = re.compile(r"(?i)^ROLE:\s*IMPLEMENTER\s*\(([^)]+)\)")
HEAD_RE = re.compile(rf"(?i)^(?:Head|COMMIT):\s*\x60?({SHA})")
VERDICT_LINE_RE = re.compile(
    rf"(?i)^(?:VERDICT|DECISION):\s*\**\s*(PASS|BLOCK)\b(?:\s*\(([^)]+)\))?(?:\s+(?:(?:at|on)\s+)?\x60?({SHA}))?"
)
BARE_VERDICT_RE = re.compile(rf"(?i)^(PASS|BLOCK)\s+(?:(?:at|on)\s+)?\x60?({SHA})\x60?\.?\s*$")
# A head or bare verdict line with the head written out or cut short:
# either way it names the head a verdict is on, not a commit.
SHORT_SHA = r"[0-9a-f]{7,40}(?![0-9a-f])"
HEAD_LINE_RE = re.compile(rf"(?i)^(?:Head|COMMIT):\s*\x60?{SHORT_SHA}")
BARE_VERDICT_LINE_RE = re.compile(rf"(?i)^(?:PASS|BLOCK)\s+(?:(?:at|on)\s+)?\x60?{SHORT_SHA}\x60?\.?\s*$")
QUEUE_REF_RE = re.compile(r"gh-readonly-queue/[^/]+/pr-(\d+)-[0-9a-f]+$")

# "pushed <sha>", "Fixed in <sha>", "Fix commit: <sha>": a claim to have made a commit.
PUSH_RE = re.compile(r"(?i)\b(?:(?:force[- ])?pushed|committed)\b([^\n]{0,80})")
FIX_RE = re.compile(r"(?i)\b(?:fix(?:ed)?\s+in|fix(?:ed)?\s+commit|fix\s+pushed)(?=[\s\x60:])([^\n]{0,80})")
ANY_SHA_RE = re.compile(r"(?i)(?<![0-9a-f])([0-9a-f]{7,40})(?![0-9a-f])")
WORD_RE = re.compile(r"[a-z][a-z'.-]*")
FIRST_PERSON = frozenset({"i", "we", "i've", "we've", "i'd", "we'd", "i'm", "we're"})
FILLER = frozenset({"have", "has", "had", "just", "also", "already", "now", "then", "since", "again", "and", "but", "so"})
OTHERS = frozenset({
    "it", "he", "she", "they", "who", "which", "that", "implementer", "implementers", "author", "authors",
    "producer", "owner", "agent", "reviewer", "someone", "session", "sweep", "thread", "bot", "kristian",
    "antigravity", "argon", "carbon", "claude", "codex", "cursor", "fable", "grok", "kimi", "krick",
    "merge-mager", "muse", "opus",
})

TRUSTED_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
TRUSTED_BOTS = frozenset({"cursor[bot]"})
# A person who can push to the repository is trusted whatever the
# association says. The workflow's token cannot see a private organisation
# membership and reads such a member as CONTRIBUTOR or NONE.
WRITE_PERMISSIONS = frozenset({"admin", "write"})
VALID_REVIEW_STATES = frozenset({"APPROVED", "COMMENTED", "CHANGES_REQUESTED"})
MERGE_GROUP_MAX_DEPTH = 100
CARRY_MAX_COMMITS = 50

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

# The reviewers whose PASS counts (AGENTS.md). A name outside this list and
# the Codex lanes cannot add a PASS.
REVIEWERS = frozenset({
    "antigravity", "argon", "carbon", "codex", "cursor", "grok", "kimi", "krick", "merge-mager", "muse", "opus",
})
KRICK_NAMES = frozenset({"fable", "krick", "krick-1", "krick fable", "krick-1 fable"})
# Names that sign for the same agent as another name in REVIEWERS.
SAME_REVIEWER = {"carbon": "argon"}
CODEX_LANES = frozenset({"astra", "iris", "sage"})
# Its PASS counts on a head carrying its own commits, as one of the two.
OWN_COMMIT_PASS = frozenset({"krick"})
# Told to fix what they find: a PASS counts on a head carrying their own fix,
# as one of the two, on a pull request they did not write.
EDITOR_PASS = frozenset({"antigravity", "kimi", "muse"})


class GitError(RuntimeError):
    pass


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


def can_push(login: str) -> bool:
    """Whether `login` has write or admin permission on the repository. A
    permission the token may not read (403) or a login GitHub does not know
    (404) is no permission."""
    try:
        perm = get(f"repos/{REPO}/collaborators/{login}/permission") or {}
    except urllib.error.HTTPError as e:
        if e.code not in (403, 404):
            raise
        print(f"approval-gate: no permission read for {login} (HTTP {e.code}); not trusted", file=sys.stderr)
        return False
    return perm.get("permission") in WRITE_PERMISSIONS


def is_trusted_author(item: dict, pushes=can_push) -> bool:
    """A member or collaborator by the association, a trusted bot, or a person
    who can push (`pushes`, asked only when the association does not say)."""
    assoc = (item.get("author_association") or "").upper()
    if assoc in TRUSTED_ASSOCIATIONS:
        return True
    user = item.get("user") or {}
    login = (user.get("login") or "").lower()
    if user.get("type") == "Bot":
        return login in TRUSTED_BOTS
    return bool(login) and pushes(login)


def reviewer_key(name: str) -> str:
    """The one reviewer a signed name stands for."""
    n = " ".join(name.strip().lower().split())
    if n in KRICK_NAMES:
        return "krick"
    tokens = [t for t in re.split(r"[\s_-]+", n) if t]
    if len(tokens) > 1 and tokens[0] == "claude":
        return reviewer_key(" ".join(tokens[1:]))
    if not tokens:
        return n
    if tokens[0] in CODEX_LANES and len(tokens) == 1:
        return f"codex-{tokens[0]}"
    if tokens[0] == "codex":
        return f"codex-{tokens[1]}" if len(tokens) > 1 and tokens[1] in CODEX_LANES else "codex"
    for family in sorted(REVIEWERS, key=len, reverse=True):
        if n == family or n.startswith((family + "-", family + " ", family + "_")):
            return SAME_REVIEWER.get(family, family)
    return n


def instance_key(name: str, pr_number: int | None = None) -> str:
    """The one instance a signed name stands for. The pull request's own
    number and commit ids in a name change from head to head, so they are
    left out: on #4069, kimi-4069-first-af2ed1b9 is kimi-first. Any other
    number is part of the name: krick-1 is not krick, muse-2 is not muse."""
    n = " ".join(name.strip().lower().split())
    own = None if pr_number is None else str(pr_number)
    tokens = [t for t in re.split(r"[\s_-]+", n) if t and t != own and not re.fullmatch(r"[0-9a-f]{7,40}", t)]
    return "-".join(tokens) or n


def counts_as_reviewer(key: str) -> bool:
    return key in REVIEWERS or (key.startswith("codex-") and key[6:] in CODEX_LANES)


def is_test_path(path: str) -> bool:
    parts = path.lower().split("/")
    stem = parts[-1].rsplit(".", 1)[0]
    return (
        any(p in ("tests", "test") for p in parts[:-1])
        or stem in ("tests", "test")
        or stem.startswith("test_")
        or stem.endswith(("_test", "-test", "_tests", "-tests"))
    )


class Git:
    """Reads the pull request's commits from a clone, to decide whether a
    verdict on an earlier commit still holds at the head. With no clone
    nothing carries."""

    def __init__(self, path: str | None = None):
        self.path = path
        self._kinds: dict[tuple[str, str], tuple[str, str]] = {}

    def _env(self) -> dict:
        env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
        t = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        if t:
            server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
            basic = base64.b64encode(f"x-access-token:{t}".encode()).decode()
            env.update(
                GIT_CONFIG_COUNT="1",
                GIT_CONFIG_KEY_0=f"http.{server}/.extraheader",
                GIT_CONFIG_VALUE_0=f"AUTHORIZATION: basic {basic}",
            )
        return env

    def run(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        if not self.path:
            raise GitError("no clone to check carried verdicts in")
        try:
            p = subprocess.run(
                ["git", "-C", self.path, *args], capture_output=True, text=True, env=self._env(), timeout=300
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            raise GitError(f"git {args[0]}: {e}") from e
        if check and p.returncode != 0:
            raise GitError(f"git {args[0]} failed: {p.stderr.strip()[:200]}")
        return p

    def ensure(self, *shas: str):
        missing = [s for s in shas if self.run("cat-file", "-e", f"{s}^{{commit}}", check=False).returncode != 0]
        if missing:
            self.run("fetch", "--quiet", "--no-tags", "origin", *missing)

    def commit_kind(self, sha: str, main: str) -> tuple[str, str]:
        """("merge", "") for a clean merge of main, ("tests", "") for a commit
        that changes test files only, else ("", why it is neither)."""
        if (sha, main) not in self._kinds:
            self._kinds[(sha, main)] = self._commit_kind(sha, main)
        return self._kinds[(sha, main)]

    def _commit_kind(self, sha: str, main: str) -> tuple[str, str]:
        self.ensure(sha, main)
        parents = self.run("rev-list", "--parents", "-n", "1", sha).stdout.split()[1:]
        if len(parents) == 1:
            names = self.run("diff-tree", "--no-commit-id", "--name-only", "-r", "-z", "--no-renames", sha).stdout
            changed = [n for n in names.split("\0") if n]
            other = [n for n in changed if not is_test_path(n)]
            return ("", f"changes {other[0]}") if other else ("tests", "")
        if len(parents) != 2:
            return "", "is no ordinary commit or merge"
        ours, theirs = parents
        if self.run("merge-base", "--is-ancestor", theirs, main, check=False).returncode != 0:
            return "", "merges a commit that is not on main"
        merged = self.run("merge-tree", "--write-tree", ours, theirs, check=False)
        if merged.returncode != 0:
            return "", "is a merge with conflicts resolved by hand"
        tree = self.run("rev-parse", f"{sha}^{{tree}}").stdout.strip()
        if merged.stdout.split() != [tree]:
            return "", "is a merge with changes of its own"
        return "merge", ""

    def carried(self, named: str, head: str, main: str) -> tuple[bool, str]:
        """Whether a verdict that names `named` still holds at `head`."""
        try:
            self.ensure(head, main)
            walk = self.run("rev-list", "--first-parent", f"--max-count={CARRY_MAX_COMMITS}", head).stdout.split()
            for sha in walk:
                if sha == named:
                    return True, ""
                kind, why = self.commit_kind(sha, main)
                if not kind:
                    return False, f"{sha[:9]} {why}"
            return False, f"{named[:9]} is not among the last {CARRY_MAX_COMMITS} commits on the branch's own line"
        except GitError as e:
            return False, str(e)

    def leaves_code_alone(self, sha: str, main: str) -> bool:
        """A clean merge of main or a commit that changes test files only."""
        try:
            return bool(self.commit_kind(sha, main)[0])
        except GitError:
            return False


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
    """(PASS or BLOCK, the name it is signed with, the commit it is on) for
    each verdict. The name is the verdict line's bracket or else the ROLE
    line's. On a BLOCK, a bracket that names no reviewer gives way to a ROLE
    line above it: in `VERDICT: BLOCK (FAIL)` the bracket is a result, not a
    name. On a PASS it stays the name, so `PASS (pending CI)` or a PASS signed
    with a name outside AGENTS.md counts for nobody and withdraws nothing."""
    role = None
    head_sha = None
    for line in non_quoted_lines(body):
        rm = ROLE_RE.match(line)
        if rm:
            role = rm.group(1).strip()
            continue
        hm = HEAD_RE.match(line)
        if hm:
            head_sha = hm.group(1).lower()
            continue
        vm = VERDICT_LINE_RE.match(line)
        if vm:
            bracket = vm.group(2)
            if vm.group(1).upper() == "BLOCK" and bracket and role and not counts_as_reviewer(reviewer_key(bracket)):
                bracket = None
            rev = (bracket or role or "").strip()
            sha = (vm.group(3) or head_sha or "").lower()
            if rev and sha:
                yield vm.group(1).upper(), rev, sha
            continue
        if role:
            bm = BARE_VERDICT_RE.match(line)
            if bm:
                yield bm.group(1).upper(), role, bm.group(2).lower()


def says_own(before: str, subjectless: bool) -> bool:
    """Whether the words before a push or fix verb make it the writer's own
    act. `I pushed`, `We've pushed` and a verb with no subject (`Pushed`,
    `Merged main and pushed`, `Fixed in`) are; `the implementer pushed` and
    `it pushed` are not."""
    clause = re.split(r"[.;:!?](?:\s|$)", before)[-1].lower().replace("’", "'")
    words = [w.strip(".-'") for w in WORD_RE.findall(clause)]
    words = [w for w in words if w]
    while words and words[-1] in FILLER:
        words.pop()
    if not words:
        return True
    last_other = max((i for i, w in enumerate(words) if w in OTHERS or w.split("-")[0] in OTHERS), default=-1)
    if any(w in FIRST_PERSON for w in words[last_other + 1:]):
        return True
    return last_other < 0 and subjectless


def claimed_commits(body: str, commit_shas: list[str]) -> list[str]:
    """The pull request's commits that the comment says its writer made."""
    found = []
    for line in non_quoted_lines(body):
        for regex, subjectless in ((PUSH_RE, True), (FIX_RE, False)):
            for m in regex.finditer(line):
                named = ANY_SHA_RE.search(m.group(1))
                if not named or not says_own(line[: m.start()], subjectless):
                    continue
                found.extend(s for s in commit_shas if s.startswith(named.group(1).lower()))
    return found


def implementers(line: str) -> list[str]:
    """Each reviewer an implementer line names. Co-authors share one line:
    `ROLE: IMPLEMENTER (muse, kimi)` marks both."""
    im = IMPL_RE.match(line)
    if not im:
        return []
    return [reviewer_key(who) for who in im.group(1).split(",") if who.strip()]


def named_commits(body: str, commit_shas: list[str]) -> list[str]:
    """The pull request's commits that a comment names, by seven or more
    leading hex digits, outside quotes and code blocks. A signer line, a
    head line and a verdict line name no commit: hex in a signed name
    (`kimi-4069-second-af2ed1b9`) or in the head a verdict is on says
    nothing about the commits the signer pushed, whether the head is
    written out or cut short (`COMMIT: 1f08a025`)."""
    found = []
    for line in non_quoted_lines(body):
        if any(r.match(line) for r in (SIGNER_RE, HEAD_LINE_RE, VERDICT_LINE_RE, BARE_VERDICT_LINE_RE)):
            continue
        for m in ANY_SHA_RE.finditer(line):
            found.extend(s for s in commit_shas if s.startswith(m.group(1).lower()) and s not in found)
    return found


def merge_queue_head_sha(n: int) -> str | None:
    owner, name = REPO.split("/", 1)
    data = graphql(MERGE_QUEUE_HEAD_QUERY, {"owner": owner, "name": name, "number": n})
    entry = ((data.get("repository") or {}).get("pullRequest") or {}).get("mergeQueueEntry")
    return ((entry or {}).get("headCommit") or {}).get("oid")


def main_sha() -> str:
    return get(f"repos/{REPO}/commits/heads/main")["sha"]


def trusted_events(n: int) -> list[dict]:
    """Every comment and submitted review a trusted author wrote, oldest first."""
    events = []
    asked: dict[str, bool] = {}

    def pushes(login: str) -> bool:
        if login not in asked:
            asked[login] = can_push(login)
        return asked[login]

    for c in get_all(f"repos/{REPO}/issues/{n}/comments"):
        if is_trusted_author(c, pushes) and (c.get("body") or "").strip():
            created = c["created_at"]
            events.append({"created": created, "edited": c.get("updated_at") or created, "id": c.get("id", 0), "body": c["body"]})
    for r in get_all(f"repos/{REPO}/pulls/{n}/reviews"):
        if is_trusted_author(r, pushes) and r.get("state") in VALID_REVIEW_STATES and (r.get("body") or "").strip():
            at = r.get("submitted_at") or ""
            events.append({"created": at, "edited": at, "id": r.get("id", 0), "body": r["body"]})
    events.sort(key=lambda e: (e["created"], e["id"]))
    return events


def analyze(n: int, head: str | None = None, git: Git | None = None) -> dict:
    git = git or Git()
    pr = get(f"repos/{REPO}/pulls/{n}")
    live_head = pr["head"]["sha"].lower()
    head = (head or live_head).lower()
    if len(head) >= 7 and live_head.startswith(head):
        head = live_head

    events = trusted_events(n)
    commits = get_all(f"repos/{REPO}/pulls/{n}/commits")
    commit_shas = [c["sha"].lower() for c in commits]
    tip: list[str] = []

    def main_now() -> str:
        if not tip:
            tip.append(main_sha())
        return tip[0]

    def no_code(sha: str) -> bool:
        return bool(git.path) and git.leaves_code_alone(sha, main_now())

    # Who wrote the pull request (its branch, its own IMPLEMENTER line), and
    # everyone with a commit on the head, writers included.
    writers: set[str] = set()
    authors: set[str] = set()
    for c in commits:
        ca = (c.get("commit") or {}).get("author") or {}
        for who in ((c.get("author") or {}).get("login"), ca.get("name"), ca.get("email")):
            if who:
                authors.add(reviewer_key(who))
    branch = (pr.get("head") or {}).get("ref") or ""
    if "/" in branch:
        writers.add(reviewer_key(branch.split("/", 1)[0]))
    for line in non_quoted_lines(pr.get("body") or ""):
        writers.update(implementers(line))
    authors |= writers
    for e in events:
        # A note that names only commits that leave code alone (clean merges
        # of main, tests-only commits) is no commit of one's own.
        named = named_commits(e["body"], commit_shas)
        if named and all(no_code(s) for s in named):
            continue
        for line in non_quoted_lines(e["body"]):
            authors.update(implementers(line))

    verdicts = []
    for e in events:
        found = list(parse_verdicts(e["body"]))
        # An edit cannot move a PASS past a later BLOCK. An edited BLOCK is as
        # late as its edit.
        for kind, raw, sha in found:
            when = e["edited"] if kind == "BLOCK" else e["created"]
            verdicts.append((when, e["created"], e["id"], kind, raw, sha))
        own = [s for s in claimed_commits(e["body"], commit_shas) if not no_code(s)]
        if own:
            for line in non_quoted_lines(e["body"]):
                sm = SIGNER_RE.match(line)
                if sm:
                    authors.add(reviewer_key(sm.group(1)))
                authors.update(implementers(line))
            authors.update(reviewer_key(raw) for _kind, raw, _sha in found)
    verdicts.sort(key=lambda v: v[:3])

    # The latest verdict of each instance that holds at the head. A BLOCK
    # stands until the instance that wrote it passes; another instance of the
    # same agent cannot withdraw it.
    latest: dict[str, tuple[str, str, str]] = {}
    not_carried: dict[str, str] = {}
    for _when, _created, _id, kind, raw, sha in verdicts:
        if sha != head:
            if sha not in commit_shas:
                continue
            ok, why = git.carried(sha, head, main_now()) if git.path else (False, "no clone to check it in")
            if not ok:
                not_carried[f"{raw} {kind} at {sha[:9]}"] = why
                continue
        latest[instance_key(raw, n)] = (kind, raw, sha)

    blocks, carried = [], []
    # One PASS for each agent, however many of its instances passed.
    agents: dict[str, tuple[str, str]] = {}
    for kind, raw, sha in latest.values():
        if sha != head:
            carried.append(f"{raw} {kind} from {sha[:9]}")
        if kind == "BLOCK":
            blocks.append(raw)
        else:
            agents.setdefault(reviewer_key(raw), (raw, sha))

    passes, own_passes, self_passes, unknown = [], [], [], []
    for key, (raw, sha) in agents.items():
        if not counts_as_reviewer(key):
            unknown.append(raw)
        elif key not in authors:
            passes.append(raw)
        elif key in OWN_COMMIT_PASS or (key in EDITOR_PASS and key not in writers):
            own_passes.append(raw)
        else:
            self_passes.append(raw)
    # A reviewer in OWN_COMMIT_PASS, or in EDITOR_PASS on a pull request it did
    # not write, adds one PASS beside one from a reviewer with no commit on
    # the head.
    counted = passes + (own_passes[:1] if passes else [])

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
    if len(counted) < NEED:
        reasons.append(f"{len(counted)} counted PASS at {head[:9]}, need {NEED}")
    if blocks:
        reasons.append(f"open BLOCK from {', '.join(blocks)}")
    approved = not reasons
    if self_passes:
        reasons.append(f"not counted, own commit on the head: {', '.join(self_passes)}")
    if own_passes and not passes:
        reasons.append(f"{', '.join(own_passes)} has commits on the head and needs a PASS from a reviewer with none")
    if unknown:
        reasons.append(f"not counted, no reviewer in AGENTS.md: {', '.join(unknown)}")
    for what, why in not_carried.items():
        reasons.append(f"{what} does not carry: {why}")
    return {
        "number": n, "head": head, "approved": approved, "need": NEED,
        "passes": counted, "blocks": blocks, "self_passes": self_passes, "unknown": unknown,
        "carried": carried, "not_carried": not_carried, "reasons": reasons,
    }


def summary(r: dict) -> str:
    if r["approved"]:
        carried = f" (carried: {'; '.join(r['carried'])})" if r["carried"] else ""
        return f"#{r['number']} approved at {r['head'][:9]}: PASS from {', '.join(r['passes'])}{carried}"
    return f"#{r['number']} NOT approved at {r['head'][:9]}: " + "; ".join(r["reasons"])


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


def signaled_pr(event: dict, target: list[str]) -> dict | None:
    """Resolve a PR update using GitHub's run metadata, never the PR-controlled title or artifacts."""
    run = event["workflow_run"]
    paths = {run.get("path"), (event.get("workflow") or {}).get("path")} - {None}
    if (
        event.get("action") != "completed"
        or (event.get("repository") or {}).get("full_name") != REPO
        or run.get("event") != "pull_request"
        or run.get("conclusion") != "success"
        or paths != {SIGNAL_PATH}
    ):
        return None

    source = run.get("head_repository") or {}
    owner = (source.get("owner") or {}).get("login")
    branch = run.get("head_branch")
    sha = run.get("head_sha")
    if not (source.get("id") and owner and branch and sha):
        return None

    def same_source(tip: dict) -> bool:
        return (
            (tip.get("repo") or {}).get("id") == source["id"]
            and tip.get("ref") == branch
            and tip.get("sha") == sha
        )

    # GitHub can omit the PR links for a fork. Require one live match on
    # the exact source even then. A delayed run cannot select an old head.
    links = run.get("pull_requests") or []
    head = urllib.parse.urlencode({"head": f"{owner}:{branch}"})
    try:
        candidates = get_all(f"repos/{REPO}/pulls?state=open&{head}")
    except Exception:
        # An API outage during a draft or base change must not leave a
        # previous success on a head GitHub has already linked to this run.
        if len(links) == 1 and same_source(links[0]["head"]):
            target.append(sha)
        raise
    matches = []
    for pr in candidates:
        if not same_source(pr["head"]):
            continue
        if links and not any(link["number"] == pr["number"] and link["head"]["sha"] == sha for link in links):
            continue
        matches.append(pr)
    if len(matches) != 1:
        print(f"approval-gate: PR signal matched {len(matches)} open pull requests at this head")
        return None
    return matches[0]


def run(argv: list[str], target: list[str]) -> int:
    """Checks what the arguments name. `target` receives the sha the status
    goes on as soon as it is known, so a failure later can still be posted
    there."""
    want_status = "--status" in argv
    git = Git(argv[argv.index("--git-dir") + 1] if "--git-dir" in argv else os.environ.get("APPROVAL_GATE_GIT_DIR"))
    checks: list[tuple[int, str | None]] = []
    in_queue = "--merge-group" in argv
    if "--pr" in argv:
        n = int(argv[argv.index("--pr") + 1])
        checks.append((n, argv[argv.index("--head") + 1] if "--head" in argv else None))
    else:
        with open(os.environ["GITHUB_EVENT_PATH"]) as f:
            event = json.load(f)
        if in_queue:
            target.append(event["merge_group"]["head_sha"])
            checks = merge_group_prs(event)
            if not checks:
                raise RuntimeError("the merge group maps to no pull request")
        else:
            pr = signaled_pr(event, target) if "workflow_run" in event else event.get("pull_request")
            if not pr and "pull_request" in (event.get("issue") or {}):
                pr = get(f"repos/{REPO}/pulls/{event['issue']['number']}")
            if not pr:
                print("approval-gate: not a pull request event, nothing to check")
                return 0
            target.append(pr["head"]["sha"])
            checks.append((pr["number"], None))

    def evaluate() -> tuple[bool, list[dict], list[str]]:
        results = [analyze(n, h, git) for n, h in checks]
        return all(r["approved"] for r in results), results, [summary(r) for r in results]

    ok, results, lines = evaluate()
    if not in_queue:
        # The event may predate a push. Report only on the evaluated
        # commit and recheck that same commit after posting success.
        target[:] = [results[0]["head"]]
        checks = [(results[0]["number"], target[0])]
    print("\n".join(lines))
    if "--json" in argv:
        print(json.dumps(results, indent=2))
    out = os.environ.get("GITHUB_STEP_SUMMARY")
    if out:
        with open(out, "a") as f:
            f.write("### approval-gate\n\n" + "\n".join(f"- {line}" for line in lines) + "\n")
    if not want_status:
        return 0 if ok else 1
    text = "; ".join(lines)
    post_status(target[0], ok, text)
    if ok:
        # A verdict can land between the read and the post, and its own run
        # may already have reported. Read again so the last word is current.
        ok, _results, lines = evaluate()
        if not ok:
            text = "; ".join(lines)
            print("approval-gate: changed while this run was reading\n" + "\n".join(lines), file=sys.stderr)
            post_status(target[0], False, text)
    if not ok and not in_queue:
        queue_sha = merge_queue_head_sha(results[0]["number"])
        if queue_sha and queue_sha != target[0]:
            post_status(queue_sha, False, text)
    # The status carries the answer. A refusal is no failed run.
    return 0


def main(argv: list[str]) -> int:
    target: list[str] = []
    try:
        return run(argv, target)
    except Exception as e:  # noqa: BLE001 - every failure must leave a failed status, never an old success
        detail = f"GitHub API error {e.code}" if isinstance(e, urllib.error.HTTPError) else f"{type(e).__name__}: {e}"
        print(f"approval-gate: could not decide: {detail}", file=sys.stderr)
        if "--status" in argv and target:
            try:
                post_status(target[0], False, f"approval-gate could not decide: {detail}")
            except Exception as again:  # noqa: BLE001
                print(f"approval-gate: could not post the failure either: {again}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
