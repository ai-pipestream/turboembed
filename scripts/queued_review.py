"""React to a submitted review on an already queued main PR (#2835)."""

import json
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path

# Read the queue entry and reviews from the same PR, in the trusted repository.
QUERY = """
query($owner: String!, $repo: String!, $number: Int!, $before: String) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $number) {
      id state baseRefName headRefOid headRefName headRepository { databaseId } mergeQueueEntry { id enqueuedAt }
      reviews(last: 100, before: $before, states: [APPROVED, COMMENTED, CHANGES_REQUESTED]) {
        nodes { id state body submittedAt isMinimized authorCanPushToRepository commit { oid }
                author { login ... on User { databaseId } } editor { login } }
        pageInfo { hasPreviousPage startCursor }
      }
    }
  }
}
"""
DEQUEUE = """
mutation($id: ID!) {
  dequeuePullRequest(input: {id: $id}) { mergeQueueEntry { id } }
}
"""


def graphql(query, **variables):
    request = json.dumps({"query": query, "variables": variables})
    response = subprocess.check_output(["gh", "api", "graphql", "--input", "-"], input=request, text=True)
    return json.loads(response)["data"]


def signal(event, repository):
    run = event["workflow_run"]
    if (event["action"] != "requested" or run["event"] != "pull_request_review"
            or run["path"] != ".github/workflows/review-submitted.yml"
            or event["repository"]["full_name"] != repository or run["repository"]["full_name"] != repository
            or run["run_attempt"] != 1):
        return None
    match = re.fullmatch(r"review ([1-9]\d{0,9}) ([A-Za-z0-9_=-]{1,120}) ([0-9a-f]{40})", run["display_title"])
    if match:
        number, review, head = match.groups()
        return int(number), review, head, run["actor"]["id"]
    return None


def verdict(body, head):
    # Only a verdict in the leading reviewer header is a declaration. A
    # shared account's other reviewer lanes cannot clear this lane's BLOCK.
    lines = [line.rstrip() for line in body.splitlines()[:8] if line.strip()]
    if len(lines) < 2:
        return None
    role = re.fullmatch(r"ROLE: REVIEWER \(([^()\r\n]+)\).*", lines[0], re.I)
    if not role:
        return None
    lines = lines[1:]
    if re.fullmatch(r"COMMIT: " + head, lines[0], re.I):
        if len(lines) < 2:
            return None
        decision = re.fullmatch(r"VERDICT: (BLOCK|PASS)(?: \([^)]+\))?", lines[1], re.I)
    else:
        decision = re.fullmatch(r"(?:VERDICT: )?(BLOCK|PASS) (?:at )?`?" + head + r"`?\.?", lines[0], re.I)
    if decision:
        return role[1].strip().casefold(), decision[1].upper()
    return None


def review_lane(row, head, actor):
    author = row["author"]
    if (row["state"] not in {"COMMENTED", "CHANGES_REQUESTED", "APPROVED"} or not author
            or not row["authorCanPushToRepository"] or row["isMinimized"]
            or author.get("databaseId") != actor or (row["commit"] or {}).get("oid") != head
            or (row["editor"] and row["editor"]["login"] != author["login"])):
        return None
    return verdict(row["body"], head)


def associated(run, pr, number, head):
    # The signal workflow can edit its run title. Bind that hint to GitHub's
    # own PR association, or the exact source ref when no association is sent.
    links = run["pull_requests"]
    if links:
        return any(item["number"] == number and item["head"]["sha"] == head for item in links)
    source = run["head_repository"]
    return (source is not None and pr["headRepository"] is not None
            and source["id"] == pr["headRepository"]["databaseId"]
            and run["head_sha"] == head and run["head_branch"] == pr["headRefName"])


def snapshot(repository, target, run):
    number, review_id, head, actor = target
    owner, repo = repository.split("/")
    cursor = None
    entry = None
    rows = []
    while True:
        data = graphql(QUERY, owner=owner, repo=repo, number=number, before=cursor)
        pr = data["repository"]["pullRequest"]
        if not pr or pr["state"] != "OPEN" or pr["baseRefName"] != "main" or pr["headRefOid"] != head:
            return None
        if not associated(run, pr, number, head):
            return None
        queued = pr["mergeQueueEntry"]
        if not queued or (entry and queued != entry):
            return None
        entry = queued
        page = pr["reviews"]
        rows.extend(page["nodes"])
        if not page["pageInfo"]["hasPreviousPage"]:
            break
        cursor = page["pageInfo"]["startCursor"]

    review = next((row for row in rows if row["id"] == review_id), None)
    if not review:
        return None
    decision = review_lane(review, head, actor)
    if not decision or decision[1] != "BLOCK":
        return None
    submitted = datetime.fromisoformat(review["submittedAt"])
    if submitted < datetime.fromisoformat(entry["enqueuedAt"]):
        return None
    # A later exact-head PASS from this same account and named reviewer
    # supersedes the signal. Another reviewer's opinion is independent.
    for row in rows:
        if (row["id"] != review_id and datetime.fromisoformat(row["submittedAt"]) >= submitted
                and review_lane(row, head, actor) == (decision[0], "PASS")):
            return None
    return pr["id"], entry["id"], entry["enqueuedAt"], decision[0]


def handle(event, repository):
    target = signal(event, repository)
    if not target:
        return "No review signal."
    first = snapshot(repository, target, event["workflow_run"])
    if not first:
        return "No current queued BLOCK."
    if snapshot(repository, target, event["workflow_run"]) != first:
        return "Review or queue changed."
    # GitHub accepts the PR node ID only. Never retry a failed or ambiguous
    # write: the PR may by then be queued again with a different entry.
    removed = graphql(DEQUEUE, id=first[0])["dequeuePullRequest"]["mergeQueueEntry"]
    if not removed or removed["id"] != first[1]:
        raise RuntimeError("GitHub did not confirm removal of the observed queue entry. Inspect before retrying.")
    return f"Dequeued #{target[0]} at {target[2]}."


if __name__ == "__main__":
    print(handle(json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text()), os.environ["GITHUB_REPOSITORY"]))
