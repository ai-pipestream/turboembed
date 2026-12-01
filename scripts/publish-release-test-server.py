"""A stand-in for the releases of one repository, for publish-release-test.sh.

It listens on a loopback port, which it prints, and serves the two calls
publish-release.sh makes at GITHUB_API_URL: the list of the releases, a
hundred to a page, and the write that puts Latest on one of them. What it
holds comes from a scenario file, one line for each thing:

    release <tag>      a published release
    prerelease <tag>   a published pre-release
    draft <tag>        a draft
    latest <tag>       the release that is Latest at the start
    arrive <tag>       a release that another publication makes, and puts
                       Latest on, just before the next write of Latest
                       reaches the repository; one line for each write
    require-auth       reads require the same token as writes
    refuse             every read of the list is refused
    garbled            every read of the list gives a list of things that
                       are no releases

Like a repository, it takes one token, `test-token`. A read may come
without a token unless the scenario requires authentication. A request
with the wrong token is refused, and writes always require the token.

Before it answers a call it writes what happened to the state file:
`write <tag>` for each write of Latest, `unsigned <method>` for a call it
refused for its token, `stray <call>` for a call the script should not
make, and `latest <tag>` last. The file is whole whenever a caller has
its answer, so the test may stop the stand-in as soon as the script
returns: the file is put in place in one step, never cut off half
written.
"""

import http.server
import json
import os
import sys
import urllib.parse

scenario, state_path = sys.argv[1], sys.argv[2]
releases, arrivals, events = [], [], []
latest, refuse, garbled = "", False, None
require_auth = False
for line in open(scenario, encoding="utf-8").read().split("\n"):
    word, _, tag = line.partition(" ")
    if word in ("release", "prerelease", "draft"):
        releases.append({"tag_name": tag, "draft": word == "draft", "prerelease": word == "prerelease"})
    elif word == "latest":
        latest = tag
    elif word == "arrive":
        arrivals.append(tag)
    elif word == "require-auth":
        require_auth = True
    elif word == "refuse":
        refuse = True
    elif word == "garbled":
        garbled = ["no release"]
    elif word == "two-lists":
        garbled = b"[] []"
    elif word == "empty-entry":
        garbled = [{}]
    elif word == "missing-id":
        garbled = [{"tag_name": "v1.0.0", "draft": False, "prerelease": False}]
    elif line:
        sys.exit(f"scenario line not understood: {line}")
for number, release in enumerate(releases, start=1):
    release["id"] = number


def save():
    with open(state_path + ".new", "w", encoding="utf-8") as out:
        out.write("".join(f"{event}\n" for event in events) + f"latest {latest}\n")
    os.replace(state_path + ".new", state_path)


class Releases(http.server.BaseHTTPRequestHandler):
    def reply(self, status, value):
        body = value if isinstance(value, bytes) else json.dumps(value).encode()
        save()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def unsigned(self, may_be_absent):
        """Refuses the call when its token is not the repository's."""
        sent = self.headers.get("Authorization")
        if sent == "Bearer test-token" or (sent is None and may_be_absent):
            return False
        events.append(f"unsigned {self.command}")
        self.reply(401, {"message": "Bad credentials"})
        return True

    def stray(self):
        events.append(f"stray {self.command} {self.path}")
        self.reply(404, {"message": "Not Found"})

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        query = urllib.parse.parse_qs(url.query)
        if url.path != "/repos/o/r/releases" or query.get("per_page") != ["100"]:
            return self.stray()
        if self.unsigned(may_be_absent=not require_auth):
            return
        if refuse:
            return self.reply(503, {"message": "Service Unavailable"})
        start = (int(query.get("page", ["1"])[0]) - 1) * 100
        if garbled is not None:
            return self.reply(200, garbled if start == 0 else [])
        self.reply(200, releases[start : start + 100])

    def do_PATCH(self):
        global latest
        if self.unsigned(may_be_absent=False):
            return
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"null")
        number = self.path.removeprefix("/repos/o/r/releases/")
        found = [r for r in releases if str(r["id"]) == number]
        if not found or body != {"make_latest": "true"}:
            return self.stray()
        if arrivals:
            releases.append({"tag_name": arrivals.pop(0), "draft": False, "prerelease": False, "id": len(releases) + 1})
        latest = found[0]["tag_name"]
        events.append(f"write {latest}")
        self.reply(200, found[0])

    def log_message(self, *args):
        pass


server = http.server.HTTPServer(("127.0.0.1", 0), Releases)
save()
print(server.server_address[1], flush=True)
server.serve_forever()
