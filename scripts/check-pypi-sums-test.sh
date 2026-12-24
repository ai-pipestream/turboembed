#!/usr/bin/env bash
# check-pypi-sums.sh run for real against a loopback stand-in for PyPI's
# JSON API, which serves each release under its PEP 503 name only: a wheel
# PyPI holds with the same bytes passes, one it holds with other bytes or
# does not list fails, a release listed only after a few reads passes, and
# an answer that is not JSON counts as no listing. With --if-listed, a
# wheel not listed yet passes after one read and other bytes still fail.
# Needs curl, jq, sha256sum and python3; nothing leaves the machine.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SCRIPT="$HERE/check-pypi-sums.sh"
WORK="$(mktemp -d)"
server=""
stop() {
  if [[ -n "$server" ]]; then
    kill "$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
    server=""
  fi
}
trap 'stop; rm -rf "$WORK"' EXIT
# The loopback address is reached directly, whatever proxy the machine has.
export NO_PROXY=127.0.0.1 no_proxy=127.0.0.1

fail() {
  echo "check-pypi-sums-test: $*" >&2
  exit 1
}

# The stand-in serves <root>/<path> for GET /<path>, and answers 404
# while <root>/<path>.misses holds a count above zero, counting it down.
cat > "$WORK/pypi.py" << 'EOF'
import http.server
import pathlib
import sys

root = pathlib.Path(sys.argv[1])


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        path = root / self.path.lstrip("/")
        misses = path.with_name(path.name + ".misses")
        if misses.is_file() and int(misses.read_text()) > 0:
            misses.write_text(str(int(misses.read_text()) - 1))
            path = root / "absent"
        if not path.is_file():
            self.send_error(404)
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
print(server.server_address[1], flush=True)
server.serve_forever()
EOF
mkdir -p "$WORK/root" "$WORK/dist"
python3 -u "$WORK/pypi.py" "$WORK/root" > "$WORK/port" &
server=$!
for _ in $(seq 50); do
  [[ -s "$WORK/port" ]] && break
  sleep 0.1
done
[[ -s "$WORK/port" ]] || fail "the stand-in did not start"
port="$(cat "$WORK/port")"
export PYPI_JSON_URL="http://127.0.0.1:$port/pypi" PYPI_WAIT=0 PYPI_TRIES=3

# One release's JSON as PyPI gives it, under the project's normalized
# name: each file with its digests.
listing() {
  local dir="$WORK/root/pypi/$1/$2" files=() file sum
  shift 2
  while [[ $# -gt 0 ]]; do
    file=$1 sum=$2
    shift 2
    files+=("{\"filename\": \"$file\", \"digests\": {\"md5\": \"0\", \"sha256\": \"$sum\"}}")
  done
  mkdir -p "$dir"
  local IFS=,
  echo "{\"info\": {}, \"urls\": [${files[*]}]}" > "$dir/json"
}

stub="$WORK/dist/turboembed_proto-1.2.3-py3-none-any.whl"
client="$WORK/dist/turboembed-1.2.3-py3-none-any.whl"
echo stubs > "$stub"
echo client > "$client"
sum() { sha256sum "$1" | cut -d ' ' -f 1; }

# Before any upload, --if-listed passes wheels PyPI does not list yet.
out="$("$SCRIPT" --if-listed "$stub" "$client" 2> /dev/null)" || fail "--if-listed refused wheels PyPI does not list: $out"
[[ "$out" == *"turboembed_proto-1.2.3-py3-none-any.whl: not on PyPI yet"* ]] || fail "no line for the stub wheel: $out"

# The same bytes, beside a file of another release: both pass. The stub
# wheel's file name says turboembed_proto, and the stand-in serves it
# only as turboembed-proto.
listing turboembed-proto 1.2.3 other.tar.gz 00 "$(basename "$stub")" "$(sum "$stub")"
listing turboembed 1.2.3 "$(basename "$client")" "$(sum "$client")"
[[ ! -e "$WORK/root/pypi/turboembed_proto" ]] || fail "the stand-in serves the unnormalized name"
out="$("$SCRIPT" "$stub" "$client")" || fail "the same bytes were refused: $out"
[[ "$out" == *"turboembed_proto-1.2.3-py3-none-any.whl: PyPI holds SHA-256 $(sum "$stub")"* ]] \
  || fail "no line for the stub wheel: $out"
"$SCRIPT" --if-listed "$stub" "$client" > /dev/null || fail "--if-listed refused the same bytes"

# Other bytes under the same name fail, and name both sums.
listing turboembed 1.2.3 "$(basename "$client")" "$(sum "$stub")"
if err="$("$SCRIPT" "$stub" "$client" 2>&1)"; then
  fail "other bytes passed: $err"
fi
[[ "$err" == *"PyPI holds turboembed-1.2.3-py3-none-any.whl with SHA-256 $(sum "$stub"), not the $(sum "$client")"* ]] \
  || fail "the mismatch is not named: $err"
if "$SCRIPT" --if-listed "$client" > /dev/null 2>&1; then
  fail "--if-listed passed other bytes"
fi

# A release that never lists the file fails once its reads run out.
listing turboembed 1.2.3
if err="$("$SCRIPT" "$client" 2>&1)"; then
  fail "a file PyPI does not list passed"
fi
[[ "$err" == *"PyPI lists no turboembed-1.2.3-py3-none-any.whl under turboembed 1.2.3"* ]] \
  || fail "the missing file is not named: $err"

# A release listed only on the third read passes.
listing turboembed 1.2.3 "$(basename "$client")" "$(sum "$client")"
echo 2 > "$WORK/root/pypi/turboembed/1.2.3/json.misses"
"$SCRIPT" "$client" > /dev/null 2>&1 || fail "a release listed on the third read was refused"
[[ "$(cat "$WORK/root/pypi/turboembed/1.2.3/json.misses")" == 0 ]] || fail "the release was not read three times"

# --if-listed reads once: a release not listed on that read passes.
echo 2 > "$WORK/root/pypi/turboembed/1.2.3/json.misses"
out="$("$SCRIPT" --if-listed "$client" 2> /dev/null)" || fail "--if-listed refused a release it did not see"
[[ "$out" == *"not on PyPI yet"* && "$(cat "$WORK/root/pypi/turboembed/1.2.3/json.misses")" == 1 ]] \
  || fail "--if-listed did not read exactly once: $out"

# An answer that is not JSON lists nothing.
echo "<html>" > "$WORK/root/pypi/turboembed/1.2.3/json"
if "$SCRIPT" "$client" > /dev/null 2>&1; then
  fail "an answer that is not JSON passed"
fi

# A file that is not named as a wheel, and no file at all, are refused.
touch "$WORK/dist/notes.txt"
if "$SCRIPT" "$WORK/dist/notes.txt" > /dev/null 2>&1; then
  fail "a file not named as a wheel passed"
fi
if "$SCRIPT" > /dev/null 2>&1; then
  fail "no wheel at all passed"
fi
echo "check-pypi-sums-test: ok"
