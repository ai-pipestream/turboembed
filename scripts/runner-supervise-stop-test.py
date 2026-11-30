"""Exercise TERM and restart at the installed supervisor's normal entry point."""
import fcntl
import os
from pathlib import Path
import selectors
import signal
import subprocess
import tempfile

SCRIPT = Path(__file__).resolve().parents[1] / ".github/runner/supervise.sh"
STUB = """#!/bin/sh
set -eu
[ -d "/proc/$$/fd" ] || { echo "cannot inspect helper descriptors" >&2; exit 9; }
for fd in /proc/$$/fd/*; do
  if [ "$fd" -ef "$STATE_DIRECTORY/test-runner.lock" ]; then
    echo "lock inherited by ${0##*/} ${1-} on ${fd##*/}" >> "$trace"
  fi
done
case "${0##*/}:${1-}" in
  gh:api)
    if [ "$2 $3 $4" = "-i -X DELETE" ]; then
      echo "delete ${5##*/}" >> "$trace"
      case "$api" in
        ok) exit 0 ;;
        hung) exec /bin/sleep 90 ;;
        bad-gateway) printf 'HTTP/2.0 502 Bad Gateway (upstream 404 not found)\r\n\r\n' ;;
        *) printf 'HTTP/2.0 404 Not Found\r\n\r\n' ;;
      esac
      exit 1
    fi
    case "$3" in
      POST)
        echo post >> "$trace"
        if [ "$mode" = restart ]; then
          exit 1
        fi
        if [ "$mode" = lost-reply ]; then kill -TERM "$owner"; exit 1; fi
        if [ "$mode" = at-post ]; then kill -TERM "$owner"; fi
        case "$mode" in
          null-jit) echo '4242 null' ;;
          space-jit) printf '4242  \n' ;;
          empty-jit) printf '4242 %s\\n' '' ;;
          id-only-jit) echo 4242 ;;
          unknown-id|unusable) echo 'null null' ;;
          *) echo '4242 ZW5jb2RlZA==' ;;
        esac
        ;;
      GET)
        echo lookup >> "$trace"
        if [ "$api" = absent ]; then exit 0; fi
        [ "$api" = ok ] && echo 4242 ;;
      *) exit 9 ;;
    esac ;;
  docker:info)
    case "$mode" in
      info-crash) echo "$$" >&2; exec /bin/sleep 90 ;;
      info-stop)
        /bin/sleep 90 </dev/null >/dev/null 2>&1 &
        echo "$!" >&2
        kill -TERM "$owner" ;;
    esac
    echo "$fixture_engine" ;;
  docker:ps)
    echo inspect >> "$trace"
    case "$remote" in
      absent) ;;
      active) echo test-runner ;;
      unknown) exit 1 ;;
      hung) exec /bin/sleep 90 ;;
    esac ;;
  docker:run)
    case " $* " in *' -i '*)
      cat >/dev/null
      echo wipe >> "$trace"
      if [ "$mode" = volume-stop ]; then
        /bin/sleep 90 </dev/null >/dev/null 2>&1 &
        echo "$!" >&2
        kill -TERM "$owner"
      fi
      exit 0
      ;;
    esac
    case " $* " in *' --sig-proxy=false '*) :;; *) echo signal-proxy >> "$trace";; esac
    cat >/dev/null
    echo run >> "$trace"
    case "$mode" in
      group-stop|direct-stop|direct-int|crash)
        trap '' TERM INT
        echo attached
        exec /bin/sleep 90 ;;
    esac
    kill -TERM "$owner"
    exec /bin/sleep 90 ;;
  docker:rm)
    case " $* " in *' -f '*) echo force >> "$trace";; esac ;;
  docker:stop|docker:kill) echo force >> "$trace" ;;
  sleep:*)
    case "$mode" in *-jit|unusable) echo "sleep $1" >> "$trace" ;; esac
    if [ "$mode" = unusable ]; then kill -TERM -"$owner"; else kill -TERM "$owner"; fi ;;
  cat:*|date:*|mv:*|rm:*|grep:*|timeout:*)
    utility=$(PATH=/usr/bin:/bin command -v "${0##*/}")
    exec "$utility" "$@" ;;
  *) exit 9 ;;
esac
"""


def start(directory, mode, remote="absent", api="ok", engine="engine-one", name="test-runner"):
    trace = directory / f"trace-{mode}"
    trace.write_text("")
    env = dict(PATH=f"{directory}/bin:/usr/bin:/bin", HOME=str(directory),
               STATE_DIRECTORY=str(directory / "journal"), RUNNER_REPO="test/project",
               mode=mode, remote=remote, api=api, fixture_engine=engine, trace=str(trace))
    if mode in ("volume", "volume-stop"):
        env.update(WORK_DIR="/volumes/test-runner", WORK_IMAGE="/images/test-runner.img")
    shell = os.environ.get("SUPERVISOR_SHELL", "/bin/sh")
    command = [shell, "-c", 'export owner=$$; exec "$@"', "_", shell, str(SCRIPT), name, "test"]
    process = subprocess.Popen(command, env=env, start_new_session=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return process, trace


def ready_line(stream):
    with selectors.DefaultSelector() as selector:
        selector.register(stream, selectors.EVENT_READ)
        assert selector.select(10), "Docker stub did not reach its wait"
        return stream.readline()


def end_session(process):
    # A surviving helper can still own the pipes after the supervisor exits.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.communicate()


def run(directory, mode, remote="absent", api="ok", engine="engine-one", expected_status=None):
    process, trace = start(directory, mode, remote, api, engine)
    attached = mode in ("group-stop", "direct-stop", "direct-int", "crash")
    try:
        if attached:
            assert ready_line(process.stdout) == b"attached\n"
            if mode == "crash":
                process.kill()
                process.wait(timeout=5)
                # The Docker stub is still running. A replacement must
                # be able to lock the journal without waiting for it.
                with (directory / "journal/test-runner.lock").open("r+") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                os.killpg(process.pid, signal.SIGKILL)
            elif mode == "group-stop":
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.send_signal(signal.SIGINT if mode == "direct-int" else signal.SIGTERM)
        _, err = process.communicate(timeout=5 if attached else 15)
    except BaseException:
        end_session(process)
        raise
    wanted = -signal.SIGKILL if mode == "crash" else 0
    assert process.returncode == (wanted if expected_status is None else expected_status), (mode, process.returncode, err)
    events = trace.read_text().splitlines()
    assert not any(e.startswith("lock inherited") for e in events), events
    return events


def check(case):
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        bin_dir = directory / "bin"
        bin_dir.mkdir()
        stub = bin_dir / "stub"
        stub.write_text(STUB)
        stub.chmod(0o755)
        for command in ("docker", "gh", "sleep", "date", "mv", "rm", "grep", "timeout", "cat"):
            (bin_dir / command).symlink_to(stub)
        case(directory)


def stopped(directory):
    assert run(directory, "at-run") == ["post", "run"]
    assert run(directory, "restart") == ["inspect", "delete 4242", "post"]


def stopped_at_registration(directory):
    events = run(directory, "at-post")
    assert events == ["post", "inspect", "delete 4242"], events


def lost_reply(directory):
    assert run(directory, "lost-reply") == ["post"]
    assert run(directory, "restart", expected_status=1) == []
    marker = (directory / "journal/test-runner.pending").read_text().split()
    assert len(marker) == 3 and marker[2].startswith("test-runner-"), marker


def incomplete_registration(directory):
    pending = directory / "journal/test-runner.pending"
    for mode, api, removal in (("null-jit", "ok", ["delete 4242"]),
                               ("empty-jit", "absent", ["delete 4242", "lookup"]),
                               ("space-jit", "ok", ["delete 4242"]),
                               ("id-only-jit", "ok", ["delete 4242"])):
        assert run(directory, mode, api=api) == ["post", *removal, "sleep 30"]
        assert not pending.exists()

    # Shutdown interrupts the cleanup backoff; restart still owns the same ID.
    assert run(directory, "null-jit", api="down") == [
        "post", "delete 4242", "lookup", "sleep 60", "inspect", "delete 4242", "lookup"]
    assert pending.read_text().split()[-1] == "4242"
    assert run(directory, "restart") == ["inspect", "delete 4242", "post"]

    # An unusable ID is recovered by name and removed before any retry.
    assert run(directory, "unknown-id") == ["post", "lookup", "delete 4242"]
    assert not pending.exists()


def already_owned(directory):
    journal = directory / "journal"
    journal.mkdir()
    with (journal / "test-runner.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert run(directory, "restart", expected_status=1) == []


def surviving_helper(directory, mode):
    process, trace = start(directory, mode)
    try:
        helper = int(ready_line(process.stderr))
        if mode == "info-crash":
            assert run(directory, "restart", expected_status=1) == []
            process.kill()
            assert process.wait(timeout=5) == -signal.SIGKILL
        else:
            assert process.wait(timeout=5) == 0
        proc_fd = os.open(f"/proc/{helper}", os.O_RDONLY | os.O_DIRECTORY)
        try:
            assert run(directory, "restart") == ["post"]
            with open(os.open("stat", os.O_RDONLY, dir_fd=proc_fd)) as stat:
                state = stat.read().rpartition(") ")[2].split()[0]
            assert state not in ("Z", "X", "x"), f"{mode} helper exited ({state}) before the replacement registered"
        finally:
            os.close(proc_fd)
        expected = ["wipe"] if mode == "volume-stop" else []
        assert trace.read_text().splitlines() == expected
    finally:
        end_session(process)


def refused(directory, diagnostic, name="test-runner"):
    # A rejected start must exit 1 before it touches Docker or GitHub.
    process, trace = start(directory, "restart", name=name)
    try:
        _, err = process.communicate(timeout=15)
    except BaseException:
        end_session(process)
        raise
    assert process.returncode == 1, (name, process.returncode, err)
    assert trace.read_text() == "", (name, trace.read_text())
    assert diagnostic in err.decode(), (name, err)


def bad_name(directory, name):
    refused(directory, "invalid runner name", name=name)
    outside = [p.name for p in directory.iterdir() if p.suffix in (".lock", ".pending")]
    assert outside == [], outside


def bad_pending(directory, record):
    journal = directory / "journal"
    journal.mkdir()
    marker = journal / "test-runner.pending"
    marker.write_text(record)
    refused(directory, f"inspect the pending registration in {marker}")
    assert marker.read_text() == record


def volume(directory):
    # The wipe helper runs before registration and never sees the lock.
    assert run(directory, "volume") == ["wipe", "post", "run"]


def unusable(directory, api):
    # A stop during either retry keeps the name-only record. No helper sees
    # the lock, including the process-group stop during the empty-listing lag.
    events = run(directory, "unusable", api=api)
    assert events == ["post", "lookup", "sleep 60"], (api, events)
    marker = (directory / "journal/test-runner.pending").read_text().split()
    assert len(marker) == 3 and marker[2].startswith("test-runner-"), marker


def delete_failures(directory, api):
    # Non-404 DELETE failures skip the listing and retain the pending ID.
    events = run(directory, "at-post", remote="absent", api=api)
    assert events == ["post", "inspect", "delete 4242"], (api, events)
    marker = (directory / "journal/test-runner.pending").read_text().split()
    assert marker[-1] == "4242", (api, marker)


def pending(directory, mode, remote, api):
    first = run(directory, mode, remote, api)
    if mode == "at-post":
        expected = ["post", "inspect"]
        if remote == "absent":
            expected.extend(["delete 4242", "lookup"])
        assert first == expected, first
    else:
        assert first == ["post", "run"], first
    journal = directory / "journal"
    contents = [p.read_bytes() for p in journal.rglob("*") if p.is_file()]
    marker = journal / "test-runner.pending"
    assert marker.read_text().split()[-1] == "4242", first
    assert marker.stat().st_mode & 0o077 == 0
    assert all(b"ZW5jb2RlZA==" not in data for data in contents)
    for state, engine in (("active", "engine-one"), ("unknown", "engine-one"), ("absent", "other-engine")):
        events = run(directory, "restart", state, engine=engine)
        assert all(e not in events for e in ("post", "force", "delete 4242")), events
    events = run(directory, "restart")
    assert events == ["inspect", "delete 4242", "post"], events
    events = run(directory, "restart")
    assert events == ["post"], events


if __name__ == "__main__":
    check(stopped)
    check(stopped_at_registration)
    check(lost_reply)
    check(incomplete_registration)
    check(already_owned)
    for name in ("", "../escape", "a/b", "a b", "a*"):
        check(lambda d: bad_name(d, name))
    for record in ("other/project engine-one test-runner-1 4242\n",
                   "test/project engine-one test-runner-1 4242",
                   "test/project engine-one other-runner-1 4242\n",
                   "test/project\n"):
        check(lambda d: bad_pending(d, record))
    check(volume)
    for api in ("down", "absent"):
        check(lambda d: unusable(d, api))
    for api in ("bad-gateway", "hung"):
        check(lambda d: delete_failures(d, api))
    for mode in ("info-crash", "info-stop", "volume-stop"):
        check(lambda d: surviving_helper(d, mode))
    for mode, remote, api in (("at-run", "active", "ok"), ("at-post", "hung", "ok"),
                              ("at-post", "absent", "down"), ("crash", "active", "ok"),
                              ("group-stop", "active", "ok"), ("direct-stop", "active", "ok"),
                              ("direct-int", "active", "ok")):
        check(lambda d: pending(d, mode, remote, api))
    print("runner supervisor: bounded stop and restart cases passed")
