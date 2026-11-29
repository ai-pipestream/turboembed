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
case "${0##*/}:$1" in
  gh:api)
    case "$3" in
      POST)
        echo post >> "$trace"
        if [ "$mode" = restart ]; then
          exit 1
        fi
        if [ "$mode" = lost-reply ]; then kill -TERM "$owner"; exit 1; fi
        if [ "$mode" = at-post ]; then kill -TERM "$owner"; fi
        echo '4242 ZW5jb2RlZA=='
        ;;
      DELETE)
        echo "delete ${4##*/}" >> "$trace"
        [ "$api" = ok ] ;;
      GET)
        echo lookup >> "$trace"
        [ "$api" = ok ] && echo 4242 ;;
      *) exit 9 ;;
    esac ;;
  docker:info) echo "$fixture_engine" ;;
  docker:ps)
    echo inspect >> "$trace"
    case "$remote" in
      absent) ;;
      active) echo test-runner ;;
      unknown) exit 1 ;;
      hung) exec /bin/sleep 90 ;;
    esac ;;
  docker:run)
    case " $* " in *' --sig-proxy=false '*) :;; *) echo signal-proxy >> "$trace";; esac
    cat >/dev/null
    echo run >> "$trace"
    if [ "$mode" = group-stop ]; then echo attached; exec /bin/sleep 90; fi
    if [ "$mode" = crash ]; then kill -KILL "$owner"; else kill -TERM "$owner"; fi
    exit 125 ;;
  docker:rm)
    case " $* " in *' -f '*) echo force >> "$trace";; esac ;;
  sleep:*) kill -TERM "$owner" ;;
  *) exit 9 ;;
esac
"""


def run(directory, mode, remote="absent", api="ok", engine="engine-one", expected_status=None):
    trace = directory / "trace"
    trace.write_text("")
    env = dict(PATH=f"{directory}/bin:/usr/bin:/bin", HOME=str(directory),
               STATE_DIRECTORY=str(directory / "journal"), RUNNER_REPO="test/project",
               mode=mode, remote=remote, api=api, fixture_engine=engine, trace=str(trace))
    shell = os.environ.get("SUPERVISOR_SHELL", "/bin/sh")
    command = [shell, "-c", 'export owner=$$; exec "$@"', "_", shell, str(SCRIPT), "test-runner", "test"]
    process = subprocess.Popen(command, env=env, start_new_session=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        if mode == "group-stop":
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                if not selector.select(10) or process.stdout.readline() != b"attached\n":
                    raise AssertionError("Docker client did not reach its foreground wait")
            os.killpg(process.pid, signal.SIGTERM)
        _, err = process.communicate(timeout=15)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
    wanted = -signal.SIGKILL if mode == "crash" else 0
    assert process.returncode == (wanted if expected_status is None else expected_status), (mode, process.returncode, err)
    return trace.read_text().splitlines()


def check(case):
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        bin_dir = directory / "bin"
        bin_dir.mkdir()
        stub = bin_dir / "stub"
        stub.write_text(STUB)
        stub.chmod(0o755)
        for command in ("docker", "gh", "sleep"):
            (bin_dir / command).symlink_to(stub)
        case(directory)


def stopped(directory):
    events = run(directory, "at-run")
    assert events == ["post", "run", "inspect", "delete 4242"], events


def stopped_at_registration(directory):
    events = run(directory, "at-post")
    assert events == ["post", "inspect", "delete 4242"], events


def lost_reply(directory):
    assert run(directory, "lost-reply") == ["post"]
    assert run(directory, "restart", expected_status=1) == []
    marker = (directory / "journal/test-runner.pending").read_text().split()
    assert len(marker) == 3 and marker[2].startswith("test-runner-"), marker


def already_owned(directory):
    journal = directory / "journal"
    journal.mkdir()
    with (journal / "test-runner.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert run(directory, "restart", expected_status=1) == []


def pending(directory, mode, remote, api):
    first = run(directory, mode, remote, api)
    assert "force" not in first, first
    if remote != "absent":
        assert "delete 4242" not in first, first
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
    check(already_owned)
    for mode, remote, api in (("at-run", "active", "ok"), ("at-run", "hung", "ok"),
                              ("at-run", "absent", "down"), ("crash", "active", "ok"),
                              ("group-stop", "active", "ok")):
        check(lambda d: pending(d, mode, remote, api))
    print("runner supervisor: bounded stop and restart cases passed")
