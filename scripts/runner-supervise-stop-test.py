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
    attached = mode in ("group-stop", "direct-stop", "direct-int", "crash")
    try:
        if attached:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                assert selector.select(10), "Docker client did not attach"
                assert process.stdout.readline() == b"attached\n"
            if mode == "crash":
                process.kill()
                process.wait(timeout=5)
                # The attached stub is still running. A replacement must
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
        # A surviving client can still own the pipes after the supervisor exits.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.communicate()
        raise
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


def already_owned(directory):
    journal = directory / "journal"
    journal.mkdir()
    with (journal / "test-runner.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert run(directory, "restart", expected_status=1) == []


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
    check(already_owned)
    for mode, remote, api in (("at-run", "active", "ok"), ("at-post", "hung", "ok"),
                              ("at-post", "absent", "down"), ("crash", "active", "ok"),
                              ("group-stop", "active", "ok"), ("direct-stop", "active", "ok"),
                              ("direct-int", "active", "ok")):
        check(lambda d: pending(d, mode, remote, api))
    print("runner supervisor: bounded stop and restart cases passed")
