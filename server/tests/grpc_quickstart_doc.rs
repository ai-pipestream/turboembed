//! `docs/grpc-quickstart.md` as a reader runs it: the guide's own shell
//! blocks, the real `turbo-kserve` binary and the real `grpcurl`, once with
//! the checkout's protos and once with the packaged proto archive.
//!
//! The shape of the guide is checked on every run. The live replay needs
//! `grpcurl` and a packaged archive, which the proto lane has, so it runs
//! where `TURBO_TEST_GRPC_QUICKSTART_ARCHIVE` names that archive and is
//! skipped, with a line saying so, where the variable is unset. The guide
//! fixes the listen address, so the replay is one test and its two rounds
//! run one after the other.
#![cfg(unix)]

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use serde_json::Value;
use turbo_scratch::Scratch;

/// The packaged proto archive (`turboembed-proto-<tag>.tar.gz`) of
/// `scripts/package-proto-stubs.sh`. Set, the replay must run in full.
const ARCHIVE: &str = "TURBO_TEST_GRPC_QUICKSTART_ARCHIVE";
/// The address every command in the guide names.
const ADDR: &str = "127.0.0.1:8081";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_owned()
}

/// The bodies of the guide's fenced blocks in language `lang`, in order.
fn blocks(guide: &str, lang: &str) -> Vec<String> {
    let open = format!("```{lang}");
    let (mut found, mut body) = (Vec::new(), None::<String>);
    for line in guide.split_inclusive('\n') {
        match &mut body {
            None if line.trim_end_matches('\n') == open => body = Some(String::new()),
            None => {}
            Some(text) if line.trim_end_matches('\n') == "```" => {
                found.push(std::mem::take(text));
                body = None;
            }
            Some(text) => text.push_str(line),
        }
    }
    assert!(body.is_none(), "a {lang} block in the guide is never closed");
    found
}

/// The guide's seven shell blocks: the server start, the proto path in a
/// checkout and in a release archive, and the four calls.
struct Guide {
    startup: String,
    source_setup: String,
    release_setup: String,
    calls: [(&'static str, String); 4],
}

fn guide() -> Guide {
    let text = fs::read_to_string(root().join("docs/grpc-quickstart.md")).unwrap();
    let shell: [String; 7] = blocks(&text, "sh")
        .try_into()
        .unwrap_or_else(|found: Vec<String>| panic!("the guide has {} sh blocks, the replay knows 7", found.len()));
    let [startup, source_setup, release_setup, minimal, default, stream, pii] = shell;
    Guide {
        startup,
        source_setup,
        release_setup,
        calls: [("minimal", minimal), ("default", default), ("stream", stream), ("pii", pii)],
    }
}

/// Python's truth of a JSON value: what the fields of a proto3 reply are
/// when unset (absent, false, 0, empty) is false.
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// The JSON messages `grpcurl` wrote to `path`, one after another.
fn messages(path: &Path) -> Vec<Value> {
    let text = fs::read_to_string(path).unwrap();
    serde_json::Deserializer::from_str(&text)
        .into_iter()
        .collect::<Result<_, _>>()
        .unwrap_or_else(|e| panic!("{}: {e}\n{text}", path.display()))
}

/// The `complete` event of a progressive call that started, made layers
/// ready, failed no step and ended with its receipt.
fn progressive(path: &Path) -> Value {
    let events = messages(path);
    let has = |key: &str| events.iter().any(|event| event.get(key).is_some());
    assert!(events.first().is_some_and(|event| event.get("started").is_some()), "{events:?}");
    assert!(has("layersReady") && !has("stepFailed"), "{events:?}");
    assert!(events.last().is_some_and(|event| event.get("receipt").is_some()), "{events:?}");
    events[events.len() - 2]["complete"].clone()
}

/// The annotations of the typed result's layers that `keep` accepts.
fn annotations<'a>(typed: &'a Value, keep: impl Fn(&Value) -> bool + 'a) -> impl Iterator<Item = &'a Value> {
    let layers = typed["layers"].as_array().into_iter().flatten().filter(move |layer| keep(layer));
    layers.flat_map(|layer| layer["annotations"].as_array().into_iter().flatten())
}

/// What the guide says each call answers, read from the four files the
/// replay wrote in `work`.
fn check_replies(work: &Path) {
    let basic = progressive(&work.join("minimal.json"));
    assert!(truthy(&basic["graph"]) && basic.get("typed").is_none(), "{basic}");

    let typed = progressive(&work.join("default.json"))["typed"].clone();
    assert_eq!(typed["offsets"], "OFFSET_MODE_CODE_POINT");
    let kinds: Vec<&String> =
        annotations(&typed, |_| true).flat_map(|ann| ann.as_object().into_iter().flat_map(|o| o.keys())).collect();
    for kind in ["sentence", "token", "entity", "chunk"] {
        assert!(kinds.iter().any(|k| *k == kind), "no {kind} annotation among {kinds:?}");
    }
    let mut chunks = annotations(&typed, |layer| layer["anchorLayer"] == "turbo:chunks");
    assert!(
        chunks.any(|ann| ann["vector"]["dim"].as_u64().is_some_and(|dim| dim > 0) && !truthy(&ann["vector"]["empty"])),
        "no chunk carries a vector: {typed}"
    );

    let replies = messages(&work.join("stream.json"));
    let ids: Vec<&Value> = replies.iter().map(|reply| &reply["id"]).collect();
    assert_eq!(ids, ["s1", "s2", "s3"], "{replies:?}");
    let first = &replies[0]["vectors"]["tokens"];
    assert!(first.is_object() && !truthy(&first["truncated"]), "{}", replies[0]);
    let tokens = &replies[1]["vectors"]["tokens"];
    assert!(
        truthy(&tokens["truncated"]) && tokens["kept"].as_u64().is_some_and(|kept| (1..=8).contains(&kept)),
        "{tokens}"
    );
    assert!(truthy(&replies[2]["failure"]["message"]), "{}", replies[2]);

    let withheld = progressive(&work.join("pii.json"))["typed"].clone();
    assert!(
        !truthy(&withheld["rawText"]) && withheld["withheldTextLen"].as_u64().is_some_and(|len| len > 0),
        "{withheld}"
    );
    let findings: Vec<&Value> =
        annotations(&withheld, |layer| layer["id"] == "turbo:pii").filter(|ann| ann.get("pii").is_some()).collect();
    assert!(!findings.is_empty(), "{withheld}");
    for finding in findings {
        assert!(truthy(&finding["spans"]) && finding["pii"]["value"].get("withheld").is_some(), "{finding}");
    }
}

/// A child that is killed and reaped when this is dropped, so a failed
/// replay leaves no server on the guide's port.
struct Running(Child);

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// `bash -ec script` in `work`, with the built `turbo-kserve` first on the
/// path the way the guide's commands name it.
fn bash(script: &str, work: &Path) -> Command {
    let built = Path::new(env!("CARGO_BIN_EXE_turbo-kserve")).parent().unwrap();
    let path = std::env::var("PATH").unwrap_or_default();
    let mut command = Command::new("bash");
    command.args(["-ec", script]).current_dir(work).env("PATH", format!("{}:{path}", built.display()));
    command
}

/// The child's exit status, or `None` once `limit` has passed.
fn wait_within(child: &mut Child, limit: Duration) -> Option<ExitStatus> {
    let deadline = Instant::now() + limit;
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            return Some(status);
        }
        if Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// One round of the guide in a fresh directory: start the server with the
/// guide's command, wait for it, run the four calls with the protos of the
/// checkout (`archive` is `None`) or of the unpacked archive, and check
/// what they answered.
fn replay(guide: &Guide, archive: Option<&Path>) {
    let tag = if archive.is_some() { "packaged" } else { "checkout" };
    let scratch =
        Scratch::at(std::env::temp_dir().join(format!("turbo-kserve-quickstart-{}-{tag}", std::process::id())));
    fs::create_dir_all(&*scratch).unwrap();
    let (work, setup) = match archive {
        None => {
            std::os::unix::fs::symlink(root().join("server"), scratch.join("server")).unwrap();
            (scratch.to_path_buf(), &guide.source_setup)
        }
        Some(archive) => {
            let unpacked = Command::new("tar").arg("-xzf").arg(archive).arg("-C").arg(&*scratch).status().unwrap();
            assert!(unpacked.success(), "tar could not unpack {}", archive.display());
            let name = archive.file_name().unwrap().to_str().unwrap();
            (scratch.join(name.strip_suffix(".tar.gz").expect("a .tar.gz archive")), &guide.release_setup)
        }
    };
    fs::create_dir(work.join("bundles")).unwrap();
    std::os::unix::fs::symlink(root().join("testdata/tiny-bert-bundle"), work.join("bundles/potion-base-8M")).unwrap();

    let log = File::create(work.join("server.log")).unwrap();
    let server = bash(&format!("exec {}", guide.startup), &work)
        .stdin(Stdio::null())
        .stdout(log.try_clone().unwrap())
        .stderr(log)
        .spawn()
        .unwrap();
    let mut server = Running(server);
    let server_log = || fs::read_to_string(work.join("server.log")).unwrap_or_default();

    let healthy =
        || bash(&format!("turbo-kserve health --addr {ADDR} >/dev/null 2>&1"), &work).status().unwrap().success();
    let up = (0..50).any(|_| {
        healthy() || {
            std::thread::sleep(Duration::from_millis(200));
            false
        }
    });
    assert!(up, "{tag}: the guide's server never answered a health check:\n{}", server_log());
    assert!(
        server.0.try_wait().unwrap().is_none(),
        "{tag}: the guide's server exited during startup:\n{}",
        server_log()
    );

    // The setup line and the calls share one shell, so they share `$proto`.
    let mut script = setup.clone();
    for (name, call) in &guide.calls {
        script.push_str(&format!("{{\n{call}}} >{name}.json\n"));
    }
    let mut calls = Running(bash(&script, &work).stdin(Stdio::null()).spawn().unwrap());
    let status = wait_within(&mut calls.0, Duration::from_secs(60));
    assert!(status.is_some_and(|s| s.success()), "{tag}: the guide's calls ended with {status:?}:\n{}", server_log());

    check_replies(&work);
}

#[test]
fn the_guide_keeps_its_seven_shell_blocks_and_the_python_client_file() {
    let guide = guide();
    assert!(guide.startup.contains(&format!("turbo-kserve --listen {ADDR}")), "{}", guide.startup);
    assert!(guide.source_setup.contains("proto=") && guide.release_setup.contains("proto="));
    for (name, call) in &guide.calls {
        assert!(call.contains("grpcurl ") && call.contains(ADDR), "the {name} block is no grpcurl call:\n{call}");
    }
    let text = fs::read_to_string(root().join("docs/grpc-quickstart.md")).unwrap();
    let client = fs::read_to_string(root().join("clients/python/quickstart_smoke.py")).unwrap();
    assert_eq!(blocks(&text, "python"), [client], "the guide's Python block is not clients/python/quickstart_smoke.py");
}

#[test]
fn the_published_grpcurl_calls_run_against_a_live_server() {
    let Some(archive) = std::env::var_os(ARCHIVE).filter(|v| !v.is_empty()).map(PathBuf::from) else {
        eprintln!("skipped: {ARCHIVE} names no packaged proto archive, so the guide's calls did not run");
        return;
    };
    assert!(archive.is_file(), "{ARCHIVE} names no file: {}", archive.display());
    let guide = guide();
    replay(&guide, None);
    replay(&guide, Some(&archive));
}
