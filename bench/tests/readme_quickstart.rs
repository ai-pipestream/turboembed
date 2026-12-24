//! The README's quick start as a reader runs it: the section's own shell
//! blocks, in a fresh clone of the committed tree, with the system's C
//! compiler, the potion model fetched from Hugging Face, and the real
//! `turbo-bundle`, `turbo-kserve` and `grpcurl`.
//!
//! The shape of the section is checked on every run. The live replay
//! builds the library, the bundle tool and the server in release inside
//! the clone, which takes minutes and the network, so it runs where
//! `TURBO_TEST_README_QUICKSTART` is `1` and is skipped, with a line saying
//! so, where it is not. The release workflow's quick start job sets it
//! (tree/readme_quickstart.rs). The section fixes the listen address, so
//! the replay is one test.

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use turbo_scratch::Scratch;

/// Set to `1`, the replay must run in full.
const LIVE: &str = "TURBO_TEST_README_QUICKSTART";
/// The address the section's server listens on and its calls name.
const ADDR: &str = "127.0.0.1:8081";
/// The bundle the section makes, serves and calls by name.
const MODEL: &str = "potion-base-8M";
/// The width of that bundle's vectors.
const DIM: usize = 256;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_owned()
}

/// What a line of the README is while it is read.
enum At {
    Text,
    /// Inside an `sh` block, with its body so far.
    Shell(String),
    /// Inside a fenced block of another language.
    Fence,
}

/// The bodies of the `sh` blocks under the README heading `heading`, in
/// order.
fn shell_blocks(readme: &str, heading: &str) -> Vec<String> {
    let (mut inside, mut at, mut found) = (false, At::Text, Vec::new());
    for line in readme.split_inclusive('\n') {
        let bare = line.trim_end_matches('\n');
        // A `break` leaves `at` as the text it was.
        at = match std::mem::replace(&mut at, At::Text) {
            At::Shell(body) if bare == "```" => {
                found.push(body);
                At::Text
            }
            At::Shell(mut body) => {
                body.push_str(line);
                At::Shell(body)
            }
            At::Fence if bare.starts_with("```") => At::Text,
            At::Fence => At::Fence,
            At::Text if bare.starts_with("## ") && inside => break,
            At::Text if bare.starts_with("## ") => {
                inside = bare == heading;
                At::Text
            }
            At::Text if inside && bare == "```sh" => At::Shell(String::new()),
            At::Text if bare.starts_with("```") => At::Fence,
            At::Text => At::Text,
        };
    }
    assert!(!matches!(at, At::Shell(_)), "an sh block under {heading} is never closed");
    found
}

/// The section's five shell blocks: the C example, the bundle and server
/// builds, the server start, and the two `grpcurl` calls. The fifth, the
/// test suite the way CI runs it, is not part of a first run.
struct QuickStart {
    embed: String,
    build: String,
    serve: String,
    query: String,
}

fn quick_start(readme: &str) -> QuickStart {
    let blocks: [String; 5] = shell_blocks(readme, "## Quick start").try_into().unwrap_or_else(|found: Vec<String>| {
        panic!("the README's Quick start has {} sh blocks, the replay knows 5", found.len())
    });
    let [embed, build, serve, query, _tests] = blocks;
    QuickStart { embed, build, serve, query }
}

/// The services the README's gRPC server table lists, in its order.
fn listed_services(readme: &str) -> Vec<String> {
    let start = readme.find("\n## gRPC server\n").expect("the README has no gRPC server section");
    let section = &readme[start + 1..];
    let section = &section[..section[1..].find("\n## ").map_or(section.len(), |end| end + 1)];
    let rows = section.lines().filter_map(|line| line.strip_prefix("| `"));
    rows.map(|row| row[..row.find('`').expect("a table row with an unclosed service name")].to_owned()).collect()
}

/// The bytes of padded standard base64, as `grpcurl` writes a `bytes`
/// field.
fn base64(text: &str) -> Vec<u8> {
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let digit = |c: u8| {
        let at = DIGITS.iter().position(|&d| d == c);
        at.unwrap_or_else(|| panic!("{:?} is no base64 digit", c as char)) as u32
    };
    let (quads, rest) = text.as_bytes().as_chunks::<4>();
    assert!(rest.is_empty(), "base64 of {} characters", text.len());
    let mut bytes = Vec::with_capacity(quads.len() * 3);
    for quad in quads {
        let pad = quad.iter().rev().take_while(|&&c| c == b'=').count();
        assert!(pad <= 2, "a base64 group of {pad} pad characters");
        let n = quad[..4 - pad].iter().fold(0u32, |n, &c| n << 6 | digit(c)) << (6 * pad);
        bytes.extend_from_slice(&n.to_be_bytes()[1..4 - pad]);
    }
    bytes
}

/// What the C example printed, run on the cpu: its two vectors of the
/// test bundle's 32 values, whose dot product covers every value, so one
/// NaN or infinity anywhere shows in it.
fn check_embedded(stdout: &str) {
    assert!(stdout.lines().any(|line| line.starts_with("selected CPU device ")), "{stdout}");
    let vectors: Vec<&str> = stdout.lines().filter(|line| line.starts_with("2 vectors of 32 values;")).collect();
    let [line] = vectors[..] else { panic!("the C example printed no single line of two vectors:\n{stdout}") };
    let dot = line.rsplit("dot product ").next().unwrap().trim();
    assert!(dot.parse::<f32>().is_ok_and(f32::is_finite), "{line}");
}

/// What the section's two calls wrote: the service list, which names every
/// service of the README's table, then the `ModelInfer` reply with two
/// finite, nonzero vectors of the bundle's width.
fn check_replies(stdout: &str, services: &[String]) {
    let json_at = stdout.find("\n{").map(|at| at + 1).unwrap_or_else(|| panic!("no reply after the list:\n{stdout}"));
    let listed: Vec<&str> = stdout[..json_at].lines().collect();
    for service in services {
        assert!(listed.contains(&service.as_str()), "grpcurl list does not name {service}: {listed:?}");
    }
    let reply: Value = serde_json::from_str(&stdout[json_at..]).unwrap_or_else(|e| panic!("{e}:\n{stdout}"));
    assert_eq!(reply["modelName"], MODEL, "{reply}");
    assert_eq!(reply["outputs"], json!([{"name": "vectors", "datatype": "FP32", "shape": ["2", DIM.to_string()]}]));
    let raw = base64(reply["rawOutputContents"][0].as_str().unwrap_or_else(|| panic!("no raw output: {reply}")));
    let (words, rest) = raw.as_chunks::<4>();
    assert!(rest.is_empty() && words.len() == 2 * DIM, "{} bytes of raw output", raw.len());
    let values: Vec<f32> = words.iter().map(|word| f32::from_le_bytes(*word)).collect();
    assert!(values.iter().all(|v| v.is_finite()), "a value is not finite");
    for (row, vector) in values.chunks(DIM).enumerate() {
        assert!(vector.iter().any(|&v| v != 0.0), "vector {row} is all zero");
    }
}

/// A child that is killed and reaped when this is dropped, so a failed
/// replay leaves no server on the section's port.
struct Running(Child);

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// `bash -ec script` in `dir`, as a reader's shell runs it: no target
/// directory of this test's own build reaches the section's `cargo`.
fn bash(script: &str, dir: &Path) -> Command {
    let mut command = Command::new("bash");
    command.args(["-ec", script]).current_dir(dir);
    command.env_remove("CARGO_TARGET_DIR").env_remove("CARGO_BUILD_TARGET_DIR");
    command
}

/// Runs `script` in `dir` to its end and returns what it wrote to stdout;
/// its stderr, the builds' progress among it, goes to the test's.
fn run(name: &str, script: &str, dir: &Path) -> String {
    let out = bash(script, dir).stdin(Stdio::null()).stderr(Stdio::inherit()).output().unwrap();
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(out.status.success(), "the {name} block ended with {}:\n{script}\n{stdout}", out.status);
    stdout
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
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git").arg("-C").arg(dir).args(args).output().unwrap();
    assert!(out.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap().trim().to_owned()
}

#[test]
fn the_quick_start_keeps_the_blocks_the_replay_runs() {
    let readme = fs::read_to_string(root().join("README.md")).unwrap();
    let QuickStart { embed, build, serve, query } = quick_start(&readme);
    assert!(embed.contains("cargo build --release -p turbo ") && embed.contains(" docs/setup/embed.c "), "{embed}");
    assert!(embed.ends_with("\n./embed testdata/tiny-bert-bundle cpu model\n"), "{embed}");
    assert!(build.contains(&format!(" bundles/{MODEL}\n")) && build.contains(" -p turbo-kserve "), "{build}");
    // One command, which the replay starts with `exec`.
    assert!(serve.starts_with(&format!("target/release/turbo-kserve --listen {ADDR} ")), "{serve}");
    assert!(serve.lines().rev().skip(1).all(|line| line.ends_with('\\')), "{serve}");
    assert!(serve.contains(&format!("--model bundle=bundles/{MODEL},device=cpu,")), "{serve}");
    let calls: Vec<&str> = query.split("grpcurl ").skip(1).collect();
    assert!(calls.len() == 2 && calls.iter().all(|call| call.contains(ADDR)), "{query}");
    assert!(calls[0].trim_end().ends_with(" list") && calls[1].contains(&format!("\"model_name\": \"{MODEL}\"")));
    assert_eq!(listed_services(&readme).len(), 7, "the gRPC server table no longer lists seven services");
}

#[test]
fn the_decoder_reads_what_grpcurl_writes() {
    assert_eq!(base64("aGVsbG8="), b"hello");
    assert_eq!(base64("d29ybGQ="), b"world");
    assert_eq!(base64("aGk="), b"hi");
    assert_eq!(base64("AAAAAIA/"), [0, 0, 0, 0, 0x80, 0x3f]);
    assert_eq!(base64(""), b"");
}

#[test]
fn the_quick_start_runs_in_a_fresh_clone() {
    if std::env::var(LIVE).as_deref() != Ok("1") {
        eprintln!("skipped: {LIVE} is not 1, so the README's quick start did not run");
        return;
    }
    let scratch = Scratch::at(std::env::temp_dir().join(format!("turbo-readme-quickstart-{}", std::process::id())));
    fs::create_dir_all(&*scratch).unwrap();
    let tree = scratch.join("turboembed");
    let head = git(&root(), &["rev-parse", "HEAD"]);
    git(&scratch, &["clone", "--quiet", "--no-checkout", root().to_str().unwrap(), "turboembed"]);
    git(&tree, &["checkout", "--quiet", "--detach", &head]);
    let readme = fs::read_to_string(tree.join("README.md")).unwrap();
    let quick = quick_start(&readme);

    check_embedded(&run("C example", &quick.embed, &tree));
    run("bundle and server build", &quick.build, &tree);
    assert!(tree.join("bundles").join(MODEL).join("manifest.json").is_file(), "the build block made no bundle");

    let log_path = scratch.join("server.log");
    let log = File::create(&log_path).unwrap();
    let server = bash(&format!("exec {}", quick.serve), &tree)
        .stdin(Stdio::null())
        .stdout(log.try_clone().unwrap())
        .stderr(log)
        .spawn()
        .unwrap();
    let mut server = Running(server);
    let server_log = || fs::read_to_string(&log_path).unwrap_or_default();
    let deadline = Instant::now() + Duration::from_secs(120);
    while !server_log().lines().any(|line| line == "turbo-kserve: ready") {
        assert!(server.0.try_wait().unwrap().is_none(), "the server exited during startup:\n{}", server_log());
        assert!(Instant::now() < deadline, "the server was not ready within 120 s:\n{}", server_log());
        std::thread::sleep(Duration::from_millis(100));
    }

    let replies_path = scratch.join("replies.txt");
    let replies = File::create(&replies_path).unwrap();
    let calls = bash(&quick.query, &tree).stdin(Stdio::null()).stdout(replies).spawn().unwrap();
    let mut calls = Running(calls);
    let status = wait_within(&mut calls.0, Duration::from_secs(60));
    let stdout = fs::read_to_string(&replies_path).unwrap();
    assert!(status.is_some_and(|s| s.success()), "the calls ended with {status:?}:\n{stdout}\n{}", server_log());
    check_replies(&stdout, &listed_services(&readme));
    assert!(server.0.try_wait().unwrap().is_none(), "the server exited during the calls:\n{}", server_log());
}
