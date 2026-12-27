//! Record and check the CPU embedding exercises using the same generated
//! clients and recipes as the workbench. Other blocks retain their figures.

use super::{Failure, report};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use turbo_manual::{BlockKind, MANUAL_DIR, Manual, Options};

pub(super) fn record(args: &[String]) -> Result<(), Failure> {
    let mode: Vec<&str> = args.iter().map(String::as_str).collect();
    let command: Vec<&str> = match mode.as_slice() {
        ["--embeddings", "--check"] => vec!["check"],
        ["--embeddings", "--server", url, "--server-commit", commit] => vec!["record", url, commit],
        _ => {
            return Err(Failure::Usage(
                "record expects --embeddings and either --check or --server URL --server-commit SHA".into(),
            ));
        }
    };
    let root = Path::new(MANUAL_DIR);
    let manual = match Manual::from_dir(root, &Options::default()) {
        Ok(manual) => manual,
        Err(errors) => return report(root, errors),
    };
    run(&manual, &command).map(|_| ())
}

pub(super) fn run(manual: &Manual, command: &[&str]) -> Result<usize, Failure> {
    let mut list = String::new();
    for lesson in &manual.lessons {
        let runs = lesson.blocks.iter().filter(|b| b.kind == BlockKind::Run);
        for (i, block) in runs.enumerate() {
            if !matches!(block.name.as_str(), "embed" | "clients" | "nearest" | "cosine" | "centroids" | "kmeans") {
                continue;
            }
            if matches!(block.name.as_str(), "nearest" | "centroids")
                && block.settings.iter().any(|(k, v)| k == "model" && v == "potion-multilingual-128M")
            {
                continue;
            }
            let mut fields = vec![lesson.slug.clone(), (i + 1).to_string(), block.name.clone()];
            for (key, value) in &block.settings {
                if matches!(key.as_str(), "text" | "query" | "example" | "k" | "seed" | "restarts") {
                    fields.push(format!("{key} {value}"));
                } else if key == "model" && value != "potion-base-8M" {
                    return Err(Failure::Usage(format!("{} needs a different recording model", lesson.slug)));
                }
            }
            if fields.len() == 3 || fields.iter().any(|s| s.contains(['\t', '\r', '\n'])) {
                return Err(Failure::Usage(format!("unsupported embedding settings in {}", lesson.slug)));
            }
            list.push_str(&fields.join("\t"));
            list.push('\n');
        }
    }
    if list.is_empty() {
        return Err(Failure::Usage("no embedding exercises to record".into()));
    }
    let mut child = Command::new("node")
        .arg("demo/web/record-embeddings.mjs")
        .args(command)
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| Failure::Usage(format!("starting the recorder: {e}")))?;
    let sent = child.stdin.take().unwrap().write_all(list.as_bytes());
    let status = child.wait().map_err(|e| Failure::Usage(format!("waiting for the recorder: {e}")))?;
    if !status.success() || sent.is_err() {
        return Err(Failure::Usage("embedding recordings failed".into()));
    }
    // One script and a binary answer with its note per listed block.
    Ok(1 + 2 * list.lines().count())
}
