//! Record and check CPU exercises using the same generated
//! clients and recipes as the workbench. Other blocks retain their figures.

use super::{Failure, report};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use turbo_manual::{BlockKind, MANUAL_DIR, Manual, Options};

pub(super) fn record(args: &[String]) -> Result<(), Failure> {
    let mode: Vec<&str> = args.iter().map(String::as_str).collect();
    let (kind, args) =
        mode.split_first().ok_or_else(|| Failure::Usage("choose --embeddings, --money, --values or --text".into()))?;
    if !matches!(*kind, "--embeddings" | "--money" | "--values" | "--text") {
        return Err(Failure::Usage("choose --embeddings, --money, --values or --text".into()));
    }
    let command: Vec<&str> = match args {
        ["--check"] => vec!["check"],
        ["--server", url, "--server-commit", commit] => vec!["record", url, commit],
        _ => {
            return Err(Failure::Usage(
                "record expects --embeddings, --money, --values or --text and either --check or --server URL --server-commit SHA".into(),
            ));
        }
    };
    let root = Path::new(MANUAL_DIR);
    let manual = match Manual::from_dir(root, &Options::default()) {
        Ok(manual) => manual,
        Err(errors) => return report(root, errors),
    };
    run(&manual, kind, &command).map(|_| ())
}

pub(super) fn run(manual: &Manual, kind: &str, command: &[&str]) -> Result<usize, Failure> {
    let mut list = String::new();
    for lesson in &manual.lessons {
        let runs = lesson.blocks.iter().filter(|b| b.kind == BlockKind::Run);
        for (i, block) in runs.enumerate() {
            let keys: &[&str] = match block.name.as_str() {
                "normalize" if matches!(kind, "--text" | "--recorded") => &["text", "query", "step", "normalize-query"],
                "pairs" if matches!(kind, "--text" | "--recorded") => &["pair", "step"],
                "stems" if matches!(kind, "--text" | "--recorded") => &["text", "query", "language"],
                "tokens" if matches!(kind, "--text" | "--recorded") => &["text", "model"],
                "views" if matches!(kind, "--text" | "--recorded") => &["text", "step", "fold"],
                "offsets" if matches!(kind, "--text" | "--recorded") => &["text", "offsets"],
                "values" if matches!(kind, "--values" | "--recorded") => &["text"],
                "filters" if matches!(kind, "--values" | "--recorded") => &["query", "today"],
                "money" if matches!(kind, "--money" | "--recorded") => {
                    &["text", "sample", "step", "home-country", "target-currency", "publication-date", "convert-from"]
                }
                "embed" | "clients" | "nearest" | "cosine" | "centroids" | "kmeans"
                    if matches!(kind, "--embeddings" | "--recorded") =>
                {
                    &["model", "text", "query", "example", "k", "seed", "restarts"]
                }
                _ => continue,
            };
            let mut fields = vec![lesson.slug.clone(), (i + 1).to_string(), block.name.clone()];
            for (key, value) in &block.settings {
                if keys.contains(&key.as_str()) {
                    fields.push(format!("{key} {value}"));
                }
            }
            if fields.len() == 3 || fields.iter().any(|s| s.contains(['\t', '\r', '\n'])) {
                return Err(Failure::Usage(format!("unsupported recording settings in {}", lesson.slug)));
            }
            list.push_str(&fields.join("\t"));
            list.push('\n');
        }
    }
    if list.is_empty() {
        return Err(Failure::Usage("no matching exercises to record".into()));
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
        return Err(Failure::Usage("recordings failed".into()));
    }
    // One script and a binary answer with its note per listed block.
    Ok(1 + 2 * list.lines().count())
}
