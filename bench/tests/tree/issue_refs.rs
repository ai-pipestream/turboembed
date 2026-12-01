//! User docs describe the software, not the tracker: `README.md`, every
//! page directly under `docs/` and `docs/setup/`, and each client's
//! `README.md` carry no issue or pull request reference, neither a bare
//! `#1234` nor a link to an issue or pull request of this repository.
//! Pages in `docs/receipts/` and other subdirectories are not user docs.

use std::path::Path;

use crate::common::workspace;

/// The `.md` files directly inside `dir`, relative to `root`.
fn markdown_in(root: &Path, dir: &str) -> Vec<String> {
    std::fs::read_dir(root.join(dir))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| n.ends_with(".md"))
        .map(|n| format!("{dir}/{n}"))
        .collect()
}

/// Every page this check covers, sorted.
fn user_pages(root: &Path) -> Vec<String> {
    let mut pages = vec!["README.md".to_owned()];
    pages.extend(markdown_in(root, "docs"));
    pages.extend(markdown_in(root, "docs/setup"));
    for client in std::fs::read_dir(root.join("clients")).unwrap() {
        let readme = client.unwrap().path().join("README.md");
        if readme.is_file() {
            pages.push(readme.strip_prefix(root).unwrap().to_string_lossy().into_owned());
        }
    }
    pages.sort();
    pages
}

/// Each `#NNN` or `#NNNN` in `text` that reads as an issue reference: the
/// `#` does not follow a letter, a digit, `&` or `/` (an HTML entity or a
/// URL fragment), and the digits are not followed by another letter or digit.
fn issue_refs(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut found = Vec::new();
    for (at, &b) in bytes.iter().enumerate() {
        if b != b'#' {
            continue;
        }
        if at > 0 {
            let before = bytes[at - 1];
            if before.is_ascii_alphanumeric() || before == b'&' || before == b'/' {
                continue;
            }
        }
        let digits = bytes[at + 1..].iter().take_while(|c| c.is_ascii_digit()).count();
        let end = at + 1 + digits;
        let joined = bytes.get(end).is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_');
        if (3..=4).contains(&digits) && !joined {
            found.push(text[at..end].to_owned());
        }
    }
    found.extend(tracker_links(text));
    found
}

/// Each link to an issue or pull request of this repository, such as
/// `github.com/ai-pipestream/turboembed/issues/1234` or `.../pull/1234`.
/// The owner must be a whole name, so `example-ai-pipestream/...` is not one.
fn tracker_links(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    for kind in ["issues/", "pull/", "pulls/"] {
        let stem = format!("ai-pipestream/turboembed/{kind}");
        let mut from = 0;
        while let Some(at) = text[from..].find(&stem) {
            let start = from + at;
            let digits = text[start + stem.len()..].bytes().take_while(u8::is_ascii_digit).count();
            let end = start + stem.len() + digits;
            let owner_starts = start == 0 || !is_name_byte(text.as_bytes()[start - 1]);
            if digits > 0 && owner_starts {
                found.push(text[start..end].to_owned());
            }
            from = end;
        }
    }
    found
}

/// A byte that can continue a GitHub owner name.
fn is_name_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.'
}

#[test]
fn issue_refs_finds_references_and_skips_entities_and_fragments() {
    assert_eq!(issue_refs("fixed in #1234, see (#321)."), vec!["#1234", "#321"]);
    assert_eq!(issue_refs("`#913` and #42 and #12345"), vec!["#913"]);
    assert!(issue_refs("&#8212; a/#1234 x#1234 #1234a [x](#audit-326)").is_empty());
}

#[test]
fn issue_refs_finds_links_to_issues_and_pull_requests() {
    let issue = "[tracker](https://github.com/ai-pipestream/turboembed/issues/2958)";
    let pull = "[change](https://github.com/ai-pipestream/turboembed/pull/2958/files)";
    assert_eq!(issue_refs(issue), vec!["ai-pipestream/turboembed/issues/2958"]);
    assert_eq!(issue_refs(pull), vec!["ai-pipestream/turboembed/pull/2958"]);
    assert!(issue_refs("[repo](https://github.com/ai-pipestream/turboembed/issues)").is_empty());
    assert!(issue_refs("[other](https://github.com/acme/thing/issues/12)").is_empty());
    assert!(issue_refs("[fork](https://github.com/example-ai-pipestream/turboembed/issues/2958)").is_empty());
    assert_eq!(issue_refs("See ai-pipestream/turboembed/issues/7."), vec!["ai-pipestream/turboembed/issues/7"]);
}

#[test]
fn clean_docs_carry_no_issue_references() {
    let root = workspace();
    let pages = user_pages(&root);
    assert!(pages.len() > 90, "expected the README, the docs and the client READMEs, found {}", pages.len());
    let mut bad = Vec::new();
    for page in &pages {
        let text = std::fs::read_to_string(root.join(page)).unwrap();
        for (n, line) in text.lines().enumerate() {
            for r in issue_refs(line) {
                bad.push(format!("{page}:{}: {r}", n + 1));
            }
        }
    }
    assert!(bad.is_empty(), "issue references in user docs:\n  {}", bad.join("\n  "));
}
