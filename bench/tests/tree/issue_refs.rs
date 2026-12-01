//! User docs describe the software, not the tracker: a page listed in
//! `CLEAN` carries no issue or pull request reference, including a bare
//! `#1234`, a qualified `owner/repo#123`, or a link to this repository's tracker.
//! A page joins the list once its references are gone.

use crate::common::workspace;

/// Pages that must stay free of issue references.
const CLEAN: &[&str] = &[
    "README.md",
    "clients/java-panama/README.md",
    "docs/analysis-features.md",
    "docs/grpc-analysis.md",
    "docs/grpc-catalog.md",
    "docs/grpc-sink.md",
    "docs/grpc-vocabulary.md",
    "docs/grpc.md",
    "docs/integration.md",
    "docs/kserve.md",
    "docs/licences.md",
    "docs/release.md",
    "docs/sentiment.md",
    "docs/setup/bundles.md",
];

/// Bare three- to five-digit references, qualified references, and tracker links.
fn issue_refs(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut found = Vec::new();
    for (at, &b) in bytes.iter().enumerate() {
        if b != b'#' {
            continue;
        }
        let digits = bytes[at + 1..].iter().take_while(|c| c.is_ascii_digit()).count();
        let end = at + 1 + digits;
        let joined = bytes.get(end).is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_');
        if digits == 0 || joined {
            continue;
        }
        if let Some(start) = qualified_start(&bytes[..at]) {
            found.push(text[start..end].to_owned());
        } else if (3..=5).contains(&digits)
            && (at == 0 || !matches!(bytes[at - 1], b'&' | b'/') && !bytes[at - 1].is_ascii_alphanumeric())
        {
            found.push(text[at..end].to_owned());
        }
    }
    found.extend(tracker_links(text));
    found
}

/// Find the start of a whole `owner/repo` immediately before the hash.
fn qualified_start(prefix: &[u8]) -> Option<usize> {
    let repo_len = prefix.iter().rev().take_while(|&&b| is_name_byte(b)).count();
    let slash = prefix.len().checked_sub(repo_len + 1)?;
    if repo_len == 0 || prefix[slash] != b'/' {
        return None;
    }
    let owner_len = prefix[..slash].iter().rev().take_while(|&&b| is_name_byte(b)).count();
    let start = slash - owner_len;
    let before_owner = &prefix[..start];
    // A path prefix or Markdown link destination can carry a numeric fragment.
    (owner_len > 0 && ![b"/".as_slice(), b"](", b"](<"].iter().any(|suffix| before_owner.ends_with(suffix)))
        .then_some(start)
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
    assert_eq!(issue_refs("`#913` and #42 and #123456"), vec!["#913"]);
    assert!(issue_refs("&#8212; a/#1234 x#1234 #1234a [x](#audit-326)").is_empty());
}

#[test]
fn issue_refs_finds_qualified_and_five_digit_references() {
    assert_eq!(
        issue_refs("See (owner/repo#7), `other-org/model.data#12345`, and #12345."),
        vec!["owner/repo#7", "other-org/model.data#12345", "#12345"]
    );
    assert!(issue_refs("&#12345; a/#12345 name#12345 https://example.invalid/owner/repo#12345").is_empty());
    assert!(issue_refs("[link](owner/repo#12345) [link](<owner/repo#12345>)").is_empty());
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
    let mut bad = Vec::new();
    for page in CLEAN {
        let text = std::fs::read_to_string(root.join(page)).unwrap();
        for (n, line) in text.lines().enumerate() {
            for r in issue_refs(line) {
                bad.push(format!("{page}:{}: {r}", n + 1));
            }
        }
    }
    assert!(bad.is_empty(), "issue references in user docs:\n  {}", bad.join("\n  "));
}
