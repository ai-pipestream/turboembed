//! User docs describe the software, not the tracker: a page listed in
//! `CLEAN` carries no issue or pull request reference such as `#1234`.
//! A page joins the list once its references are gone.

use crate::common::workspace;

/// Pages that must stay free of issue references.
const CLEAN: &[&str] = &["docs/analysis-features.md", "docs/licences.md", "docs/sentiment.md"];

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
    found
}

#[test]
fn issue_refs_finds_references_and_skips_entities_and_fragments() {
    assert_eq!(issue_refs("fixed in #1234, see (#321)."), vec!["#1234", "#321"]);
    assert_eq!(issue_refs("`#913` and #42 and #12345"), vec!["#913"]);
    assert!(issue_refs("&#8212; a/#1234 x#1234 #1234a [x](#audit-326)").is_empty());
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
