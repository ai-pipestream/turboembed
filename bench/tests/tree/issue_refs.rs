//! User docs describe the software, not the tracker: a page listed in
//! `CLEAN` carries no issue or pull request reference, neither a bare
//! `#1234` nor a link to an issue or pull request of this repository.
//! A page joins the list once its references are gone.

use std::{collections::HashMap, ops::Range};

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
fn line_issue_refs(text: &str, mut in_markdown_destination: impl FnMut(usize) -> bool) -> Vec<String> {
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
        let start = if let Some(start) = qualified_start(&bytes[..at]) {
            start
        } else if (3..=5).contains(&digits)
            && (at == 0 || !matches!(bytes[at - 1], b'&' | b'/') && !bytes[at - 1].is_ascii_alphanumeric())
        {
            at
        } else {
            continue;
        };
        if !in_markdown_destination(at) && !html_href_start(&text[..start]) && !shell_prefix_pattern(&text[..at]) {
            found.push(text[start..end].to_owned());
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
    (owner_len > 0 && !prefix[..start].ends_with(b"/")).then_some(start)
}

/// Detect a fragment at the start of an HTML href value.
fn html_href_start(prefix: &str) -> bool {
    let Some(attr) = prefix.trim_end_matches(['\'', '"']).trim_end().strip_suffix('=') else {
        return false;
    };
    let Some((_, tag)) = attr.rsplit_once('<') else { return false };
    !tag.contains('>') && tag.split_ascii_whitespace().next_back().is_some_and(|s| s.eq_ignore_ascii_case("href"))
}

/// Return just the destination, leaving link labels and titles visible to the scan.
fn markdown_destination(text: &str, start: usize) -> Option<Range<usize>> {
    let mut tail = text[start..].trim_start_matches([' ', '\t', '\r']);
    if let Some(next_line) = tail.strip_prefix('\n') {
        tail = next_line.trim_start_matches([' ', '\t']);
    }
    let start = text.len() - tail.len();
    if let Some(angle) = tail.strip_prefix('<') {
        let end = angle.find(['>', '\n', '<'])?;
        return (angle.as_bytes()[end] == b'>').then_some(start + 1..start + 1 + end);
    }

    let mut depth = 0;
    let mut escaped = false;
    for (at, ch) in tail.char_indices() {
        if ch.is_ascii_whitespace() || (!escaped && ch == ')' && depth == 0) {
            return Some(start..start + at);
        }
        if escaped {
            escaped = false;
        } else {
            match ch {
                '(' => depth += 1,
                ')' => depth -= 1,
                '\\' => escaped = true,
                _ => {}
            }
        }
    }
    Some(start..text.len())
}

/// Code spans pair equal backtick runs within a paragraph. A different run
/// length inside a matched span is literal text.
fn code_spans(text: &str) -> Vec<Range<usize>> {
    let mut runs = Vec::new();
    let mut paragraph = 0;
    let mut offset = 0;
    for line in text.split_inclusive('\n') {
        if line.trim_ascii().is_empty() {
            paragraph += 1;
        }
        let mut at = offset;
        for chunk in line.as_bytes().chunk_by(|a, b| (*a == b'`') == (*b == b'`')) {
            let end = at + chunk.len();
            if chunk[0] == b'`' {
                let escapes = text.as_bytes()[offset..at].iter().rev().take_while(|&&b| b == b'\\').count();
                runs.push((paragraph, at..end, escapes % 2));
            }
            at = end;
        }
        offset += line.len();
    }

    // Index the nearest possible closer so unmatched runs need no rescanning.
    let mut next_run = HashMap::new();
    let mut closers = vec![None; runs.len()];
    for (index, (paragraph, run, escaped)) in runs.iter().enumerate().rev() {
        closers[index] = next_run.get(&(*paragraph, run.len() - escaped)).copied();
        next_run.insert((*paragraph, run.len()), index);
    }

    let mut spans = Vec::new();
    let mut index = 0;
    while index < runs.len() {
        if let Some(close) = closers[index] {
            spans.push(runs[index].1.end..runs[close].1.start);
            index = close + 1;
        } else {
            index += 1;
        }
    }
    spans
}

fn markdown_destinations(text: &str) -> Vec<Range<usize>> {
    let mut starts: Vec<_> = text.match_indices("](").map(|(at, _)| at + 2).collect();
    let mut offset = 0;
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim_start_matches(' ');
        let indent = line.len() - trimmed.len();
        if indent <= 3
            && let Some(label) = trimmed.strip_prefix('[')
            && let Some((name, rest)) = label.split_once(']')
            && !name.is_empty()
            && rest.starts_with(':')
        {
            starts.push(offset + indent + name.len() + 3);
        }
        offset += line.len();
    }

    starts.sort_unstable();
    let mut code = code_spans(text).into_iter().peekable();
    let mut spans: Vec<_> = starts
        .into_iter()
        .filter(|start| {
            // The closing bracket determines whether the link syntax is literal.
            let bracket = start - 2;
            while code.peek().is_some_and(|span| span.end <= bracket) {
                code.next();
            }
            !code.peek().is_some_and(|span| span.contains(&bracket))
        })
        .filter_map(|start| markdown_destination(text, start))
        .filter(|span| !span.is_empty())
        .collect();
    spans.sort_unstable_by_key(|span| span.start);
    spans
}

/// The second hash in the shell's `${name##pattern}` prefix removal.
fn shell_prefix_pattern(prefix: &str) -> bool {
    prefix
        .strip_suffix('#')
        .and_then(|s| s.rsplit_once("${"))
        .is_some_and(|(_, name)| !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'))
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
fn destination_fragments_and_shell_patterns_are_not_tracker_references() {
    for text in [
        "[Jump](#12345)",
        "[Guide]( docs/guide#12345 )",
        "[guide]: docs/guide#12345",
        "[guide]: <docs/guide#12345>",
        r#"<a href="docs/guide#12345">Jump</a>"#,
        "<A HREF = '#12345'>Jump</A>",
        r#"printf '%s\n' "${part##12345}""#,
    ] {
        assert!(issue_refs(text).is_empty(), "{text}");
    }
    assert_eq!(
        issue_refs("[#12345](#12345) and `owner/repo#7` beside `#12345`."),
        ["#12345", "owner/repo#7", "#12345"]
    );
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

fn document_issue_refs(text: &str) -> Vec<(usize, String)> {
    let mut destinations = markdown_destinations(text).into_iter().peekable();
    let mut found = Vec::new();
    let mut offset = 0;
    for (line, text) in text.split_inclusive('\n').enumerate() {
        let references = line_issue_refs(text, |hash| {
            let at = offset + hash;
            while destinations.peek().is_some_and(|span| span.end <= at) {
                destinations.next();
            }
            destinations.peek().is_some_and(|span| span.contains(&at))
        });
        found.extend(references.into_iter().map(|reference| (line + 1, reference)));
        offset += text.len();
    }
    found
}

fn issue_refs(text: &str) -> Vec<String> {
    document_issue_refs(text).into_iter().map(|(_, reference)| reference).collect()
}

#[test]
fn markdown_destinations_preserve_labels_and_diagnostic_lines() {
    let text = "[Guide](<user guides/intro#12345>) and #12345\n\
                [intro]:\n  docs/guide#12345\n\
                [#1234](https://github.com/ai-pipestream/turboembed/issues/42)";
    assert_eq!(
        document_issue_refs(text),
        [(1, "#12345".into()), (4, "#1234".into()), (4, "ai-pipestream/turboembed/issues/42".into())]
    );
}

#[test]
fn clean_docs_carry_no_issue_references() {
    let root = workspace();
    let mut bad = Vec::new();
    for page in CLEAN {
        let text = std::fs::read_to_string(root.join(page)).unwrap();
        for (line, reference) in document_issue_refs(&text) {
            bad.push(format!("{page}:{line}: {reference}"));
        }
    }
    assert!(bad.is_empty(), "issue references in user docs:\n  {}", bad.join("\n  "));
}

#[test]
fn code_spans_leave_references_visible() {
    let text = concat!(
        "Use `[example](<see owner/repo#7>)`.\n",
        "[example](<see owner/repo#7>)\n",
        "Use `` a ` [example](<see owner/repo#8>)\n",
        "and [example](<see owner/repo#9>) ``.\n",
        "An unmatched ` before [example](<see owner/repo#10>).\n",
        "\n",
        "A new paragraph [example](<see owner/repo#11>) ` ends here.\n",
        "\n",
        "An escaped \\``[example](<see owner/repo#12>)`.",
    );
    assert_eq!(
        document_issue_refs(text),
        [
            (1, "owner/repo#7".into()),
            (3, "owner/repo#8".into()),
            (4, "owner/repo#9".into()),
            (9, "owner/repo#12".into()),
        ]
    );
}
