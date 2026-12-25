//! Four numbers with dots that are no IPv4 address: a version
//! (`version 1.2.3.4`), or the number of a section (`section 3.4.5.6`) or
//! of its heading.

use turbo_analysis::Span;
use turbo_analysis_layers::PiiKind;

use crate::window::{has_kind_label, is_one_of, word_in_front};

/// Words for a version or a part of a document, right before its number.
const NAMES: [&str; 59] = [
    "version",
    "versions",
    "ver",
    "vers",
    "v",
    "release",
    "releases",
    "build",
    "firmware",
    "revision",
    "rev",
    "section",
    "sections",
    "sec",
    "subsection",
    "chapter",
    "chapters",
    "clause",
    "clauses",
    "paragraph",
    "paragraphs",
    "para",
    "article",
    "articles",
    "art",
    "appendix",
    "annex",
    "figure",
    "figures",
    "fig",
    "table",
    "tables",
    "versionen",
    "abschnitt",
    "abschnitte",
    "kapitel",
    "ziffer",
    "absatz",
    "tabelle",
    "abbildung",
    "chapitre",
    "paragraphe",
    "figura",
    "tabla",
    "tabella",
    "tabela",
    "versi\u{f3}n",
    "secci\u{f3}n",
    "cap\u{ed}tulo",
    "versione",
    "sezione",
    "capitolo",
    "paragrafo",
    "vers\u{e3}o",
    "se\u{e7}\u{e3}o",
    "sec\u{e7}\u{e3}o",
    "versie",
    "hoofdstuk",
    "paragraaf",
];
/// Words between that name and the number.
const BETWEEN: [&str; 12] =
    ["number", "no", "nr", "num", "nummer", "is", "was", "ist", "est", "es", "\u{e8}", "\u{e9}"];
/// Words that join two numbers of a series.
const JOINS: [&str; 10] = ["and", "or", "to", "through", "und", "bis", "et", "y", "e", "en"];
/// How many numbers of a series before this one are read.
const SERIES: usize = 8;
/// Bytes before a heading in which the heading above it is looked for.
const PARENT_WITHIN: usize = 16 * 1024;

/// Whether the four numbers over `start..end` count versions or sections.
/// An IP label in the word window says that they do not.
pub(super) fn is_version_or_section(text: &str, start: usize, end: usize) -> bool {
    (named(text, start) || heading(text, start, end))
        && !has_kind_label(text, Span::new(start as u32, end as u32), PiiKind::Ipv4)
}

/// A name stands before the number, or before a series of numbers that ends
/// with it and starts with the same first part
/// (`versions 1.2.3.4, 1.2.3.5 and 1.2.4.1`).
fn named(text: &str, start: usize) -> bool {
    let first = text[start..].split('.').next().unwrap_or("");
    let mut at = start;
    for _ in 0..SERIES {
        if text[..at].trim_end().ends_with('\u{a7}') {
            return true;
        }
        let Some((word, from)) = word_in_front(text, at, &BETWEEN) else {
            // Only a comma stands before the number.
            let Some(before) = text[..at].trim_end().strip_suffix(',') else { return false };
            let Some(from) = dotted_before(before, first) else { return false };
            at = from;
            continue;
        };
        if is_one_of(word, &NAMES) {
            return true;
        }
        let before = if is_one_of(word, &JOINS) { text[..from].trim_end() } else { &text[..from + word.len()] };
        let Some(from) = dotted_before(before, first) else { return false };
        at = from;
    }
    false
}

/// The start of the numbers with dots that end `before`, when their first
/// part is `first`.
fn dotted_before(before: &str, first: &str) -> Option<usize> {
    let run = before.bytes().rev().take_while(|c| c.is_ascii_digit() || *c == b'.').count();
    let from = before.len() - run;
    let mut parts = before[from..].split('.');
    (parts.next() == Some(first) && parts.count() == 3).then_some(from)
}

/// `2.3.2.1. Changes` at the start of a line, below `2.3.2. The Series` at
/// the start of an earlier one. No section number holds a zero.
fn heading(text: &str, start: usize, end: usize) -> bool {
    let starts_line = |at: usize| {
        let before = text[..at].trim_end_matches([' ', '\t']);
        before.is_empty() || before.ends_with('\n')
    };
    let number = &text[start..end];
    if !starts_line(start)
        || !text[end..].trim_start_matches('.').starts_with([' ', '\t'])
        || number.split('.').any(|part| part == "0" || part.len() > 2)
    {
        return false;
    }
    let parent = &number[..number.rfind('.').unwrap_or(0)];
    let mut from = start.saturating_sub(PARENT_WITHIN);
    while !text.is_char_boundary(from) {
        from += 1;
    }
    text[from..start].rmatch_indices(parent).any(|(at, _)| {
        let after = text[from + at + parent.len()..].trim_start_matches('.');
        starts_line(from + at) && after.starts_with([' ', '\t'])
    })
}
