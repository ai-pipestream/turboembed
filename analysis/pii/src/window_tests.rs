use std::cell::Cell;

use turbo_analysis::{Layer, Span, ViewId};
use turbo_analysis_layers::{Pii, PiiKind};

use super::{
    BOUNDARY_CHARS_VISITED, LONGEST_WORD, default_label_phrases, default_labels, has_label, words_after, words_before,
};
use crate::{Pack, PiiDetector};

/// Regional indicator runs have `letter_or_digit == false` and must not
/// trigger quadratic backtracking in `context_before` when `words_before` and
/// `words_after` scan across them. Counts characters visited in
/// `context_before`, never wall-clock time (#1936).
#[test]
fn regional_indicator_runs_scan_in_linear_time() {
    let imei_window = PiiDetector::pack(Pack::Device).with_label_window(PiiKind::Imei, 4);
    let visited_for = |n: usize| {
        let flags = "\u{1F1E6}".repeat(n);
        let text = format!("{flags} 490154203237518 {flags}");
        let start = flags.len() as u32 + 1;
        BOUNDARY_CHARS_VISITED.with(|c| c.set(0));
        assert!(!has_label(&text, Span::new(start, start + 15), &["imei"], 4));
        let mut pii = Pii::new(ViewId::SOURCE);
        imei_window.detect(&text, &mut pii);
        assert_eq!(pii.len(), 0);
        BOUNDARY_CHARS_VISITED.with(Cell::get)
    };
    let (v1, v4) = (visited_for(1_000), visited_for(4_000));
    assert!(v1 > 0 && v4 <= v1 * 4, "context_before char visits must grow linearly: N={v1}, 4N={v4}");
    assert!(v4 <= 8 * 4_000 + 32, "expected O(1) context chars per boundary, visited {v4}");
}

/// The two label tables hold the same words: each label, split as the text
/// around a number is, is a phrase of its kind, and no phrase is without one.
#[test]
fn both_label_tables_hold_the_same_words() {
    for kind in PiiKind::TABLE.iter().map(|row| row.kind) {
        let labels: Vec<Vec<&str>> = default_labels(kind).iter().map(|l| words_after(l, usize::MAX)).collect();
        let phrases: Vec<Vec<&str>> = default_label_phrases(kind).iter().map(|p| p.to_vec()).collect();
        assert!(labels.iter().all(|l| phrases.contains(l)), "{kind}: {labels:?} {phrases:?}");
        assert!(phrases.iter().all(|p| labels.contains(p)), "{kind}: {labels:?} {phrases:?}");
    }
}

/// A word of a text longer than the limit ends the search; the words of a
/// caller's label are all read.
#[test]
fn a_long_word_ends_the_search_but_not_a_label() {
    let long = "a".repeat(LONGEST_WORD + 50);
    let text = format!("one {long} two");
    assert_eq!(words_before(&text, 8), ["two"]);
    assert_eq!(words_after(&text, 8), ["one"]);
    assert_eq!(words_after(&text, usize::MAX), ["one", &long, "two"]);
    let longest = "a".repeat(LONGEST_WORD);
    let text = format!("one {longest} two");
    assert_eq!(words_before(&text, 8), ["one", &longest, "two"]);
    assert_eq!(words_after(&text, 8), ["one", &longest, "two"]);
}

/// Blanks, dots and lines to fill in are no word, however many there are.
#[test]
fn a_long_run_without_a_letter_ends_no_search() {
    for blank in [" ", "_", ".", "\u{3000}", "\u{a0}", "\n", "\u{2026}"] {
        let text = format!("one {} two", blank.repeat(LONGEST_WORD * 3));
        assert_eq!(words_before(&text, 8), ["one", "two"], "{blank:?}");
        assert_eq!(words_after(&text, 8), ["one", "two"], "{blank:?}");
    }
}
