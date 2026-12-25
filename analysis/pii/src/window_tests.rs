use std::cell::Cell;

use turbo_analysis::{Layer, Span, ViewId};
use turbo_analysis_layers::{Pii, PiiKind};

use super::{
    BOUNDARY_CHARS_VISITED, default_label_phrases, default_labels, has_label, keep_long_words, words_after,
    words_before,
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

#[test]
fn digits_count_wherever_they_are_in_a_word() {
    let long = "a".repeat(100);
    for (word, digits) in [("1234", 4), ("a1b2c3", 3), (&format!("12{long}34"), 4), (&format!("1234{long}"), 4)] {
        assert!(super::near::has_digits(word, digits), "{word}");
        assert!(!super::near::has_digits(word, digits + 1), "{word}");
    }
}

/// The search goes on past a word of any length, and finds the same words in a
/// text whose long words it has read before.
#[test]
fn a_long_word_is_one_word() {
    let digits = "490154203237518_".repeat(20);
    let thai = "\u{e01}\u{e31}".repeat(120);
    let marks = format!("a{}b", "\u{301}".repeat(100)).repeat(4);
    let apart = "7'".repeat(200);
    let blanks = "_ \u{2026}".repeat(200);
    let parts = [&digits, &thai, "IMEI is", &marks, &apart, "caf\u{e9}", &blanks, &thai, "end", &digits];
    let text = parts.join(" ");
    let cuts = || (0..=text.len()).step_by(7).filter(|&at| text.is_char_boundary(at));
    let words = |at: usize| (words_before(&text[..at], 5), words_after(&text[at..], 5));
    let alone: Vec<_> = cuts().map(words).collect();
    assert_eq!(words_before(&text, 3), [thai.as_str(), "end", &digits]);
    assert_eq!(words_after(&text, 4), [digits.as_str(), &thai, "IMEI", "is"]);
    let kept = keep_long_words(&text);
    // Forward, as the scans read, and back.
    let again: Vec<_> = cuts().map(words).collect();
    assert!(again == alone);
    assert!(cuts().zip(&alone).collect::<Vec<_>>().into_iter().rev().all(|(at, w)| words(at) == *w));
    // A slice that starts or ends inside the text is a text of its own.
    let part = |a: usize, b: usize| (words_before(&text[a..b], 3), words_after(&text[a..b], 3));
    let ends: Vec<_> = cuts().step_by(5).collect();
    let parts = || ends.iter().flat_map(|&a| ends.iter().filter(move |&&b| b > a).map(move |&b| part(a, b)));
    let inside: Vec<_> = parts().collect();
    // Another text at another place is not mixed up with this one.
    let other = format!("x{text}");
    assert_eq!(words_after(&other[..200], 1), [&other[..200]]);
    drop(kept);
    assert!(cuts().map(words).collect::<Vec<_>>() == alone);
    assert!(parts().eq(inside));
}
