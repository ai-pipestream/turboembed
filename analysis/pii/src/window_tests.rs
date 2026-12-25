use std::cell::Cell;

use turbo_analysis::{Layer, Span, ViewId};
use turbo_analysis_layers::{Pii, PiiKind};

use super::{
    BOUNDARY_CHARS_VISITED, boundary_by_rules, default_label_phrases, default_labels, has_label, keep_long_words,
    long_words, plain, words_after, words_before,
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
    assert!(v1 > 0 && v4 <= v1 * 4 + 32, "context_before char visits must grow linearly: N={v1}, 4N={v4}");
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

/// Texts of eight parts from a seeded generator, with every kind of character
/// that can join a word or part it, and runs of marks longer than the bytes
/// from which a word is kept: where a slice ends inside those, it does not
/// show the letter after them. U+FF9E and U+FF9F are marks and letters both.
/// Each text is cut in one order, in the other, and at random places.
#[test]
fn a_kept_word_is_the_one_every_slice_has() {
    let sounds = "\u{ff9e}".repeat(50);
    let sounds_and_mark = format!("{}\u{301}", "\u{ff9f}".repeat(45));
    let marks = "\u{301}".repeat(70);
    let letters = "a1".repeat(70);
    let parts = [
        "1",
        "23",
        "a",
        "z",
        "'",
        "'",
        ".",
        ":",
        ",",
        "_",
        "\"",
        " ",
        "\u{5d0}",
        "\u{30a2}",
        "\u{4e2d}",
        "\u{e01}",
        "\u{200d}",
        "\u{1f469}",
        "\u{2139}",
        "\u{301}",
        "\u{ff9e}",
        &sounds,
        &sounds,
        &sounds_and_mark,
        &sounds_and_mark,
        &marks,
        &letters,
    ];
    let mut state = 0x5075_u64;
    let mut roll = |sides: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 33) as usize % sides
    };
    for _ in 0..150 {
        let text: String = (0..8).map(|_| parts[roll(parts.len())]).collect();
        // Every place next to another sort of character, and some more.
        let at: Vec<usize> = text.char_indices().map(|(at, _)| at).chain([text.len()]).collect();
        let sort = |at: usize| text[at..].chars().next();
        let cuts: Vec<usize> =
            at.iter().zip(&at[1..]).filter(|&(&a, &b)| sort(a) != sort(b) || a % 4 == 0).map(|(_, &b)| b).collect();
        let words = |at: usize| (words_before(&text[..at], 3), words_after(&text[at..], 3));
        let alone: Vec<_> = cuts.iter().map(|&at| words(at)).collect();
        let mixed: Vec<usize> = cuts.iter().map(|_| roll(cuts.len())).collect();
        let orders = [(0..cuts.len()).collect(), (0..cuts.len()).rev().collect(), mixed];
        for order in orders {
            let _kept = keep_long_words(&text);
            for i in order {
                assert_eq!(words(cuts[i]), alone[i], "{text:?} at {}", cuts[i]);
            }
        }
    }
}

/// A text inside another one is read with its own words, and after it the outer
/// text has the words it had. After both, nothing is known of either.
#[test]
fn the_words_of_a_text_go_with_it() {
    let outer = "a_".repeat(200);
    let inner = "b_".repeat(200);
    let kept = keep_long_words(&outer);
    assert_eq!(words_before(&outer, 1), [&outer]);
    let known = |text: &str| long_words::start_of(text, 200);
    assert_eq!(known(&outer), Some(0));
    let within = keep_long_words(&inner);
    assert_eq!((known(&outer), known(&inner)), (None, None));
    assert_eq!(words_before(&inner, 1), [&inner]);
    assert_eq!(known(&inner), Some(0));
    drop(within);
    assert_eq!((known(&outer), known(&inner)), (Some(0), None));
    drop(kept);
    assert_eq!(known(&outer), None);
}

/// The short way to a boundary gives what the rules give, for every three
/// characters of ASCII with a letter, a mark, a joiner and a blank of other
/// kinds around them.
#[test]
fn the_boundary_in_ascii_is_that_of_the_rules() {
    let some = [' ', 'a', 'Z', '0', '9', ',', '.', '\'', '"', ':', ';', '_', '-', '\n', '\r', '\t'];
    let others = [
        '\u{e9}',
        '\u{5d0}',
        '\u{30a2}',
        '\u{301}',
        '\u{ff9e}',
        '\u{200d}',
        '\u{ad}',
        '\u{a0}',
        '\u{2009}',
        '\u{1f469}',
    ];
    let all: Vec<char> = some.into_iter().chain(others).collect();
    let mut short = 0;
    for text in
        all.iter().flat_map(|a| all.iter().flat_map(|b| all.iter().map(|c| String::from_iter([*a, *b, *c, '1']))))
    {
        let at: Vec<(usize, char)> = text.char_indices().collect();
        for pair in at.windows(2) {
            let ((_, p), (at, c)) = (pair[0], pair[1]);
            if let Some(found) = plain::boundary(text.as_bytes(), at, p, c) {
                assert_eq!(found, boundary_by_rules(&text, at, p, c), "{text:?} at {at}");
                short += 1;
            }
        }
    }
    assert!(short > 4_000, "{short}");
}
