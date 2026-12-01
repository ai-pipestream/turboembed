//! `MultiRepChunkIndex` keeps a combining mark inside its word and
//! matches a word in any normal form.

use turbo_analysis::{Ix, Span};
use turbo_chunker::multirep::{MultiRepChunkIndex, RepresentationKind};

fn indexed(texts: &[&str]) -> MultiRepChunkIndex {
    let mut index = MultiRepChunkIndex::new();
    for (i, text) in texts.iter().enumerate() {
        let i = i as u32;
        index.add(RepresentationKind::Summary, Ix::new(i), None, Span { start: i, end: i + 1 }, *text).unwrap();
    }
    index
}

#[test]
fn marks_do_not_split_words() {
    let index =
        indexed(&["\u{0909}\u{0938}\u{0928}\u{0947} \u{0915}\u{093F}\u{0924}\u{093E}\u{092C} \u{0926}\u{0940}"]);
    // The virama joins the consonants of one word: no part of it is the word "di".
    assert!(index.rank(&["\u{0939}\u{093F}\u{0928}\u{094D}\u{0926}\u{0940}"]).unwrap().is_empty());
    assert_eq!(index.rank(&["\u{0926}\u{0940}"]).unwrap().len(), 1);
    // A final mark is part of the word too.
    let thai = indexed(&["\u{0E1E}\u{0E35}\u{0E48} \u{0E19}\u{0E49}\u{0E2D}\u{0E07}"]);
    assert_eq!(thai.rank(&["\u{0E1E}\u{0E35}\u{0E48}"]).unwrap().len(), 1);
    assert!(thai.rank(&["\u{0E1E}\u{0E35}"]).unwrap().is_empty());
}

#[test]
fn a_word_matches_itself_in_any_normal_form() {
    let index = indexed(&["the cafe\u{301} opens"]);
    for query in ["caf\u{e9}", "cafe\u{301}", "CAF\u{c9}", "CAFE\u{301}"] {
        assert_eq!(index.rank(&[query]).unwrap().len(), 1, "{query}");
    }
    assert!(index.rank(&["cafe"]).unwrap().is_empty());
    let composed = indexed(&["the caf\u{e9} opens"]);
    assert_eq!(composed.rank(&["cafe\u{301}"]).unwrap().len(), 1);
}

#[test]
fn ascii_words_still_match_by_case_folding() {
    let index = indexed(&["Alpha, beta; gamma-delta."]);
    for query in ["alpha", "BETA", "Gamma", "delta"] {
        assert_eq!(index.rank(&[query]).unwrap().len(), 1, "{query}");
    }
    assert!(index.rank(&["gammadelta"]).unwrap().is_empty());
}

#[test]
fn emoji_and_unattached_marks_do_not_make_query_terms() {
    let index = indexed(&["☀\u{fe0f} forecast", "❤\u{fe0f} menu"]);
    // U+0345 is a combining mark even though char::is_alphanumeric accepts it.
    for query in ["❤\u{fe0f}", "\u{fe0f}", "\u{0345}", "!\u{0301}"] {
        assert_eq!(index.rank(&[query]).unwrap_err(), "a query with no terms ranks nothing", "{query:?}");
    }
}

#[test]
fn an_orphan_mark_does_not_hide_the_next_word_or_its_count() {
    let index = indexed(&["☕\u{fe0f}coffee,coffee", "coffee"]);
    for query in ["coffee", "!\u{0345}coffee"] {
        let hits = index.rank(&[query]).unwrap();
        let scores: Vec<_> = hits.iter().map(|hit| (hit.rep, hit.score)).collect();
        // Both entries contain the term (idf 1), with two and one occurrences.
        assert_eq!(scores, [(0, 2.0 / 3.0), (1, 0.5)], "{query:?}");
    }
}

#[test]
fn a_variation_selector_is_no_part_of_its_word() {
    // A keycap digit, an ideograph with a variation sequence, and a letter in text presentation.
    let index = indexed(&["press 1\u{fe0f}\u{20e3} now", "\u{845b}\u{e0100} ward", "A\u{fe0e} b"]);
    for (query, rep) in [("1", 0), ("\u{845b}", 1), ("a", 2)] {
        let hits = index.rank(&[query]).unwrap();
        assert_eq!(hits.iter().map(|hit| hit.rep).collect::<Vec<_>>(), [rep], "{query:?}");
    }
}

#[test]
fn selectors_inside_words_do_not_create_fragment_hits() {
    let plain = "葛飾";
    let variant = "葛\u{e0100}飾";
    for (text, query) in [(variant, plain), (plain, variant)] {
        let index = indexed(&[text, "飾"]);
        let hits = index.rank(&[query]).unwrap();
        assert_eq!(hits.iter().map(|hit| hit.rep).collect::<Vec<_>>(), [0]);
        assert_eq!(index.rank(&["飾"]).unwrap().iter().map(|hit| hit.rep).collect::<Vec<_>>(), [1]);
    }
}

#[test]
fn both_forms_of_a_digit_keycap_match_the_plain_digit() {
    let index = indexed(&["press 1\u{fe0f}\u{20e3} now", "press 1\u{20e3} now", "press 1 now"]);
    for query in ["1", "1\u{20e3}", "1\u{fe0f}\u{20e3}"] {
        let hits = index.rank(&[query]).unwrap();
        assert_eq!(hits.iter().map(|hit| hit.rep).collect::<Vec<_>>(), [0, 1, 2]);
    }
}

#[test]
fn selectors_and_non_joiners_within_a_term_are_ignored_together() {
    let decorated = "葛\u{e0100}\u{200c}飾";
    for (text, query) in [(decorated, "葛飾"), ("葛飾", decorated)] {
        let index = indexed(&[text, "飾"]);
        assert_eq!(index.rank(&[query]).unwrap().iter().map(|hit| hit.rep).collect::<Vec<_>>(), [0]);
        assert_eq!(index.rank(&["飾"]).unwrap().iter().map(|hit| hit.rep).collect::<Vec<_>>(), [1]);
    }
    let index = indexed(&["1\u{fe0f}\u{200c}\u{20e3}a"]);
    assert_eq!(index.rank(&["1"]).unwrap().len(), 1);
    assert_eq!(index.rank(&["a"]).unwrap().len(), 1);
}

#[test]
fn an_ignored_character_does_not_move_an_accent() {
    // Alpha with iota subscript, then an acute: NFKC puts the acute on the
    // alpha before folding turns the subscript into an iota.
    let plain = "\u{1fb3}\u{301}";
    for ignored in ["\u{200c}", "\u{fe0f}", "\u{e0100}"] {
        let decorated = format!("\u{1fb3}{ignored}\u{301}");
        for (text, query) in [(plain, decorated.as_str()), (decorated.as_str(), plain)] {
            let index = indexed(&[text, "\u{3b1}\u{3af}"]);
            let hits = index.rank(&[query]).unwrap();
            assert_eq!(hits.iter().map(|hit| hit.rep).collect::<Vec<_>>(), [0], "{ignored:?}");
        }
    }
}
