//! A combining mark after the last letter of an entity's surface is part
//! of the word, not edge punctuation: the key keeps it. A mark with no
//! letter before it is dropped.

use turbo_chunker::entity::normalize_surface;

#[test]
fn a_final_mark_is_part_of_the_word() {
    for (with_mark, without) in [
        ("\u{0ba4}\u{0bae}\u{0bbf}\u{0bb4}\u{0bcd}", "\u{0ba4}\u{0bae}\u{0bbf}\u{0bb4}"),
        ("\u{0e1e}\u{0e35}\u{0e48}", "\u{0e1e}\u{0e35}"),
        (
            "\u{0938}\u{092e}\u{094d}\u{0930}\u{093e}\u{091f}\u{094d}",
            "\u{0938}\u{092e}\u{094d}\u{0930}\u{093e}\u{091f}",
        ),
        ("\u{0995}\u{09cd}", "\u{0995}"),
        ("x\u{20d7}", "x"),
    ] {
        assert_ne!(normalize_surface(with_mark), normalize_surface(without), "{with_mark}");
        assert_eq!(normalize_surface(with_mark), with_mark, "{with_mark}");
    }
}

#[test]
fn punctuation_around_a_final_mark_is_still_dropped() {
    let word = "\u{0ba4}\u{0bae}\u{0bbf}\u{0bb4}\u{0bcd}";
    for wrapped in
        [format!("\"{word}\""), format!("({word}),"), format!("\u{201c}{word}\u{201d}."), format!("  {word} \u{3002}")]
    {
        assert_eq!(normalize_surface(&wrapped), word, "{wrapped}");
    }
}

#[test]
fn latin_surfaces_key_as_before() {
    for (surface, key) in
        [("Apple Inc.", "apple inc"), ("\"Paris\",", "paris"), ("Caf\u{e9}!", "caf\u{e9}"), ("...", "")]
    {
        assert_eq!(normalize_surface(surface), key, "{surface}");
    }
}

#[test]
fn a_mark_with_no_letter_before_it_is_no_part_of_the_word() {
    for (surface, key) in [
        ("\u{301}Paris", "paris"),
        ("Paris.\u{301}", "paris"),
        ("Paris \u{301}", "paris"),
        ("\u{301}", ""),
        ("\u{BCD}", ""),
        ("\u{301}\u{327}", ""),
        ("\u{2708}\u{FE0F}", ""),
        ("#\u{FE0F}\u{20E3}", ""),
        ("\u{0BBF}Paris", "paris"),
        ("Paris.\u{0BBF}", "paris"),
        ("\"\u{0BBF}\"", ""),
        ("\u{093E}", ""),
        ("\u{0E35}", ""),
    ] {
        assert_eq!(normalize_surface(surface), key, "{surface:?}");
    }
}

#[test]
fn a_variation_selector_at_the_end_is_dropped() {
    for (surface, plain) in [("1\u{FE0F}\u{20E3}", "1"), ("a\u{FE0F}", "a"), ("B A\u{FE0E}", "b a")] {
        assert_eq!(normalize_surface(surface), plain, "{surface:?}");
    }
}
