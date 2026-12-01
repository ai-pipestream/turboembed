//! A combining mark at either end of an entity's surface is part of the
//! word, not edge punctuation: the key keeps it.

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
