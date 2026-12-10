//! The two-byte tests of `vocabulary_white.rs` against the pairs they
//! stand for, and rows whose terms start and end with every kind of
//! character, ASCII and beyond, against `str::trim` and `str::split`.

use super::*;

const HEAD: &str = "# turbo-vocabulary 1\n# language=en\tdocuments=3\ttokens=32\n\
                    term\tkind\ttf\tdf\tidf\tpmi\tseed\n";

/// What the reader makes of a row with this term and kind, by the rules
/// of the format alone: the term is trimmed, its pieces between spaces
/// each hold a character that is no white space, and an n-gram has two
/// or more.
fn expected(term: &str, kind: &str) -> Result<String, String> {
    let trimmed = term.trim();
    let pieces: Vec<&str> = trimmed.split(' ').filter(|p| !p.is_empty()).collect();
    if pieces.is_empty() || pieces.iter().any(|p| p.chars().all(char::is_whitespace)) {
        return Err(format!("line 4: {term:?} {kind} has a piece that is no word"));
    }
    if kind == "ngram" && pieces.len() < 2 {
        return Err(format!("line 4: {term:?} ngram is not two or more words"));
    }
    Ok(trimmed.to_owned())
}

/// Reads one row and holds it to [`expected`].
fn check(term: &str, kind: &str) {
    let text = format!("{HEAD}{term}\t{kind}\t2\t1\t0.5\t\t0\n");
    let got = rows(&text).map(|r| r[0].term.to_owned());
    assert_eq!(got, expected(term, kind), "{term:?} {kind}");
}

/// Every ASCII character a term can hold (a tab or a line end cuts it),
/// and characters beyond ASCII of each kind the two-byte tests know: a
/// letter of two bytes, three and four, white space of two bytes and of
/// three, and characters that share two bytes with white space.
fn probes() -> Vec<char> {
    let ascii = (0u8..0x80).map(char::from).filter(|c| !matches!(c, '\t' | '\n' | '\r'));
    let beyond =
        "\u{e9}\u{44f}\u{3042}\u{1f600}\u{85}\u{a0}\u{1680}\u{2003}\u{202f}\u{205f}\u{3000}\u{200b}\u{3001}\u{1040}";
    ascii.chain(beyond.chars()).collect()
}

#[test]
fn the_two_byte_tests_hold_the_white_space_pairs_and_the_low_bytes_and_no_other() {
    // The pairs as `matches!` spells them, for every two bytes there are.
    for (a, b) in (0..=u8::MAX).flat_map(|a| (0..=u8::MAX).map(move |b| (a, b))) {
        let start = matches!((a, b), (0xc2, 0x85 | 0xa0) | (0xe1, 0x9a) | (0xe2, 0x80 | 0x81) | (0xe3, 0x80));
        assert_eq!(white_start(a, b), start || a <= b' ', "start {a:#x} {b:#x}");
        let end = matches!(
            (a, b),
            (0xc2, 0x85 | 0xa0) | (0x9a, 0x80) | (0x80, 0x80..=0x8a | 0xa8 | 0xa9 | 0xaf) | (0x81, 0x9f)
        );
        assert_eq!(white_end(a, b), end || b <= b' ', "end {a:#x} {b:#x}");
    }
}

#[test]
fn a_term_of_one_character_or_two_reads_as_trim_leaves_it() {
    // A term of one byte has no two bytes to ask its end with, and one of
    // two bytes is asked with its first byte before its last.
    for first in probes() {
        for kind in ["term", "ngram"] {
            check(&first.to_string(), kind);
            for last in probes() {
                check(&format!("{first}{last}"), kind);
            }
        }
    }
    check("", "term");
    check("", "ngram");
}

#[test]
fn a_term_starts_and_ends_with_any_character_and_reads_as_trim_leaves_it() {
    for first in probes() {
        for last in probes() {
            for kind in ["term", "ngram"] {
                check(&format!("{first}a{last}"), kind);
                check(&format!("{first}a b{last}"), kind);
            }
        }
    }
}

#[test]
fn a_space_comes_before_any_character_and_the_pieces_are_counted_as_split_counts_them() {
    for c in probes() {
        for kind in ["term", "ngram"] {
            for term in [format!("a {c}"), format!("a {c}b"), format!("{c} a"), format!("a b {c}"), format!("a {c} b")]
            {
                check(&term, kind);
            }
            for d in probes() {
                check(&format!("a {c}{d}"), kind);
                check(&format!("{c} {d}"), kind);
            }
        }
    }
}

#[test]
fn rows_that_start_within_and_beyond_ascii_by_turns_read_the_same() {
    // The order of ASCII and other first characters must not matter: the
    // same rows in a shuffled order, each read as it is read alone.
    let terms =
        ["office", "\u{e9}cole", "a\u{e9}", "new york", "\u{44f}\u{431} \u{e9}t\u{e9}", "caf\u{e9} noir", "\u{3042}"];
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut body = String::new();
    let mut want = Vec::new();
    for _ in 0..2000 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let term = terms[(state >> 33) as usize % terms.len()];
        let kind = if term.contains(' ') { "ngram" } else { "term" };
        body += &format!("{term}\t{kind}\t2\t1\t0.5\t\t0\n");
        want.push(term);
    }
    let text = format!("{HEAD}{body}");
    let got: Vec<&str> = rows(&text).unwrap().into_iter().map(|r| r.term).collect();
    assert_eq!(got, want);
}

#[test]
fn a_file_that_ends_just_after_a_space_in_a_term_is_refused_for_its_fields() {
    // A space is asked about with the two bytes after it; a file may end
    // before them, and such a line has no seven fields.
    for end in ["a ", "a b", "a bc", "a \u{e9}", "a \n", "a b\n", "a \r\n"] {
        let text = format!("{HEAD}office\tterm\t5\t3\t0.1\t\t0\n{end}");
        assert_eq!(rows(&text), Err("line 5: 1 fields, expected 7".to_owned()), "{end:?}");
    }
}
