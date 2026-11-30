//! `java::Lines` against the documented CR, LF and CRLF line-ending contract.

use turbo_unicode::java::{Lines, lines};

/// The lines of `text`, derived here independently of the iterator under test.
fn expected(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if c != '\n' && c != '\r' {
            continue;
        }
        out.push(&text[start..i]);
        start = i + c.len_utf8();
        if c == '\r' && chars.peek().is_some_and(|&(_, next)| next == '\n') {
            let (j, _) = chars.next().unwrap();
            start = j + 1;
        }
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

#[test]
fn every_short_combination_of_letters_and_line_endings_matches_the_contract() {
    let mut cases = 0;
    for length in 0..=5usize {
        for n in 0..3usize.pow(length as u32) {
            let mut text = String::new();
            let mut rest = n;
            for _ in 0..length {
                text.push(['a', '\n', '\r'][rest % 3]);
                rest /= 3;
            }
            let got: Vec<&str> = lines(&text).collect();
            assert_eq!(got, expected(&text), "{text:?}");
            cases += 1;
        }
    }
    assert_eq!(cases, 364);
}

#[test]
fn other_unicode_line_separators_stay_in_the_line() {
    for (text, want) in [
        ("a\u{85}b\u{2028}c\u{2029}d\n", &["a\u{85}b\u{2028}c\u{2029}d"][..]),
        ("\u{b}x\u{c}y\n", &["\u{b}x\u{c}y"][..]),
        ("é\r日\n😀\r\n", &["é", "日", "😀"][..]),
        ("one\r\ntwo\rthree\nfour", &["one", "two", "three", "four"][..]),
        ("\u{feff}a\n\n\nb\r\r\rc\r\n\r\n\r\n", &["\u{feff}a", "", "", "b", "", "", "c", "", ""][..]),
    ] {
        let got: Vec<&str> = lines(text).collect();
        assert_eq!(got, want, "{text:?}");
        assert_eq!(got, expected(text), "{text:?}");
    }
}

#[test]
fn the_offset_the_number_and_the_rest_follow_each_line() {
    let text = "x\r\ny\n\nz\rlast";
    let mut lines = Lines::new(text);
    assert_eq!((lines.offset(), lines.line_number(), lines.rest()), (0, 0, text));
    let mut seen = Vec::new();
    loop {
        let start = lines.offset();
        let Some(line) = lines.next() else { break };
        assert_eq!(&text[start..start + line.len()], line);
        assert_eq!(lines.rest(), &text[lines.offset()..]);
        seen.push((lines.line_number(), start, line));
    }
    assert_eq!(seen, [(1, 0, "x"), (2, 3, "y"), (3, 5, ""), (4, 6, "z"), (5, 8, "last")]);
    assert_eq!((lines.offset(), lines.line_number(), lines.rest()), (text.len(), 5, ""));
    assert_eq!(lines.next(), None);
    assert_eq!(lines.line_number(), 5);
}

#[test]
fn a_carriage_return_before_a_longer_character_is_one_line_end() {
    // The byte after the carriage return is the first of three: it is
    // looked at, and it is no line feed.
    let got: Vec<&str> = lines("a\r\u{65e5}\r\n\u{e9}").collect();
    assert_eq!(got, ["a", "\u{65e5}", "\u{e9}"]);
}
