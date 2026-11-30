//! `java::Lines` against what a JDK reads.
//!
//! `tests/vectors/read-lines.txt` is the output of
//! `tests/jdk/ReadLines.java`: every text of up to five characters over a
//! letter, a line feed and a carriage return, and a few more, each with
//! the lines `BufferedReader.readLine` returns for it.

use turbo_unicode::java::{Lines, lines};

const READ: &str = include_str!("vectors/read-lines.txt");

/// A fixture field as text: `\n`, `\r` and `\uXXXX` (a UTF-16 unit, two of
/// them for a character above U+FFFF) written out.
fn unescape(field: &str) -> String {
    let mut units: Vec<u16> = Vec::new();
    let mut chars = field.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            units.push(c as u16);
            continue;
        }
        match chars.next().unwrap() {
            'n' => units.push(0x0a),
            'r' => units.push(0x0d),
            'u' => {
                let hex: String = chars.by_ref().take(4).collect();
                units.push(u16::from_str_radix(&hex, 16).unwrap());
            }
            other => panic!("an escape the fixture does not write: {other}"),
        }
    }
    String::from_utf16(&units).unwrap()
}

/// The text of a fixture line and the lines the JDK read from it.
fn case(line: &str) -> (String, Vec<String>) {
    let (text, read) = line.split_once(" [").unwrap_or((line, ""));
    let read = match read.strip_suffix(']') {
        Some(inner) => inner.split("] [").map(unescape).collect(),
        None => Vec::new(),
    };
    (unescape(text), read)
}

#[test]
fn lines_are_what_the_jdk_reads() {
    let mut cases = 0;
    for line in READ.lines() {
        let (text, expected) = case(line);
        let got: Vec<&str> = lines(&text).collect();
        assert_eq!(got, expected, "{line}");
        cases += 1;
    }
    // 1 + 3 + 9 + 27 + 81 + 243 texts over three characters, and five more.
    assert_eq!(cases, 364 + 5);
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
