//! `java::parse_int` and `java::parse_long` against what a JDK reads.
//!
//! `tests/vectors/parse-integers.txt` is the output of
//! `tests/jdk/ParseIntegers.java`: a text as its UTF-16 units, then what
//! `Integer.parseInt` and `Long.parseLong` make of it, `NFE` where they
//! throw.

use std::collections::BTreeSet;

use turbo_unicode::java::{NotAscii, digit, parse_int, parse_int_ascii, parse_long};

const PARSED: &str = include_str!("vectors/parse-integers.txt");

/// The text of a fixture line with what the JDK read from it as an `int`
/// and as a `long`.
fn case(line: &str) -> (String, Option<i32>, Option<i64>) {
    let mut fields = line.split(" | ");
    let units: Vec<u16> = fields
        .next()
        .expect("the units")
        .split(' ')
        .filter(|unit| !unit.is_empty())
        .map(|unit| u16::from_str_radix(unit, 16).expect("a hexadecimal unit"))
        .collect();
    let text = String::from_utf16(&units).expect("no fixture text has a lone surrogate");
    let int = fields.next().expect("the int");
    let long = fields.next().expect("the long");
    assert_eq!(fields.next(), None, "{line}");
    let read = |field: &str| (field != "NFE").then(|| field.parse::<i64>().expect("a long as Java prints it"));
    (text, read(int).map(|v| i32::try_from(v).expect("an int as Java prints it")), read(long))
}

#[test]
fn every_text_reads_as_the_jdk_reads_it() {
    let mut cases = 0;
    for line in PARSED.lines() {
        let (text, int, long) = case(line);
        assert_eq!(parse_int(&text), int, "Integer.parseInt of {text:?} ({line})");
        assert_eq!(parse_long(&text), long, "Long.parseLong of {text:?} ({line})");
        cases += 1;
    }
    assert_eq!(cases, 1071);
}

/// Read by the byte, a text of ASCII alone always has its answer, the
/// JDK's. A text with other characters has the JDK's answer or none yet,
/// and some are settled before their first such character.
#[test]
fn the_bytes_of_a_text_read_as_the_jdk_reads_it_or_ask_for_the_text() {
    let (mut settled_early, mut open) = (0, 0);
    for line in PARSED.lines() {
        let (text, int, _) = case(line);
        match parse_int_ascii(text.as_bytes()) {
            Ok(read) => {
                assert_eq!(read, int, "Integer.parseInt of {text:?} ({line})");
                settled_early += usize::from(!text.is_ascii());
            }
            Err(NotAscii) => {
                assert!(!text.is_ascii(), "{text:?} is ASCII and has no answer ({line})");
                open += 1;
            }
        }
    }
    assert!(settled_early > 0 && open > 0, "{settled_early} settled early, {open} left open");
}

/// The fixture has every decimal digit its JDK knows as a text of its
/// own. The ones in the Basic Multilingual Plane read as their value and
/// the ones outside it are refused, and every character of the plane that
/// reads as a digit here is one of the fixture's.
#[test]
fn a_digit_is_a_digit_of_the_basic_multilingual_plane() {
    let mut inside = BTreeSet::new();
    let mut outside = 0;
    for line in PARSED.lines() {
        let (text, int, _) = case(line);
        let mut chars = text.chars();
        let (Some(c), None) = (chars.next(), chars.next()) else { continue };
        if u32::from(c) > 0xFFFF {
            assert!(digit(c).is_some(), "{c:?} is a digit of its own");
            assert_eq!(int, None, "{c:?}");
            outside += 1;
        } else if let Some(value) = int {
            assert_eq!(digit(c).map(i32::from), Some(value), "{c:?}");
            inside.insert(c);
        }
    }
    assert!(outside > 0);
    for c in (0..=0xFFFFu32).filter_map(char::from_u32) {
        assert_eq!(parse_int(c.encode_utf8(&mut [0; 4])).is_some(), inside.contains(&c), "{c:?}");
    }
}

#[test]
fn the_range_ends_read_and_the_next_values_do_not() {
    assert_eq!(parse_int("2147483647"), Some(i32::MAX));
    assert_eq!(parse_int("2147483648"), None);
    assert_eq!(parse_int("-2147483648"), Some(i32::MIN));
    assert_eq!(parse_int("-2147483649"), None);
    assert_eq!(parse_long("9223372036854775807"), Some(i64::MAX));
    assert_eq!(parse_long("9223372036854775808"), None);
    assert_eq!(parse_long("-9223372036854775808"), Some(i64::MIN));
    assert_eq!(parse_long("-9223372036854775809"), None);
}
