//! The number text helpers against what a JDK prints.
//!
//! `tests/fixtures/number-text.txt` is the output of
//! `tests/jdk/NumberText.java`: a value's bits and what `Double.toString` or
//! `Float.toString` gives for it. Every line is formatted again here and
//! compared, and the text is parsed back to the same bits.
//!
//! The powers of two are all there because they are where the nearest
//! decimal of the shortest length can fail to round back: the values below
//! a power of two are twice as close together as the values above it.

use std::collections::BTreeSet;

use turbo_train::text::{ParseError, double_to_string, float_to_string, parse_double, parse_float, parse_int};

const FIXTURE: &str = include_str!("fixtures/number-text.txt");

/// One fixture line: `d` or `f`, the bits, the text.
fn fields(line: &str) -> (&str, u64, &str) {
    let mut parts = line.splitn(3, ' ');
    let kind = parts.next().expect("a kind");
    let bits = u64::from_str_radix(parts.next().expect("the bits"), 16).expect("hexadecimal bits");
    (kind, bits, parts.next().expect("the text"))
}

#[test]
fn doubles_print_and_parse_as_the_jdk_has_them() {
    let mut powers_of_two = BTreeSet::new();
    for line in FIXTURE.lines() {
        let ("d", bits, text) = fields(line) else { continue };
        let x = f64::from_bits(bits);
        assert_eq!(double_to_string(x), text, "bits {bits:x}");
        assert_eq!(parse_double(text).map(f64::to_bits), Ok(bits), "{text}");
        let (exponent, fraction) = (bits >> 52, bits & ((1 << 52) - 1));
        if (exponent == 0 && fraction.count_ones() == 1) || ((1..0x7ff).contains(&exponent) && fraction == 0) {
            powers_of_two.insert(bits);
        }
    }
    // 2^-1074 to 2^1023, all of them.
    assert_eq!(powers_of_two.len(), 2098);
}

#[test]
fn floats_print_and_parse_as_the_jdk_has_them() {
    let mut powers_of_two = BTreeSet::new();
    for line in FIXTURE.lines() {
        let ("f", bits, text) = fields(line) else { continue };
        let bits = u32::try_from(bits).expect("the bits of a float");
        let x = f32::from_bits(bits);
        assert_eq!(float_to_string(x), text, "bits {bits:x}");
        assert_eq!(parse_float(text).map(f32::to_bits), Ok(bits), "{text}");
        let (exponent, fraction) = (bits >> 23, bits & ((1 << 23) - 1));
        if (exponent == 0 && fraction.count_ones() == 1) || ((1..0xff).contains(&exponent) && fraction == 0) {
            powers_of_two.insert(bits);
        }
    }
    // 2^-149 to 2^127, all of them.
    assert_eq!(powers_of_two.len(), 277);
}

/// A power of two whose nearest decimal of the shortest length does not
/// round back, in both widths, by name.
#[test]
fn a_power_of_two_takes_the_next_decimal_up_when_the_nearest_does_not_round_back() {
    // 2^-24 is 5.9604644775390625E-8: sixteen digits is a tie, the even
    // one is ...062, and only ...063 rounds back.
    assert_eq!(double_to_string(2f64.powi(-24)), "5.960464477539063E-8");
    // 2^-1017 is 7.1202363472230444...E-307: ...044 is nearer and does not
    // round back.
    assert_eq!(double_to_string(2f64.powi(-1017)), "7.120236347223045E-307");
    assert_eq!(float_to_string(2f32.powi(-96)), "1.2621775E-29");
    assert_eq!(float_to_string(2f32.powi(87)), "1.5474251E26");
}

/// `parse_int` takes what `Integer.parseInt` takes: the decimal digits of
/// every script in the Basic Multilingual Plane, and none outside it.
#[test]
fn an_integer_reads_in_the_digits_of_another_script() {
    assert_eq!(parse_int("-\u{661}\u{662}\u{663}"), Ok(-123));
    assert_eq!(parse_int("\u{ff13}"), Ok(3));
    assert_eq!(parse_int("\u{1d7cf}"), Err(ParseError::NotANumber("\u{1d7cf}".into())));
    assert_eq!(parse_int(" 1"), Err(ParseError::NotANumber(" 1".into())));
}
