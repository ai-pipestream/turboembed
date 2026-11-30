//! Number text helpers checked against exact IEEE-754 and decimal arithmetic.
//!
//! Every power of two is covered because values below one are twice as close
//! together as values above it, which can make the nearest shortest decimal
//! fail to round back.

#[path = "number_text/natural.rs"]
mod natural;

use natural::Natural;
use std::collections::BTreeSet;
use turbo_train::text::{double_to_string, float_to_string, parse_boolean, parse_double, parse_float};

#[derive(Debug)]
struct Decimal {
    negative: bool,
    coefficient: Natural,
    exponent: i32,
    scientific: bool,
    digits: usize,
}

fn decimal(text: &str) -> Decimal {
    let (negative, text) = text.strip_prefix('-').map_or((false, text), |rest| (true, rest));
    let scientific = text.contains('E');
    let (mut digits, mut exponent) = if let Some((mantissa, exponent)) = text.split_once('E') {
        let digits = mantissa.bytes().filter(u8::is_ascii_digit).map(|b| b - b'0').collect::<Vec<_>>();
        let power = exponent.parse::<i32>().unwrap() - digits.len() as i32 + 1;
        (digits, power)
    } else {
        let (_, fraction) = text.split_once('.').expect("plain output has a decimal point");
        (text.bytes().filter(u8::is_ascii_digit).map(|b| b - b'0').collect::<Vec<_>>(), -(fraction.len() as i32))
    };
    while digits.len() > 1 && digits.first() == Some(&0) {
        digits.remove(0);
    }
    while digits.len() > 1 && digits.last() == Some(&0) {
        digits.pop();
        exponent += 1;
    }
    let count = digits.len();
    let coefficient = Natural::from_digits(&digits);
    Decimal { negative, coefficient, exponent, scientific, digits: count }
}

fn difference(value: &Decimal, significand: u64, binary_exponent: i32) -> Natural {
    let coefficient = value.coefficient.clone();
    let (numerator, denominator) = if value.exponent >= 0 {
        (coefficient * Natural::pow(10, value.exponent as u32), Natural::from_u64(1))
    } else {
        (coefficient, Natural::pow(10, (-value.exponent) as u32))
    };
    if binary_exponent >= 0 {
        numerator.abs_diff(significand * Natural::pow(2, binary_exponent as u32) * denominator)
    } else {
        (numerator * Natural::pow(2, (-binary_exponent) as u32)).abs_diff(significand * denominator)
    }
}

fn compare_distances(a: &Decimal, b: &Decimal, significand: u64, binary_exponent: i32) -> std::cmp::Ordering {
    let a_distance = difference(a, significand, binary_exponent);
    let b_distance = difference(b, significand, binary_exponent);
    let a_scale = (-a.exponent).max(0) as u32;
    let b_scale = (-b.exponent).max(0) as u32;
    let a_scaled = a_distance * Natural::pow(10, b_scale);
    let b_scaled = b_distance * Natural::pow(10, a_scale);
    a_scaled.cmp_magnitude(&b_scaled)
}

fn render(value: &Decimal) -> String {
    let digits = value.coefficient.to_string();
    let exponent = value.exponent + digits.len() as i32 - 1;
    let mut out = if value.negative { "-".to_string() } else { String::new() };
    if value.scientific {
        out.push(digits.as_bytes()[0] as char);
        out.push('.');
        if digits.len() > 1 {
            out.push_str(&digits[1..]);
        } else {
            out.push('0');
        }
        out.push('E');
        out.push_str(&exponent.to_string());
    } else if exponent >= 0 {
        let int_len = exponent as usize + 1;
        for i in 0..int_len {
            out.push(digits.as_bytes().get(i).copied().unwrap_or(b'0') as char);
        }
        out.push('.');
        if digits.len() > int_len {
            out.push_str(&digits[int_len..]);
        } else {
            out.push('0');
        }
    } else {
        out.push_str("0.");
        for _ in 0..(-exponent - 1) {
            out.push('0');
        }
        out.push_str(&digits);
    }
    out
}

fn verify(value: &Decimal, significand: u64, binary_exponent: i32, roundtrips: impl Fn(&Decimal) -> bool) {
    let scientific_exponent = value.exponent + value.digits as i32 - 1;
    assert_eq!(value.scientific, !(-3..=6).contains(&scientific_exponent), "layout {value:?}");
    let grid_digits = value.digits.max(2);
    let mut center = value.coefficient.clone();
    let mut exponent = value.exponent;
    if value.digits == 1 {
        center.mul_small(10);
        exponent -= 1;
    }
    let mut lower = center.clone() - 1u8;
    let mut lower_exponent = exponent;
    if lower.to_string().len() < grid_digits {
        lower = Natural::from_digits(&vec![9; grid_digits]);
        lower_exponent -= 1;
    }
    let mut upper = center.clone() + 1u8;
    let mut upper_exponent = exponent;
    if upper.to_string().len() > grid_digits {
        upper = Natural::pow(10, (grid_digits - 1) as u32);
        upper_exponent += 1;
    }
    for (coefficient, exponent) in [(lower, lower_exponent), (upper, upper_exponent)] {
        let other = Decimal {
            negative: value.negative,
            digits: coefficient.to_string().len(),
            coefficient,
            exponent,
            scientific: value.scientific,
        };
        if roundtrips(&other) {
            let ordering = compare_distances(&other, value, significand, binary_exponent);
            assert!(ordering != std::cmp::Ordering::Less, "a closer decimal exists: {other:?}");
            if ordering == std::cmp::Ordering::Equal {
                assert!(center.is_even(), "an odd digit wins a tie: {value:?}");
            }
        }
    }
    if value.digits > 2 {
        let mut shorter = value.coefficient.clone();
        shorter.div_small(10);
        for coefficient in [shorter.clone(), shorter + 1u8] {
            let other = Decimal {
                negative: value.negative,
                digits: coefficient.to_string().len(),
                coefficient,
                exponent: value.exponent + 1,
                scientific: value.scientific,
            };
            assert!(!roundtrips(&other), "a shorter decimal rounds back: {other:?}");
        }
    }
}

fn check_double(x: f64) {
    let text = double_to_string(x);
    assert_eq!(parse_double(&text).map(f64::to_bits), Ok(x.to_bits()), "{text}");
    if !x.is_finite() || x == 0.0 {
        return;
    }
    let parsed = decimal(&text);
    assert_eq!(render(&parsed), text);
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1u64 << 52) - 1);
    let (significand, binary_exponent) =
        if exponent == 0 { (fraction, -1074) } else { (fraction | 1 << 52, exponent - 1075) };
    verify(&parsed, significand, binary_exponent, |other| render(other).parse::<f64>().ok() == Some(x));
}

fn check_float(x: f32) {
    let text = float_to_string(x);
    assert_eq!(parse_float(&text).map(f32::to_bits), Ok(x.to_bits()), "{text}");
    if !x.is_finite() || x == 0.0 {
        return;
    }
    let parsed = decimal(&text);
    assert_eq!(render(&parsed), text);
    let bits = x.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32;
    let fraction = bits & ((1u32 << 23) - 1);
    let (significand, binary_exponent) =
        if exponent == 0 { (fraction as u64, -149) } else { ((fraction | 1 << 23) as u64, exponent - 150) };
    verify(&parsed, significand, binary_exponent, |other| render(other).parse::<f32>().ok() == Some(x));
}

fn expect_double(x: f64, text: &str) {
    assert_eq!(double_to_string(x), text);
    check_double(x);
}

fn expect_float(x: f32, text: &str) {
    assert_eq!(float_to_string(x), text);
    check_float(x);
}

#[test]
fn division_carries_between_limbs_and_trims_the_quotient() {
    for (dividend, remainder, quotient, text) in [
        (1_000_000_000, 0, 100_000_000, "100000000"),
        (1_000_000_009, 9, 100_000_000, "100000000"),
        (19_999_999_999, 9, 1_999_999_999, "1999999999"),
    ] {
        let mut divided = Natural::from_u64(dividend);
        assert_eq!(divided.div_small(10), remainder);
        assert_eq!(divided, Natural::from_u64(quotient));
        assert_eq!(divided.to_string(), text);
    }
}

#[test]
fn unequal_limb_subtraction_keeps_high_limbs() {
    let nines = |count: usize| Natural::from_digits(&vec![9u8; count]);
    assert_eq!(Natural::pow(10, 18).abs_diff(Natural::from_u64(1)), nines(18));
    assert_eq!(Natural::from_u64(1).abs_diff(Natural::pow(10, 18)), nines(18));
    let mut digits = vec![9u8; 9];
    digits.extend([0u8; 9]);
    assert_eq!(Natural::pow(10, 18).abs_diff(Natural::pow(10, 9)), Natural::from_digits(&digits));
}

#[test]
fn doubles_print_and_parse_independently() {
    expect_double(0.0, "0.0");
    expect_double(-0.0, "-0.0");
    for x in [f64::INFINITY, f64::NEG_INFINITY, f64::MIN_POSITIVE, -f64::MIN_POSITIVE, f64::MAX, -f64::MAX] {
        check_double(x);
    }
    expect_double(f64::from_bits(1), "4.9E-324");
    expect_double(-f64::from_bits(1), "-4.9E-324");
    expect_double(1.0, "1.0");
    expect_double(-42.0, "-42.0");
    expect_double(9_999_999.0, "9999999.0");
    let mut powers = BTreeSet::new();
    for e in -1074..=1023 {
        let bits = if e < -1022 { 1u64 << (e + 1074) } else { ((e + 1023) as u64) << 52 };
        powers.insert(bits);
        check_double(f64::from_bits(bits));
        check_double(f64::from_bits(bits | 1 << 63));
    }
    assert_eq!(powers.len(), 2098);
    for e in -323..=308 {
        let p: f64 = format!("1e{e}").parse().unwrap();
        for x in [p.next_down(), p, p.next_up()] {
            check_double(x);
            check_double(-x);
        }
    }
    expect_double(f64::from_bits(0x4310000000000001), "1.1258999068426242E15");
    expect_double(-f64::from_bits(0x4310000000000001), "-1.1258999068426242E15");
    expect_double(f64::from_bits(0x4310000000000003), "1.1258999068426248E15");
    expect_double(-f64::from_bits(0x4310000000000003), "-1.1258999068426248E15");
    expect_double(1e7, "1.0E7");
    expect_double(-1e7, "-1.0E7");
    expect_double(1e-3, "0.001");
    expect_double(-1e-3, "-0.001");
    let mut state = 2645u64;
    for _ in 0..500 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let x = f64::from_bits(state);
        if x.is_finite() {
            check_double(x);
        }
    }
}

#[test]
fn floats_print_and_parse_independently() {
    expect_float(0.0, "0.0");
    expect_float(-0.0, "-0.0");
    for x in [f32::INFINITY, f32::NEG_INFINITY, f32::MIN_POSITIVE, -f32::MIN_POSITIVE, f32::MAX, -f32::MAX] {
        check_float(x);
    }
    expect_float(f32::from_bits(1), "1.4E-45");
    expect_float(-f32::from_bits(1), "-1.4E-45");
    expect_float(1.0, "1.0");
    expect_float(-42.0, "-42.0");
    expect_float(9_999_999.0, "9999999.0");
    let mut powers = BTreeSet::new();
    for e in -149..=127 {
        let bits = if e < -126 { 1u32 << (e + 149) } else { ((e + 127) as u32) << 23 };
        powers.insert(bits);
        check_float(f32::from_bits(bits));
        check_float(f32::from_bits(bits | 1 << 31));
    }
    assert_eq!(powers.len(), 277);
    assert_eq!(powers.first(), Some(&0x0000_0001));
    assert!(powers.contains(&f32::MIN_POSITIVE.to_bits()));
    assert_eq!(powers.last(), Some(&0x7f00_0000));
    for e in -44..=38 {
        let p: f32 = format!("1e{e}").parse().unwrap();
        for x in [p.next_down(), p, p.next_up()] {
            check_float(x);
            check_float(-x);
        }
    }
    expect_float(f32::from_bits(0x4a000001), "2097152.2");
    expect_float(-f32::from_bits(0x4a000001), "-2097152.2");
    expect_float(f32::from_bits(0x4a000003), "2097152.8");
    expect_float(-f32::from_bits(0x4a000003), "-2097152.8");
    expect_float(f32::from_bits(0x3ac00000), "0.0014648438");
    expect_float(-f32::from_bits(0x3ac00000), "-0.0014648438");
    expect_float(1e7, "1.0E7");
    expect_float(-1e7, "-1.0E7");
    expect_float(1e-3, "0.001");
    expect_float(-1e-3, "-0.001");
    let mut state = 2645u64;
    for _ in 0..500 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let x = f32::from_bits(state as u32);
        if x.is_finite() {
            check_float(x);
        }
    }
}

#[test]
fn nan_and_infinity_spellings_do_not_depend_on_sign_or_payload() {
    for bits in [f64::NAN.to_bits(), (-f64::NAN).to_bits(), 0x7ff8000000000001, 0xfff8000000000042] {
        let x = f64::from_bits(bits);
        assert_eq!(double_to_string(x), "NaN");
        assert!(parse_double("NaN").unwrap().is_nan());
    }
    for bits in [f32::NAN.to_bits(), (-f32::NAN).to_bits(), 0x7f800001, 0xffc00042] {
        let x = f32::from_bits(bits);
        assert_eq!(float_to_string(x), "NaN");
        assert!(parse_float("NaN").unwrap().is_nan());
    }
    assert_eq!(double_to_string(f64::INFINITY), "Infinity");
    assert_eq!(double_to_string(f64::NEG_INFINITY), "-Infinity");
    assert_eq!(float_to_string(f32::INFINITY), "Infinity");
    assert_eq!(float_to_string(f32::NEG_INFINITY), "-Infinity");
}

#[test]
fn a_power_of_two_takes_the_next_decimal_up_when_the_nearest_does_not_round_back() {
    expect_double(2f64.powi(-24), "5.960464477539063E-8");
    expect_double(2f64.powi(-1017), "7.120236347223045E-307");
    expect_float(2f32.powi(-96), "1.2621775E-29");
    expect_float(2f32.powi(87), "1.5474251E26");
}

#[test]
fn the_number_parsers_accept_only_the_documented_grammar() {
    for text in ["+1.5", "1.5f", "1.5F", "1.5d", "1.5D", " 1.5 "] {
        assert_eq!(parse_double(text), Ok(1.5), "{text}");
        assert_eq!(parse_float(text), Ok(1.5), "{text}");
    }
    assert_eq!(parse_double("+Infinity"), Ok(f64::INFINITY));
    assert_eq!(parse_float("+Infinity"), Ok(f32::INFINITY));
    assert!(parse_double("+NaN").unwrap().is_nan());
    assert!(parse_float("+NaN").unwrap().is_nan());
    for text in ["inf", "infinity", "nan", "", "+", "1.5x", "1e", "1e+"] {
        assert!(parse_double(text).is_err(), "{text}");
        assert!(parse_float(text).is_err(), "{text}");
    }
    for text in ["TRUE", "true", "TrUe", "tRUe"] {
        assert!(parse_boolean(text), "{text}");
    }
    for text in ["false", "yes", "1", ""] {
        assert!(!parse_boolean(text), "{text}");
    }
}
