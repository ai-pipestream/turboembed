//! Number text helpers against an independent decimal and round-trip model.
//!
//! Every power of two is covered because values below one are twice as close
//! together as values above it, which can make the nearest shortest decimal
//! fail to round back.

use std::collections::BTreeSet;

use turbo_train::text::{double_to_string, float_to_string, parse_double, parse_float};

#[derive(Clone, Debug)]
struct Decimal {
    negative: bool,
    digits: Vec<u8>,
    exponent: i32,
}

fn decimal(text: &str) -> Decimal {
    let (negative, text) = text.strip_prefix('-').map_or((false, text), |rest| (true, rest));
    if let Some((mantissa, exponent)) = text.split_once(['e', 'E']) {
        return Decimal {
            negative,
            digits: mantissa.bytes().filter(u8::is_ascii_digit).map(|b| b - b'0').collect(),
            exponent: exponent.parse().unwrap(),
        };
    }
    let (whole, fraction) = text.split_once('.').unwrap_or((text, ""));
    if whole != "0" {
        return Decimal {
            negative,
            digits: whole.bytes().chain(fraction.bytes()).map(|b| b - b'0').collect(),
            exponent: whole.len() as i32 - 1,
        };
    }
    let first = fraction.find(|c: char| c != '0').unwrap_or(0);
    Decimal {
        negative,
        digits: fraction.as_bytes()[first..].iter().map(|b| b - b'0').collect(),
        exponent: -(first as i32) - 1,
    }
}

fn layout(value: Decimal, plain: bool) -> String {
    let mut out = String::new();
    if value.negative {
        out.push('-');
    }
    if plain {
        if value.exponent >= 0 {
            let int_len = value.exponent as usize + 1;
            for i in 0..int_len {
                out.push((b'0' + value.digits.get(i).copied().unwrap_or(0)) as char);
            }
            out.push('.');
            if value.digits.len() > int_len {
                value.digits[int_len..].iter().for_each(|&d| out.push((b'0' + d) as char));
            } else {
                out.push('0');
            }
        } else {
            out.push_str("0.");
            for _ in 0..(-value.exponent - 1) {
                out.push('0');
            }
            value.digits.iter().for_each(|&d| out.push((b'0' + d) as char));
        }
    } else {
        out.push((b'0' + value.digits[0]) as char);
        out.push('.');
        if value.digits.len() > 1 {
            value.digits[1..].iter().for_each(|&d| out.push((b'0' + d) as char));
        } else {
            out.push('0');
        }
        out.push('E');
        out.push_str(&value.exponent.to_string());
    }
    out
}

fn rounded(candidate: Decimal, exact: Decimal, plain: bool, roundtrips: impl Fn(&str) -> bool) -> String {
    let n = candidate.digits.len().max(2);
    let mut value = Decimal {
        negative: candidate.negative,
        digits: exact.digits[..n.min(exact.digits.len())].to_vec(),
        exponent: exact.exponent,
    };
    value.digits.resize(n, 0);
    let rest = &exact.digits[n.min(exact.digits.len())..];
    let up = match rest.first() {
        None => false,
        Some(&d) if d > 5 => true,
        Some(&d) if d < 5 => false,
        Some(_) => rest[1..].iter().any(|&d| d != 0) || value.digits[n - 1] % 2 == 1,
    };
    if up {
        let mut i = n;
        loop {
            if i == 0 {
                value.digits.insert(0, 1);
                value.digits.pop();
                value.exponent += 1;
                break;
            }
            i -= 1;
            if value.digits[i] == 9 {
                value.digits[i] = 0;
            } else {
                value.digits[i] += 1;
                break;
            }
        }
    }
    while value.digits.len() > 1 && value.digits.last() == Some(&0) {
        value.digits.pop();
    }
    let text = layout(value, plain);
    if roundtrips(&text) { text } else { layout(candidate, plain) }
}

fn reference_f64(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    rounded(decimal(&format!("{x:e}")), decimal(&format!("{x:.800e}")), (1e-3..1e7).contains(&x.abs()), |text| {
        text.parse::<f64>().ok() == Some(x)
    })
}

fn reference_f32(x: f32) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    rounded(decimal(&format!("{x:e}")), decimal(&format!("{x:.200e}")), (1e-3..1e7).contains(&x.abs()), |text| {
        text.parse::<f32>().ok() == Some(x)
    })
}

fn check_double(x: f64) {
    let text = reference_f64(x);
    assert_eq!(double_to_string(x), text, "bits {:x}", x.to_bits());
    assert_eq!(parse_double(&text).map(f64::to_bits), Ok(x.to_bits()), "{text}");
}

fn check_float(x: f32) {
    let text = reference_f32(x);
    assert_eq!(float_to_string(x), text, "bits {:x}", x.to_bits());
    assert_eq!(parse_float(&text).map(f32::to_bits), Ok(x.to_bits()), "{text}");
}

#[test]
fn doubles_print_and_parse_independently() {
    for x in [
        0.0,
        -0.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        f64::MAX,
        -f64::MAX,
    ] {
        check_double(x);
    }
    check_double(f64::from_bits(1));
    check_double(-f64::from_bits(1));
    let mut powers = BTreeSet::new();
    for e in -1074..=1023 {
        let bits = if e < -1022 { 1u64 << (e + 1074) } else { ((e + 1023) as u64) << 52 };
        let x = f64::from_bits(bits);
        powers.insert(bits);
        check_double(x);
    }
    assert_eq!(powers.len(), 2098);
    for e in -323..=308 {
        let p: f64 = format!("1e{e}").parse().unwrap();
        check_double(p.next_down());
        check_double(p);
        check_double(p.next_up());
    }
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
    for x in [
        0.0,
        -0.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::MAX,
        -f32::MAX,
    ] {
        check_float(x);
    }
    check_float(f32::from_bits(1));
    check_float(-f32::from_bits(1));
    let mut powers = BTreeSet::new();
    for e in -149..=127 {
        let bits = if e < -126 { 1u32 << (e + 149) } else { ((e + 126) as u32) << 23 };
        let x = f32::from_bits(bits);
        powers.insert(bits);
        check_float(x);
    }
    assert_eq!(powers.len(), 277);
    for e in -44..=38 {
        let p: f32 = format!("1e{e}").parse().unwrap();
        check_float(p.next_down());
        check_float(p);
        check_float(p.next_up());
    }
    let mut state = 2645u64;
    for _ in 0..500 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let x = f32::from_bits(state as u32);
        if x.is_finite() {
            check_float(x);
        }
    }
}

/// A power of two whose nearest decimal of the shortest length does not
/// round back, in both widths, by name.
#[test]
fn a_power_of_two_takes_the_next_decimal_up_when_the_nearest_does_not_round_back() {
    assert_eq!(double_to_string(2f64.powi(-24)), "5.960464477539063E-8");
    assert_eq!(double_to_string(2f64.powi(-1017)), "7.120236347223045E-307");
    assert_eq!(float_to_string(2f32.powi(-96)), "1.2621775E-29");
    assert_eq!(float_to_string(2f32.powi(87)), "1.5474251E26");
}
