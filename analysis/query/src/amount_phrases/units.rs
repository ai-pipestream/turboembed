//! The unit, currency and scale words one end of a range lends the other.

use super::gap_char;
use super::ranges::is_dash;

/// `number` written with what stands around the number of `amount`: its
/// sign or code in front, and from its unit words the longest tail first,
/// so `10` of `10 to 25 million dollars` reads `10 million dollars` before
/// `10 dollars`. A half after the unit is the amount's own (`10 dollars
/// and a half`). An amount in two parts (`6 ft 2 in`) lends no unit.
pub(super) fn with_unit_of(number: &str, amount: &str) -> Vec<String> {
    let front = amount.find(char::is_numeric);
    let front_text = front.map_or("", |at| &amount[..at]);
    let rest = &amount[front.unwrap_or(0)..];
    let digits = if front.is_some() { number_len(rest) } else { 0 };
    let unit = without_half(&rest[digits..]);
    if front_text.contains(is_dash) || unit.split(gap_char).any(|part| part.starts_with(char::is_numeric)) {
        return Vec::new();
    }
    let mut tails: Vec<&str> = Vec::new();
    if front.is_some() {
        tails.push(&unit);
    }
    // Every later word boundary: past number words or a scale.
    let mut at = 0;
    while let Some(gap) = unit[at..].find(gap_char) {
        at += gap;
        tails.push(&unit[at..]);
        at += unit[at..].len() - unit[at..].trim_start_matches(gap_char).len();
    }
    if !front_text.is_empty() {
        tails.push("");
    }
    tails.dedup();
    tails.into_iter().map(|tail| format!("{front_text}{number}{tail}")).collect()
}

/// The scale word of `second` that `first`, a sign and a bare number,
/// leaves out: the `million` of `$5 to $10 million`.
pub(super) fn shared_scale<'a>(first: &str, second: &'a str) -> Option<&'a str> {
    #[rustfmt::skip]
    const SCALES: &[&str] = &[
        "thousand", "million", "billion", "trillion", "millones", "duizend", "miljoen", "miljard", "millionen",
        "milliarden", "millions", "milliards", "milioni", "miliardi",
    ];
    if !first.ends_with(char::is_numeric) {
        return None;
    }
    second.split(gap_char).skip(1).find(|word| SCALES.contains(&super::normal(word).as_str()))
}

/// The bytes of the number `text` starts with: its digits and marks, more
/// digits in groups of three, and a fraction after a space (`3 1/2`).
fn number_len(text: &str) -> usize {
    let run = |s: &str| {
        s.len() - s.trim_start_matches(|c: char| c.is_numeric() || matches!(c, '.' | ',' | '/' | '\u{2044}')).len()
    };
    let mut len = run(text);
    loop {
        let rest = &text[len..];
        let next = rest.trim_start_matches(gap_char);
        let part = &next[..run(next)];
        let group = part.len() == 3 && part.bytes().all(|b| b.is_ascii_digit());
        let fraction = part.contains(['/', '\u{2044}']) || part.starts_with(|c: char| !c.is_ascii_digit());
        if next.len() == rest.len() || part.is_empty() || !(group || fraction) {
            return len;
        }
        len = text.len() - next.len() + part.len();
    }
}

/// `unit` with no half after it: ` dollars per hour` of ` dollars and a
/// half per hour`.
fn without_half(unit: &str) -> String {
    const HALVES: &[&str] = &[" and a half", " and half", " y medio", " y media", " en een half", " en half"];
    let lower = unit.to_ascii_lowercase();
    match HALVES.iter().find_map(|half| Some((lower.find(half)?, half.len()))) {
        Some((at, len)) => [&unit[..at], &unit[at + len..]].concat(),
        None => unit.to_owned(),
    }
}
