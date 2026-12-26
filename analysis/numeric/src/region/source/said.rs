//! The amounts that say their currency in a way that
//! [`MoneyExtractor`](crate::MoneyExtractor) does not read as an amount.
//! They are evidence for the others, and no amounts of the layer.

use turbo_analysis::Span;
use turbo_analysis_layers::Currency;

use crate::money::{DOLLAR_PREFIXES, code};
use crate::scan::boundary_before;

/// The names before `dollars` that say whose they are, the longer first
/// where one starts or ends with another.
pub(super) const WHOSE_DOLLARS: [(&str, Currency); 37] = [
    ("AU", code(b"AUD")),
    ("Australian", code(b"AUD")),
    ("Aussie", code(b"AUD")),
    ("Bahamian", code(b"BSD")),
    ("Barbadian", code(b"BBD")),
    ("Barbados", code(b"BBD")),
    ("Belize", code(b"BZD")),
    ("Bermudian", code(b"BMD")),
    ("Bermuda", code(b"BMD")),
    ("Brunei", code(b"BND")),
    ("Canadian", code(b"CAD")),
    ("Cayman Islands", code(b"KYD")),
    ("Cayman", code(b"KYD")),
    ("East Caribbean", code(b"XCD")),
    ("Eastern Caribbean", code(b"XCD")),
    ("Fijian", code(b"FJD")),
    ("Fiji", code(b"FJD")),
    ("Guyanese", code(b"GYD")),
    ("HK", code(b"HKD")),
    ("Hong Kong", code(b"HKD")),
    ("Jamaican", code(b"JMD")),
    ("Kiwi", code(b"NZD")),
    ("Liberian", code(b"LRD")),
    ("Namibian", code(b"NAD")),
    ("NZ", code(b"NZD")),
    ("New Zealand", code(b"NZD")),
    ("Singaporean", code(b"SGD")),
    ("Singapore", code(b"SGD")),
    ("Surinamese", code(b"SRD")),
    ("Taiwanese", code(b"TWD")),
    ("New Taiwan", code(b"TWD")),
    ("Taiwan", code(b"TWD")),
    ("Trinidad and Tobago", code(b"TTD")),
    ("U.S.", code(b"USD")),
    ("US", code(b"USD")),
    ("United States", code(b"USD")),
    ("American", code(b"USD")),
];

/// The currency of the name that `text` starts with, where that can be one
/// before `dollars`, in letters of either case, and the text behind it.
pub(super) fn whose_dollars(text: &str) -> Option<(&str, Currency)> {
    WHOSE_DOLLARS.iter().find_map(|&(name, currency)| {
        let start = text.get(..name.len()).filter(|start| start.eq_ignore_ascii_case(name))?;
        let next = &text[start.len()..];
        Some((next.strip_prefix([' ', '\u{A0}', '\n', '-'])?, currency))
    })
}

/// The letters of the Canadian dollar with its sign, beside those of
/// [`DOLLAR_PREFIXES`].
const CANADIAN: [&str; 3] = ["CAN", "CDN", "Cdn"];

/// The most bytes of a number that are looked at before its currency.
const LONGEST: usize = 64;

/// The words of a number that a currency follows.
const SCALES: [&str; 7] = ["hundred", "thousand", "million", "billion", "trillion", "bn", "mn"];

/// All of them in `text`, each with its currency.
pub(super) fn others(text: &str) -> Vec<(Span, Currency)> {
    let mut said = Vec::new();
    in_words(text, &mut said);
    in_codes(text, &mut said);
    in_signs(text, &mut said);
    said
}

fn span(start: usize, end: usize) -> Span {
    Span::new(start as u32, end as u32)
}

/// The amounts of `Australian dollars`.
fn in_words(text: &str, said: &mut Vec<(Span, Currency)>) {
    for (at, word) in text.match_indices("dollar") {
        let before = text[..at].trim_end();
        let found = WHOSE_DOLLARS.iter().find(|(name, _)| before.ends_with(name));
        let Some(&(name, currency)) = found else { continue };
        let start = before.len() - name.len();
        let number = text[..start].trim_end();
        let near = &number[number.floor_char_boundary(number.len().saturating_sub(LONGEST))..];
        #[cfg(test)]
        super::tests::BYTES.with(|count| count.set(count.get() + near.len()));
        let last = near.rsplit(char::is_whitespace).next().unwrap_or_default();
        if number.len() < start && (last.ends_with(|c: char| c.is_ascii_digit()) || SCALES.contains(&last)) {
            let end = at + word.len() + usize::from(text[at + word.len()..].starts_with('s'));
            said.push((span(number.len() - last.len(), end), currency));
        }
    }
}

/// The amounts with a code and no space (`AUD15 billion`, `AUD1,500`). Any
/// three capitals are a code here, and
/// [`Shown::carried`](super::Shown::carried) looks for those of its sign. A
/// short number alone is that of a part, a flight or a bond
/// (`CAD500`).
fn in_codes(text: &str, said: &mut Vec<(Span, Currency)>) {
    let bytes = text.as_bytes();
    for at in 0..bytes.len().saturating_sub(3) {
        if bytes[at + 3].is_ascii_digit()
            && bytes[at..at + 3].iter().all(u8::is_ascii_uppercase)
            && boundary_before(text, at)
            && let Some(currency) = Currency::parse(&text[at..at + 3])
        {
            let (end, amount) = number(text, at + 3);
            if amount {
                said.push((span(at, end), currency));
            }
        }
    }
}

/// The amounts with the letters behind the sign (`$A40`), and those with
/// three letters before it (`CDN$40`).
fn in_signs(text: &str, said: &mut Vec<(Span, Currency)>) {
    for (at, sign) in text.match_indices('$') {
        let (before, behind) = (&text[..at], &text[at + sign.len()..]);
        let digit = |s: &str| s.starts_with(|c: char| c.is_ascii_digit());
        let start = CANADIAN.iter().find(|name| before.ends_with(*name)).map(|name| at - name.len());
        if let Some(start) = start.filter(|&start| digit(behind) && boundary_before(text, start)) {
            said.push((span(start, number(text, at + 1).0), code(b"CAD")));
            continue;
        }
        let letters = behind.bytes().take_while(u8::is_ascii_uppercase).count();
        if letters == 0 || !digit(&behind[letters..]) || !boundary_before(text, at) {
            continue;
        }
        let named = |prefix: &[u8]| prefix.strip_suffix(b"$") == Some(&behind.as_bytes()[..letters]);
        if let Some(&(_, currency)) = DOLLAR_PREFIXES.iter().find(|(prefix, _)| named(prefix)) {
            said.push((span(at, number(text, at + 1 + letters).0), currency));
        }
    }
}

/// The end of the number that starts at `at`, with the word of its scale,
/// and whether it is written as an amount is: with such a word, or with a
/// point or a comma in it.
pub(super) fn number(text: &str, at: usize) -> (usize, bool) {
    let bytes = text.as_bytes();
    let digit = |i: usize| bytes.get(i).is_some_and(u8::is_ascii_digit);
    let mut end = at;
    let mut parts = false;
    while digit(end) || matches!(bytes.get(end), Some(b',' | b'.')) && digit(end + 1) {
        parts |= !digit(end);
        end += 1;
    }
    let rest = &text[end..];
    let word = rest.strip_prefix([' ', '\u{A0}']).unwrap_or(rest);
    let length = word.find(|c: char| !c.is_alphanumeric()).unwrap_or(word.len());
    if SCALES.contains(&&word[..length]) {
        return (text.len() - word.len() + length, true);
    }
    (end, parts)
}
