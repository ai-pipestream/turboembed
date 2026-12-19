use super::is_whole;

/// Whether `c` is a sign the query's money reader reads as a price (`$`,
/// `€`, `£`, `¥`, `₹`, ...: [`turbo_numeric::money::DEFAULT_SYMBOLS`]).
/// A currency sign it does not read (`¢`, `₦`) is no price sign: no
/// price would take the number's place.
fn is_price_sign(c: char) -> bool {
    turbo_numeric::money::DEFAULT_SYMBOLS.iter().any(|&(sign, _)| sign == c)
}

/// Digits with at most one decimal or group mark (`5`, `12.5`, `5,50`),
/// excluding dotted dates (`2.1.2026`) and suffixed tokens (`3pm`).
fn is_plain_digits(token: &str) -> bool {
    let marks = token.bytes().filter(|&b| b == b'.' || b == b',').count();
    token.bytes().any(|b| b.is_ascii_digit())
        && token.bytes().all(|b| b.is_ascii_digit() || b == b'.' || b == b',')
        && marks <= 1
}

/// Whether the token at `start..end` is an amount a sign before it can
/// price: plain digits (`5`, `12.5`, `5,50`, `2024`) that open no date or
/// clock (`1/2/2026`, `10:30`). A sign before any other token (`€3pm`,
/// `€10:30`, `€1/2/2026`, `€2.1.2026`) leaves it the reading it has alone.
fn prefix_amount(src: &str, start: usize, end: usize) -> bool {
    let token = src.get(start..end).unwrap_or_default();
    is_plain_digits(token) && !src.get(end..).unwrap_or_default().starts_with(['/', ':', '-'])
}

/// Whether the token at `start..end` is an amount a sign after it can
/// price: plain digits (`5`, `12.5`, `5,50`) that are no year (`2024`) and
/// continue no date or clock (`1/2`, `10:30`). A sign after any other
/// token (`2024€`, `2024-01-02€`, `3pm€`) leaves it the reading it has
/// alone.
fn plain_amount(src: &str, start: usize, end: usize) -> bool {
    let token = src.get(start..end).unwrap_or_default();
    let year = token.len() == 4 && is_whole(token) && token.parse::<u16>().is_ok_and(|n| (1900..=2099).contains(&n));
    is_plain_digits(token) && !year && !src.get(..start).unwrap_or_default().ends_with(['/', ':', '-'])
}

/// Whether a price sign stands immediately before `start` or
/// immediately after `end` in `src`. Each side prices only a plain
/// amount of its own, and a sign after `end` prices nothing when a
/// digit right behind it opens the next amount (`7/4/2026€20`, `3pm€5`).
pub(crate) fn is_currency_adjacent(src: &str, start: usize, end: usize) -> bool {
    let mut after = src.get(end..).unwrap_or_default().chars();
    (src.get(..start).and_then(|s| s.chars().next_back()).is_some_and(is_price_sign) && prefix_amount(src, start, end))
        || (after.next().is_some_and(is_price_sign)
            && !after.next().is_some_and(|c| c.is_ascii_digit())
            && plain_amount(src, start, end))
}
