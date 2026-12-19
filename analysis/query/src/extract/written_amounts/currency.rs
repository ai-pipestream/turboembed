use super::is_whole;

/// Whether `c` is a sign the query's money reader reads as a price (`$`,
/// `€`, `£`, `¥`, `₹`, ...: [`turbo_numeric::money::DEFAULT_SYMBOLS`]).
/// A currency sign it does not read (`¢`, `₦`) is no price sign: no
/// price would take the number's place.
fn is_price_sign(c: char) -> bool {
    turbo_numeric::money::DEFAULT_SYMBOLS.iter().any(|&(sign, _)| sign == c)
}

/// Whether the token at `start..end` is exactly one amount as the money
/// reader's own scan reads it ([`turbo_numeric::scan::parse`]) in either
/// notation: plain, decimal or grouped digits (`5`, `12.5`, `5,50`,
/// `1,000,000`, `1.000.000,50`), excluding dotted dates (`2.1.2026`, no
/// scan ends there) and suffixed tokens (`3pm`).
fn is_amount(src: &str, start: usize, end: usize) -> bool {
    use turbo_analysis_layers::NumberNotation::{LatinEu, LatinUs};
    let mut coefficient = String::new();
    [LatinUs, LatinEu].iter().any(|&notation| {
        turbo_numeric::scan::parse(src, start, false, notation, &mut coefficient).is_some_and(|r| r.numeral_end == end)
    })
}

/// Whether the token at `start..end` is an amount a sign before it can
/// price: an amount (`5`, `12.5`, `1,000,000`, `2024`) that opens no
/// date or clock (`1/2/2026`, `10:30`). A sign before any other token
/// (`€3pm`, `€10:30`, `€1/2/2026`, `€2.1.2026`) leaves it the reading
/// it has alone.
fn prefix_amount(src: &str, start: usize, end: usize) -> bool {
    is_amount(src, start, end) && !src.get(end..).unwrap_or_default().starts_with(['/', ':', '-'])
}

/// Whether the token at `start..end` is an amount a sign after it can
/// price: an amount (`5`, `12.5`, `5,50`) that is no year and continues
/// no date or clock (`1/2`, `10:30`). A year is what the date grammars
/// read bare (`b_year_digits` in `turbo-grammar`, shared by en, es and
/// nl): four digits from 1000 to 2999. A sign after any other token
/// (`2024€`, `1492€`, `2024-01-02€`, `3pm€`) leaves it the reading it
/// has alone.
fn plain_amount(src: &str, start: usize, end: usize) -> bool {
    let token = src.get(start..end).unwrap_or_default();
    let year = token.len() == 4 && is_whole(token) && token.parse::<u16>().is_ok_and(|n| (1000..3000).contains(&n));
    is_amount(src, start, end) && !year && !src.get(..start).unwrap_or_default().ends_with(['/', ':', '-'])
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
