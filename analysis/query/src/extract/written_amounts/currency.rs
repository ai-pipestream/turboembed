use super::is_whole;

/// Whether `c` is a sign the query's money reader reads as a price (`$`,
/// `€`, `£`, `¥`, `₹`, ...: [`turbo_numeric::money::DEFAULT_SYMBOLS`]).
/// A currency sign it does not read (`¢`, `₦`) is no price sign: no
/// price would take the number's place.
pub(crate) fn is_price_sign(c: char) -> bool {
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
    if !is_amount(src, start, end) {
        return false;
    }
    let tail = &src[end..];
    let Some(right) = tail.strip_prefix('-') else {
        return !tail.starts_with(['/', ':']);
    };
    // Keep the existing dollar price outside the time window in
    // `$10-12 ½ hour ago`. Other signs keep the full temporal range.
    // Neither case should split a year-month or a three-field date.
    if !src[..start].ends_with('$') || is_year(&src[start..end]) {
        return false;
    }
    let rest = right.trim_start_matches(|c: char| c.is_ascii_digit());
    let second = &right[..right.len() - rest.len()];
    !second.is_empty() && !rest.starts_with('-') && !is_year(second)
}

/// Bare year in each date grammar (`b_year_digits` in `turbo-grammar`).
fn is_year(token: &str) -> bool {
    token.len() == 4 && is_whole(token) && token.parse::<u16>().is_ok_and(|n| (1000..3000).contains(&n))
}

/// Whether the token at `start..end` is an amount a sign after it can
/// price: an amount (`5`, `12.5`, `5,50`) that is no year and continues
/// no date or clock (`1/2`, `10:30`). A sign after any other token
/// (`2024€`, `1492€`, `2024-01-02€`, `3pm€`) leaves it the reading it
/// has alone.
fn plain_amount(src: &str, start: usize, end: usize) -> bool {
    let token = src.get(start..end).unwrap_or_default();
    let hhmm = token.len() == 4
        && token.starts_with('0')
        && token.parse::<u16>().is_ok_and(|n| n / 100 <= 23 && n % 100 <= 59);
    is_amount(src, start, end)
        && !is_year(token)
        && !hhmm
        && !src.get(..start).unwrap_or_default().ends_with(['/', ':', '-'])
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

/// Where a proper fraction after a price ends. The grammar only joins
/// a positive fraction smaller than one to a whole number. Leave a
/// separate date (`$20 12/5` or `$20 1/2/2026`) to the time reader.
fn priced_fraction_end(src: &str, mut start: usize) -> Option<usize> {
    // A caller can point to either field. Back up by at most one slash.
    if src.get(..start).is_some_and(|before| before.ends_with('/')) {
        let mut numerator = start - 1;
        while src.as_bytes().get(numerator.wrapping_sub(1)).is_some_and(u8::is_ascii_digit) {
            numerator -= 1;
        }
        if numerator < start - 1 {
            start = numerator;
        }
    }
    let mut at = start;
    while let Some(c) = src.get(..at).unwrap_or_default().chars().next_back().filter(|c| c.is_whitespace()) {
        at -= c.len_utf8();
    }
    if turbo_grammar::engine::paragraph_break_in(&src[at..start]) {
        return None;
    }
    let suffix_sign = src.get(..at).and_then(|s| s.chars().next_back()).filter(|&c| is_price_sign(c));
    if let Some(sign) = suffix_sign {
        at -= sign.len_utf8();
    }
    let end = at;
    while src.as_bytes().get(at.wrapping_sub(1)).is_some_and(|b| b.is_ascii_digit() || matches!(b, b'.' | b',')) {
        at -= 1;
    }
    if at == end {
        return None;
    }
    let prefix =
        src.get(..at).and_then(|s| s.chars().next_back()).is_some_and(is_price_sign) && prefix_amount(src, at, end);
    let suffix = suffix_sign.is_some() && plain_amount(src, at, end);
    if !(prefix || suffix) {
        return None;
    }
    let bytes = src.as_bytes();
    let mut after = start;
    while bytes.get(after).is_some_and(u8::is_ascii_digit) {
        after += 1;
    }
    if after == start || bytes.get(after) != Some(&b'/') {
        return None;
    }
    let denom = after + 1;
    after = denom;
    while bytes.get(after).is_some_and(u8::is_ascii_digit) {
        after += 1;
    }
    // Compare significant digits without converting either field to a machine integer.
    let numerator = src[start..denom - 1].trim_start_matches('0');
    let denominator = src[denom..after].trim_start_matches('0');
    (!numerator.is_empty()
        && (numerator.len(), numerator) < (denominator.len(), denominator)
        && bytes.get(after) != Some(&b'/'))
    .then_some(after)
}

/// Whether a priced `m/n` fraction starts at `start`, with or without a unit.
pub(crate) fn follows_priced_amount(src: &str, start: usize) -> bool {
    priced_fraction_end(src, start).is_some()
}

/// Whether a bare priced `m/n` fraction starts at `start`, with no unit or
/// other word after it except the standalone-clock cue `at`.
pub(crate) fn follows_bare_priced_fraction(src: &str, start: usize) -> bool {
    priced_fraction_end(src, start).is_some_and(|after| {
        let word = src
            .get(after..)
            .unwrap_or_default()
            .trim_start()
            .split(|c: char| !c.is_alphabetic())
            .next()
            .unwrap_or_default();
        word.is_empty() || word.eq_ignore_ascii_case("at")
    })
}

/// Whether `span` ends in a priced `m/n` fraction (`$5 1/2`, `€1,000 1/2`,
/// `$ 1/2` after `5$`), so a grammar money span absorbed a fraction that
/// follows a separate price.
pub(crate) fn ends_in_priced_fraction(src: &str, span: turbo_analysis::Span) -> bool {
    let (start, end) = (span.start as usize, span.end as usize);
    let bytes = src.as_bytes();
    let mut denom = end;
    while denom > start && bytes.get(denom - 1).is_some_and(u8::is_ascii_digit) {
        denom -= 1;
    }
    denom < end && denom > start && bytes.get(denom - 1) == Some(&b'/') && priced_fraction_end(src, denom) == Some(end)
}

#[cfg(test)]
mod tests {
    use turbo_analysis::Span;

    use super::{ends_in_priced_fraction, follows_bare_priced_fraction, follows_priced_amount};

    #[test]
    fn dollar_ranges_leave_dates_whole() {
        for (src, first) in [("$2024-01", "2024"), ("$12-2024", "12"), ("$01-02-2024", "01")] {
            assert!(!super::is_currency_adjacent(src, 1, 1 + first.len()), "{src}");
        }
        assert!(super::is_currency_adjacent("$8-9 hours ago", 1, 2));
    }

    #[test]
    fn priced_fractions_cover_both_slash_fields() {
        for src in ["€12.5 1/2", "€1,000 1/2"] {
            let numerator = src[..src.find('/').unwrap() - 1].rfind(' ').map_or(0, |at| at + 1);
            assert!(follows_priced_amount(src, numerator), "{src:?}");
            assert!(follows_priced_amount(src, src.find('/').unwrap() + 1), "{src:?}");
            assert!(follows_bare_priced_fraction(src, numerator), "{src:?}");
            assert!(ends_in_priced_fraction(src, Span::new(0, src.len() as u32)), "{src:?}");
        }
        for src in ["5$ 1/2 dag", "€5 1/2 hour ago"] {
            let numerator = src[..src.find('/').unwrap() - 1].rfind(' ').map_or(0, |at| at + 1);
            assert!(follows_priced_amount(src, numerator), "{src:?}");
            assert!(!follows_bare_priced_fraction(src, numerator), "{src:?}");
            assert!(!follows_bare_priced_fraction(src, src.find('/').unwrap() + 1), "{src:?}");
        }
        assert!(ends_in_priced_fraction("5$ 1/2 at 3pm", Span::new(1, 6)));
        for (src, end) in [("$5", 2), ("$5/hour", 7), ("$5 1/2 per hour", 15), ("$1/2", 4), ("€5\n\n1/2", 8)] {
            assert!(!ends_in_priced_fraction(src, Span::new(0, end)), "{src:?}");
        }
        assert!(!ends_in_priced_fraction("€5 1/2/2026", Span::new(0, 8)));
        for src in ["$20 0/2", "$20 1/0", "$20 2/2", "$20 12/05", "$20 1/2/2026"] {
            assert!(!follows_priced_amount(src, 4), "{src}");
            assert!(!follows_priced_amount(src, src.find('/').unwrap() + 1), "{src}");
        }
        assert!(follows_priced_amount("$20 01/2", 4));
    }
}
