//! A day pair in one month whose first day is after its last (`May 31
//! to 2`, `december 31 tot 2`) reads nothing in the grammar that owns
//! its connector: the range rule reads the whole pair and the resolver
//! gives it no span. A grammar of another language in the same profile
//! does not read that connector, so it can still read the part whose
//! month name it shares (`May 31` from the Spanish grammar, `december
//! 31` from the English one), and no owning mention remains to mask it.
//! Those fragments are dropped here, in the style of
//! [`super::refused_shifts`]: the pair is found again in the source
//! words, and every temporal filter overlapping it goes with it, so its
//! words stay free text. A clock after the last day in the connector's
//! language (`May 31 to 2 pm`, `december 31 tot 2 uur`), a pair from
//! February 29, forward days and a pair naming two months keep their
//! readings, as they do in the grammars.

use turbo_analysis::{Document, Span};

use crate::model::QueryFilter;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lang {
    En,
    Es,
    Nl,
    Any,
}

struct Tok {
    start: u32,
    end: u32,
    lower: String,
}

fn tokenize(src: &str) -> Vec<Tok> {
    let mut toks = Vec::new();
    let mut start: Option<usize> = None;
    for (at, c) in src.char_indices() {
        if c.is_alphanumeric() {
            start.get_or_insert(at);
        } else if let Some(s) = start.take() {
            toks.push(Tok { start: s as u32, end: at as u32, lower: src[s..at].to_lowercase() });
        }
    }
    if let Some(s) = start {
        toks.push(Tok { start: s as u32, end: src.len() as u32, lower: src[s..].to_lowercase() });
    }
    toks
}

/// A month name or abbreviation in English, Spanish or Dutch, as its
/// month number. Spellings shared between the languages name the same
/// month in each.
#[rustfmt::skip]
fn month_of(lower: &str) -> Option<u8> {
    Some(match lower {
        "january" | "jan" | "enero" | "ene" | "januari" => 1,
        "february" | "feb" | "febrero" | "februari" => 2,
        "march" | "mar" | "marzo" | "maart" | "mrt" => 3,
        "april" | "apr" | "abril" | "abr" => 4,
        "may" | "mayo" | "mei" => 5,
        "june" | "jun" | "junio" | "juni" => 6,
        "july" | "jul" | "julio" | "juli" => 7,
        "august" | "aug" | "agosto" | "ago" | "augustus" => 8,
        "september" | "sep" | "sept" | "septiembre" | "setiembre" | "set" => 9,
        "october" | "oct" | "octubre" | "oktober" | "okt" => 10,
        "november" | "nov" | "noviembre" => 11,
        "december" | "dec" | "diciembre" | "dic" => 12,
        _ => return None,
    })
}

/// A day of a month: digits with an ordinal suffix, or an English day
/// word. A glued clock (`2pm`, `2u`) is no day, so a pair ending in one
/// is never matched here and keeps the grammar's split reading.
fn day_of(lower: &str) -> Option<u8> {
    let digits: usize = lower.bytes().take_while(u8::is_ascii_digit).count();
    if (1..=2).contains(&digits) {
        let suffix = &lower[digits..];
        if matches!(suffix, "" | "st" | "nd" | "rd" | "th" | "e" | "ste" | "de") {
            return lower[..digits].parse().ok().filter(|d: &u8| (1..=31).contains(d));
        }
        return None;
    }
    word_day(lower)
}

#[rustfmt::skip]
fn word_day(lower: &str) -> Option<u8> {
    Some(match lower {
        "one" | "first" => 1, "two" | "second" => 2, "three" | "third" => 3,
        "four" | "fourth" => 4, "five" | "fifth" => 5, "six" | "sixth" => 6,
        "seven" | "seventh" => 7, "eight" | "eighth" => 8, "nine" | "ninth" => 9,
        "ten" | "tenth" => 10, "eleven" | "eleventh" => 11, "twelve" | "twelfth" => 12,
        "thirteen" | "thirteenth" => 13, "fourteen" | "fourteenth" => 14,
        "fifteen" | "fifteenth" => 15, "sixteen" | "sixteenth" => 16,
        "seventeen" | "seventeenth" => 17, "eighteen" | "eighteenth" => 18,
        "nineteen" | "nineteenth" => 19, "twenty" | "twentieth" => 20,
        "thirty" | "thirtieth" => 30,
        _ => return None,
    })
}

/// The day at token `at` and the token after it. A spelled compound
/// (`twenty-third`, `twenty first`) is one day over two tokens, so
/// its parts never read as two days joined by the hyphen between them.
fn day_at(src: &str, toks: &[Tok], at: usize) -> Option<(u8, usize)> {
    let tok = toks.get(at)?;
    let tens = match tok.lower.as_str() {
        "twenty" => Some(20u8),
        "thirty" => Some(30),
        _ => None,
    };
    if let Some(tens) = tens
        && let Some(unit) = toks.get(at + 1).and_then(|t| word_day(&t.lower)).filter(|u| *u <= 9)
        && matches!(gap(src, toks, at + 1).trim(), "" | "-")
        && tens + unit <= 31
    {
        return Some((tens + unit, at + 2));
    }
    day_of(&tok.lower).map(|day| (day, at + 1))
}

/// Whether a digit token sits in a glued numeric date or time
/// (`15/06`, `2026-07-15`), where its numbers are not two days of a
/// named month. A spaced dash (`31 - 2`) is no numeric run.
fn in_numeric_run(src: &str, toks: &[Tok], at: usize) -> bool {
    let digits =
        |k: usize| toks.get(k).is_some_and(|t| !t.lower.is_empty() && t.lower.bytes().all(|b| b.is_ascii_digit()));
    if !digits(at) {
        return false;
    }
    let glued = |gap: &str| matches!(gap, "/" | "." | "-" | ":" | "\u{2013}");
    (at > 0 && digits(at - 1) && glued(gap(src, toks, at)))
        || (digits(at + 1) && toks.get(at + 1).is_some_and(|_| glued(gap(src, toks, at + 1))))
}

/// Whether digit token `at` is glued only on its right to a digit token
/// by `:` or `.`, so what follows may be the minute of a clock on the
/// day (`2:30`, Dutch `2.30`). The caller still lets `clock_after`
/// validate the hour and minute: a valid clock splits the pair, and
/// an invalid one (`2:75`, `25:00`, `2.75`) leaves it inverted.
fn glued_clock_tail(src: &str, toks: &[Tok], at: usize) -> bool {
    let digits =
        |k: usize| toks.get(k).is_some_and(|t| !t.lower.is_empty() && t.lower.bytes().all(|b| b.is_ascii_digit()));
    if !digits(at) || !digits(at + 1) {
        return false;
    }
    if at > 0 && digits(at - 1) && matches!(gap(src, toks, at), "/" | "." | "-" | ":" | "\u{2013}") {
        return false;
    }
    matches!(gap(src, toks, at + 1), ":" | ".")
}

fn days_in(month: u8) -> u8 {
    match month {
        2 => 29,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

fn gap<'a>(src: &'a str, toks: &[Tok], at: usize) -> &'a str {
    &src[toks[at - 1].end as usize..toks[at].start as usize]
}

/// Whether the words from `lo` to `hi` sit in one phrase: no paragraph
/// break and no sentence end between them. A month abbreviation keeps its dot.
fn phrase_ok(src: &str, toks: &[Tok], lo: usize, hi: usize) -> bool {
    (lo + 1..hi).all(|at| {
        let gap = gap(src, toks, at);
        let abbreviation =
            month_of(&toks[at - 1].lower).is_some() && gap.strip_prefix('.').is_some_and(|rest| rest.trim().is_empty());
        !turbo_grammar::engine::rule::gap_has_paragraph_break(gap)
            && !gap.contains([';', '?', '!'])
            && (!gap.contains('.') || abbreviation)
    })
}

/// The connector between the two days at token `at`, and how many
/// tokens it takes. `and`, `en` and `y` join two days only before
/// their shared month, never after a leading one (`May 31 and 2
/// tickets` keeps its day), so the caller allows them only there.
fn connector_at(toks: &[Tok], at: usize, allow_and: bool) -> Option<(Lang, usize)> {
    let word = |k: usize| toks.get(k).map_or("", |t| t.lower.as_str());
    if word(at) == "tot" && word(at + 1) == "en" && word(at + 2) == "met" {
        return Some((Lang::Nl, 3));
    }
    if word(at) == "t" && word(at + 1) == "m" {
        return Some((Lang::Nl, 2));
    }
    Some(match word(at) {
        "to" | "through" | "thru" | "till" | "til" | "until" => (Lang::En, 1),
        "tot" => (Lang::Nl, 1),
        "al" | "hasta" => (Lang::Es, 1),
        "and" if allow_and => (Lang::En, 1),
        "en" if allow_and => (Lang::Nl, 1),
        "y" if allow_and => (Lang::Es, 1),
        _ => return None,
    })
}

/// The month named at token `at`, with a link word before it (`2 of
/// july`, `2 de julio`, `2 van juli`) or standing alone, and the token
/// after it.
fn month_after(toks: &[Tok], at: usize) -> Option<(u8, usize)> {
    if let Some(month) = toks.get(at).and_then(|t| month_of(&t.lower)) {
        return Some((month, at + 1));
    }
    let link = toks.get(at).map_or("", |t| t.lower.as_str());
    if matches!(link, "of" | "in" | "de" | "del" | "van")
        && let Some(month) = toks.get(at + 1).and_then(|t| month_of(&t.lower))
    {
        return Some((month, at + 2));
    }
    None
}

/// The second day after a connector at `at`: the connector's language,
/// the day's token and value, and a month named right before the day
/// (`may 20 to may 5`). A bare dash between the days needs no token.
fn second_day(
    src: &str,
    toks: &[Tok],
    first: usize,
    at: usize,
    allow_and: bool,
) -> Option<(Lang, usize, usize, u8, Option<u8>)> {
    let word = |k: usize| toks.get(k).map_or("", |t| t.lower.as_str());
    if first + 1 == at
        && toks.get(at).is_some()
        && matches!(gap(src, toks, at).trim(), "-" | "~" | "\u{2013}")
        && let Some((day, next)) = day_at(src, toks, at)
    {
        return Some((Lang::Any, at, next, day, None));
    }
    let (lang, taken) = connector_at(toks, at, allow_and)?;
    if word(at) == "t" && word(at + 1) == "m" && gap(src, toks, at + 1) != "/" {
        return None;
    }
    let mut k = at + taken;
    let month_first = first > 0 && month_of(word(first - 1)).is_some();
    let dutch_opener = first > 0 && matches!(word(first - 1), "van" | "tussen")
        || first > 1 && word(first - 1) == "de" && word(first - 2) == "van";
    let article = match lang {
        Lang::En => word(k) == "the",
        Lang::Es => !month_first && word(k) == "el",
        Lang::Nl => !month_first && dutch_opener && word(k) == "de",
        Lang::Any => false,
    };
    if article && (day_at(src, toks, k + 1).is_some() || month_of(word(k + 1)).is_some()) {
        k += 1;
    }
    let before = month_of(word(k));
    if before.is_some() && day_at(src, toks, k + 1).is_some() {
        k += 1;
    } else if before.is_some() {
        return None;
    }
    if in_numeric_run(src, toks, k) && !glued_clock_tail(src, toks, k) {
        return None;
    }
    let (day, next) = day_at(src, toks, k)?;
    Some((lang, k, next, day, before.filter(|_| k > 0 && month_of(word(k - 1)).is_some())))
}

fn two_digit_minute(lower: &str) -> Option<u8> {
    (lower.len() == 2 && lower.bytes().all(|b| b.is_ascii_digit()))
        .then(|| lower.parse::<u8>().ok())
        .flatten()
        .filter(|m| *m <= 59)
}

/// Whether a clock or duration mark valid for `lang` follows the pair,
/// mirroring the grammars' stand-down for a clock after the last day.
/// `tail` is the first token after the pair; a glued `:` or Dutch `.`
/// minute must sit right on the day token itself.
fn clock_after(src: &str, toks: &[Tok], tail: usize, day: usize, hour: u8, lang: Lang) -> bool {
    if lang == Lang::Any {
        return [Lang::En, Lang::Es, Lang::Nl].iter().any(|&one| clock_after(src, toks, tail, day, hour, one));
    }
    let Some(first) = toks.get(tail) else { return false };
    if tail == day + 1 {
        let glued = gap(src, toks, tail);
        if glued == ":" {
            return two_digit_minute(&first.lower)
                .is_some_and(|min| hour <= 24 && (lang != Lang::Es || hour != 24 || min == 0));
        }
        if lang == Lang::Nl && glued == "." {
            return hour <= 23 && two_digit_minute(&first.lower).is_some();
        }
    }
    let word = first.lower.as_str();
    let next = toks.get(tail + 1).map_or("", |t| t.lower.as_str());
    let third = toks.get(tail + 2).map_or("", |t| t.lower.as_str());
    if lang == Lang::En
        && matches!(word, "hour" | "hours" | "day" | "days" | "week" | "weeks")
        && next == "from"
        && third == "now"
    {
        return true;
    }
    if lang != Lang::Nl && (hour <= 12 || hour == 24) {
        if matches!(word, "am" | "pm") {
            return true;
        }
        if matches!(word, "a" | "p") && next == "m" {
            return true;
        }
    }
    match lang {
        Lang::En => word == "oclock" && hour <= 24 || word == "o" && next == "clock" && hour <= 24 || word == "hrs",
        Lang::Es => matches!(word, "hs" | "hrs" | "horas"),
        Lang::Nl => word == "uur",
        Lang::Any => unreachable!(),
    }
}

/// The pair's span when the days run backwards in `month` and no clock
/// in the connector's language follows. `named_after` is a month named
/// after the second day (before it, in `named_before_second`, or after
/// it): a different month there makes the pair cross months, and it
/// keeps its reading.
#[allow(clippy::too_many_arguments)]
fn pair_span(
    src: &str,
    toks: &[Tok],
    start: usize,
    month: u8,
    first_day: u8,
    second: usize,
    second_day: u8,
    mut end: usize,
    named: Option<u8>,
    lang: Lang,
) -> Option<Span> {
    if named.is_some_and(|other| other != month) || first_day <= second_day {
        return None;
    }
    let dutch_clock_range =
        lang == Lang::Nl && first_day <= 24 && second_day <= 24 && start > 0 && toks[start - 1].lower == "van";
    if dutch_clock_range {
        return None;
    }
    if (month, first_day) == (2, 29) || first_day > days_in(month) || second_day > days_in(month) {
        return None;
    }
    if let Some(year) = toks.get(end)
        && year.lower.len() == 4
        && year.lower.bytes().all(|b| b.is_ascii_digit())
    {
        end += 1;
    }
    if !phrase_ok(src, toks, start, end) || clock_after(src, toks, end, second, second_day, lang) {
        return None;
    }
    Some(Span::new(toks[start].start, toks[end - 1].end))
}

/// Every inverted pair in the source words.
fn inverted_pairs(src: &str, toks: &[Tok]) -> Vec<Span> {
    let mut pairs = Vec::new();
    let word = |k: usize| toks.get(k).map_or("", |t| t.lower.as_str());
    for at in 0..toks.len() {
        // `May 31 to 2`, `december 31 tot en met 2`, `may 20 to may 5`.
        if let Some(month) = month_of(word(at)) {
            let mut first = at + 1;
            if matches!(word(first), "the" | "de") && day_at(src, toks, first + 1).is_some() {
                first += 1;
            }
            if let Some((first_day, first_next)) = day_at(src, toks, first)
                && let Some((lang, _, second_next, second_day, before)) =
                    second_day(src, toks, first_next - 1, first_next, false)
            {
                let (named, end) = match month_after(toks, second_next) {
                    Some((m, end)) => (Some(m), end),
                    None => (before, second_next),
                };
                if let Some(span) =
                    pair_span(src, toks, at, month, first_day, second_next - 1, second_day, end, named, lang)
                {
                    pairs.push(span);
                    continue;
                }
            }
        }
        let Some((first_day, first_next)) = day_at(src, toks, at) else { continue };
        if in_numeric_run(src, toks, at) || at > 0 && month_of(word(at - 1)).is_some() {
            continue;
        }
        // `and`, `y` and `en` need the same opener as the grammar.
        let lead =
            at.checked_sub(1).filter(|&k| !matches!(word(k), "the" | "de" | "el")).unwrap_or(at.saturating_sub(2));
        let allow_and = at > 0 && matches!(word(lead), "between" | "entre" | "tussen");
        if let Some((lang, _, second_next, second_day, before)) =
            second_day(src, toks, first_next - 1, first_next, allow_and)
        {
            let after = month_after(toks, second_next);
            if let Some(month) = after.map(|(m, _)| m).or(before) {
                let end = after.map_or(second_next, |(_, end)| end);
                if let Some(span) =
                    pair_span(src, toks, at, month, first_day, second_next - 1, second_day, end, None, lang)
                {
                    pairs.push(span);
                    continue;
                }
            }
        }
        // `31 mei tot 2`, `31 de mayo al 2`.
        if let Some((month, after_month)) = month_after(toks, first_next)
            && let Some((lang, _, second_next, second_day, before)) =
                second_day(src, toks, first_next - 1, after_month, false)
        {
            let (named, end) = match month_after(toks, second_next) {
                Some((m, end)) => (Some(m), end),
                None => (before, second_next),
            };
            if let Some(span) =
                pair_span(src, toks, at, month, first_day, second_next - 1, second_day, end, named, lang)
            {
                pairs.push(span);
            }
        }
    }
    pairs
}

/// Drops the temporal filters a non-owning grammar read from part of
/// an inverted day pair.
pub(super) fn drop_inverted_pair_fragments(doc: &Document, filters: &mut Vec<QueryFilter>) {
    if filters.is_empty() {
        return;
    }
    let src = doc.source();
    let toks = tokenize(src);
    let pairs = inverted_pairs(src, &toks);
    if !pairs.is_empty() {
        filters.retain(|f| !pairs.iter().any(|pair| pair.overlaps(f.span)));
    }
}
