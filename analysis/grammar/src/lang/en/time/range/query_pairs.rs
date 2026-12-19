//! Finds inverted day ranges across an entire query, including pairs cut by
//! the query's sentence or token windows.

use core::ops::Range;

use turbo_analysis_layers::Date;

use super::{ClockLang, backwards_before_clock};
use crate::engine::{Chart, Ctx, Grammar, Interned, Kind, Lexed};
use crate::value::Value;

/// One language's words around a day pair.
struct DayPairWords {
    /// Words or phrases that join two days of a month written first:
    /// `to`, `al`, `tot en met`, `t/m`.
    to: &'static [&'static [&'static str]],
    /// Words that also join two days before their month: `and`, `y`, `en`.
    and: &'static [&'static str],
    /// An article before a day: `the`, `el`, `de`.
    articles: &'static [&'static str],
    /// A suffix glued to a day numeral: `st`, `º`, `e`.
    ordinals: &'static [&'static str],
    /// Words between the days and their month: `of`, `de`, `van`.
    of: &'static [&'static str],
    /// The month as a unit, after a word or two: `of next month`.
    month: &'static str,
    /// The grammar whose clock rules apply after the last day.
    clock_language: ClockLang,
    /// The number of a named month.
    month_number: fn(&str) -> Option<u8>,
    /// A day spelled out at a lexeme, and the lexeme after it.
    spelled: fn(&Ctx<'_>, usize) -> Option<(u8, usize)>,
}

const DASHES: &[&str] = &["-", "\u{2013}", "~"];

static ENGLISH: DayPairWords = DayPairWords {
    to: &[&["to"], &["till"], &["til"], &["until"], &["through"], &["thru"]],
    and: &["and"],
    articles: &["the"],
    ordinals: &["st", "nd", "rd", "th"],
    of: &["of", "in"],
    month: "month",
    clock_language: ClockLang::En,
    month_number: |w| month_in(&crate::lang::en::ENGLISH_TIMES, crate::lang::en::time::MONTH, w),
    spelled: |_, _| None,
};

static SPANISH: DayPairWords = DayPairWords {
    to: &[&["al"], &["a"], &["hasta"]],
    and: &["y"],
    articles: &["el"],
    ordinals: &["º", "ª", "o", "ro"],
    of: &["de", "del"],
    month: "mes",
    clock_language: ClockLang::Es,
    month_number: |w| month_in(&crate::lang::es::SPANISH_TIMES, crate::lang::es::time::MONTH, w),
    spelled: spanish_day,
};

static DUTCH: DayPairWords = DayPairWords {
    to: &[&["tot", "en", "met"], &["tot"], &["t", "/", "m"]],
    and: &["en"],
    articles: &["de"],
    ordinals: &["e", "ste", "de"],
    of: &["van"],
    month: "maand",
    clock_language: ClockLang::Nl,
    month_number: |w| month_in(&crate::lang::nl::DUTCH_TIMES, crate::lang::nl::time::MONTH, w),
    spelled: |_, _| None,
};

/// A Spanish day spelled out: `dos`, `veintiocho`, `treinta`, `treinta y
/// uno`. A tens word with `y` and a unit after it that make no day
/// (`treinta y dos`) is none, so its `treinta` is not read alone.
fn spanish_day(ctx: &Ctx<'_>, i: usize) -> Option<(u8, usize)> {
    use crate::lang::es::{SPANISH, TEEN, TENS, UNIT};
    let value = |i: usize, dims: &[crate::engine::Dim]| {
        (i < ctx.lexed.len())
            .then(|| SPANISH.lexicon().lookup(ctx.word(i)).iter().find(|e| dims.contains(&e.dim)).map(|e| e.value))
            .flatten()
    };
    let n = value(i, &[UNIT, TEEN, TENS])?;
    let (n, next) = match value(i + 2, &[UNIT]) {
        Some(unit) if (n >= 20 || (n == 10 && unit >= 6)) && n % 10 == 0 && ctx.word(i + 1) == "y" => (n + unit, i + 3),
        _ => (n, i + 1),
    };
    u8::try_from(n).ok().filter(|d| (1..=31).contains(d)).map(|d| (d, next))
}

fn month_in(grammar: &dyn crate::engine::Grammar, month: crate::engine::Dim, word: &str) -> Option<u8> {
    grammar.lexicon().lookup(word).iter().find(|e| e.dim == month).map(|e| e.value as u8)
}

/// The lexemes of the inverted pair whose first day is at `first`, with
/// its month and a year after it.
fn inverted_at(ctx: &Ctx<'_>, w: &DayPairWords, first: usize) -> Option<(usize, usize)> {
    let (from, i) = day(ctx, w, first)?;
    let (mut i, and) = join_end(ctx, w, i)?;
    if and {
        let lead =
            first.checked_sub(1).filter(|&k| !w.articles.contains(&ctx.word(k))).unwrap_or(first.saturating_sub(2));
        if !matches!(ctx.word(lead), "between" | "entre" | "tussen") {
            return None;
        }
    }
    let month_first = month_before(ctx, w, first).is_some();
    let dutch_opener = first > 0 && matches!(ctx.word(first - 1), "van" | "tussen")
        || first > 1 && ctx.word(first - 1) == "de" && ctx.word(first - 2) == "van";
    let article = match w.clock_language {
        ClockLang::En => true,
        ClockLang::Es => !month_first,
        ClockLang::Nl => !month_first && dutch_opener,
    };
    if article && i < ctx.lexed.len() && w.articles.contains(&ctx.word(i)) {
        i += 1;
    }
    let (to, days_end) = day(ctx, w, i)?;
    let day_value = |day: u8| Value::Term { value: i64::from(day), flags: 0 };
    let pair = Ctx { start: first, end: days_end, ..*ctx };
    let duration_from_now = w.clock_language == ClockLang::En
        && days_end < ctx.lexed.len()
        && matches!(ctx.word(days_end), "hour" | "hours" | "day" | "days" | "week" | "weeks")
        && ctx.word(days_end + 1) == "from"
        && ctx.word(days_end + 2) == "now";
    let dutch_clock_range =
        w.clock_language == ClockLang::Nl && from <= 24 && to <= 24 && first > 0 && ctx.word(first - 1) == "van";
    if from <= to
        || duration_from_now
        || dutch_clock_range
        || backwards_before_clock(&pair, &day_value(from), &day_value(to), w.clock_language)
    {
        return None;
    }
    let (start, end) = match (month_before(ctx, w, first), month_after(ctx, w, days_end)) {
        (Some(start), None) if !and => (start, days_end),
        (None, Some(end)) => (first, end),
        // `july 31 to 2 of july`: the same month on both sides.
        (Some(start), Some(end)) if !and && ctx.word(start) == ctx.word(end - 1) => (start, end),
        _ => return None,
    };
    let month = (w.month_number)(ctx.word(start)).or_else(|| (w.month_number)(ctx.word(end - 1)));
    let with_year = year_after(ctx, end);
    if let Some(month) = month {
        let fixed_year = (with_year > end).then(|| ctx.word(with_year - 1)).and_then(|word| word.parse().ok());
        // Leave impossible dates and the yearless leap day to the resolver.
        if Date::new(fixed_year.unwrap_or(2000), month, from).is_none()
            || fixed_year.is_none() && (month, from) == (2, 29)
        {
            return None;
        }
    }
    let end = with_year;
    let pair = Ctx { text: ctx.text, lexed: ctx.lexed, start, end, times: ctx.times, chart: ctx.chart };
    let phrase = (start + 1..end).all(|i| {
        !matches!(ctx.word(i), ";" | "?" | "!") && (ctx.word(i) != "." || (w.month_number)(ctx.word(i - 1)).is_some())
    });
    (phrase && !pair.has_paragraph_break()).then_some((start, end))
}

/// A day of the month written in digits at `i`, with an ordinal suffix
/// glued to it, or spelled out, and the lexeme after it. Not the minutes
/// of a clock, a decimal, or the last field of an ISO date.
fn day(ctx: &Ctx<'_>, w: &DayPairWords, i: usize) -> Option<(u8, usize)> {
    if i >= ctx.lexed.len() {
        return None;
    }
    if ctx.lexeme(i).kind != Kind::Numeral {
        return (w.spelled)(ctx, i);
    }
    let iso_day = i >= 4
        && ctx.lexeme(i).glued
        && ctx.punct(i - 1) == Some('-')
        && ctx.lexeme(i - 2).kind == Kind::Numeral
        && ctx.lexeme(i - 2).glued
        && ctx.punct(i - 3) == Some('-')
        && ctx.lexeme(i - 4).kind == Kind::Numeral
        && ctx.word(i - 4).len() == 4;
    if iso_day {
        return None;
    }
    if i > 0 && ctx.lexeme(i).glued && matches!(ctx.punct(i - 1), Some(':' | '.' | ',' | '/')) {
        return None;
    }
    let day = ctx.word(i).parse::<u8>().ok().filter(|d| (1..=31).contains(d))?;
    let suffix = i + 1 < ctx.lexed.len() && ctx.lexeme(i + 1).glued && w.ordinals.contains(&ctx.word(i + 1));
    Some((day, i + 1 + usize::from(suffix)))
}

/// The lexeme after a range connector at `i`, and whether it is an `and`
/// word (`and`, `y`, `en`) that only joins days before their month.
fn join_end(ctx: &Ctx<'_>, w: &DayPairWords, i: usize) -> Option<(usize, bool)> {
    let n = ctx.lexed.len();
    if i >= n {
        return None;
    }
    for phrase in w.to {
        if i + phrase.len() <= n && phrase.iter().enumerate().all(|(k, &word)| ctx.word(i + k) == word) {
            return Some((i + phrase.len(), false));
        }
    }
    let word = ctx.word(i);
    if DASHES.contains(&word) {
        return Some((i + 1, false));
    }
    w.and.contains(&word).then_some((i + 1, true))
}

/// The start of a month named right before the first day: `july 31`,
/// `juli van 31`.
fn month_before(ctx: &Ctx<'_>, w: &DayPairWords, first: usize) -> Option<usize> {
    let p = first.checked_sub(1)?;
    if (w.month_number)(ctx.word(p)).is_some() {
        return Some(p);
    }
    let m = p.checked_sub(1)?;
    (w.of.contains(&ctx.word(p)) && (w.month_number)(ctx.word(m)).is_some()).then_some(m)
}

/// The end of a month named after the last day: `2 july`, `2 de julio`,
/// `2nd of next month`, `2 del próximo mes`.
fn month_after(ctx: &Ctx<'_>, w: &DayPairWords, i: usize) -> Option<usize> {
    let n = ctx.lexed.len();
    if i < n && (w.month_number)(ctx.word(i)).is_some() {
        return Some(i + 1);
    }
    if i >= n || !w.of.contains(&ctx.word(i)) {
        return None;
    }
    if i + 1 < n && (w.month_number)(ctx.word(i + 1)).is_some() {
        return Some(i + 2);
    }
    (i + 1..n.min(i + 4))
        .take_while(|&j| ctx.lexeme(j).kind == Kind::Word)
        .find(|&j| ctx.word(j) == w.month)
        .map(|j| j + 1)
}

/// The end of a year written after the month: `july 31-2, 2026`, `2 de
/// julio de 2026`.
fn year_after(ctx: &Ctx<'_>, end: usize) -> usize {
    let n = ctx.lexed.len();
    let year = |i: usize| i < n && ctx.lexeme(i).kind == Kind::Numeral && ctx.word(i).len() == 4;
    if year(end) {
        end + 1
    } else if end < n && matches!(ctx.word(end), "," | "de" | "of" | "van") && year(end + 1) {
        end + 2
    } else {
        end
    }
}

/// Calls `found` with the language (`en`, `es`, `nl`) whose words read
/// each inverted day pair in `text`, the pair's byte span, and the byte
/// where its first day ends, so a reader that sees only part of a text (a
/// query's time window, or another language's grammar) can drop what
/// overlaps a pair. `lexed` is kept between calls so its buffers are
/// reused.
pub fn inverted_day_pairs(text: &str, lexed: &mut Lexed, mut found: impl FnMut(&'static str, Range<usize>, usize)) {
    let times = Interned::default();
    let chart = Chart::default();
    let languages: [(&str, &dyn Grammar, &DayPairWords); 3] = [
        ("en", &crate::lang::en::ENGLISH_TIMES, &ENGLISH),
        ("es", &crate::lang::es::SPANISH_TIMES, &SPANISH),
        ("nl", &crate::lang::nl::DUTCH_TIMES, &DUTCH),
    ];
    for (language, grammar, words) in languages {
        lexed.lex_words(text, &grammar.style(), grammar.words());
        let ctx = Ctx { text, lexed, start: 0, end: 0, times: &times, chart: &chart };
        for first in 0..lexed.len() {
            if let Some((start, end)) = inverted_at(&ctx, words, first) {
                let first_end = day(&ctx, words, first).map_or(first + 1, |(_, next)| next);
                let byte = |i: usize| lexed.lexemes[i].end as usize;
                found(language, lexed.lexemes[start].start as usize..byte(end - 1), byte(first_end - 1));
            }
        }
    }
}
