//! A day range inside one month whose first day is after its last (`del
//! 31 al 2 de julio`, `july 31-2`, `van 31 tot 2 juli`) names no days of
//! that month. The range builders refuse it ([`super::bounds`]), and each
//! language's keep refuses every shorter reading that touches it (`2 de
//! julio`, `july 31`, `from july 31st`, `july`), so its words stay free
//! text. Equal days, a range that names both months (`del 31 de julio al
//! 2 de agosto`) and a day pair with a clock after it (`july 31 to 2pm`)
//! are no inverted pair.

use crate::engine::{Ctx, Kind};

/// One language's words around a day pair.
pub(in crate::lang) struct DayPairWords {
    /// Words that join two days of a month written first: `to`, `al`.
    pub to: &'static [&'static str],
    /// Words that also join two days before their month: `and`, `y`, `en`.
    pub and: &'static [&'static str],
    /// An article before a day: `the`, `el`, `de`.
    pub articles: &'static [&'static str],
    /// A suffix glued to a day numeral: `st`, `º`, `e`.
    pub ordinals: &'static [&'static str],
    /// Words between the days and their month: `of`, `de`, `van`.
    pub of: &'static [&'static str],
    /// The month as a unit, after a word or two: `of next month`.
    pub month: &'static str,
    /// Words after a number that make it a clock: `pm`, `uur`.
    pub clock: &'static [&'static str],
    /// Whether a word names a month.
    pub is_month: fn(&str) -> bool,
}

const DASHES: &[&str] = &["-", "\u{2013}", "~"];

pub(in crate::lang) static ENGLISH: DayPairWords = DayPairWords {
    to: &["to", "till", "til", "until", "through", "thru"],
    and: &["and"],
    articles: &["the"],
    ordinals: &["st", "nd", "rd", "th"],
    of: &["of", "in"],
    month: "month",
    clock: &["am", "pm", "a", "p", "h", "o"],
    is_month: |w| month_in(&crate::lang::en::ENGLISH_TIMES, crate::lang::en::time::MONTH, w),
};

pub(in crate::lang) static SPANISH: DayPairWords = DayPairWords {
    to: &["al", "a", "hasta"],
    and: &["y"],
    articles: &["el"],
    ordinals: &["º", "ª", "o", "ro"],
    of: &["de", "del"],
    month: "mes",
    clock: &["am", "pm", "h", "hs", "hrs", "horas"],
    is_month: |w| month_in(&crate::lang::es::SPANISH_TIMES, crate::lang::es::time::MONTH, w),
};

pub(in crate::lang) static DUTCH: DayPairWords = DayPairWords {
    to: &["tot", "met", "t", "/", "m"],
    and: &["en"],
    articles: &["de"],
    ordinals: &["e", "ste", "de"],
    of: &["van"],
    month: "maand",
    clock: &["uur", "u", "h", "am", "pm"],
    is_month: |w| month_in(&crate::lang::nl::DUTCH_TIMES, crate::lang::nl::time::MONTH, w),
};

fn month_in(grammar: &dyn crate::engine::Grammar, month: crate::engine::Dim, word: &str) -> bool {
    grammar.lexicon().lookup(word).iter().any(|e| e.dim == month)
}

/// How far before a candidate the first day of a pair touching it can be.
const REACH: usize = 16;

/// Whether the candidate `ctx` overlaps an inverted day pair with its
/// month. The first day can follow the candidate when the month comes
/// first (`july` in `july 31-2`, `juli van 31 tot 2`).
pub(in crate::lang) fn touches_inverted_days(ctx: &Ctx<'_>, w: &DayPairWords) -> bool {
    (ctx.start.saturating_sub(REACH)..ctx.lexed.len().min(ctx.end + 2))
        .any(|first| inverted_at(ctx, w, first).is_some_and(|(start, end)| start < ctx.end && ctx.start < end))
}

/// The lexemes of the inverted pair whose first day is at `first`, with
/// its month and a year after it.
fn inverted_at(ctx: &Ctx<'_>, w: &DayPairWords, first: usize) -> Option<(usize, usize)> {
    let (from, mut i) = day(ctx, w, first)?;
    let joins = i;
    let mut and = false;
    while i < joins + 3 && i < ctx.lexed.len() && joins_days(ctx, w, i) {
        and |= w.and.contains(&ctx.word(i));
        i += 1;
    }
    if i == joins {
        return None;
    }
    if i < ctx.lexed.len() && w.articles.contains(&ctx.word(i)) {
        i += 1;
    }
    let (to, days_end) = day(ctx, w, i)?;
    if from <= to || clock_after(ctx, w, days_end) {
        return None;
    }
    let (start, end) = match (month_before(ctx, w, first), month_after(ctx, w, days_end)) {
        (Some(start), None) if !and => (start, days_end),
        (None, Some(end)) => (first, end),
        // `july 31 to 2 of july`: the same month on both sides.
        (Some(start), Some(end)) if !and && ctx.word(start) == ctx.word(end - 1) => (start, end),
        _ => return None,
    };
    let end = year_after(ctx, end);
    let pair = Ctx { text: ctx.text, lexed: ctx.lexed, start, end, times: ctx.times };
    (!pair.has_paragraph_break()).then_some((start, end))
}

/// A day of the month written in digits at `i`, with an ordinal suffix
/// glued to it, and the lexeme after it. Not the minutes of a clock or a
/// decimal (`10:31`, `1.31`).
fn day(ctx: &Ctx<'_>, w: &DayPairWords, i: usize) -> Option<(u8, usize)> {
    if i >= ctx.lexed.len() || ctx.lexeme(i).kind != Kind::Numeral {
        return None;
    }
    if i > 0 && ctx.lexeme(i).glued && matches!(ctx.punct(i - 1), Some(':' | '.' | ',' | '/')) {
        return None;
    }
    let day = ctx.word(i).parse::<u8>().ok().filter(|d| (1..=31).contains(d))?;
    let suffix = i + 1 < ctx.lexed.len() && ctx.lexeme(i + 1).glued && w.ordinals.contains(&ctx.word(i + 1));
    Some((day, i + 1 + usize::from(suffix)))
}

fn joins_days(ctx: &Ctx<'_>, w: &DayPairWords, i: usize) -> bool {
    let word = ctx.word(i);
    w.to.contains(&word) || w.and.contains(&word) || DASHES.contains(&word)
}

/// A clock after the last day: `2pm`, `2 pm`, `2:30`, `2.30`. A lone
/// letter is a clock only as part of one: `a` and `p` glued to the day
/// (`2p`) or before `m` or a glued dot (`2 a.m.`), `o` before `clock`
/// (`2 o'clock`), so `july 31 to 2 a meeting` keeps its day pair.
fn clock_after(ctx: &Ctx<'_>, w: &DayPairWords, i: usize) -> bool {
    let n = ctx.lexed.len();
    if i >= n {
        return false;
    }
    let glued_next = |j: usize| j < n && ctx.lexeme(j).glued;
    let word = ctx.word(i);
    match word {
        "a" | "p" if w.clock.contains(&word) => {
            ctx.lexeme(i).glued || glued_next(i + 1) && (ctx.word(i + 1) == "m" || ctx.punct(i + 1) == Some('.'))
        }
        "o" if w.clock.contains(&word) => (i + 1..n.min(i + 3)).any(|j| glued_next(j) && ctx.word(j) == "clock"),
        _ => w.clock.contains(&word) || ctx.lexeme(i).glued && matches!(ctx.punct(i), Some(':' | '.')),
    }
}

/// The start of a month named right before the first day: `july 31`,
/// `juli van 31`.
fn month_before(ctx: &Ctx<'_>, w: &DayPairWords, first: usize) -> Option<usize> {
    let p = first.checked_sub(1)?;
    if (w.is_month)(ctx.word(p)) {
        return Some(p);
    }
    let m = p.checked_sub(1)?;
    (w.of.contains(&ctx.word(p)) && (w.is_month)(ctx.word(m))).then_some(m)
}

/// The end of a month named after the last day: `2 july`, `2 de julio`,
/// `2nd of next month`, `2 del próximo mes`.
fn month_after(ctx: &Ctx<'_>, w: &DayPairWords, i: usize) -> Option<usize> {
    let n = ctx.lexed.len();
    if i < n && (w.is_month)(ctx.word(i)) {
        return Some(i + 1);
    }
    if i >= n || !w.of.contains(&ctx.word(i)) {
        return None;
    }
    if i + 1 < n && (w.is_month)(ctx.word(i + 1)) {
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
