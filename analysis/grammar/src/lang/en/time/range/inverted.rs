//! A day range inside one month whose first day is after its last (`del
//! 31 al 2 de julio`, `july 31-2`, `van 31 tot 2 juli`) names no days of
//! that month. The range rules still read the whole pair, and the
//! resolver gives it no span (`backwards_in_month` in
//! `time/resolve/ranges/yearless.rs`), so the mention drops out with every
//! word it covers and no shorter reading of a part of it (`2 de julio`,
//! `july 31`) takes its place. Equal days and a range that names both
//! months (`del 31 de julio al 2 de agosto`) run forward. A clock after
//! the last day (`july 31 to 2 pm`) is no day pair: the rule stands
//! down, and the day and the clock read apart.

use crate::engine::{Ctx, Grammar, Interned, Kind, Lexed};

use super::term;
use crate::value::Value;

/// The grammar whose clock and duration rules apply after the last number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::lang) enum ClockLang {
    En,
    Es,
    Nl,
}

/// Whether the pair `first`, `last` runs backwards with a clock or duration
/// mark valid for `lang` and the hour `last` right after the match, so the
/// last number is not a day of the month.
pub(in crate::lang) fn backwards_before_clock(c: &Ctx<'_>, first: &Value, last: &Value, lang: ClockLang) -> bool {
    let (Ok(first), Ok(last)) = (u8::try_from(term(first).0), u8::try_from(term(last).0)) else {
        return false;
    };
    first > last && clock_after(c, c.end, last, lang)
}

/// Whether `hour` is accepted with `am` / `pm` (`0..=12`, or `24` which `hm`
/// folds to `0` before `with_meridiem`).
fn meridiem_hour(hour: u8) -> bool {
    hour <= 12 || hour == 24
}

/// Two ASCII minute digits `00..=59` right at lexeme `i`.
fn two_digit_minute(c: &Ctx<'_>, i: usize) -> Option<u8> {
    if i >= c.lexed.len() || !c.lexeme(i).glued || c.lexeme(i).kind != Kind::Numeral {
        return None;
    }
    let raw = c.raw(i);
    (raw.len() == 2 && raw.bytes().all(|b| b.is_ascii_digit()))
        .then(|| raw.parse::<u8>().ok())
        .flatten()
        .filter(|&m| m <= 59)
}

/// Whether `2 a.m.`, `2 a m`, `2p` at `i` forms a meridiem for `lang`.
fn meridiem_after(c: &Ctx<'_>, i: usize, hour: u8, lang: ClockLang) -> bool {
    if lang == ClockLang::Nl || !meridiem_hour(hour) {
        return false;
    }
    let n = c.lexed.len();
    let word = c.word(i);
    if matches!(word, "am" | "pm") {
        return true;
    }
    if matches!(word, "a" | "p") {
        if lang == ClockLang::En && c.lexeme(i).glued {
            return true;
        }
        return i + 1 < n
            && (c.word(i + 1) == "m"
                || c.lexeme(i + 1).glued && c.punct(i + 1) == Some('.') && i + 2 < n && c.word(i + 2) == "m");
    }
    false
}

/// Whether `2 o'clock`, `2 o clock`, `2 o ' clock`, `2 oclock` follows in English.
fn oclock_after(c: &Ctx<'_>, i: usize, hour: u8) -> bool {
    if hour > 24 {
        return false;
    }
    let n = c.lexed.len();
    let word = c.word(i);
    if word == "oclock" {
        return true;
    }
    word == "o"
        && ((i + 1 < n && c.word(i + 1) == "clock")
            || (i + 2 < n && matches!(c.word(i + 1), "'" | "\u{2019}") && c.word(i + 2) == "clock"))
}

/// A clock or duration mark at lexeme `i`, right after a day-sized number:
/// validated against the grammar rules of `lang` so invalid hours (`25 pm`,
/// `13 pm`, `2:75`, `2:5`, `25:00`, `25 o'clock`), foreign marks (`july 31 to
/// 2 uur`), and sentence punctuation (`july 31 to 2.`) never stand the pair down.
fn clock_after(c: &Ctx<'_>, i: usize, hour: u8, lang: ClockLang) -> bool {
    if i >= c.lexed.len() {
        return false;
    }
    let glued = c.lexeme(i).glued;
    let word = c.word(i);
    if glued && c.punct(i) == Some(':') {
        return two_digit_minute(c, i + 1)
            .is_some_and(|min| hour <= 24 && (lang != ClockLang::Es || hour != 24 || min == 0));
    }
    if glued && c.punct(i) == Some('.') && lang == ClockLang::Nl {
        return hour <= 23 && two_digit_minute(c, i + 1).is_some();
    }
    if meridiem_after(c, i, hour, lang) {
        return true;
    }
    match lang {
        ClockLang::En => oclock_after(c, i, hour) || word == "hrs" || (word == "h" && glued),
        ClockLang::Es => matches!(word, "hs" | "hrs" | "horas") || (word == "h" && glued),
        ClockLang::Nl => word == "uur" || (word == "u" && glued && hour <= 24),
    }
}

/// One language's words around a day pair.
pub(in crate::lang) struct DayPairWords {
    /// Words or phrases that join two days of a month written first:
    /// `to`, `al`, `tot en met`, `t/m`.
    pub to: &'static [&'static [&'static str]],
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
    /// A day spelled out at a lexeme, and the lexeme after it.
    pub spelled: fn(&Ctx<'_>, usize) -> Option<(u8, usize)>,
}

const DASHES: &[&str] = &["-", "\u{2013}", "~"];

pub(in crate::lang) static ENGLISH: DayPairWords = DayPairWords {
    to: &[&["to"], &["till"], &["til"], &["until"], &["through"], &["thru"]],
    and: &["and"],
    articles: &["the"],
    ordinals: &["st", "nd", "rd", "th"],
    of: &["of", "in"],
    month: "month",
    clock: &["am", "pm", "a", "p", "h", "o"],
    is_month: |w| month_in(&crate::lang::en::ENGLISH_TIMES, crate::lang::en::time::MONTH, w),
    spelled: |_, _| None,
};

pub(in crate::lang) static SPANISH: DayPairWords = DayPairWords {
    to: &[&["al"], &["a"], &["hasta"]],
    and: &["y"],
    articles: &["el"],
    ordinals: &["º", "ª", "o", "ro"],
    of: &["de", "del"],
    month: "mes",
    clock: &["am", "pm", "h", "hs", "hrs", "horas"],
    is_month: |w| month_in(&crate::lang::es::SPANISH_TIMES, crate::lang::es::time::MONTH, w),
    spelled: spanish_day,
};

pub(in crate::lang) static DUTCH: DayPairWords = DayPairWords {
    to: &[&["tot", "en", "met"], &["tot"], &["t", "/", "m"]],
    and: &["en"],
    articles: &["de"],
    ordinals: &["e", "ste", "de"],
    of: &["van"],
    month: "maand",
    clock: &["uur", "u", "h", "am", "pm"],
    is_month: |w| month_in(&crate::lang::nl::DUTCH_TIMES, crate::lang::nl::time::MONTH, w),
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
    let (from, i) = day(ctx, w, first)?;
    let (mut i, and) = join_end(ctx, w, i)?;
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
        _ => return None,
    };
    let end = year_after(ctx, end);
    let pair = Ctx { text: ctx.text, lexed: ctx.lexed, start, end, times: ctx.times };
    (!pair.has_paragraph_break()).then_some((start, end))
}

/// A day of the month written in digits at `i`, with an ordinal suffix
/// glued to it, or spelled out, and the lexeme after it. Not the minutes
/// of a clock or a decimal (`10:31`, `1.31`).
fn day(ctx: &Ctx<'_>, w: &DayPairWords, i: usize) -> Option<(u8, usize)> {
    if i >= ctx.lexed.len() {
        return None;
    }
    if ctx.lexeme(i).kind != Kind::Numeral {
        return (w.spelled)(ctx, i);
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

/// A clock after the last day: `2pm`, `2 pm`, `2:30`, `2.30`.
fn clock_after(ctx: &Ctx<'_>, w: &DayPairWords, i: usize) -> bool {
    i < ctx.lexed.len()
        && (w.clock.contains(&ctx.word(i)) || ctx.lexeme(i).glued && matches!(ctx.punct(i), Some(':' | '.')))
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

/// Calls `found` with the byte span of each inverted day pair in `text`,
/// read with the English, Spanish and Dutch words, so a reader that sees
/// only part of a text (a query's time window, or another language's
/// grammar) can drop what overlaps a pair. `lexed` is kept between calls
/// so its buffers are reused.
pub fn inverted_day_pairs(text: &str, lexed: &mut Lexed, mut found: impl FnMut(usize, usize)) {
    let times = Interned::default();
    let languages: [(&dyn Grammar, &DayPairWords); 3] = [
        (&crate::lang::en::ENGLISH_TIMES, &ENGLISH),
        (&crate::lang::es::SPANISH_TIMES, &SPANISH),
        (&crate::lang::nl::DUTCH_TIMES, &DUTCH),
    ];
    for (grammar, words) in languages {
        lexed.lex_words(text, &grammar.style(), grammar.words());
        let ctx = Ctx { text, lexed, start: 0, end: 0, times: &times };
        for first in 0..lexed.len() {
            if let Some((start, end)) = inverted_at(&ctx, words, first) {
                found(lexed.lexemes[start].start as usize, lexed.lexemes[end - 1].end as usize);
            }
        }
    }
}
