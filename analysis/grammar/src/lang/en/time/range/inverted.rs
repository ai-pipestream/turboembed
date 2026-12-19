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

use crate::engine::{Ctx, Kind};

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
