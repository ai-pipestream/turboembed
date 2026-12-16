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

/// Words after a number that make it a clock, in the three languages
/// that share the day-pair builders. A lone letter counts only as part
/// of a clock ([`clock_after`]).
const CLOCK_WORDS: &[&str] = &["am", "pm", "hs", "hrs", "horas", "uur"];

/// Letters that open a meridiem: `2 a.m.`, `2p`, `2 p m`.
const MERIDIEM_LETTERS: &[&str] = &["a", "p"];

/// Letters that are an hour mark only glued to their number: `2h`, `2u`.
const GLUED_HOUR_MARKS: &[&str] = &["h", "u"];

/// Whether the pair `first`, `last` runs backwards with a clock right
/// after the match, so the last number is an hour and not a day.
pub(in crate::lang) fn backwards_before_clock(c: &Ctx<'_>, first: &Value, last: &Value) -> bool {
    term(first).0 > term(last).0 && clock_after(c, c.end)
}

/// A clock mark at lexeme `i`, right after a number: `2pm`, `2 pm`,
/// `2:30`, `2.30`, `2 uur`, `2u`. A lone letter is a clock only as part
/// of one: `a` and `p` glued to the number (`2p`) or before `m` or a
/// glued dot (`2 a.m.`, `2 a m`), `h` and `u` glued to the number, `o`
/// before `clock` (`2 o'clock`), so `july 31 to 2 a meeting` and `juli
/// 31 tot 2 u` keep their day pair. A colon or a dot is a clock only
/// with digits glued after it, so the full stop of `july 31 to 2.` is
/// none.
fn clock_after(c: &Ctx<'_>, i: usize) -> bool {
    let n = c.lexed.len();
    if i >= n {
        return false;
    }
    let glued = |j: usize| j < n && c.lexeme(j).glued;
    let word = c.word(i);
    if MERIDIEM_LETTERS.contains(&word) {
        return glued(i) || i + 1 < n && (c.word(i + 1) == "m" || glued(i + 1) && c.punct(i + 1) == Some('.'));
    }
    if GLUED_HOUR_MARKS.contains(&word) {
        return glued(i);
    }
    if word == "o" {
        return (i + 1..n.min(i + 3)).any(|j| glued(j) && c.word(j) == "clock");
    }
    CLOCK_WORDS.contains(&word)
        || glued(i) && matches!(c.punct(i), Some(':' | '.')) && glued(i + 1) && c.lexeme(i + 1).kind == Kind::Numeral
}
