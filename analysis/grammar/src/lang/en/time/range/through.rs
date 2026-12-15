//! `through`, `thru` and `up to`, and Dutch `tot en met`, in a query: an
//! upper bound before a whole period named from the reference.

use crate::engine::{Dim, Grammar, Lexicon};
use crate::lang::en::time::{ENGLISH_TIMES, PART, WEEKDAY};

use super::modifiers::{relate, whole_relative_period};
use super::*;

/// The English query builder for `through`, `thru` and `up to`.
pub(in crate::lang) fn b_through_period(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    through_period(v, c, ENGLISH_TIMES.lexicon(), &[WEEKDAY, PART])
}

/// Before a whole period named from the reference (`through next week`)
/// the cue is an upper bound that takes in the period, as `until` is.
/// Before any other point it reads nothing, and the point reads alone. So
/// does a period that the next words go on naming ([`goes_on`]): the
/// period is then only the start of a longer point. `joining` are the
/// lexicon dims of the words that join a period (a weekday, a part of the
/// day). A bare `to` has no such rule: with no range start before it, it
/// names a goal (`move the meeting to next week`), not a range end.
pub(in crate::lang) fn through_period(v: &[Value], c: &Ctx<'_>, lexicon: &Lexicon, joining: &[Dim]) -> Option<Value> {
    let point = v.last()?;
    if !whole_relative_period(c, point)? {
        return None;
    }
    let TimeValue::Point { point: p, .. } = tval(c, point)? else { return None };
    (!goes_on(c, p.date.is_day(), lexicon, joining)).then(|| relate(c, point, Relation::Until))?
}

/// Whether the words after the match go on naming its period: `of`,
/// `after` or `van` (`the month of october`, `the week after`), a weekday
/// or a part of the day (`next week monday`, `tomorrow morning`), or a
/// number or a clock after a day or after an article and a unit
/// (`tomorrow 3pm`, `tomorrow at noon`, `the week 31`, `het jaar 2008`).
/// A clock after a longer period does not join it (`through next week
/// 3pm`), so that period keeps its bound.
fn goes_on(c: &Ctx<'_>, day: bool, lexicon: &Lexicon, joining: &[Dim]) -> bool {
    let Some(next) = c.after() else { return false };
    let word = c.word(next);
    if matches!(word, "of" | "after" | "van") || lexicon.lookup(word).iter().any(|e| joining.contains(&e.dim)) {
        return true;
    }
    let article = c.end >= 2 && matches!(c.word(c.end - 2), "the" | "de" | "het");
    let clock = c.lexeme(next).kind == Kind::Numeral || matches!(word, "at" | "om" | "noon" | "midnight");
    clock && (day || article)
}

/// The document builder of the rules [`through_period`] reads in a query:
/// the document grammar keeps the Recognizers-Text reading, which has no
/// bound there.
pub(in crate::lang) fn b_query_only(_: &[Value], _: &Ctx<'_>) -> Option<Value> {
    None
}
