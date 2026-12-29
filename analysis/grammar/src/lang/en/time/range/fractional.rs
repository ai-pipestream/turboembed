//! A range bound moved by a fraction of a day or a week.

use super::bounds::{date_bound, in_start_week, open_day, with_end_year, with_start_year};
use super::*;

/// A bound moved from a day by a fraction of a day or a week that
/// comes to a whole number of hours (`1.5 days after today`), which
/// names no day for a day range but bounds one at the instant it
/// lands on. A fraction with no exact move, one that is no whole
/// number of hours, and a move in clock units bound no range here.
fn fractional_bound(c: &Ctx<'_>, v: &Value) -> Option<Point> {
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v)? else { return None };
    // One pass over the move: no clock unit, and some fraction.
    let (mut clock, mut fraction) = (false, false);
    for &(unit, n) in point.shift.parts() {
        clock |= unit.is_clock();
        fraction |= n % MILLI != 0;
    }
    if modifier.relation != Relation::None
        || modifier.portion != Portion::Whole
        || point.time != TimeOfDay::None
        || !point.date.is_day()
        || open_day(point.date)
        || clock
        || !fraction
    {
        return None;
    }
    let exact = point.shift.exact_move()?;
    let mut seconds = 0i64;
    for &(unit, n) in exact.parts() {
        if n % MILLI != 0 {
            return None;
        }
        seconds = seconds.checked_add(unit.seconds().checked_mul(i64::from(n / MILLI))?)?;
    }
    (seconds % 3_600 == 0).then_some(point)
}

/// Whether a relation word right before the range would take the
/// whole range as its bound (`after Monday to ...`, `antes de
/// mañana a ...`). A fractional range built there collapses to one
/// open bound or to nothing, losing both mentions, so it declines
/// and the modifier keeps its own bound as it does without the
/// fraction. Range openers (`from`, `between`, `entre`, `desde`)
/// are part of the match, so they stand in this head only when
/// their own match declined (`after Monday and from Friday to
/// ...`). The bare range after `from` declines there too, or the
/// query step reads `from` and that range as one open start and
/// drops its end. So does the one after `from the` (`from the start
/// of Friday to ...`).
fn modified_before(c: &Ctx<'_>) -> bool {
    let head = crate::lang::en::time::compose::head_words(c);
    head.last() == Some(&"from")
        || head.ends_with(&["from", "the"])
        || head.iter().any(|w| {
            matches!(
                *w,
                "after"
                    | "since"
                    | "before"
                    | "until"
                    | "till"
                    | "til"
                    | "by"
                    | "prior"
                    | "antes"
                    | "despues"
                    | "desde"
                    | "hasta"
                    | "anterior"
                    | "posterior"
                    | "vanaf"
                    | "sinds"
                    | "voor"
                    | "na"
                    | "tot"
                    | "uiterlijk"
                    | "starting"
                    | "beginning"
            )
        })
}

/// Whether a clock or a part of the day right after the match
/// continues the fractional second bound (`... after today at
/// noon`, `... después de hoy a las 9`, `... na vandaag om 9`).
/// The shorter bound declines there, so the whole clock-qualified
/// move survives on its own instead of stranding an undated clock.
fn clock_continues(c: &Ctx<'_>) -> bool {
    let Some(mut i) = c.after() else { return false };
    if i < c.lexed.len() && c.word(i) == "," {
        i += 1;
    }
    if i >= c.lexed.len() {
        return false;
    }
    let next = |k: usize| (i + k < c.lexed.len()).then(|| c.word(i + k));
    let w = c.word(i);
    matches!(w, "at" | "om" | "noon" | "midnight" | "midday" | "morning" | "afternoon" | "evening" | "night")
        || (w == "a" && matches!(next(1), Some("las" | "la")))
        || (w == "in" && next(1) == Some("the"))
        || w.starts_with(|ch: char| ch.is_ascii_digit())
}

/// Whether the second bound `b` only opens a longer time the chart
/// reads from the same word: a clock or a part of the day in any of
/// the languages (`... después de hoy por la mañana`, `... na vandaag
/// 's ochtends`, `... and today at noon`), the day a bare move counts
/// from (`1,5 días después` in `1,5 días después de hoy a las 9`), a
/// comparison after it (`... after today or later`), or a range of
/// its own (`... and Friday to Sunday`). Binding the shorter bound
/// would cut that reading apart and strand its tail, so the range
/// declines and the longer reading stands whole. A longer date
/// (`July 20, 2027`) is a bound of its own candidate, which has
/// nothing longer. A reading the chart holds only across a paragraph
/// break or a skipped address is no such reading.
fn opens_a_longer_time(c: &Ctx<'_>, b: &Value) -> bool {
    (c.start + 1..c.end).any(|pos| {
        // One walk of the nodes at `pos` collects both facts.
        let (mut bound, mut longer) = (false, false);
        for (_, n) in c.chart.starting_at(pos) {
            bound |= n.end as usize == c.end && n.value == *b;
            if n.end as usize > c.end && tval(c, &n.value).is_some() {
                let span = Ctx { start: pos, end: n.end as usize, ..*c };
                longer |= !span.has_paragraph_break() && !span.has_skipped_address();
            }
            if bound && longer {
                return true;
            }
        }
        bound && longer
    })
}

/// Whether the word the fraction counts from opens a range of its own
/// up to the end of the match: `half day from Monday to Friday` and
/// `2.5 days from July 20 to July 22` are a length and that range, as
/// `36 hours from Monday to Wednesday` is, and as a Spanish length
/// before `después` or `antes` and its range is. With a range opener before
/// the count (`from 1.5 days from today to Friday`) the count is the
/// first bound.
fn counts_from_a_range(c: &Ctx<'_>) -> bool {
    if matches!(c.word(c.start), "from" | "between" | "desde" | "entre" | "vanaf" | "tussen") {
        return false;
    }
    (c.start + 1..c.end).any(|pos| {
        let partir = c.word(pos) == "a" && pos + 1 < c.end && c.word(pos + 1) == "partir";
        (partir || matches!(c.word(pos), "from" | "vanaf" | "van" | "desde" | "despues" | "antes"))
            && c.chart
                .starting_at(pos)
                .any(|(_, n)| n.end as usize == c.end && matches!(tval(c, &n.value), Some(TimeValue::Range { .. })))
    })
}

/// A range between a plain day and a bound moved by a fraction of a
/// day: `between Monday and 1.5 days after today`. The plain bound
/// must name its day on its own, as the resolver requires; `now`
/// names no day, so it never bounds one. Order needs a reference, so
/// an inverted candidate resolves to nothing, its bounds on their own.
pub(super) fn fractional_between(c: &Ctx<'_>, a: &Value, b: &Value) -> Option<Value> {
    // The head and tail checks below matter only when one bound is a
    // fraction move, so they run after that match, not on every pair.
    let plain_day = |v: &Value| {
        let (point, edge) = date_bound(c, v)?;
        (matches!(edge, Edge::Start | Edge::ExplicitStart) && point.shift.is_zero() && point.date.is_day())
            .then_some((point, edge))
    };
    let (mut sp, se, mut ep, ee) = match (fractional_bound(c, a), fractional_bound(c, b)) {
        (None, Some(frac)) => {
            if clock_continues(c) {
                return None;
            }
            let (day, edge) = plain_day(a)?;
            (day, edge, frac, Edge::Start)
        }
        (Some(frac), None) => {
            if counts_from_a_range(c) {
                return None;
            }
            let (day, edge) = plain_day(b)?;
            (frac, Edge::Start, day, edge)
        }
        _ => return None,
    };
    if modified_before(c) || opens_a_longer_time(c, b) {
        return None;
    }
    sp.date = with_end_year(sp.date, ep.date);
    ep.date = with_start_year(ep.date, sp.date);
    ep.date = in_start_week(sp.date, ep.date);
    emit(c, TimeValue::range(Range::Between { start: sp, start_edge: se, end: ep, end_edge: ee }))
}
