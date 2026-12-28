//! Pair the two ends of a range whose start names no year.

use super::*;

fn month_day(d: &Dated) -> Option<(u8, u8)> {
    match d.timex {
        DateTimex::Date(TimexDate::Ymd { year: TimexYear::Any, month: Some(m), day: Some(d) }) => Some((m, d)),
        _ => None,
    }
}

/// The past and future pairings of two ends that cannot be read apart.
pub(super) fn pairs(
    cs: &Choice,
    se: Edge,
    gs: TimeGrain,
    ce: &Choice,
    ee: Edge,
    ge: TimeGrain,
) -> Option<[(Date, Date); 2]> {
    leap_day_pairs(cs, se, ce, ee).or_else(|| weekday_end(cs, se, gs, ce, ee, ge))
}

/// Anchor both bounds to each occurrence of February 29. The other
/// endpoint belongs to that year, or the adjacent year for a range
/// crossing December. Independent searches can otherwise pair dates
/// separated by several years. Apply edges after pairing the raw days,
/// so an inclusive February 29 end still belongs to its leap year.
fn leap_day_pairs(cs: &Choice, se: Edge, ce: &Choice, ee: Edge) -> Option<[(Date, Date); 2]> {
    let (sm, em) = (month_day(&cs.past)?, month_day(&ce.past)?);
    if sm != (2, 29) && em != (2, 29) {
        return None;
    }
    let anchor = if sm == (2, 29) { cs } else { ce };
    let pair = |d: &Dated| {
        let anchor_year = d.span?.0.year();
        let crosses_year = i32::from(em < sm);
        let sy = if sm == (2, 29) { anchor_year } else { anchor_year.checked_sub(crosses_year)? };
        let ey = sy.checked_add(crosses_year)?;
        let (s, e) = (Date::new(sy, sm.0, sm.1)?, Date::new(ey, em.0, em.1)?);
        Some((edge_of((s, s.plus_days(1)?), se, TimeGrain::Day)?, edge_of((e, e.plus_days(1)?), ee, TimeGrain::Day)?))
    };
    Some([pair(&anchor.past)?, pair(&anchor.future)?])
}

/// A day with no year before a bare weekday (`from July 20 until Friday`).
/// The weekday is within a week of the reference, so the start is the
/// reading nearer to it. A start still to come ends on that weekday in
/// its own week, or in the next one when the weekday falls before it;
/// pairing last year's start with this week's weekday would span a year.
/// A start already past keeps the independent readings: `from July 1
/// until Friday`, said in the middle of July, runs to the coming Friday.
fn weekday_end(
    cs: &Choice,
    se: Edge,
    gs: TimeGrain,
    ce: &Choice,
    ee: Edge,
    ge: TimeGrain,
) -> Option<[(Date, Date); 2]> {
    month_day(&cs.past)?;
    let DateTimex::Date(TimexDate::Weekday(wd)) = ce.past.timex else { return None };
    if !(1..=7).contains(&wd) {
        return None;
    }
    let (past, coming, near) = (cs.past.span?.0, cs.future.span?.0, ce.future.span?.0);
    if coming < near || coming.epoch_day() - near.epoch_day() >= near.epoch_day() - past.epoch_day() {
        return None;
    }
    let start = edge_of(cs.future.span?, se, gs)?;
    let in_week = weekday_of_week(start, wd)?;
    let day = if in_week < start { in_week.plus_days(7)? } else { in_week };
    let pair = (start, edge_of((day, day.plus_days(1)?), ee, ge)?);
    Some([pair, pair])
}

/// The reference day closes the range, so a start with no year is its
/// last one up to that day and takes that year: `November to date` in
/// July is last November, `March to date` this March.
pub(super) fn last_before_today(start: &Point, end: &Point, now: DateTime) -> Point {
    let today = now.date();
    match (start.date, end.date) {
        (DateSpec::Cal { year: YearRef::Any, month: month @ 1.., day, weekday }, DateSpec::CurrentDate) => {
            let back = (month, day) > (today.month(), today.day());
            Point { date: DateSpec::Cal { year: YearRef::Rel(-i16::from(back)), month, day, weekday }, ..*start }
        }
        _ => *start,
    }
}
