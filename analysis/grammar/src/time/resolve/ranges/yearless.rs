//! Pair annual date bounds around their shared leap-day occurrence.

use super::*;

fn month_day(d: &Dated) -> Option<(u8, u8)> {
    match d.timex {
        DateTimex::Date(TimexDate::Ymd { year: TimexYear::Any, month: Some(m), day: Some(d) }) => Some((m, d)),
        _ => None,
    }
}

/// Anchor both bounds to each occurrence of February 29. The other
/// endpoint belongs to that year, or the adjacent year for a range
/// crossing December. Independent searches can otherwise pair dates
/// separated by several years. Apply edges after pairing the raw days,
/// so an inclusive February 29 end still belongs to its leap year.
pub(super) fn pairs(cs: &Choice, se: Edge, ce: &Choice, ee: Edge) -> Option<[(Date, Date); 2]> {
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

/// Whether two annual days of one month run backwards: `july 31 to 2`,
/// `del 31 al 2 de julio`. The month does not say which of the two days
/// belongs to a neighbouring month, so the pair names no days and has
/// no span; without this the end would roll to the next year's month.
/// A pair that starts on February 29 is not one: the leap day pairs
/// with the days up to the next year's February ([`pairs`]).
pub(super) fn backwards_in_month(cs: &Choice, ce: &Choice) -> bool {
    let (Some((sm, sd)), Some((em, ed))) = (month_day(&cs.past), month_day(&ce.past)) else { return false };
    sm == em && ed < sd && (sm, sd) != (2, 29)
}
