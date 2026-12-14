//! The days strictly between a day and that day moved by a calendar
//! length: `less than 3 days after christmas`.

use super::*;

/// The window from the day after the earlier of the two days up to, and
/// not including, the later one. Both days come from the occurrence of
/// the point that a move starts from, its next one (`may 20` seen from
/// July is May 20 of next year), so the window meets `more than` and
/// `no less than` on the same moved day. A length that leaves no day
/// between the two (`less than 1 day after christmas`) has no reading, and
/// so has a clock length, which moves to no day.
pub(super) fn resolve(point: &Point, length: &Duration, now: DateTime) -> Option<(TimeKind, TimeGrain, Vec<Moment>)> {
    if !point.shift.is_zero()
        || point.time != TimeOfDay::None
        || !point.date.is_day()
        || length.parts().iter().any(|(u, _)| u.is_clock())
    {
        return None;
    }
    let (_, readings) = super::super::points::moments(point, now)?;
    let day = match readings.iter().rev().find(|m| m.future)?.span? {
        Span::Point(Instant::Date(d)) | Span::Range(Some(Instant::Date(d)), _) => d,
        _ => return None,
    };
    let moved = plus(day, length)?;
    let (s, e) = if moved > day { (day.plus_days(1)?, moved) } else { (moved.plus_days(1)?, day) };
    if e <= s {
        return None;
    }
    let timex = Timex::Range(day_timex(s, false), day_timex(e, false), date_duration(s, e, Unit::Day)?);
    let span = Some(Span::Range(Some(Instant::Date(s)), Some(Instant::Date(e))));
    Some((TimeKind::DateRange, TimeGrain::Day, vec![Moment { timex, span, future: true, first: true }]))
}
