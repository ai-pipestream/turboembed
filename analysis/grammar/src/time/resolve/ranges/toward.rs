//! The days strictly between a day and that day moved by a calendar
//! length: `less than 3 days after christmas`.

use super::*;

/// The window from the day after the earlier of the two days up to, and
/// not including, the later one. The point's day is the one a window from
/// it opens on ([`window_day`]), and the moved day is that day plus
/// `length`, as the moved point reads it. A length that leaves no day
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
    let day = window_day(point.date, now)?;
    let moved = plus(day, length)?;
    let (s, e) = if moved > day { (day.plus_days(1)?, moved) } else { (moved.plus_days(1)?, day) };
    if e <= s {
        return None;
    }
    let timex = Timex::Range(day_timex(s, false), day_timex(e, false), date_duration(s, e, Unit::Day)?);
    let span = Some(Span::Range(Some(Instant::Date(s)), Some(Instant::Date(e))));
    Some((TimeKind::DateRange, TimeGrain::Day, vec![Moment { timex, span, future: true, first: true }]))
}
