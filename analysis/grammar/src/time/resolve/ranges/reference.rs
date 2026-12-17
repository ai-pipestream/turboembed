//! Ranges from the reference instant: `from now until 3 min later` is now
//! to a shifted now.

use super::*;

/// `from now until 3 min later`: now to a shifted now.
pub(super) fn now_to_shift(start: &Point, end: &Point, now: DateTime) -> Option<(TimeKind, TimeGrain, Vec<Moment>)> {
    if start.time != TimeOfDay::Now || end.time != TimeOfDay::Now || !start.shift.is_zero() || end.shift.millis() < 0 {
        return None;
    }
    let b = shift(now, &end.shift)?;
    if b < now {
        return None;
    }
    let end_timex = TimexPoint { date: TimexDate::day(b.date()), time: TimexTime::seconds(b.second_of_day()) };
    let timex = Timex::Range(TimexPoint { date: TimexDate::Present, time: TimexTime::None }, end_timex, end.shift);
    let span = Some(Span::Range(Some(Instant::DateTime(now)), Some(Instant::DateTime(b))));
    let grain = super::super::points::grain(end)?;
    Some((TimeKind::DateTimeRange, grain, vec![Moment { timex, span, future: true, first: true, whole_end: false }]))
}
