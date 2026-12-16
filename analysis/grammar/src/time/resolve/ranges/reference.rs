//! Ranges from the reference instant: `from now until 3 min later` is now
//! to a shifted now, and `less than 3 hours after today` starts at
//! today's 00:00.

use super::*;

/// `from now until 3 min later`: now to a shifted now. `less than 3
/// hours after today` starts at today's 00:00 instead.
pub(super) fn now_to_shift(start: &Point, end: &Point, now: DateTime) -> Option<(TimeKind, TimeGrain, Vec<Moment>)> {
    if end.time != TimeOfDay::Now || end.shift.millis() < 0 {
        return None;
    }
    let b = shift(now, &end.shift)?;
    let today = Point::date(DateSpec::Rel { grain: TimeGrain::Day, n: 0 });
    let (a, start_timex, length) = if start.time == TimeOfDay::Now && start.shift.is_zero() {
        (now, TimexPoint { date: TimexDate::Present, time: TimexTime::None }, end.shift)
    } else if *start == today {
        let a = DateTime::midnight(now.date());
        let shown = match end.shift.finest() {
            Some(Unit::Minute) => Shown::Minute,
            Some(Unit::Second) => Shown::Second,
            _ => Shown::Hour,
        };
        let time = TimexTime::Clock { hour: 0, minute: 0, second: 0, shown };
        let midnight = TimexPoint { date: TimexDate::day(a.date()), time };
        (a, midnight, clock_duration(b.local_seconds() - a.local_seconds())?)
    } else {
        return None;
    };
    (b >= a).then_some(())?;
    let timex = Timex::Range(start_timex, datetime_timex(b), length);
    let span = Some(Span::Range(Some(Instant::DateTime(a)), Some(Instant::DateTime(b))));
    let grain = super::super::points::grain(end)?;
    Some((TimeKind::DateTimeRange, grain, vec![Moment { timex, span, future: true, first: true, whole_end: false }]))
}
