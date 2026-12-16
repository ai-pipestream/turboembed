//! A length from the reference instant: `2 hours starting now`.

use super::*;

/// The range `length` covers from `now`. The instant has no grain of
/// its own: the range reports its length's finest unit, as `next 3
/// days` does.
pub(super) fn for_length(length: &Duration, now: DateTime) -> Option<(TimeKind, TimeGrain, Vec<Moment>)> {
    let grain = super::super::unit_grain(length.finest()?);
    let end = shift_relative_clock_range(now, length)?;
    if end < now {
        return None;
    }
    let start = TimexPoint { date: TimexDate::Present, time: TimexTime::None };
    let timex = Timex::Range(start, datetime_timex(end), *length);
    let span = Some(Span::Range(Some(Instant::DateTime(now)), Some(Instant::DateTime(end))));
    Some((TimeKind::DateTimeRange, grain, vec![Moment { timex, span, future: true, first: true, whole_end: false }]))
}
