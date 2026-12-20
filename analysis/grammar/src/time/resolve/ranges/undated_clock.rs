//! Clock-only lengths shorter than a day are recurring windows. A
//! length of at least a day must retain its day offset, so anchor it to
//! the reference date rather than wrapping its end around the clock.

use super::*;

pub(super) fn for_length(
    c: &Clock,
    length: &Duration,
    grain: TimeGrain,
    now: DateTime,
) -> Option<(TimeKind, TimeGrain, Vec<Moment>)> {
    if has_working_days(length) {
        return None;
    }
    let seconds = whole_seconds(length.millis())?;
    if anchors_length(length) {
        // Use the same calendar shift and TIMEX duration as an explicit
        // "today". Months and years have no fixed length in seconds.
        let date = DateSpec::Rel { grain: TimeGrain::Day, n: 0 };
        let start = Point { date, ..Point::time(TimeOfDay::Clock(*c)) };
        // A calendar shift accepts only whole weeks. Convert a week
        // fraction and any accompanying fixed units to an exact clock
        // length before applying the shift.
        if length.parts().iter().any(|&(unit, n)| unit == Unit::Week && n % MILLI != 0) {
            return super::for_length(&start, &length.exact_move()?, now);
        }
        return super::for_length(&start, length, now);
    }
    let (hours, n) = c.hours();
    let mut out = Vec::new();
    for (k, &h) in hours[..n].iter().enumerate() {
        let start = c.seconds_at(h);
        let end = u32::try_from(i64::from(start).checked_add(seconds)?).ok()?;
        let timex = Timex::Range(
            TimexPoint { date: TimexDate::None, time: clock_timex(h, c) },
            TimexPoint { date: TimexDate::None, time: TimexTime::seconds(end) },
            clock_duration(seconds)?,
        );
        let span = Span::Range(Some(Instant::Time(start)), Some(Instant::Time(end % 86_400)));
        out.push(Moment { timex, span: Some(span), future: true, first: k == 0, whole_end: false });
    }
    Some((TimeKind::TimeRange, grain, out))
}

pub(in crate::time::resolve) fn anchors_length(length: &Duration) -> bool {
    length.millis() >= 86_400 * i64::from(MILLI)
}
