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
    let anchored = anchors_length(length);
    let (hours, n) = c.hours();
    let mut out = Vec::new();
    for (k, &h) in hours[..n].iter().enumerate() {
        let start = c.seconds_at(h);
        let (a, b, span) = if anchored {
            let a = at(now.date(), start)?;
            let b = a.plus_seconds(seconds)?;
            (datetime_timex(a), datetime_timex(b), Span::Range(Some(Instant::DateTime(a)), Some(Instant::DateTime(b))))
        } else {
            let end = u32::try_from(i64::from(start).checked_add(seconds)?).ok()?;
            (
                TimexPoint { date: TimexDate::None, time: clock_timex(h, c) },
                TimexPoint { date: TimexDate::None, time: TimexTime::seconds(end) },
                Span::Range(Some(Instant::Time(start)), Some(Instant::Time(end % 86_400))),
            )
        };
        let timex = Timex::Range(a, b, clock_duration(seconds)?);
        out.push(Moment { timex, span: Some(span), future: true, first: k == 0, whole_end: false });
    }
    let kind = if anchored { TimeKind::DateTimeRange } else { TimeKind::TimeRange };
    Some((kind, grain, out))
}

pub(in crate::time::resolve) fn anchors_length(length: &Duration) -> bool {
    length.millis() >= 86_400 * i64::from(MILLI)
}
