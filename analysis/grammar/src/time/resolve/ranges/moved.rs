//! A length from a start already moved: `less than 3 hours after 2 days
//! ago` runs from 00:00 two days back, `less than 3 days after 2 days
//! ago` over the three days from that day.

use super::*;

/// The moved start's one reading, then `length` on from it: whole days
/// from a day, clock to clock from a time.
pub(super) fn moved_for(
    start: &Point,
    length: &Duration,
    grain: TimeGrain,
    now: DateTime,
) -> Option<(TimeKind, TimeGrain, Vec<Moment>)> {
    let (_, readings) = super::super::points::moments(start, now)?;
    let [reading] = readings.as_slice() else { return None };
    let (kind, timex, span) = match reading.span? {
        Span::Point(Instant::Date(s)) => {
            let e = window_end(s, length)?;
            if e < s {
                return None;
            }
            let timex = Timex::Range(day_timex(s, false), day_timex(e, false), *length);
            (TimeKind::DateRange, timex, Span::Range(Some(Instant::Date(s)), Some(Instant::Date(e))))
        }
        Span::Point(Instant::DateTime(a)) => {
            let b = shift(a, length)?;
            if b < a {
                return None;
            }
            let at = |t: DateTime| TimexPoint {
                date: TimexDate::day(t.date()),
                time: TimexTime::seconds(t.second_of_day()),
            };
            let timex = Timex::Range(at(a), at(b), *length);
            (TimeKind::DateTimeRange, timex, Span::Range(Some(Instant::DateTime(a)), Some(Instant::DateTime(b))))
        }
        _ => return None,
    };
    Some((kind, grain, vec![Moment { timex, span: Some(span), future: true, first: true, whole_end: false }]))
}
