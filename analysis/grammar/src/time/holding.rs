//! A query range to an upper period that already holds its start:
//! `from today to this week` (#4210).

use turbo_analysis_layers::{DateTime, Modifier};

use super::resolve::{Instant, Resolution, resolve};
use super::spec::{Edge, Point, Range, TimeOfDay, TimeValue};

/// `from today to this week` as a query reads it. The query takes an upper
/// period in whole (#4191), and this one already holds the start, so the
/// range ends with the period, as `from today to the end of this week`
/// does: the returned value reads the end period at its end. `None` when
/// the end period does not hold the start (`from today to next week`,
/// `from today to last week`), which keep their own reading. The document
/// grammars do not take the end period in whole and never call this.
pub(crate) fn hold_end(value: &TimeValue, now: DateTime) -> Option<TimeValue> {
    let TimeValue::Range { range: Range::Between { start, start_edge, end, end_edge }, modifier } = *value else {
        return None;
    };
    if start_edge != Edge::Start || end_edge != Edge::Start || modifier != Modifier::NONE || end.time != TimeOfDay::None
    {
        return None;
    }
    let s = first_second(&start, now)?.0;
    let (from, to) = first_second(&end, now)?;
    (from < s && s < to?)
        .then_some(TimeValue::Range { range: Range::Between { start, start_edge, end, end_edge: Edge::End }, modifier })
}

/// The first second of a point's preferred reading, and the first second
/// after it when it is a span.
fn first_second(point: &Point, now: DateTime) -> Option<(i64, Option<i64>)> {
    let r = resolve(&TimeValue::Point { point: *point, modifier: Modifier::NONE, clip: false }, now)?;
    match r.alternatives.get(r.preferred)?.value {
        Resolution::Point(i) => Some((i.seconds(), None)),
        Resolution::Range { start: Some(s), end } => Some((s.seconds(), end.map(Instant::seconds))),
        _ => None,
    }
}
