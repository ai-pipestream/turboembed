//! Unit tests of `extract.rs`'s private filter bounds.

use turbo_analysis::Span;
use turbo_analysis_layers::{DAY_SECONDS, Modifier, Portion, Relation, TimeGrain, TimeKind, TimeMention};

#[test]
fn filter_bounds_of_a_clock_a_day_and_a_duration() {
    // No English rule is known to make one, but a clock moved by whole
    // days (`2 days after 5pm tomorrow` read as one point) has day grain
    // and is an instant: its bound stays, and `after` leaves it out.
    let at = DAY_SECONDS + 17 * 3_600;
    let m = TimeMention {
        span: Span::new(0, 0),
        kind: TimeKind::DateTimeRange,
        grain: TimeGrain::Day,
        modifier: Modifier { relation: Relation::After, portion: Portion::Whole },
        start: Some(at),
        end: None,
        duration_ms: None,
        ambiguous: false,
        relative: false,
        timex: "",
    };
    assert_eq!(super::filter_bounds(&m), (Some(at), None, false, false));
    let until = TimeMention { modifier: Modifier::relation(Relation::Until), start: None, end: Some(at), ..m };
    assert_eq!(super::filter_bounds(&until), (None, Some(at), true, true));
    let day = TimeMention { kind: TimeKind::DateRange, start: Some(DAY_SECONDS), ..m };
    assert_eq!(super::filter_bounds(&day), (Some(2 * DAY_SECONDS), None, true, false));
    // `after the end of` that day is bound at the end of a period.
    let end = Modifier { relation: Relation::After, portion: Portion::End };
    let end_of_day = TimeMention { modifier: end, start: Some(2 * DAY_SECONDS), ..m };
    assert_eq!(super::filter_bounds(&end_of_day), (Some(2 * DAY_SECONDS), None, true, false));
    // `more than` a duration is strict; `less than` one has no lower bound.
    let more = TimeMention { kind: TimeKind::Duration, modifier: Modifier::relation(Relation::More), start: None, ..m };
    assert_eq!(super::filter_bounds(&more), (None, None, false, false));
    let less = TimeMention { modifier: Modifier::relation(Relation::Less), ..more };
    assert_eq!(super::filter_bounds(&less), (None, None, true, false));
}
