//! A window of days whose length holds a fraction of a day or a week:
//! `next 1.5 days`, `within 2.5 weeks`, `last 1.5 days`. The window opens
//! on the same day as its whole-day form, at that day's 00:00, and lasts
//! the length's exact clock length ([`Duration::exact`]).

use turbo_analysis_layers::{Date, DateTime, TimeGrain, TimeKind};

use super::super::super::duration::Duration;
use super::super::super::timex::Timex;
use super::super::points::shift;
use super::super::{Instant, Moment, Span};
use super::{datetime_timex, has_working_days};

// Relative clock ranges require a duration without a working-day count.
pub(super) fn shift_relative_clock_range(now: DateTime, length: &Duration) -> Option<DateTime> {
    if has_working_days(length) {
        return None;
    }
    shift(now, length)
}

/// The exact length of `length` when it holds a fraction of a day or a
/// week: `Some(Some(36 hours))` for `1.5 days`, `Some(None)` for a length
/// without one, and `None` when the fraction has no exact length (`1.5
/// months`), which refuses the window.
pub(super) fn fraction(length: &Duration) -> Option<Option<Duration>> {
    let exact = length.exact()?;
    Some((exact != *length).then_some(exact))
}

/// The window from 00:00 of `day` for `exact`, or up to it when `back`.
/// The TIMEX keeps the length as written.
pub(super) fn window(
    day: Date,
    written: &Duration,
    exact: &Duration,
    back: bool,
) -> Option<(TimeKind, TimeGrain, Vec<Moment>)> {
    let midnight = DateTime::midnight(day);
    let (a, b) =
        if back { (shift(midnight, &exact.negated())?, midnight) } else { (midnight, shift(midnight, exact)?) };
    let timex = Timex::Range(datetime_timex(a), datetime_timex(b), *written);
    let span = Span::Range(Some(Instant::DateTime(a)), Some(Instant::DateTime(b)));
    let grain = super::super::unit_grain(exact.finest()?);
    Some((
        TimeKind::DateTimeRange,
        grain,
        vec![Moment { timex, span: Some(span), future: true, first: true, whole_end: false }],
    ))
}
