//! The day a length from a week, month, quarter or year starts on.

use super::*;

/// The first day of the period `date`, as a day of its own. A month
/// with no year stays a day with no year, so a length from it lands
/// where its first day written out does: `30 minutes starting march`
/// is the next March 1 at 00:00, as `30 minutes starting march 1` is,
/// and `2 weeks starting march` counts in the reference's year, as `2
/// weeks starting march 1` does. A short decade reads as it does
/// alone: `2 weeks starting the 90s` counts from 1990, the last such
/// decade by the reference.
pub(super) fn first_day(date: DateSpec, now: DateTime) -> Option<DateSpec> {
    if let DateSpec::Cal { year: YearRef::Any, month: month @ 1..=12, day: 0, weekday: 0 } = date {
        return Some(DateSpec::Cal { year: YearRef::Any, month, day: 1, weekday: 0 });
    }
    let first = if let DateSpec::Decade { year: YearRef::Short(_) } = date {
        dates(date, now)?.past.span?.0
    } else {
        window_day(date, now)?
    };
    let year = YearRef::Abs(i16::try_from(first.year()).ok()?);
    Some(DateSpec::Cal { year, month: first.month(), day: first.day(), weekday: 0 })
}
