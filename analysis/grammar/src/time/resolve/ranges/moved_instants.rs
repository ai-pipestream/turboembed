//! A counted move in clock units, or by an exact fraction of a day:
//! `3 to 5 hours from today`, `3 to 5 hours from 5pm`, `3 to 5 hours ago`,
//! `1.5 to 3 days from today`. Both bounds move the same point. A move
//! from a day starts at that day's 00:00, from a clock at the clock, and
//! from `now` at the reference instant. The range runs from where the
//! earlier bound lands to the end of the unit the later bound lands in:
//! the end of that hour, minute or second, or of that day when the later
//! bound moves by whole days. A move in whole days at both ends is a day
//! range ([`super::moved_days`]).

use super::super::super::duration::{MILLI, SECONDS_PER_DAY};
use super::*;

/// The window between two moved instants, or else the day range with
/// one bound moved by a fraction. One call keeps the caller's chain short.
pub(super) fn instant_range(
    start: &Point,
    se: Edge,
    end: &Point,
    ee: Edge,
    now: DateTime,
) -> Option<(TimeKind, TimeGrain, Vec<Moment>)> {
    moved_instant_range(start, end, now).or_else(|| day_instant_range(start, se, end, ee, now))
}

/// The window from `start` to the end of the unit `end` lands in. `None`
/// unless both bounds move one point, each by a nonzero length, and the
/// window is not empty.
fn moved_instant_range(start: &Point, end: &Point, now: DateTime) -> Option<(TimeKind, TimeGrain, Vec<Moment>)> {
    if start.shift.is_zero() || end.shift.is_zero() || start.date != end.date || start.time != end.time {
        return None;
    }
    let grain = super::super::points::grain(start)?.min(super::super::points::grain(end)?);
    if let (DateSpec::None, TimeOfDay::Clock(c)) = (start.date, start.time) {
        return dateless(&c, start, end, grain);
    }
    let (a, _) = landing(start, now)?;
    let (to, to_day) = landing(end, now)?;
    let b = if to_day { DateTime::midnight(to.date().plus_days(1)?) } else { to.plus_seconds(unit_seconds(end)?)? };
    if b <= a {
        return None;
    }
    let length = clock_duration(b.local_seconds() - a.local_seconds())?;
    let timex = Timex::Range(datetime_timex(a), datetime_timex(b), length);
    let span = Some(Span::Range(Some(Instant::DateTime(a)), Some(Instant::DateTime(b))));
    Some((TimeKind::DateTimeRange, grain, vec![Moment { timex, span, future: true, first: true, whole_end: false }]))
}

/// A day range with one bound moved by a fraction of a day or a week
/// that comes to a whole number of hours: `between Monday and 1.5
/// days after today`. The moved bound names no day, so the range
/// runs to the end of the hour it lands in, as the window between two
/// moved instants does. A fraction that is no whole number of hours,
/// and a move in clock units (`36 hours after today`), name no such
/// bound and decline.
fn day_instant_range(
    start: &Point,
    se: Edge,
    end: &Point,
    ee: Edge,
    now: DateTime,
) -> Option<(TimeKind, TimeGrain, Vec<Moment>)> {
    let (frac, day, frac_is_start, landed) = if let Some(landed) = fractional_landing(start, now) {
        (start, end, true, landed)
    } else {
        (end, start, false, fractional_landing(end, now)?)
    };
    if !matches!(if frac_is_start { se } else { ee }, Edge::Start | Edge::ExplicitStart)
        || !matches!(if frac_is_start { ee } else { se }, Edge::Start | Edge::ExplicitStart)
    {
        return None;
    }
    // `now` names no day: flooring it to midnight would move the
    // range before the reference instant, so it bounds no such range.
    if !day.shift.is_zero() || !day.date.is_day() {
        return None;
    }
    let choice = date_choice(day, now)?;
    let mut out = Vec::new();
    for (future, dated) in [(false, &choice.past), (true, &choice.future)] {
        let (day_start, day_end) = dated.span?;
        let (a, b) = if frac_is_start {
            // A day named at its start ends the range there, as a
            // whole-day range to that day does; a plain day bound
            // takes in its whole day.
            (landed, DateTime::midnight(if ee == Edge::ExplicitStart { day_start } else { day_end }))
        } else {
            (DateTime::midnight(day_start), landed.plus_seconds(3_600)?)
        };
        if b <= a {
            continue;
        }
        let length = clock_duration(b.local_seconds() - a.local_seconds())?;
        let timex = Timex::Range(datetime_timex(a), datetime_timex(b), length);
        let span = Some(Span::Range(Some(Instant::DateTime(a)), Some(Instant::DateTime(b))));
        out.push(Moment { timex, span, future, first: true, whole_end: false });
    }
    (!out.is_empty()).then_some((TimeKind::DateTimeRange, super::super::points::grain(frac)?, out))
}

/// Where a bound moved by a fraction of a calendar unit lands, when
/// the move comes to a whole number of hours.
fn fractional_landing(p: &Point, now: DateTime) -> Option<DateTime> {
    if p.shift.is_zero()
        || p.shift.parts().iter().any(|(u, _)| u.is_clock())
        || !p.shift.parts().iter().any(|(_, n)| n % MILLI != 0)
    {
        return None;
    }
    let (t, whole_day) = landing(p, now)?;
    (!whole_day && t.second_of_day() % 3_600 == 0).then_some(t)
}

/// Where a moved point lands, and whether it names a whole day.
fn landing(p: &Point, now: DateTime) -> Option<(DateTime, bool)> {
    let (_, moments) = super::super::points::moments(p, now)?;
    let [moment] = moments.as_slice() else { return None };
    match moment.span? {
        Span::Point(Instant::Date(d)) => Some((DateTime::midnight(d), true)),
        Span::Point(Instant::DateTime(t)) => Some((t, false)),
        _ => None,
    }
}

/// The length of the finest clock unit a bound moves by.
fn unit_seconds(p: &Point) -> Option<i64> {
    let unit = p.shift.finest()?;
    unit.is_clock().then(|| unit.seconds())
}

/// The seconds a move in clock units covers, when they are whole.
fn clock_seconds(shift: &Duration) -> Option<i64> {
    let mut millis = 0i64;
    for &(unit, n) in shift.parts() {
        if !unit.is_clock() {
            return None;
        }
        millis = millis.checked_add(unit.seconds().checked_mul(i64::from(n))?)?;
    }
    (millis % i64::from(MILLI) == 0).then_some(millis / i64::from(MILLI))
}

/// A move from a clock with no date: a time-of-day window for each hour
/// the clock may name, which may cross midnight as `for 3 hours from
/// 10pm` does.
fn dateless(c: &Clock, start: &Point, end: &Point, grain: TimeGrain) -> Option<(TimeKind, TimeGrain, Vec<Moment>)> {
    let (lo, hi) = (clock_seconds(&start.shift)?, clock_seconds(&end.shift)?.checked_add(unit_seconds(end)?)?);
    if hi <= lo {
        return None;
    }
    let length = clock_duration(hi - lo)?;
    let (hours, n) = c.hours();
    let mut out = Vec::new();
    for (k, &h) in hours[..n].iter().enumerate() {
        let base = i64::from(c.seconds_at(h));
        let day = |s: i64| u32::try_from(s.rem_euclid(SECONDS_PER_DAY)).ok();
        let (st, et) = (day(base + lo)?, day(base + hi)?);
        let timex = Timex::Range(
            TimexPoint { date: TimexDate::None, time: TimexTime::seconds(st) },
            TimexPoint { date: TimexDate::None, time: TimexTime::seconds(et) },
            length,
        );
        let span = Some(Span::Range(Some(Instant::Time(st)), Some(Instant::Time(et))));
        out.push(Moment { timex, span, future: true, first: k == 0, whole_end: false });
    }
    Some((TimeKind::TimeRange, grain, out))
}
