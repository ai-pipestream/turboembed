//! A day range with a bound moved by whole days, weeks, months or years:
//! `from today to 9 days from today` runs from today to the end of the
//! day nine days on.

use super::*;

/// The readings of a range bound that names a day. A moved day moves each
/// reading of its day, so `from july 1 to 3 days after july 10` pairs the
/// same year on both sides. A clock move, or a move from anything but a
/// day, names no day here.
fn day_choice(p: &Point, now: DateTime) -> Option<Choice> {
    if p.shift.is_zero() {
        return date_choice(p, now);
    }
    if p.time != TimeOfDay::None
        || !p.date.is_day()
        || matches!(p.date, DateSpec::ShiftedWeekday { .. })
        || p.shift.parts().iter().any(|(u, _)| u.is_clock())
    {
        return None;
    }
    let base = dates(p.date, now)?;
    let moved = |d: Dated| -> Option<Dated> {
        let day = plus(d.span?.0, &p.shift)?;
        Some(Dated { timex: DateTimex::Date(TimexDate::day(day)), span: Some((day, day.plus_days(1)?)) })
    };
    Some(Choice { past: moved(base.past)?, future: moved(base.future)? })
}

/// The grain a range bound counts in: a moved day and `now` count days.
fn bound_grain(p: &Point) -> Option<TimeGrain> {
    if !p.shift.is_zero() || p.time == TimeOfDay::Now { Some(TimeGrain::Day) } else { p.date.grain() }
}

/// The days from `start` to `end`, one of which is moved. `None` when a
/// bound names no day or the end comes before the start.
pub(super) fn moved_day_range(
    start: &Point,
    se: Edge,
    end: &Point,
    ee: Edge,
    now: DateTime,
) -> Option<(TimeKind, TimeGrain, Vec<Moment>)> {
    let (cs, ce) = (day_choice(start, now)?, day_choice(end, now)?);
    let (gs, ge) = (bound_grain(start)?, bound_grain(end)?);
    date_range(&cs, se, gs, &ce, ee, ge).map(|ms| (TimeKind::DateRange, gs.min(ge), ms))
}
