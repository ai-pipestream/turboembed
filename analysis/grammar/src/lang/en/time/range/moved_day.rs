//! A length before or after a day: `more than 2 weeks before today`,
//! `less than 3 hours after today`, `no less than 3 days after today`.

use crate::time::duration::{MILLI, Unit};

use super::bounds::past_cue_hyphen;
use super::*;

fn day_move(c: &Ctx<'_>, v: &[Value]) -> Option<(Point, Duration)> {
    let d = duration_of(c, &v[0])?.for_shift();
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v.last()?)? else { return None };
    if !modifier.is_none() || !point.shift.is_zero() || !point.date.is_day() || point.time != TimeOfDay::None {
        return None;
    }
    Some((point, d))
}

/// `no less than 3 hours after today`, `no-less-than 3 days after today`,
/// `no menos de 3 horas después de hoy`, in every joining the rules admit.
/// The negation shares a line with its comparison word: a `no` on the line
/// before `less than 3 hours after today` leaves the plain window. A
/// fraction of a day or a week is that many hours, as in [`shifted`]: `no
/// less than 1.5 days after today` is from tomorrow at 12:00.
pub(in crate::lang) fn b_no_less_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let less = past_cue_hyphen(c, c.start)?;
    crate::time::comparison::horizontal_gaps(&Ctx { end: less + 1, ..*c }, c.start).then_some(())?;
    past_cue_hyphen(c, less)?;
    let (point, shift) = day_move(c, v)?;
    let point = Point { shift: shift.exact()?, ..point };
    emit(c, TimeValue::Point { point, modifier: Modifier::relation(Relation::Since), clip: false })
}

/// `more than 2 weeks before today`: before the shifted day; `less than
/// 3 days after tomorrow` and `less than 3 days before christmas` are
/// the days between the point and the shifted day, neither included. A
/// length in hours, minutes or seconds runs from the start of the day:
/// `less than 3 hours after today` is today from 00:00 to 03:00. A
/// fraction of a day or a week is that many hours ([`Duration::exact`]):
/// `less than 1.5 days after today` is today from 00:00 to tomorrow at
/// 12:00. A fraction of a month, a year or a working day has no exact
/// length, so the rule refuses it.
pub(super) fn shifted(c: &Ctx<'_>, v: &[Value], more: bool, after: bool) -> Option<Value> {
    let (point, d) = day_move(c, v)?;
    let d = d.exact()?;
    let shift = if after { d } else { d.negated() };
    let moved = Point { shift, ..point };
    if more {
        let relation = if after { Relation::After } else { Relation::Before };
        return emit(c, TimeValue::Point { point: moved, modifier: Modifier::relation(relation), clip: false });
    }
    // A clock after a named day counts from that day's midnight, shown in the length's
    // finest unit. Keep mixed calendar and clock lengths separate from whole-day windows.
    if after && d.parts().iter().all(|(u, _)| u.is_clock()) && d.millis() > 0 && d.millis() % i64::from(MILLI) == 0 {
        let shown = match d.finest() {
            Some(Unit::Minute) => Shown::Minute,
            Some(Unit::Second) => Shown::Second,
            _ => Shown::Hour,
        };
        let midnight = Clock::new(0, 0, 0, shown, Meridiem::Day)?;
        let start = Point { time: TimeOfDay::Clock(midnight), ..point };
        return emit(
            c,
            TimeValue::Range { range: Range::For { start, length: d }, modifier: Modifier::relation(Relation::Before) },
        );
    }
    // Into the past the length runs the other way, so the moved day the
    // window stops short of lands before the point, as `more than` puts it.
    if d.parts().iter().any(|(u, _)| u.is_clock()) && d.millis() != 0 {
        return None;
    }
    // A window counts the whole days between the point and the moved day, neither included.
    let length = if after { d } else { d.negated() };
    emit(c, TimeValue::range(Range::Toward { point, length }))
}

pub(in crate::lang) fn b_more_before(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    shifted(c, v, true, false)
}

pub(in crate::lang) fn b_more_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    shifted(c, v, true, true)
}

pub(in crate::lang) fn b_less_before(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    shifted(c, v, false, false)
}

/// `less than 3 hours after today`, `less-than 3 hours after today`; the
/// word after a hyphen must touch it, as `past_cue_hyphen` enforces, so
/// `less- than` is no cue.
pub(in crate::lang) fn b_less_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    past_cue_hyphen(c, c.start)?;
    shifted(c, v, false, true)
}
