//! A length before or after a day: `more than 2 weeks before today`,
//! `less than 3 hours after today`, `no less than 3 days after today`.

use crate::lang::en::time::compose::head_words;
use crate::lang::en::time::emit_point;
use crate::time::duration::Unit;

use super::modifiers::{length_start, part_of_day_follows, past_cue_hyphen};
use super::*;

/// The words that join the two ends of an English range.
pub(in crate::lang) const TO_WORDS: &[&str] = &["to", "-", "\u{2013}", "~", "till", "til", "until", "through", "thru"];

/// A point moved after or before another, which may be a day already
/// moved or a clock, as `moved_point` moves it: `3 hours after today` is
/// 03:00 today, `3 days after 2 days ago` is tomorrow, `3 hours after
/// 5pm` is 20:00.
///
/// `more than`, `less than`, Spanish `más de`, `menos de` and Dutch `meer
/// dan`, `minder dan` (`langer`, `korter`) compare the length and reach
/// such a point through their own rules, so right after
/// one of them only the move the bound rules always read is built here: a
/// whole-day move from a day or a move from a dated clock. Where those
/// rules build nothing (`less than 3 days and 2 hours before christmas`,
/// `less- than 3 hours after today`) the length keeps its comparison and
/// the point its bound.
///
/// The same holds before one of the range connectors `to`: in `3 hours
/// after 5pm to 7pm` the point starts a range, so the length and the
/// bound on that range stay two readings. A whole-day move from a day
/// starts a range itself (`3 days after christmas to january 5`).
fn moved(c: &Ctx<'_>, d: Duration, base: &Value, to: &[&str]) -> Option<Value> {
    let (point, d) = (plain(c, base)?, d.for_shift());
    let clock = d.parts().iter().any(|(unit, _)| unit.is_clock());
    let plain_move = point.shift.is_zero() && point.date != DateSpec::None && !(clock && point.time == TimeOfDay::None);
    let compared = matches!(
        head_words(c).as_slice(),
        [.., "than"] | [.., "más" | "mas" | "menos", "de"] | [.., "meer" | "langer" | "minder" | "korter", "dan"]
    );
    if !plain_move && (compared || c.after().is_some_and(|i| to.contains(&c.word(i)))) {
        return None;
    }
    // Hours from a day followed by a part of it (`3 hours after tomorrow
    // morning`) do not start at its 00:00: the part belongs to the point.
    if clock && part_of_day_follows(c) {
        return None;
    }
    emit_point(c, moved_point(point, &d)?)
}

/// `N after <point>`, where `to` lists the range connectors of the
/// language of the rule.
pub(in crate::lang) fn moved_after(v: &[Value], c: &Ctx<'_>, to: &[&str]) -> Option<Value> {
    moved(c, duration_of(c, &v[0])?, v.last()?, to)
}

/// `N before <point>`.
pub(in crate::lang) fn moved_before(v: &[Value], c: &Ctx<'_>, to: &[&str]) -> Option<Value> {
    moved(c, duration_of(c, &v[0])?.negated(), v.last()?, to)
}

/// `point` moved by `d`, or `None` when the move has no start. A day,
/// one already moved by whole days (`2 days ago`) included, moves from its
/// 00:00 when `d` counts hours, minutes or seconds, and a part of a day
/// moves by those units from the start of the part (`length_start`); a
/// clock or `now` moves from itself. A clock with no date moves only by
/// clock units: `3 days after 5pm` names no day.
fn moved_point(point: Point, d: &Duration) -> Option<Point> {
    let point = landed(point);
    let clock_length = d.parts().iter().any(|(unit, _)| unit.is_clock());
    let clock_only = d.parts().iter().all(|(unit, _)| unit.is_clock());
    let whole_days = point.shift.parts().iter().all(|(unit, _)| !unit.is_clock());
    let start = match point.time {
        TimeOfDay::None if point.date.is_day() && whole_days => length_start(point, d)?,
        TimeOfDay::Part(_) if whole_days && clock_only => length_start(point, d)?,
        TimeOfDay::None if point.date != DateSpec::None && point.shift.is_zero() && !clock_length => point,
        TimeOfDay::Clock(_) if point.date == DateSpec::None => {
            if !point.shift.is_zero() || !clock_only {
                return None;
            }
            point
        }
        TimeOfDay::Clock(_) | TimeOfDay::Now => point,
        TimeOfDay::None | TimeOfDay::Part(_) => return None,
    };
    // A move from a point not yet moved keeps its written units, zero
    // ones too: `0 days before christmas` still says which way it moves.
    let shift = if point.shift.is_zero() { *d } else { point.shift.then(d)? };
    Some(Point { shift, ..start })
}

/// A day counted from today and moved by whole days or weeks is the day
/// it lands on: `2 days ago` is the day before yesterday. A move from it
/// then starts where a move from that day starts, so `1 month after 1 day
/// ago` is `1 month after yesterday`.
pub(super) fn landed(point: Point) -> Point {
    let DateSpec::Rel { grain: TimeGrain::Day, n } = point.date else { return point };
    if point.time != TimeOfDay::None {
        return point;
    }
    let mut days = i64::from(n);
    for &(unit, milli) in point.shift.parts() {
        let per = match unit {
            Unit::Week => 7,
            Unit::Day => 1,
            _ => return point,
        };
        if milli % MILLI != 0 {
            return point;
        }
        days += per * i64::from(milli / MILLI);
    }
    match i16::try_from(days) {
        Ok(n) => Point { date: DateSpec::Rel { grain: TimeGrain::Day, n }, shift: Duration::ZERO, ..point },
        Err(_) => point,
    }
}

fn day_move(c: &Ctx<'_>, v: &[Value]) -> Option<(Point, Duration)> {
    let d = duration_of(c, &v[0])?.for_shift();
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v.last()?)? else { return None };
    let point = landed(point);
    if !modifier.is_none() || !point.shift.is_zero() || !point.date.is_day() || point.time != TimeOfDay::None {
        return None;
    }
    Some((point, d))
}

/// The same for a clock or a point that is no plain day: the point, the
/// length, and the point moved after or before it as `moved_point` moves
/// it.
fn point_move(c: &Ctx<'_>, v: &[Value], after: bool) -> Option<(Point, Duration, Point)> {
    let d = duration_of(c, &v[0])?.for_shift();
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v.last()?)? else { return None };
    if !modifier.is_none() || (point.time == TimeOfDay::None && !point.date.is_day()) {
        return None;
    }
    let moved = moved_point(point, &if after { d } else { d.negated() })?;
    Some((point, d, moved))
}

/// `no less than 3 hours after today`, `no-less-than 3 days after today`,
/// `no menos de 3 horas después de hoy`, in every joining the rules admit.
/// From a clock the bound starts at the moved clock: `no less than 3
/// hours after 5pm` is 20:00 and later.
pub(in crate::lang) fn b_no_less_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    past_cue_hyphen(c, past_cue_hyphen(c, c.start)?)?;
    let point = match day_move(c, v) {
        Some((point, shift)) => Point { shift, ..point },
        None => point_move(c, v, true)?.2,
    };
    emit(c, TimeValue::Point { point, modifier: Modifier::relation(Relation::Since), clip: false })
}

/// `more than 2 weeks before today`: before the shifted day; `less than
/// 3 days after tomorrow` and `less than 3 days before christmas` are
/// the days between the point and the shifted day, neither included. A
/// length in hours, minutes or seconds runs from the start of the day:
/// `less than 3 hours after today` is today from 00:00 to 03:00.
///
/// A day already moved by whole days (`2 days ago`) is the day it lands
/// on and reads as that day does. A clock moves as `moved_point` moves
/// it: `more than 3 hours after 5pm` is after 20:00, and `less than 3
/// hours after 5pm` is 17:00 to 20:00.
pub(super) fn shifted(c: &Ctx<'_>, v: &[Value], more: bool, after: bool) -> Option<Value> {
    let Some((point, d)) = day_move(c, v) else { return shifted_point(c, v, more, after) };
    let shift = if after { d } else { d.negated() };
    let moved = Point { shift, ..point };
    if more {
        let relation = if after { Relation::After } else { Relation::Before };
        return emit(c, TimeValue::Point { point: moved, modifier: Modifier::relation(relation), clip: false });
    }
    // A clock after a named day counts from that day's midnight, shown in the length's
    // finest unit. Keep mixed calendar and clock lengths separate from whole-day windows.
    if after && d.parts().iter().all(|(u, _)| u.is_clock()) && d.millis() > 0 && d.millis() % 1000 == 0 {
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

fn shifted_point(c: &Ctx<'_>, v: &[Value], more: bool, after: bool) -> Option<Value> {
    let (point, d, moved) = point_move(c, v, after)?;
    if more {
        let relation = if after { Relation::After } else { Relation::Before };
        return emit(c, TimeValue::Point { point: moved, modifier: Modifier::relation(relation), clip: false });
    }
    // Whole days from a day read as the window of days between the two,
    // which only a day counted from today or named has.
    if !after || (point.time == TimeOfDay::None && !d.parts().iter().any(|(u, _)| u.is_clock())) {
        return None;
    }
    // As from a plain day, the span is a window before its end, so a
    // negation before it (`no less than 3 hours from 5pm`) flips to the
    // moved point and later.
    let range = Range::For { start: length_start(point, &d)?, length: d };
    emit(c, TimeValue::Range { range, modifier: Modifier::relation(Relation::Before) })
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
