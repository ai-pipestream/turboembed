//! A counted length moved from a point: `3 to 5 days from today`, `3 to 5
//! days ago`.

use super::*;

/// `3 to 5 days from today`, `3 to 5 days before today`, `de 3 a 5 días
/// después de hoy`: the window from where the nearer count moves the point
/// to the end of where the farther one does, or the mirror window for a
/// move back (`before`, `antes de`). Each count is in the one unit. A
/// reversed pair (`5 to 3 days`) reads as the ordered one. A fraction
/// moves by its exact length ([`Duration::exact`]: `1.5 days` is 36
/// hours), and one with no fixed length (`1.5 months`) names no range. A
/// day moves by any unit, a move in clock units from it starting at its
/// 00:00, or from now when the day is today (`3 to 5 hours from today`);
/// a clock moves by clock units only. Yearless named dates take their
/// own upcoming occurrence, as the single move reads them.
pub(in crate::lang) fn counted_move(
    c: &Ctx<'_>,
    lower: &Value,
    upper: &Value,
    unit: &Value,
    point: &Value,
    back: bool,
) -> Option<Value> {
    let point = plain(c, point)?;
    let day = point.time == TimeOfDay::None && point.date.is_day();
    if !point.shift.is_zero() || !(day || matches!(point.time, TimeOfDay::Clock(_) | TimeOfDay::Now)) {
        return None;
    }
    // Clock units from a day followed by a part of it (`3 to 5 hours from
    // tomorrow morning`) do not start at its 00:00, as one such move does
    // not (`3 hours after tomorrow morning`).
    if day && unit_of(unit)?.0.is_clock() && super::modifiers::part_of_day_follows(c) {
        return None;
    }
    counted(c, lower, upper, unit, point, back)
}

/// `3 to 5 days ago`, `hace de 3 a 5 días`: a counted move back from
/// today, or from now in clock units, as `5 days ago` and `5 hours ago`
/// move.
pub(in crate::lang) fn counted_ago(c: &Ctx<'_>, lower: &Value, upper: &Value, unit: &Value) -> Option<Value> {
    let clock = unit_of(unit)?.0.is_clock();
    let point = if clock {
        Point { time: TimeOfDay::Now, ..Point::default() }
    } else {
        Point::date(DateSpec::Rel { grain: TimeGrain::Day, n: 0 })
    };
    counted(c, lower, upper, unit, point, true)
}

fn counted(c: &Ctx<'_>, lower: &Value, upper: &Value, unit: &Value, point: Point, back: bool) -> Option<Value> {
    let ((a, a_flags), (b, b_flags)) = (term(lower), term(upper));
    if a_flags != 0 || b_flags != 0 {
        return None;
    }
    let clock_unit = unit_of(unit)?.0.is_clock();
    if point.time != TimeOfDay::None && !clock_unit {
        return None;
    }
    let (near, far) = (length(a.min(b), unit)?.exact()?, length(a.max(b), unit)?.exact()?);
    let (start, end) = if back { (far.negated(), near.negated()) } else { (near, far) };
    // A count in clock units moves as one such move does (`moved_point`),
    // from now when the day is today. A count in days stays a move in
    // days even when its fraction comes to hours (`1.5 to 3 days`).
    let at =
        |shift: Duration| if clock_unit { super::moved_point(point, &shift) } else { Some(Point { shift, ..point }) };
    let (start, end) = (at(start)?, at(end)?);
    emit(c, TimeValue::range(Range::Between { start, start_edge: Edge::Start, end, end_edge: Edge::Start }))
}
