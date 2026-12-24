//! A day range followed by a time of day: `monday to friday at 5pm`, `de
//! lunes a viernes a las 5 de la tarde`, `del lunes al viernes por la
//! tarde`. A reading of the range's last day with its time
//! (`viernes a las 5 de la tarde`) is longer than the range, so without
//! this rule it takes the last day and leaves the first day alone. The
//! range keeps both of its days, and the reading keeps only the words
//! after the shared day, as a time of day of its own. A bound before the
//! range that takes in its first day with a time (`after 3pm, july 1 to
//! july 5`) gives that day back the same way and keeps only its time.

use super::clock::TimeOfDay;
use super::spec::{DateSpec, Point, Range, TimeValue, YearRef};

/// What a reading that starts on the last day of a day range, and runs
/// past the range, leaves once the range keeps that day.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum RangeTail {
    /// The two readings are not a day range and a time on its last day.
    Keep,
    /// The reading is the range's own end bound with a time (`hasta el
    /// viernes a las 5`): its cue belongs to the range, so nothing is left.
    Drop,
    /// The time of day the reading states, without its day.
    Rest(TimeValue),
}

/// What a bound reading that starts before a day range and takes in its
/// first day leaves once the range keeps that day.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum RangeHead {
    /// The two readings are not a day range and a bound on its first day.
    Keep,
    /// The bound's time of day, without the range's first day.
    Rest(TimeValue),
}

/// What `reading` leaves after `range`, a range of whole days whose last
/// day `reading` starts on.
pub(crate) fn range_tail(range: TimeValue, reading: TimeValue) -> RangeTail {
    let TimeValue::Range { range: Range::Between { start, end, .. }, modifier } = range else {
        return RangeTail::Keep;
    };
    if !modifier.is_none() || !whole_day(start) || !whole_day(end) {
        return RangeTail::Keep;
    }
    let (rest, modifier) = match reading {
        TimeValue::Point { point, modifier, clip: false } if timed_on(point, end) => {
            (TimeValue::point(Point::time(point.time)), modifier)
        }
        TimeValue::Range { range: Range::Between { start: from, start_edge, end: to, end_edge }, modifier }
            if timed_on(from, end) && timed_on(to, end) =>
        {
            let range =
                Range::Between { start: Point::time(from.time), start_edge, end: Point::time(to.time), end_edge };
            (TimeValue::range(range), modifier)
        }
        _ => return RangeTail::Keep,
    };
    if modifier.is_none() { RangeTail::Rest(rest) } else { RangeTail::Drop }
}

/// What `reading`, a bound whose point is a time on the range's first
/// day, leaves once `range`, a range of whole days, keeps that day. The
/// bound's cue bounds its time, not the range (`after 3pm, july 1 to
/// july 5`), so the rest keeps the modifier where [`range_tail`] drops
/// the range's own end bound.
pub(crate) fn range_head(range: TimeValue, reading: TimeValue) -> RangeHead {
    let TimeValue::Range { range: Range::Between { start, end, .. }, modifier } = range else {
        return RangeHead::Keep;
    };
    if !modifier.is_none() || !whole_day(start) || !whole_day(end) {
        return RangeHead::Keep;
    }
    let rest = match reading {
        TimeValue::Point { point, modifier, clip: false } if !modifier.is_none() && timed_on(point, start) => {
            TimeValue::Point { point: Point::time(point.time), modifier, clip: false }
        }
        TimeValue::Range { range: Range::Between { start: from, start_edge, end: to, end_edge }, modifier }
            if !modifier.is_none() && timed_on(from, start) && timed_on(to, start) =>
        {
            let range =
                Range::Between { start: Point::time(from.time), start_edge, end: Point::time(to.time), end_edge };
            TimeValue::Range { range, modifier }
        }
        _ => return RangeHead::Keep,
    };
    RangeHead::Rest(rest)
}

/// Whether `range` is a range of whole days with no modifier, the only
/// reading that can take its first day back from a bound.
pub(crate) fn is_day_range(range: TimeValue) -> bool {
    let TimeValue::Range { range: Range::Between { start, end, .. }, modifier } = range else {
        return false;
    };
    modifier.is_none() && whole_day(start) && whole_day(end)
}

fn whole_day(point: Point) -> bool {
    point.date.is_day() && point.time == TimeOfDay::None && point.shift.is_zero()
}

/// Whether `point` is a clock or a part of the day on the day `day` names.
fn timed_on(point: Point, day: Point) -> bool {
    same_day(point.date, day.date)
        && point.shift.is_zero()
        && matches!(point.time, TimeOfDay::Clock(_) | TimeOfDay::Part(_))
}

/// Whether a reading that starts on the range's last day names that day.
/// The reading may hold only the weekday word of a last day that the
/// range moves to a week of its own: `friday` in `monday to next friday`,
/// `viernes` in `de lunes a este viernes`.
fn same_day(reading: DateSpec, last: DateSpec) -> bool {
    match (reading, last) {
        (DateSpec::Cal { year: YearRef::Any, month: 0, day: 0, weekday }, DateSpec::WeekdayRel { weekday: w, .. }) => {
            weekday == w
        }
        _ => reading == last,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::time::clock::{Clock, Meridiem, Shown};
    use crate::time::spec::Edge;
    use turbo_analysis_layers::{Modifier, Relation};

    fn weekday(weekday: u8) -> Point {
        Point::date(DateSpec::Cal { year: YearRef::Any, month: 0, day: 0, weekday })
    }

    fn monday_to_friday() -> TimeValue {
        TimeValue::range(Range::Between {
            start: weekday(1),
            start_edge: Edge::Start,
            end: weekday(5),
            end_edge: Edge::End,
        })
    }

    fn five_pm() -> TimeOfDay {
        TimeOfDay::Clock(Clock::new(5, 0, 0, Shown::Hour, Meridiem::Pm).unwrap())
    }

    #[test]
    fn a_time_on_the_last_day_keeps_only_its_time() {
        let friday_at_five = TimeValue::point(Point { time: five_pm(), ..weekday(5) });
        assert_eq!(
            range_tail(monday_to_friday(), friday_at_five),
            RangeTail::Rest(TimeValue::point(Point::time(five_pm())))
        );
    }

    #[test]
    fn a_weekday_read_on_a_next_weekday_end_keeps_only_its_time() {
        let next_friday = Point::date(DateSpec::WeekdayRel { weekday: 5, weeks: 1 });
        let range = TimeValue::range(Range::Between {
            start: weekday(1),
            start_edge: Edge::Start,
            end: next_friday,
            end_edge: Edge::End,
        });
        let friday_at_five = TimeValue::point(Point { time: five_pm(), ..weekday(5) });
        let thursday_at_five = TimeValue::point(Point { time: five_pm(), ..weekday(4) });
        assert_eq!(range_tail(range, friday_at_five), RangeTail::Rest(TimeValue::point(Point::time(five_pm()))));
        assert_eq!(range_tail(range, thursday_at_five), RangeTail::Keep);
    }

    #[test]
    fn an_end_bound_with_a_time_leaves_nothing() {
        let until = TimeValue::Point {
            point: Point { time: five_pm(), ..weekday(5) },
            modifier: Modifier::relation(Relation::Until),
            clip: false,
        };
        assert_eq!(range_tail(monday_to_friday(), until), RangeTail::Drop);
    }

    #[test]
    fn another_day_or_a_bare_day_is_kept() {
        for reading in [
            TimeValue::point(Point { time: five_pm(), ..weekday(4) }),
            TimeValue::point(weekday(5)),
            TimeValue::point(Point::time(five_pm())),
        ] {
            assert_eq!(range_tail(monday_to_friday(), reading), RangeTail::Keep, "{reading:?}");
        }
        let timed_range = TimeValue::range(Range::Between {
            start: Point { time: five_pm(), ..weekday(1) },
            start_edge: Edge::Start,
            end: weekday(5),
            end_edge: Edge::End,
        });
        let friday_at_five = TimeValue::point(Point { time: five_pm(), ..weekday(5) });
        assert_eq!(range_tail(timed_range, friday_at_five), RangeTail::Keep);
    }

    fn after_five_pm(point: Point) -> TimeValue {
        TimeValue::Point { point, modifier: Modifier::relation(Relation::After), clip: false }
    }

    #[test]
    fn a_bound_on_the_first_day_keeps_only_its_time_and_modifier() {
        let monday_at_five = after_five_pm(Point { time: five_pm(), ..weekday(1) });
        assert_eq!(
            range_head(monday_to_friday(), monday_at_five),
            RangeHead::Rest(after_five_pm(Point::time(five_pm())))
        );
    }

    #[test]
    fn a_bound_on_any_other_day_or_an_unbound_time_is_kept() {
        let unbound = TimeValue::point(Point { time: five_pm(), ..weekday(1) });
        assert_eq!(range_head(monday_to_friday(), unbound), RangeHead::Keep);
        for day in [weekday(2), weekday(5)] {
            assert_eq!(range_head(monday_to_friday(), after_five_pm(day)), RangeHead::Keep, "{day:?}");
        }
    }

    #[test]
    fn a_bound_timed_range_on_the_first_day_keeps_only_its_times() {
        let at_five = |day: Point| Point { time: five_pm(), ..day };
        let reading = TimeValue::Range {
            range: Range::Between {
                start: at_five(weekday(1)),
                start_edge: Edge::Start,
                end: at_five(weekday(1)),
                end_edge: Edge::End,
            },
            modifier: Modifier::relation(Relation::After),
        };
        let rest = TimeValue::Range {
            range: Range::Between {
                start: Point::time(five_pm()),
                start_edge: Edge::Start,
                end: Point::time(five_pm()),
                end_edge: Edge::End,
            },
            modifier: Modifier::relation(Relation::After),
        };
        assert_eq!(range_head(monday_to_friday(), reading), RangeHead::Rest(rest));
    }
}
