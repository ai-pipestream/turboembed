//! Points: dates, times of day and both, moved by a duration, with their
//! modifiers (`before 2018`, `end of the month`, `around 1pm`).

use turbo_analysis_layers::{Date, DateTime, Modifier, Portion, Relation, TimeGrain, TimeKind};

use super::super::duration::{Duration, MILLI, SECONDS_PER_DAY, Unit};
use super::super::spec::{DateSpec, Holiday, Point, Shown, TimeOfDay, YearRef};
use super::super::timex::{Timex, TimexDate, TimexPoint, TimexTime, TimexYear};
use super::dates::{DateTimex, Dated, dates, plus};
use super::{Instant, Moment, Resolved, Span, finish};

/// The grain of a point. A shift by a fraction of a day or a week moves
/// by its exact clock length, so its grain is that length's finest unit.
/// A shift by a fraction of a second lands inside a second, and bounds
/// are whole seconds, so its grain is the second.
pub(super) fn grain(p: &Point) -> Option<TimeGrain> {
    let (whole, rest) = p.shift.subsecond()?;
    if rest != 0 {
        return Some(TimeGrain::Second);
    }
    let by = whole.exact_move()?;
    if !by.is_zero() && (!matches!(p.time, TimeOfDay::Clock(_)) || by.parts().iter().any(|(u, _)| u.is_clock())) {
        return by.finest().map(super::unit_grain);
    }
    match p.time {
        TimeOfDay::Clock(c) => Some(match c.shown {
            Shown::Hour => TimeGrain::Hour,
            Shown::Minute => TimeGrain::Minute,
            Shown::Second => TimeGrain::Second,
        }),
        TimeOfDay::Part(_) => Some(TimeGrain::PartOfDay),
        TimeOfDay::Now => Some(TimeGrain::Second),
        TimeOfDay::None => p.date.grain(),
    }
}

pub(super) fn point_timex(date: TimexDate, time: TimexTime) -> Timex {
    Timex::Point(TimexPoint { date, time })
}

/// `d` at `seconds` after its midnight, which may be a day or more on.
pub(super) fn at(d: Date, seconds: u32) -> Option<DateTime> {
    DateTime::midnight(d).plus_seconds(i64::from(seconds))
}

/// `t` moved by `length`, calendar units first. Bounds are whole
/// seconds, so a clock length that comes to no whole number of seconds
/// (`1.5 seconds`) is refused rather than truncated: a range keeps
/// whole-second ends. A point is moved by [`Duration::subsecond`]'s whole part
/// instead, and reads the whole second that holds it. The clock parts are
/// summed before that check: `1.01 minutes and 1.4 seconds` is 62
/// seconds, though neither part is whole on its own. A length that does
/// not move an instant exactly ([`Duration::exact_move`]: a fraction of
/// a month, or a fraction of a day beside a part with no fixed length,
/// as in `1 month and 1.5 days`) is refused too, so a length from a
/// clock start is refused exactly as the same move of a point is.
pub(super) fn shift(t: DateTime, length: &Duration) -> Option<DateTime> {
    length.exact_move()?;
    let mut out = t;
    let mut clock_millis = 0i64;
    for &(unit, milli) in length.parts() {
        // A clock move can include a fractional day. Its fraction has
        // an exact length in seconds, unlike a fraction of a month.
        if unit.is_clock() || (unit == Unit::Day && milli % MILLI != 0) {
            clock_millis = clock_millis.checked_add(unit.seconds().checked_mul(i64::from(milli))?)?;
        } else {
            let d = plus(out.date(), &Duration::of(unit, milli))?;
            out = DateTime::at(d, out.second_of_day())?;
        }
    }
    out.plus_seconds(whole_seconds(clock_millis)?)
}

/// `millis` in whole seconds, or `None` when it holds a fraction of one.
pub(super) fn whole_seconds(millis: i64) -> Option<i64> {
    (millis % 1000 == 0).then_some(millis / 1000)
}

/// A reading whose end, if any, is a plain end.
pub(super) fn moment(timex: Timex, span: Option<Span>, future: bool, first: bool) -> Moment {
    Moment { timex, span, future, first, whole_end: false }
}

/// The readings of a point and its kind, before any modifier.
pub(super) fn moments(p: &Point, now: DateTime) -> Option<(TimeKind, Vec<Moment>)> {
    let mut out = Vec::new();
    let kind = match (p.date, p.time) {
        (DateSpec::None, TimeOfDay::None) => return None,
        (_, TimeOfDay::Now) => {
            let span = Some(Span::Point(Instant::DateTime(now)));
            out.push(moment(point_timex(TimexDate::Present, TimexTime::None), span, true, true));
            TimeKind::DateTime
        }
        (DateSpec::None, TimeOfDay::Clock(c)) => {
            let (hours, n) = c.hours();
            for (k, &h) in hours[..n].iter().enumerate() {
                let time = TimexTime::Clock { hour: h, minute: c.minute, second: c.second, shown: c.shown };
                let span = Some(Span::Point(Instant::Time(c.seconds_at(h))));
                out.push(moment(point_timex(TimexDate::None, time), span, true, k == 0));
            }
            TimeKind::Time
        }
        (DateSpec::None, TimeOfDay::Part(part)) => {
            let (s, e) = part.seconds();
            let span = Some(Span::Range(Some(Instant::Time(s)), Some(Instant::Time(e))));
            out.push(moment(point_timex(TimexDate::None, TimexTime::Part(part)), span, true, true));
            TimeKind::TimeRange
        }
        (date, time) => {
            let day = date.is_day();
            for (future, d) in dates(date, now)?.readings() {
                push_dated(&mut out, d, time, day, future)?;
            }
            match time {
                TimeOfDay::None if day => TimeKind::Date,
                TimeOfDay::None => TimeKind::DateRange,
                TimeOfDay::Clock(_) => TimeKind::DateTime,
                _ => TimeKind::DateTimeRange,
            }
        }
    };
    if p.shift.is_zero() {
        return Some((kind, out));
    }
    if kind == TimeKind::Time {
        return Some((kind, moved_times(&out, &p.shift)?));
    }
    // A fraction of a day or a week moves by that many hours, from the
    // day's 00:00 (`1.5 days after today` is 12:00 tomorrow); a fraction
    // with no fixed length (`1.5 months`) or beside one (`1 month and 1.5
    // days`) is refused. A fraction of a second moves last.
    let (whole, rest) = p.shift.subsecond()?;
    let by = whole.exact_move()?;
    // A shift moves the future reading: `2 weeks from January 15`. A bare
    // hour has two readings on that day (`today at 9`), and the move starts
    // from the first, the one the point reads as on its own.
    let base = *out.iter().rev().find(|m| m.future && m.first)?;
    let clock = rest != 0 || by.parts().iter().any(|(u, _)| u.is_clock());
    // A period moves from its start: `in two years since 2011`.
    let from = match base.span? {
        Span::Point(i) | Span::Range(Some(i), _) => i,
        Span::Range(None, _) => return None,
    };
    let moved = match from {
        Instant::Date(d) if !clock => {
            let mut d = plus(d, &by)?;
            if let DateSpec::ShiftedWeekday { weekday: wd, .. } = p.date {
                d = if by.parts().iter().any(|(u, _)| matches!(u, Unit::Year | Unit::Month)) {
                    d.plus_days((i64::from(wd) - i64::from(d.day_of_week())).rem_euclid(7))?
                } else {
                    let sun = d.plus_days(-(i64::from(d.day_of_week()) % 7))?;
                    sun.plus_days(i64::from(wd % 7))?
                };
            }
            // An adjacent day of a fixed holiday keeps the holiday's open
            // year. The selected instant still follows the holiday occurrence.
            let date = match p.date {
                DateSpec::Holiday { holiday: Holiday::Fixed { .. }, year: YearRef::Any } if matches!(by.parts(), [(Unit::Day, n)] if n.unsigned_abs() == MILLI as u32) => {
                    TimexDate::Ymd { year: TimexYear::Any, month: Some(d.month()), day: Some(d.day()) }
                }
                _ => TimexDate::day(d),
            };
            let timex = point_timex(date, TimexTime::None);
            return Some((TimeKind::Date, vec![moment(timex, Some(Span::Point(Instant::Date(d))), true, true)]));
        }
        Instant::Date(d) => shift(DateTime::midnight(d), &by)?,
        Instant::DateTime(t) => shift(t, &by)?,
        Instant::Time(_) => return None,
    };
    let moved = moved.plus_seconds(rest.div_euclid(1000))?;
    let millis = moved.second_of_day() * 1000 + rest.rem_euclid(1000) as u32;
    let timex = point_timex(TimexDate::day(moved.date()), TimexTime::millis(millis));
    Some((TimeKind::DateTime, vec![moment(timex, Some(Span::Point(Instant::DateTime(moved))), true, true)]))
}

/// Each reading of a clock with no date moved by clock units, which
/// stays a time of day: `3 hours after 10pm` is 01:00, as `for 3 hours
/// from 10pm` ends at 01:00. A move by a fraction of a second reads the
/// whole second that holds it: `1.5 seconds after 5pm` is 17:00:01.
fn moved_times(readings: &[Moment], length: &Duration) -> Option<Vec<Moment>> {
    if !length.parts().iter().all(|(u, _)| u.is_clock()) {
        return None;
    }
    let by = length.millis();
    let mut out = Vec::with_capacity(readings.len());
    for m in readings {
        let Some(Span::Point(Instant::Time(s))) = m.span else { return None };
        let moved = (i64::from(s) * i64::from(MILLI)).checked_add(by)?.rem_euclid(SECONDS_PER_DAY * i64::from(MILLI));
        let millis = u32::try_from(moved).ok()?;
        let timex = point_timex(TimexDate::None, TimexTime::millis(millis));
        out.push(moment(timex, Some(Span::Point(Instant::Time(millis / 1000))), m.future, m.first));
    }
    Some(out)
}

fn push_dated(out: &mut Vec<Moment>, d: Dated, time: TimeOfDay, day: bool, future: bool) -> Option<()> {
    let date_timex = match d.timex {
        DateTimex::Date(t) => t,
        DateTimex::Range(s, e, l) if time == TimeOfDay::None => {
            let span = d.span.map(|(s, e)| Span::Range(Some(Instant::Date(s)), Some(Instant::Date(e))));
            let point = |date| TimexPoint { date, time: TimexTime::None };
            out.push(moment(Timex::Range(point(s), point(e), l), span, future, true));
            return Some(());
        }
        DateTimex::Range(..) => return None,
    };
    match time {
        TimeOfDay::None => {
            let span = d.span.map(|(s, e)| {
                if day {
                    Span::Point(Instant::Date(s))
                } else {
                    Span::Range(Some(Instant::Date(s)), Some(Instant::Date(e)))
                }
            });
            out.push(moment(point_timex(date_timex, TimexTime::None), span, future, true));
        }
        TimeOfDay::Clock(c) if day => {
            let (hours, n) = c.hours();
            for (k, &h) in hours[..n].iter().enumerate() {
                let time = TimexTime::Clock { hour: h, minute: c.minute, second: c.second, shown: c.shown };
                let span = match d.span {
                    Some((s, _)) => Some(Span::Point(Instant::DateTime(at(s, c.seconds_at(h))?))),
                    None => None,
                };
                out.push(moment(point_timex(date_timex, time), span, future, k == 0));
            }
        }
        TimeOfDay::Part(part) if day => {
            let (ps, pe) = part.seconds();
            let span = match d.span {
                Some((s, _)) => {
                    Some(Span::Range(Some(Instant::DateTime(at(s, ps)?)), Some(Instant::DateTime(at(s, pe)?))))
                }
                None => None,
            };
            out.push(moment(point_timex(date_timex, TimexTime::Part(part)), span, future, true));
        }
        _ => return None,
    }
    Some(())
}

/// Whether the spec counts its year from the reference (`this year`,
/// `end of year`): such a year splits in halves, a named one in thirds.
fn relative_year(spec: DateSpec) -> bool {
    matches!(
        spec,
        DateSpec::Rel { grain: TimeGrain::Year, .. }
            | DateSpec::PeriodOfDay { grain: TimeGrain::Year, .. }
            | DateSpec::Cal { year: YearRef::Rel(_), month: 0, day: 0, .. }
    )
}

fn date_of(i: Instant) -> Option<Date> {
    match i {
        Instant::Date(d) => Some(d),
        Instant::DateTime(t) => Some(t.date()),
        Instant::Time(_) => None,
    }
}

/// An instant `seconds` after `like`'s, of the same kind.
fn moved(like: Instant, seconds: i64) -> Option<Instant> {
    match like {
        Instant::DateTime(t) => t.plus_seconds(seconds).map(Instant::DateTime),
        Instant::Time(s) => u32::try_from(i64::from(s) + seconds).ok().map(Instant::Time),
        Instant::Date(d) => DateTime::midnight(d).plus_seconds(seconds).map(Instant::DateTime),
    }
}

/// The part of the period `s`..`e` a portion picks; with `clip` a portion
/// of the reference's own period stops at the reference.
#[allow(clippy::too_many_arguments)]
fn portion_of(
    s: Instant,
    e: Instant,
    portion: Portion,
    spec: DateSpec,
    grain: TimeGrain,
    clip: bool,
    now: DateTime,
) -> Option<(Instant, Instant)> {
    if grain == TimeGrain::PartOfDay {
        // A part of the day splits in halves.
        let half = (e.seconds() - s.seconds()) / 2;
        return match portion {
            Portion::Start => Some((s, moved(s, half)?)),
            Portion::End => Some((moved(s, half)?, e)),
            _ => None,
        };
    }
    let (ds, de) = (date_of(s)?, date_of(e)?);
    let today = now.date();
    let early = |cut: Date| if clip { cut.min(today) } else { cut };
    let late = |cut: Date| if clip { cut.max(today) } else { cut };
    let (start, end) = match grain {
        TimeGrain::Week => {
            let thursday = ds.plus_days(3)?;
            match portion {
                Portion::Start => (ds, early(thursday)),
                Portion::Mid => (ds.plus_days(1)?, ds.plus_days(4)?),
                Portion::End => (late(thursday), de),
                _ => return None,
            }
        }
        TimeGrain::Month => {
            let at = |d: u8| Date::new(ds.year(), ds.month(), d);
            match portion {
                Portion::Start => (ds, early(at(16)?)),
                Portion::Mid => (at(10)?, at(21)?),
                Portion::End => (late(at(16)?), de),
                _ => return None,
            }
        }
        TimeGrain::Year if relative_year(spec) => {
            let july = Date::new(ds.year(), 7, 1)?;
            match portion {
                Portion::Start => (ds, early(july)),
                Portion::Mid => (Date::new(ds.year(), 5, 1)?, Date::new(ds.year(), 9, 1)?),
                Portion::End => (late(july), de),
                _ => return None,
            }
        }
        // A decade splits by years as a year does by months: `the early
        // eighties` is 1980 to 1983, the middle 1984 to 1986, the late
        // 1987 to 1989.
        TimeGrain::Decade => {
            let at = |n: i32| Date::new(ds.year().checked_add(n)?, 1, 1);
            match portion {
                Portion::Start => (ds, early(at(4)?)),
                Portion::Mid => (at(4)?, at(7)?),
                Portion::End => (late(at(7)?), de),
                _ => return None,
            }
        }
        TimeGrain::Year => {
            let at = |m: u8| Date::new(ds.year(), m, 1);
            match portion {
                Portion::Start => (ds, at(5)?),
                Portion::Mid => (at(5)?, at(9)?),
                Portion::End => (at(9)?, de),
                _ => return None,
            }
        }
        _ => return None,
    };
    (start <= end).then_some((Instant::Date(start), Instant::Date(end)))
}

/// A day's portion as date-times: `early in the day` is its first half,
/// `mid today` 10:00 to 14:00, `later in today` its second half.
fn day_portion(d: Date, portion: Portion) -> Option<(Instant, Instant)> {
    let (a, b) = match portion {
        Portion::Start => (0, 12),
        Portion::Mid => (10, 14),
        Portion::End => (12, 24),
        _ => return None,
    };
    Some((Instant::DateTime(at(d, a * 3600)?), Instant::DateTime(at(d, b * 3600)?)))
}

pub(super) fn range_kind(kind: TimeKind) -> TimeKind {
    match kind {
        TimeKind::Date => TimeKind::DateRange,
        TimeKind::Time => TimeKind::TimeRange,
        TimeKind::DateTime => TimeKind::DateTimeRange,
        k => k,
    }
}

/// The end of the day `t` names, to the second: `end of tomorrow`.
fn end_of_day(m: &mut Moment, d: Date) -> Option<()> {
    let t = DateTime::new(d, 23, 59, 59)?;
    if let Timex::Point(p) = m.timex {
        let time = TimexTime::Clock { hour: 23, minute: 59, second: 59, shown: Shown::Second };
        m.timex = Timex::Point(TimexPoint { time, ..p });
    }
    m.span = Some(Span::Point(Instant::DateTime(t)));
    Some(())
}

/// Applies a modifier to the readings of a point; gives the new kind.
pub(super) fn modify(
    kind: TimeKind,
    moments: &mut [Moment],
    modifier: Modifier,
    clip: bool,
    spec: DateSpec,
    grain: TimeGrain,
    now: DateTime,
) -> Option<TimeKind> {
    if modifier.relation == Relation::Approx || modifier.portion == Portion::Undefined || modifier.is_none() {
        return Some(kind);
    }
    let portion = modifier.portion;
    let mut out = if matches!(portion, Portion::Start | Portion::Mid | Portion::End) && kind == TimeKind::Date {
        if portion == Portion::End && !clip && modifier.relation == Relation::None {
            TimeKind::DateTime
        } else {
            TimeKind::DateTimeRange
        }
    } else {
        kind
    };
    if modifier.relation != Relation::None {
        out = range_kind(out);
    }
    // A strict window clipped at the reference is bounded by instants
    // even when the point it moves is a plain day, as a fractional
    // length's window is.
    if clip && portion == Portion::Whole && kind == TimeKind::Date {
        out = TimeKind::DateTimeRange;
    }
    for m in moments.iter_mut() {
        // A part of a season (`early summer 2026`) has no documented dates:
        // the mention stays unresolved. A season said loosely is still the
        // season (`until around spring 2016`).
        if grain == TimeGrain::Season && !matches!(portion, Portion::Whole | Portion::Approx) {
            m.span = None;
        }
        let Some(span) = m.span else { continue };
        let (s, e) = match span {
            Span::Point(s) => (s, s),
            Span::Range(Some(s), Some(e)) => (s, e),
            Span::Range(..) => return None,
        };
        let (ps, pe) = match portion {
            Portion::Start | Portion::Mid | Portion::End if kind == TimeKind::Date => {
                let d = date_of(s)?;
                if portion == Portion::End && !clip && modifier.relation == Relation::None {
                    end_of_day(m, d)?;
                    continue;
                }
                day_portion(d, portion)?
            }
            Portion::Start | Portion::Mid | Portion::End => portion_of(s, e, portion, spec, grain, clip, now)?,
            _ => (s, e),
        };
        let span = match modifier.relation {
            Relation::None => Span::Range(Some(ps), Some(pe)),
            Relation::Before => Span::Range(None, Some(if portion == Portion::End { pe } else { ps })),
            Relation::After => Span::Range(Some(if portion == Portion::Start { ps } else { pe }), None),
            Relation::Since => Span::Range(Some(ps), None),
            // `<=` before the start of a period names that start, the
            // instant `until` bounds before, and takes it in. The middle,
            // the end and the whole period keep their exclusive end.
            Relation::Until => Span::Range(None, Some(if portion == Portion::Start { ps } else { pe })),
            _ => return None,
        };
        // Keep the full mention unresolved when the strict window is empty.
        // Its inner duration must not become a separate date.
        m.span = if clip && portion == Portion::Whole { clip_at_reference(span, now) } else { Some(span) };
    }
    Some(out)
}

/// A one-sided bound clipped at the reference: an open end becomes
/// now. A day bound clips at the reference instant too, not at the
/// end of the reference day, so a whole-day length's strict window
/// has the same shape as a fractional length's (`less than 2 days
/// ago` runs from the instant two days back to now, as `less than
/// 1.5 days ago` does). A strict bound must leave room before the
/// reference. At zero distance the window would exclude its only
/// point.
fn clip_at_reference(span: Span, now: DateTime) -> Option<Span> {
    let today = now.date();
    match span {
        Span::Range(Some(Instant::Date(d)), None) if d < today => {
            Some(Span::Range(Some(Instant::DateTime(DateTime::midnight(d))), Some(Instant::DateTime(now))))
        }
        Span::Range(None, Some(Instant::Date(d))) if d > today => {
            Some(Span::Range(Some(Instant::DateTime(now)), Some(Instant::DateTime(DateTime::midnight(d)))))
        }
        Span::Range(Some(s @ Instant::DateTime(t)), None) if t < now => {
            Some(Span::Range(Some(s), Some(Instant::DateTime(now))))
        }
        Span::Range(None, Some(e @ Instant::DateTime(t))) if t > now => {
            Some(Span::Range(Some(Instant::DateTime(now)), Some(e)))
        }
        _ => None,
    }
}

/// The month of a day the month does not have, with a clock or without:
/// `9 del 31 del mes pasado` read in July. The day names nothing, but the month does,
/// and it is no bound (`hasta las 9 del 31 del mes pasado`): one drawn at
/// its start would leave the whole month out.
fn month_without_the_day(p: &Point, now: DateTime) -> Option<Point> {
    let (DateSpec::RelMonthDay { months, day: 1..=31 }, TimeOfDay::Clock(_) | TimeOfDay::None) = (p.date, p.time)
    else {
        return None;
    };
    let missing = p.shift.is_zero() && dates(p.date, now)?.readings().all(|(_, d)| d.span.is_none());
    missing.then(|| Point::date(DateSpec::Rel { grain: TimeGrain::Month, n: months.into() }))
}

pub(super) fn resolve(p: &Point, modifier: Modifier, clip: bool, now: DateTime) -> Option<Resolved> {
    let month = month_without_the_day(p, now);
    let modifier = if month.is_some() { Modifier::NONE } else { modifier };
    let p = month.as_ref().unwrap_or(p);
    let (kind, mut ms) = moments(p, now)?;
    // A calendar shift resolves to a single date regardless of its displacement unit.
    let grain = if kind == TimeKind::Date && !p.shift.is_zero() { TimeGrain::Day } else { grain(p)? };
    let modified = modify(kind, &mut ms, modifier, clip, p.date, grain, now)?;
    // Recognizers-Text names no modifier for the end of a day (`end of
    // tomorrow` is 23:59:59) or for a clipped period (`later this week`).
    let end_of_day = kind == TimeKind::Date && modified == TimeKind::DateTime;
    let clipped = clip && matches!(grain, TimeGrain::Week | TimeGrain::Month | TimeGrain::Year);
    let shown = if end_of_day || clipped { Modifier::NONE } else { modifier };
    let grain = if end_of_day { TimeGrain::Second } else { grain };
    let mut r = finish(modified, grain, shown, &ms);
    // A decade without its century (`the eighties`) means the last one
    // that starts by the reference far more often than the next.
    if matches!(p.date, DateSpec::Decade { year: YearRef::Short(_) })
        && let Some(i) =
            ms.iter().find(|m| !m.future).and_then(|m| r.alternatives.iter().position(|a| *a == m.alternative()))
    {
        r.preferred = i;
    }
    Some(r)
}
