//! What a time expression states, before it is resolved against a
//! reference date-time: calendar fields that may be missing (`May 29`),
//! periods counted from the reference (`next week`), clock times whose
//! half of the day may be open (`at 5`), durations, ranges and sets.
//!
//! Every type is `Copy` and small, so a chart node carries one. Resolution
//! ([`fn@super::resolve`]) turns a [`TimeValue`] into dates and times.

use turbo_analysis_layers::{Modifier, TimeGrain};

pub use super::clock::{Clock, Meridiem, Part, Shown, TimeOfDay};
use super::duration::Duration;

/// A year as written.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum YearRef {
    /// Not written: `May 29`.
    #[default]
    Any,
    /// `2016`.
    Abs(i16),
    /// Two digits whose century the text leaves open: `12/12/30`.
    Short(u8),
    /// The reference's year moved by `n`: `this September` (0), `the 9th
    /// month of next year` (1).
    Rel(i16),
}

impl YearRef {
    /// The year, when the text and the reference year fix it.
    pub fn year(self, reference: i32) -> Option<i32> {
        match self {
            YearRef::Abs(y) => Some(i32::from(y)),
            YearRef::Rel(n) => reference.checked_add(i32::from(n)),
            YearRef::Any | YearRef::Short(_) => None,
        }
    }
}

/// A month as written: `July` or `next month`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MonthRef {
    /// 1 to 12, in the year beside it.
    Abs(u8),
    /// The reference's month moved by `n`.
    Rel(i8),
}

/// A season; Recognizers-Text leaves seasons unresolved, and so does
/// this grammar while the text and the reference give it no year.
/// docs/grammar.md documents the bounds a known year adds.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Season {
    Spring,
    Summer,
    Fall,
    Winter,
}

impl Season {
    pub fn code(self) -> &'static str {
        match self {
            Season::Spring => "SP",
            Season::Summer => "SU",
            Season::Fall => "FA",
            Season::Winter => "WI",
        }
    }
}

/// A year that does not start in January, which Recognizers-Text leaves
/// unresolved.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum YearKind {
    Fiscal,
    School,
}

impl YearKind {
    pub fn code(self) -> &'static str {
        match self {
            YearKind::Fiscal => "FY",
            YearKind::School => "SY",
        }
    }
}

/// A holiday whose date follows from the year.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Holiday {
    /// A fixed month and day: Christmas is 12-25.
    Fixed { month: u8, day: u8 },
    /// Easter Sunday moved by `days`: Easter Monday is 1.
    Easter { days: i8 },
    /// The `n`th `weekday` of `month` (0 for the last) moved by `days`:
    /// Thanksgiving is the fourth Thursday of November, Black Friday one
    /// day later.
    Nth { month: u8, weekday: u8, n: u8, days: i8 },
}

/// The date part of a point.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DateSpec {
    #[default]
    None,
    /// Calendar fields, 0 where the text names none: `2016-10-16`, `May
    /// 29` (any year), `the 18th` (any month), `Friday`, `2016`, `this
    /// September` (the reference's year).
    Cal {
        year: YearRef,
        month: u8,
        day: u8,
        weekday: u8,
    },
    /// A weekday on a day of the month: `Monday 21` is the nearest month
    /// whose 21st is a Monday; with `this_month`, as `Monday the 21st`
    /// says, the 21st of the reference's month.
    WeekdayDay {
        weekday: u8,
        day: u8,
        this_month: bool,
    },
    /// The period of `grain` that holds the reference, moved by `n`:
    /// `today`, `tomorrow`, `this week`, `next month`, `last year`.
    Rel {
        grain: TimeGrain,
        n: i16,
    },
    /// The week, month or year that contains a relative day.
    /// Move by days before choosing the period (`the week of tomorrow`).
    PeriodOfDay {
        grain: TimeGrain,
        days: i16,
    },
    /// The first Monday through Friday strictly after the reference day.
    NextBusinessDay,
    /// Two weeks from the reference week's Monday, moved by `n` of them.
    Fortnight {
        n: i8,
    },
    /// `weekday` of the week `weeks` from the reference's: `next Monday`.
    WeekdayRel {
        weekday: u8,
        weeks: i8,
    },
    /// The last `weekday` before the reference day: `past Wednesday`.
    WeekdayPast {
        weekday: u8,
    },
    /// ISO week `week` of a year, 0 for its last: `week 31`.
    Week {
        year: YearRef,
        week: u8,
    },
    /// A day in an ISO week, such as `2026-W29-2`. The week must exist
    /// in the given year, and the weekday is 1 (Monday) through 7 (Sunday).
    WeekDay {
        year: YearRef,
        week: u8,
        weekday: u8,
    },
    /// Week `week` of a month, 0 for its last, counting the weeks that
    /// hold the month's Thursdays: `the last week of July`.
    MonthWeek {
        year: YearRef,
        month: MonthRef,
        week: u8,
    },
    /// Day `day` of the reference's month moved by `months`: `the 15th
    /// day of next month`, `the 21st this month`.
    RelMonthDay {
        months: i8,
        day: u8,
    },
    /// As [`DateSpec::RelMonthDay`] where that month has the day; where it
    /// has not, the day of an open month: `el 31 del ya pasado mes` read
    /// in July.
    RelMonthDayIfAny {
        months: i8,
        day: u8,
    },
    /// The week, Monday to Monday, holding a day of an open year (or of
    /// an open month when `month` is 0), written as that day: `the week
    /// of April 10th`, `w/c Feb 4`.
    WeekOf {
        month: u8,
        day: u8,
    },
    /// The `n`th `weekday` of a month: `the first Monday of next month`.
    NthWeekday {
        year: YearRef,
        month: MonthRef,
        weekday: u8,
        n: u8,
    },
    /// `Q1 2017`, `the first quarter of the year`.
    Quarter {
        year: YearRef,
        quarter: u8,
    },
    /// `2019 H2`.
    Half {
        year: YearRef,
        half: u8,
        /// A bare half names this year's while it has not ended (it
        /// contains the reference or starts after it); once it has
        /// ended the year is open, as for a bare quarter. Set only
        /// where no year is said.
        nearest: bool,
    },
    Season {
        year: YearRef,
        season: Season,
    },
    /// The decade starting in `year`: `the 1990s`, `the nineties`.
    Decade {
        year: YearRef,
    },
    /// The `n`th century: `the 15th century` is 1400 to 1500.
    Century {
        n: u8,
    },
    Holiday {
        holiday: Holiday,
        year: YearRef,
    },
    /// The holiday's next date after the reference, or with `future`
    /// false its last one before it: `next Easter`, `last Easter`.
    HolidayNear {
        holiday: Holiday,
        future: bool,
    },
    /// `FY2018`, `this school year`.
    OtherYear {
        kind: YearKind,
        year: YearRef,
    },
    /// A period of `grain` the text does not place: `the same week`, `that
    /// weekend`; read as the reference's.
    Undefined {
        grain: TimeGrain,
    },
    /// `year to date`: January 1 of the reference year to the reference day.
    YearToDate,
    /// `till date`, `to date`, `current date`: the reference day as `PRESENT_REF`.
    CurrentDate,
    /// Monday to Saturday of the week `n` weeks from the reference week.
    WorkWeek {
        n: i8,
    },
    /// From the reference day to the end of its ISO week.
    RestOfWeek,
    /// The weekend adjacent to a holiday: `Labor Day weekend`,
    /// `weekend of Thanksgiving 2023`.
    HolidayWeekend {
        holiday: Holiday,
        year: YearRef,
    },
    /// `days` days from a holiday: `semana santa` is the eight days from
    /// Palm Sunday to Easter Sunday.
    HolidayDays {
        holiday: Holiday,
        days: u8,
        year: YearRef,
    },
    /// The run of [`Self::HolidayDays`] that starts next after the
    /// reference, or with `future` false the last one to have ended by it:
    /// `la próxima semana santa`, `semana santa pasada`.
    HolidayDaysNear {
        holiday: Holiday,
        days: u8,
        future: bool,
    },
    /// The weekend adjacent to the holiday's date that [`Self::HolidayNear`]
    /// names: `next Labor Day weekend`, `the weekend of last Easter`.
    HolidayWeekendNear {
        holiday: Holiday,
        future: bool,
    },
    /// The first or last `count` units (`Day`, `Week` or `Month`) of a year:
    /// `the first 2 weeks of 2021`, `the last four months of 2021`.
    YearSlice {
        year: YearRef,
        unit: super::duration::Unit,
        count: u8,
        last: bool,
    },
    /// A weekday paired with a shifted base date (`Monday two weeks from now`,
    /// `3 weeks after Christmas on Friday`).
    ShiftedWeekday {
        base: HolidayOrRel,
        weekday: u8,
    },
}

/// The base date of a [`DateSpec::ShiftedWeekday`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum HolidayOrRel {
    Today,
    MonthDay { month: u8, day: u8 },
    Holiday(Holiday),
}

impl DateSpec {
    /// The grain of the dates the spec names.
    pub fn grain(self) -> Option<TimeGrain> {
        Some(match self {
            DateSpec::None => return None,
            DateSpec::Cal { month, day, weekday, .. } => {
                if day > 0 || weekday > 0 {
                    TimeGrain::Day
                } else if month > 0 {
                    TimeGrain::Month
                } else {
                    TimeGrain::Year
                }
            }
            DateSpec::WeekdayDay { .. }
            | DateSpec::WeekDay { .. }
            | DateSpec::WeekdayRel { .. }
            | DateSpec::WeekdayPast { .. }
            | DateSpec::NthWeekday { .. }
            | DateSpec::Holiday { .. }
            | DateSpec::HolidayNear { .. }
            | DateSpec::RelMonthDay { .. }
            | DateSpec::RelMonthDayIfAny { .. }
            | DateSpec::CurrentDate
            | DateSpec::NextBusinessDay
            | DateSpec::ShiftedWeekday { .. } => TimeGrain::Day,
            DateSpec::Rel { grain, .. } | DateSpec::PeriodOfDay { grain, .. } | DateSpec::Undefined { grain } => grain,
            DateSpec::Fortnight { .. }
            | DateSpec::Week { .. }
            | DateSpec::MonthWeek { .. }
            | DateSpec::WeekOf { .. }
            | DateSpec::WorkWeek { .. }
            | DateSpec::RestOfWeek
            | DateSpec::HolidayDays { .. }
            | DateSpec::HolidayDaysNear { .. } => TimeGrain::Week,
            DateSpec::HolidayWeekend { .. } | DateSpec::HolidayWeekendNear { .. } => TimeGrain::Weekend,
            DateSpec::Quarter { .. } => TimeGrain::Quarter,
            DateSpec::Half { .. } => TimeGrain::Half,
            DateSpec::Season { .. } => TimeGrain::Season,
            DateSpec::Decade { .. } => TimeGrain::Decade,
            DateSpec::Century { .. } => TimeGrain::Century,
            DateSpec::OtherYear { .. } | DateSpec::YearToDate => TimeGrain::Year,
            DateSpec::YearSlice { unit, .. } => super::resolve::unit_grain(unit),
        })
    }

    /// Whether the spec names a single day.
    pub fn is_day(self) -> bool {
        self.grain() == Some(TimeGrain::Day) && !matches!(self, DateSpec::YearSlice { .. })
    }

    /// Whether a length starts on this year period through its first
    /// day: the year to date, a relative year or a numbered one.
    pub fn is_year_period(self) -> bool {
        matches!(self, DateSpec::YearToDate | DateSpec::Rel { grain: TimeGrain::Year, .. })
            || matches!(self, DateSpec::Cal { month: 0, day: 0, weekday: 0, .. })
    }
}

/// A point, or a period named as one: a date, a time of day, or both,
/// moved by a duration (`3 days after January 12th`, `in 5 minutes`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Point {
    pub date: DateSpec,
    pub time: TimeOfDay,
    pub shift: Duration,
}

impl Point {
    pub fn date(date: DateSpec) -> Point {
        Point { date, ..Point::default() }
    }

    pub fn time(time: TimeOfDay) -> Point {
        Point { time, ..Point::default() }
    }
}

/// Which instant of a period a range bound takes: `from 2007` starts at
/// the start of 2007, `to the end of 2008` ends at its end.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Edge {
    #[default]
    Start,
    /// `the start of 2008`, written explicitly so a year-to-year range
    /// measures its duration in months (`P12M`) rather than years (`P1Y`).
    ExplicitStart,
    Mid,
    End,
}

/// A range of time.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Range {
    /// From one point to another, which ends the range where it starts
    /// unless its edge says otherwise: `2014 to 2018` ends on 2018-01-01.
    Between { start: Point, start_edge: Edge, end: Point, end_edge: Edge },
    /// From a point for a duration: `from 9 for 2.5 hrs`.
    For { start: Point, length: Duration },
    /// The coming or the past `length` from the reference, by the sign of
    /// its amounts: `next 3 days` starts tomorrow, `last 3 months` ends
    /// today, `next hour` starts now, `last 2 quarters` ends at this
    /// quarter's start.
    Next { length: Duration, align: TimeGrain },
    /// From the reference for a duration: `within 9 months`.
    Within { length: Duration },
    /// The days strictly between a day and that day moved by `length`,
    /// forward or back, with neither day included: `less than 3 days
    /// after christmas` is December 26 and 27.
    Toward { point: Point, length: Duration },
}

/// A recurrence.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Recurrence {
    /// `weekly`, `every two days`.
    Every(Duration),
    /// `every Monday at 4pm`, `3pm each day`, `mornings`.
    At(Point),
}

/// What a time expression states.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TimeValue {
    /// With `clip`, a portion of the reference's own period stops at the
    /// reference: `later this week` starts no earlier than today. A bound
    /// with `clip` is the window between its point and the reference:
    /// `less than 3 days ago` is after the day the move lands on, up to
    /// the end of today, and `in less than 3 hours` is from now to the
    /// moved instant.
    Point {
        point: Point,
        modifier: Modifier,
        clip: bool,
    },
    Range {
        range: Range,
        modifier: Modifier,
    },
    Duration {
        length: Duration,
        modifier: Modifier,
    },
    Set(Recurrence),
}

impl TimeValue {
    pub fn point(point: Point) -> TimeValue {
        TimeValue::Point { point, modifier: Modifier::NONE, clip: false }
    }

    pub fn range(range: Range) -> TimeValue {
        TimeValue::Range { range, modifier: Modifier::NONE }
    }

    pub fn modifier(&self) -> Modifier {
        match *self {
            TimeValue::Point { modifier, .. }
            | TimeValue::Range { modifier, .. }
            | TimeValue::Duration { modifier, .. } => modifier,
            TimeValue::Set(_) => Modifier::NONE,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_and_grains() {
        assert_eq!(Part::Night.seconds(), (72_000, 86_399));
        assert_eq!(Part::Lunch.code(), "MEL");
        assert_eq!(Part::Night.meridiem(3), Meridiem::Am);
        assert_eq!(Part::Night.meridiem(10), Meridiem::Pm);
        assert_eq!(Season::Winter.code(), "WI");
        assert_eq!(YearKind::School.code(), "SY");
        let may = DateSpec::Cal { year: YearRef::Any, month: 5, day: 0, weekday: 0 };
        assert_eq!(may.grain(), Some(TimeGrain::Month));
        assert!(DateSpec::Cal { year: YearRef::Any, month: 0, day: 0, weekday: 5 }.is_day());
        assert_eq!(DateSpec::None.grain(), None);
        assert_eq!(YearRef::Rel(1).year(2018), Some(2019));
        assert_eq!(YearRef::Rel(1).year(i32::MAX), None);
        assert_eq!(YearRef::Short(30).year(2018), None);
    }

    #[test]
    fn a_time_value_fits_in_a_chart_node() {
        assert!(std::mem::size_of::<TimeValue>() <= 112, "{}", std::mem::size_of::<TimeValue>());
    }
}
