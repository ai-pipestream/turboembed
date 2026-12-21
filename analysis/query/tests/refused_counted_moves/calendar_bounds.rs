//! An inexact count must not erase a calendar bound already resolved
//! by the grammar, or separate an exact duration from its own range.

use super::{
    Date, DateTime, LANGUAGES, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
    local,
};
use QueryComparisonOp::{Gte, Lt, Range};

type Bounds<'a> = (&'a str, Option<i64>, Option<i64>);
type Compared<'a> = (&'a str, QueryComparisonOp, Option<i64>, Option<i64>);

struct Queries {
    language: &'static str,
    timed: bool,
    one: OnePassQueryAnalyzer,
    profile: QueryAnalysisProfile,
}

fn profiles(mut test: impl FnMut(&Queries)) {
    let date = Date::new(2026, 7, 14).unwrap();
    let clock = DateTime::parse("2026-07-14T15:20:00").unwrap();
    for language in LANGUAGES {
        for timed in [false, true] {
            let a = OnePassQueryAnalyzer::builder().with_default_language(language);
            let p = QueryAnalysisProfile::builder().with_default_language(language);
            let one =
                if timed { a.with_reference_datetime(clock) } else { a.with_reference_date(date) }.build().unwrap();
            let profile =
                if timed { p.with_reference_datetime(clock) } else { p.with_reference_date(date) }.build().unwrap();
            test(&Queries { language, timed, one, profile });
        }
    }
}

impl Queries {
    fn check(&self, query: &str, expected: &[Compared<'_>], profile: &[Bounds<'_>]) {
        let result = self.one.analyze(query).unwrap();
        let plan = self.profile.analyze(query).unwrap();
        let rows = result
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
                assert_eq!(f.surface, query[f.span.range()]);
                (f.surface.as_str(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
            })
            .collect::<Vec<_>>();
        let bounds = plan
            .filters
            .iter()
            .map(|f| {
                let turbo_query::FilterKind::Temporal(t) = &f.kind else { panic!("{query}: {f:?}") };
                assert_eq!(f.surface, query[f.span.range()]);
                (f.surface.as_str(), t.start_epoch_seconds, t.end_epoch_seconds)
            })
            .collect::<Vec<_>>();
        assert_eq!(rows, expected, "{} timed={} {query}", self.language, self.timed);
        assert_eq!(bounds, profile, "{} timed={} {query}", self.language, self.timed);
    }
}

#[test]
fn padded_calendar_bounds_can_have_only_an_end_or_start_after_an_opener() {
    profiles(|q| {
        for (prefix, day, end) in [
            ("before", "01/02", "2027-01-02T00:00"),
            ("by", "1/02", "2027-01-03T00:00"),
            ("until", "01/2", "2027-01-03T00:00"),
            ("hasta", "01/02", "2027-02-02T00:00"),
            ("before", "03/04", "2027-03-04T00:00"),
            ("tot", "01/02", "2027-02-02T00:00"),
        ] {
            if prefix == "tot" && q.language != "nl" {
                continue;
            }
            let first = format!("{prefix} {day}");
            let last = Some(local(end));
            q.check(&format!("{first} to 3.5 months from today"), &[(&first, Lt, None, last)], &[(&first, None, last)]);
        }
        for (prefix, range, day) in [
            ("desde", "01/02 to 3 months from today", "2026-01-02T00:00"),
            ("from", "01/02 tot 3 maanden vanaf vandaag", "2026-02-01T00:00"),
        ] {
            if prefix == "from" && q.language != "nl" {
                continue;
            }
            let query = format!("{prefix} {range}");
            let start = Some(local(day));
            q.check(&query, &[(&query, Gte, start, None)], &[(range, start, Some(local("2026-10-15T00:00")))]);
        }
    })
}

#[test]
fn a_separate_date_keeps_an_exact_after_move_in_its_own_range() {
    profiles(|q| {
        let (start, end) =
            if q.timed { ("2027-07-14T00:00", "2027-07-15T00:00") } else { ("2026-07-14T00:00", "2026-07-15T00:00") };
        let (lo, hi) = (Some(local(start)), Some(local(end)));
        for (opening, range, first, last) in [
            ("7/14 to", "3 months after tomorrow until friday", "2026-10-15T00:00", "2026-10-17T00:00"),
            ("7/14 to", "3 months after today until next year", "2026-10-14T00:00", "2028-01-01T00:00"),
            ("7/14 until", "3 months after tomorrow until friday", "2026-10-15T00:00", "2026-10-17T00:00"),
            ("from 7/14 to", "3 months after tomorrow until next year", "2026-10-15T00:00", "2028-01-01T00:00"),
        ] {
            let (first, last) = (Some(local(first)), Some(local(last)));
            let left = if opening.starts_with("from") { ("from 7/14", Gte, lo, None) } else { ("7/14", Range, lo, hi) };
            let until = format!("until {range}");
            let right =
                if opening.ends_with("until") { (until.as_str(), Lt, None, last) } else { (range, Range, first, last) };
            q.check(&format!("{opening} {range}"), &[left, right], &[("7/14", lo, hi), (range, first, last)]);
        }
    })
}

#[test]
fn exact_day_ranges_keep_both_dates_and_the_comparison() {
    profiles(|q| {
        let end = Some(local("2026-07-18T00:00"));
        for (day, start) in [("2/3", "2026-02-03T00:00"), ("1/12", "2026-01-12T00:00")] {
            let start = Some(local(start));
            let range = format!("{day} to 3 days from today");
            for prefix in ["", "from ", "before ", "after ", "by ", "in ", "of ", "for ", "desde ", "tot ", "hasta "] {
                let query = format!("{prefix}{range}");
                let profile = if prefix == "from " { &query } else { &range };
                let expected = match prefix {
                    "before " | "by " => (&query, Lt, None, start),
                    "after " => (&query, Gte, end, None),
                    "desde " => (&query, Gte, start, None),
                    "hasta " => (&query, Lt, None, end),
                    "of " | "for " | "tot " => (&range, Range, start, end),
                    _ => (&query, Range, start, end),
                };
                q.check(&query, &[(expected.0, expected.1, expected.2, expected.3)], &[(profile, start, end)]);
            }
        }
        for refused in ["1/2 to 3 months from today", "1/3 to 3 hours from today", "1/7 to 3 weeks from today"] {
            q.check(refused, &[], &[]);
        }
    })
}

#[test]
fn a_spanish_clock_after_a_date_range_stays_separate() {
    profiles(|q| {
        for (date, first, clock, seconds) in [
            ("15/06", "2026-06-15T00:00", "16:00", 60),
            ("01/02", "2026-02-01T00:00", "08:30", 60),
            ("15/06", "2026-06-15T00:00", "4pm", 3600),
            ("01/02", "2026-02-01T00:00", "4pm", 3600),
        ] {
            let range = format!("entre {date} y 3 meses después de hoy");
            let start = Some(local(first));
            let end = Some(local("2026-10-15T00:00"));
            let time = if clock == "08:30" { local("1970-01-01T08:30") } else { local("1970-01-01T16:00") };
            let (lo, hi) = (Some(time), Some(time + seconds));
            q.check(
                &format!("{range} a las {clock}"),
                &[(&range, Range, start, end), (clock, Range, lo, hi)],
                &[(&range, start, end), (clock, lo, hi)],
            );
        }
    })
}

#[test]
fn a_clock_does_not_turn_a_fraction_of_a_month_into_a_date() {
    profiles(|q| {
        for count in ["1/2", "2/3", "3/4", "0.5", "½"] {
            let phrase = format!("entre {count} y 3 meses después de hoy");
            for suffix in ["", " a la casa", " a la venta", " a las reuniones", " a la mañana"] {
                q.check(&format!("{phrase}{suffix}"), &[], &[]);
            }
            for (cue, clock, time, seconds) in [
                ("a las", "4pm", "16:00", 3600),
                ("a las", "16:00", "16:00", 60),
                ("a la", "1", "01:00", 3600),
                ("a las", "08:30", "08:30", 60),
                ("a la", "una", "01:00", 3600),
                ("a las", "cuatro", "04:00", 3600),
            ] {
                let start = local(&format!("1970-01-01T{time}"));
                let (lo, hi) = (Some(start), Some(start + seconds));
                let query = format!("{phrase} {cue} {clock}");
                q.check(&query, &[(clock, Range, lo, hi)], &[(clock, lo, hi)]);
                assert!(q.one.analyze(&query).unwrap().free_text.contains("meses"));
                assert!(q.profile.analyze(&query).unwrap().free_text.contains("meses"));
                if clock == "16:00" {
                    q.check(&format!("{phrase}, {cue} {clock}"), &[(clock, Range, lo, hi)], &[(clock, lo, hi)]);
                }
            }
        }
    })
}
