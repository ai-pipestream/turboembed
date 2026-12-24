//! A bare counted offset filters on the period it lands in however its
//! count is written and in every query language: `a month ago` is the
//! whole of June 2026 as `1 month ago` is, and `hace 3 meses`, `3
//! maanden geleden` and `over 3 weken` are the month and the week they
//! land in. These forms used to filter on the one day the offset lands
//! on. Read on Tuesday 2026-07-14.

use turbo_analysis::ViewId;
use turbo_grammar::TimeAnnotator;
use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, QueryProfileBuilder, StructuredFilterPayload, TimeGrain,
    TimeKind,
};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn reference() -> Date {
    Date::new(2026, 7, 14).unwrap()
}

type Row = (String, TimeKind, QueryComparisonOp, Option<i64>, Option<i64>, TimeGrain);

/// Every temporal filter of the query, with the free text.
fn one_pass(language: &str, query: &str) -> (Vec<Row>, String) {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_reference_date(reference())
        .with_default_language(language)
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                assert_eq!(&query[f.span.range()], f.surface, "{query}");
                Some((f.surface.clone(), t.kind, f.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.grain))
            }
            _ => None,
        })
        .collect();
    (rows, plan.free_text.clone())
}

/// The same filters through the English query profile.
fn profile(query: &str) -> Vec<(String, Option<i64>, Option<i64>, TimeGrain)> {
    let profile = QueryProfileBuilder::new().with_reference_date(reference()).build().unwrap();
    let analysis = profile.analyze(query).unwrap();
    analysis
        .temporal_filters()
        .map(|(f, t)| (f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds, t.grain))
        .collect()
}

fn period(language: &str, query: &str, surface: &str, start: &str, end: &str, grain: TimeGrain, free: &str) {
    let (start, end) = (Some(local(&format!("{start}T00:00"))), Some(local(&format!("{end}T00:00"))));
    let row = (surface.to_owned(), TimeKind::DateRange, QueryComparisonOp::Range, start, end, grain);
    assert_eq!(one_pass(language, query), (vec![row], free.to_owned()), "{language} {query}");
}

#[test]
fn an_english_count_in_words_is_the_period_it_lands_in() {
    use TimeGrain::{Month, Quarter, Week, Year};
    for (query, start, end, grain) in [
        ("a month ago", "2026-06-01", "2026-07-01", Month),
        ("one month ago", "2026-06-01", "2026-07-01", Month),
        ("three months ago", "2026-04-01", "2026-05-01", Month),
        ("in a month", "2026-08-01", "2026-09-01", Month),
        ("in three months", "2026-10-01", "2026-11-01", Month),
        ("a week ago", "2026-07-06", "2026-07-13", Week),
        ("in a week", "2026-07-20", "2026-07-27", Week),
        ("in two weeks", "2026-07-27", "2026-08-03", Week),
        ("a couple of weeks ago", "2026-06-29", "2026-07-06", Week),
        ("a wk ago", "2026-07-06", "2026-07-13", Week),
        ("a year ago", "2025-01-01", "2026-01-01", Year),
        ("two years ago", "2024-01-01", "2025-01-01", Year),
        ("in one year", "2027-01-01", "2028-01-01", Year),
        ("in 3 yrs", "2029-01-01", "2030-01-01", Year),
        ("a quarter ago", "2026-04-01", "2026-07-01", Quarter),
        ("in two quarters", "2027-01-01", "2027-04-01", Quarter),
        ("A Month Ago", "2026-06-01", "2026-07-01", Month),
        ("IN A WEEK", "2026-07-20", "2026-07-27", Week),
    ] {
        period("en", query, query, start, end, grain, "");
        let bounds = (Some(local(&format!("{start}T00:00"))), Some(local(&format!("{end}T00:00"))));
        assert_eq!(profile(query), [(query.to_owned(), bounds.0, bounds.1, grain)], "{query}");
    }
    period("en", "reports a month ago", "a month ago", "2026-06-01", "2026-07-01", Month, "reports");
    period("en", "in a week budget review", "in a week", "2026-07-20", "2026-07-27", Week, "budget review");
}

/// With `a`, `an` or `one` for the count, every phrase reads as it does
/// with `1`: the same filters with the same bounds, apart from the
/// count in the surface.
#[test]
fn the_article_reads_as_the_digit_does() {
    for unit in ["week", "month", "quarter", "year"] {
        for template in [
            "{} ago",
            "in {}",
            "reports {} ago",
            "since {} ago",
            "before {} ago",
            "after {} ago",
            "until {} ago",
            ">= {} ago",
            "<= {} ago",
            "{} ago or later",
            "{} ago or earlier",
            "more than {} ago",
            "less than {} ago",
            "at least {} ago",
            "over {} ago",
            "about {} ago",
            "exactly {} ago",
            "not {} ago",
            "starting {} ago",
            "within {}",
            "{} from now",
            "{} from today",
            "{} before friday",
            "{} and 2 days ago",
            "{} ago on friday",
            "{} ago at 5pm",
            "{} ago today",
            "{} ago in 2025",
            "from {} ago",
            "the report from {} ago",
            "friday {} ago",
            "{}, 3 days ago",
            "from {} ago to today",
            "between 3 years ago and {} ago",
        ] {
            // The kind is left out: beside a digit offset `today` is
            // a range of one day, beside a worded one a day.
            let bounds = |(rows, free): (Vec<Row>, String), count: &str| {
                let written = format!("{count} {unit}");
                let rows: Vec<_> = rows.into_iter().map(|r| (r.0.replace(&written, "1"), r.2, r.3, r.4, r.5)).collect();
                (rows, free)
            };
            let digit = bounds(one_pass("en", &template.replace("{}", &format!("1 {unit}"))), "1");
            for count in ["a", "one"] {
                let worded = one_pass("en", &template.replace("{}", &format!("{count} {unit}")));
                assert_eq!(bounds(worded, count), digit, "{template} with {count} {unit}");
            }
        }
    }
}

#[test]
fn a_spanish_offset_is_the_period_it_lands_in() {
    use TimeGrain::{Month, Quarter, Week, Year};
    for (query, start, end, grain) in [
        ("hace 3 meses", "2026-04-01", "2026-05-01", Month),
        ("hace un mes", "2026-06-01", "2026-07-01", Month),
        ("hace tres meses", "2026-04-01", "2026-05-01", Month),
        ("hace una semana", "2026-07-06", "2026-07-13", Week),
        ("hace 3 semanas", "2026-06-22", "2026-06-29", Week),
        ("hace dos años", "2024-01-01", "2025-01-01", Year),
        ("hace 2 trimestres", "2026-01-01", "2026-04-01", Quarter),
        ("en 3 meses", "2026-10-01", "2026-11-01", Month),
        ("en 3 semanas", "2026-08-03", "2026-08-10", Week),
        ("en un mes", "2026-08-01", "2026-09-01", Month),
        ("en dos años", "2028-01-01", "2029-01-01", Year),
        ("HACE 3 MESES", "2026-04-01", "2026-05-01", Month),
    ] {
        period("es", query, query, start, end, grain, "");
    }
    period("es", "informes hace 3 meses", "hace 3 meses", "2026-04-01", "2026-05-01", Month, "informes");
    period("es", "reunión en 2 semanas", "en 2 semanas", "2026-07-27", "2026-08-03", Week, "reunión");
}

#[test]
fn a_dutch_offset_is_the_period_it_lands_in() {
    use TimeGrain::{Month, Quarter, Week, Year};
    for (query, start, end, grain) in [
        ("3 maanden geleden", "2026-04-01", "2026-05-01", Month),
        ("een maand geleden", "2026-06-01", "2026-07-01", Month),
        ("drie weken geleden", "2026-06-22", "2026-06-29", Week),
        ("een week geleden", "2026-07-06", "2026-07-13", Week),
        ("2 jaar geleden", "2024-01-01", "2025-01-01", Year),
        ("twee jaar geleden", "2024-01-01", "2025-01-01", Year),
        ("een kwartaal geleden", "2026-04-01", "2026-07-01", Quarter),
        ("over 3 weken", "2026-08-03", "2026-08-10", Week),
        ("over een week", "2026-07-20", "2026-07-27", Week),
        ("over een maand", "2026-08-01", "2026-09-01", Month),
        ("over 3 maanden", "2026-10-01", "2026-11-01", Month),
        ("over twee jaar", "2028-01-01", "2029-01-01", Year),
        ("in 3 weken", "2026-08-03", "2026-08-10", Week),
        ("in een maand", "2026-08-01", "2026-09-01", Month),
        ("OVER 3 WEKEN", "2026-08-03", "2026-08-10", Week),
    ] {
        period("nl", query, query, start, end, grain, "");
    }
    period("nl", "rapporten 3 maanden geleden", "3 maanden geleden", "2026-04-01", "2026-05-01", Month, "rapporten");
}

/// A count of days or hours, a compound count, an offset from a named
/// day and an offset under a bound land on their day or their hour.
#[test]
fn an_offset_that_names_its_day_keeps_it() {
    use QueryComparisonOp::{Gte, Lt, Range};
    use TimeKind::{Date as Day, DateRange, DateTime as Hour};
    let day = |s: &str| Some(local(&format!("{s}T00:00")));
    for (language, query, kind, op, start, end) in [
        ("en", "a day ago", Day, Range, day("2026-07-13"), day("2026-07-14")),
        ("en", "in a day", Day, Range, day("2026-07-15"), day("2026-07-16")),
        ("en", "an hour ago", Hour, Range, Some(local("2026-07-13T23:00")), day("2026-07-14")),
        ("en", "a month and 2 days ago", Day, Range, day("2026-06-12"), day("2026-06-13")),
        ("en", "in 3 months and 2 weeks", Day, Range, day("2026-10-28"), day("2026-10-29")),
        ("en", "a month from today", Day, Range, day("2026-08-14"), day("2026-08-15")),
        ("en", "a month from now", Day, Range, day("2026-08-14"), day("2026-08-15")),
        ("en", "a month ago on friday", Day, Range, day("2026-06-19"), day("2026-06-20")),
        ("en", "since a month ago", DateRange, Gte, day("2026-06-14"), None),
        ("en", "before a month ago", DateRange, Lt, None, day("2026-06-14")),
        ("en", "more than a month ago", DateRange, Lt, None, day("2026-06-14")),
        ("es", "hace 3 días", Day, Range, day("2026-07-11"), day("2026-07-12")),
        ("es", "hace 3 meses y 2 días", Day, Range, day("2026-04-12"), day("2026-04-13")),
        ("es", "2 semanas desde hoy", Day, Range, day("2026-07-28"), day("2026-07-29")),
        ("es", "3 meses después del lunes", Day, Range, day("2026-10-20"), day("2026-10-21")),
        ("es", "desde hace 3 meses", DateRange, Gte, day("2026-04-14"), None),
        ("es", "antes de hace 3 meses", DateRange, Lt, None, day("2026-04-14")),
        ("es", "hace más de 3 meses", DateRange, Lt, None, day("2026-04-14")),
        ("nl", "3 dagen geleden", Day, Range, day("2026-07-11"), day("2026-07-12")),
        ("nl", "over 3 dagen", Day, Range, day("2026-07-17"), day("2026-07-18")),
        ("nl", "3 maanden en 2 dagen geleden", Day, Range, day("2026-04-12"), day("2026-04-13")),
        ("nl", "2 weken vanaf vandaag", Day, Range, day("2026-07-28"), day("2026-07-29")),
        ("nl", "2 weken na vandaag", Day, Range, day("2026-07-28"), day("2026-07-29")),
        ("nl", "sinds 3 maanden geleden", DateRange, Gte, day("2026-04-14"), None),
        ("nl", "voor 3 maanden geleden", DateRange, Lt, None, day("2026-04-14")),
        ("nl", "meer dan 3 maanden geleden", DateRange, Lt, None, day("2026-04-14")),
    ] {
        let (rows, free) = one_pass(language, query);
        let [row] = rows.as_slice() else { panic!("{language} {query}: {rows:?}") };
        assert_eq!((row.0.as_str(), row.1, row.2, row.3, row.4), (query, kind, op, start, end), "{language} {query}");
        assert_eq!(free, "", "{language} {query}");
    }
    // A day the offset is counted from stays outside the period reading.
    let (rows, _) = one_pass("es", "hace 3 meses desde el lunes");
    assert_eq!(rows[0].0, "hace 3 meses");
    assert_eq!((rows[0].1, rows[0].3, rows[0].4), (Day, day("2026-04-14"), day("2026-04-15")));
}

/// A clock, a day or a part of the day joined to the offset is read
/// with the day the offset lands on, so the offset keeps that day.
#[test]
fn an_offset_joined_to_a_clock_or_a_day_keeps_its_day() {
    let day = |s: &str| Some(local(&format!("{s}T00:00")));
    for (language, query, offset, start, other) in [
        ("en", "a month ago at 5pm", "a month ago", "2026-06-14", "5pm"),
        ("en", "3 months ago at 5pm", "3 months ago", "2026-04-14", "5pm"),
        ("en", "in 1 week at 5pm", "in 1 week", "2026-07-21", "5pm"),
        ("en", "3 months ago today", "3 months ago", "2026-04-14", "today"),
        ("en", "a month ago at noon", "a month ago", "2026-06-14", "noon"),
        ("en", "a week ago today", "a week ago", "2026-07-07", "today"),
        ("es", "hace 3 meses a las 5", "hace 3 meses", "2026-04-14", "5"),
        ("es", "hace 3 meses el viernes", "hace 3 meses", "2026-04-14", "viernes"),
        ("es", "hace un mes por la mañana", "hace un mes", "2026-06-14", "por la mañana"),
        ("nl", "3 maanden geleden om 5 uur", "3 maanden geleden", "2026-04-14", "5 uur"),
        ("nl", "over 3 weken op vrijdag", "over 3 weken", "2026-08-04", "vrijdag"),
    ] {
        let (rows, _) = one_pass(language, query);
        let [first, second] = rows.as_slice() else { panic!("{language} {query}: {rows:?}") };
        let end = day(start).map(|s| s + 86_400);
        assert_eq!((first.0.as_str(), first.1, first.3, first.4), (offset, TimeKind::Date, day(start), end), "{query}");
        assert_eq!(second.0, other, "{language} {query}");
    }
    let (rows, _) = one_pass("en", "the morning of a month ago");
    assert_eq!((rows[1].0.as_str(), rows[1].1, rows[1].3), ("a month ago", TimeKind::Date, day("2026-06-14")));
    // A clock or a part of a day before the offset is read with its day
    // too, with no joining word and across a comma, on either side.
    for (language, query, clock, offset, start) in [
        ("en", "at 5pm a month ago", "5pm", "a month ago", "2026-06-14"),
        ("en", "5pm a month ago", "5pm", "a month ago", "2026-06-14"),
        ("en", "5pm three months ago", "5pm", "three months ago", "2026-04-14"),
        ("en", "5pm 3 months ago", "5pm", "3 months ago", "2026-04-14"),
        ("en", "noon a week ago", "noon", "a week ago", "2026-07-07"),
        ("en", "at 5pm, a month ago", "5pm", "a month ago", "2026-06-14"),
        ("es", "a las 5 hace un mes", "5", "hace un mes", "2026-06-14"),
        ("es", "a las 5 hace 3 meses", "5", "hace 3 meses", "2026-04-14"),
        ("es", "por la mañana hace un mes", "por la mañana", "hace un mes", "2026-06-14"),
        ("nl", "om 17 uur een maand geleden", "17 uur", "een maand geleden", "2026-06-14"),
        ("nl", "om 17 uur 3 maanden geleden", "17 uur", "3 maanden geleden", "2026-04-14"),
        ("nl", "'s ochtends een maand geleden", "'s ochtends", "een maand geleden", "2026-06-14"),
        ("en", "9:30am a month ago", "9:30am", "a month ago", "2026-06-14"),
        ("en", "17:00 a month ago", "17:00", "a month ago", "2026-06-14"),
        ("en", "in the morning a week ago", "in the morning", "a week ago", "2026-07-07"),
        ("en", "10am-11am a week ago", "10am-11am", "a week ago", "2026-07-07"),
        ("en", "5pm in a week", "5pm", "in a week", "2026-07-21"),
        ("en", "5 pm a year ago", "5 pm", "a year ago", "2025-07-14"),
        ("es", "a las 17:00 hace un mes", "17:00", "hace un mes", "2026-06-14"),
        ("es", "17:00 hace una semana", "17:00", "hace una semana", "2026-07-07"),
        ("nl", "om 17:00 een maand geleden", "17:00", "een maand geleden", "2026-06-14"),
        ("nl", "17:00 een week geleden", "17:00", "een week geleden", "2026-07-07"),
        ("nl", "om 5 uur over een week", "5 uur", "over een week", "2026-07-21"),
    ] {
        let (rows, _) = one_pass(language, query);
        let [first, second] = rows.as_slice() else { panic!("{language} {query}: {rows:?}") };
        let end = day(start).map(|s| s + 86_400);
        assert_eq!(first.0, clock, "{language} {query}");
        assert_eq!(
            (second.0.as_str(), second.1, second.3, second.4),
            (offset, TimeKind::Date, day(start), end),
            "{query}"
        );
    }
    for (query, at, offset, start) in [
        ("a month ago, at 5pm", 0, "a month ago", "2026-06-14"),
        ("3 months ago, at 5pm", 0, "3 months ago", "2026-04-14"),
        ("a month ago, 5pm", 0, "a month ago", "2026-06-14"),
        ("meeting at 5pm a week ago", 1, "a week ago", "2026-07-07"),
    ] {
        let (rows, _) = one_pass("en", query);
        assert_eq!((rows[at].0.as_str(), rows[at].1, rows[at].3), (offset, TimeKind::Date, day(start)), "{query}");
        let listed = profile(query);
        assert_eq!(
            (listed[at].0.as_str(), listed[at].1, listed[at].3),
            (offset, day(start), TimeGrain::Day),
            "{query}"
        );
    }
    for (language, query, offset, start) in [
        ("es", "hace un mes, a las 5", "hace un mes", "2026-06-14"),
        ("es", "hace 3 meses, a las 5", "hace 3 meses", "2026-04-14"),
        ("nl", "een maand geleden, om 5 uur", "een maand geleden", "2026-06-14"),
        ("nl", "3 maanden geleden, om 5 uur", "3 maanden geleden", "2026-04-14"),
    ] {
        let (rows, _) = one_pass(language, query);
        assert_eq!((rows[0].0.as_str(), rows[0].1, rows[0].3), (offset, TimeKind::Date, day(start)), "{query}");
    }
    // A filter that is only listed beside the offset leaves it its period.
    for (language, query, at, start, end) in [
        ("en", "last week and a month ago", 1, "2026-06-01", "2026-07-01"),
        ("en", "a month ago in 2025", 0, "2026-06-01", "2026-07-01"),
        ("en", "3 months ago in 2025", 0, "2026-04-01", "2026-05-01"),
        ("en", "in a month in june", 0, "2026-08-01", "2026-09-01"),
        ("en", "christmas 2 years ago", 1, "2024-01-01", "2025-01-01"),
        ("en", "christmas, 2 years ago", 1, "2024-01-01", "2025-01-01"),
        ("en", "a month ago, friday", 0, "2026-06-01", "2026-07-01"),
        ("en", "5pm and a month ago", 1, "2026-06-01", "2026-07-01"),
        ("en", "5pm or a week ago", 1, "2026-07-06", "2026-07-13"),
        ("en", "july a year ago", 1, "2025-01-01", "2026-01-01"),
        ("en", "a month ago, 2025", 0, "2026-06-01", "2026-07-01"),
        ("es", "hace 3 meses, 2025", 0, "2026-04-01", "2026-05-01"),
        ("nl", "3 maanden geleden, 2025", 0, "2026-04-01", "2026-05-01"),
    ] {
        let (rows, _) = one_pass(language, query);
        assert_eq!((rows[at].1, rows[at].3, rows[at].4), (TimeKind::DateRange, day(start), day(end)), "{query}");
    }
}

/// A day named before the offset is the day it lands on, whether the
/// count is a digit or a word.
#[test]
fn a_day_word_before_the_offset_keeps_its_day() {
    let day = |s: &str| Some(local(&format!("{s}T00:00")));
    for (language, query, offset, start) in [
        ("en", "this day a year ago", "a year ago", "2025-07-14"),
        ("en", "on this day a year ago", "a year ago", "2025-07-14"),
        ("en", "photos from this day a year ago", "a year ago", "2025-07-14"),
        ("en", "on this date a year ago", "a year ago", "2025-07-14"),
        ("en", "the same day a year ago", "a year ago", "2025-07-14"),
        ("en", "this time a year ago", "a year ago", "2025-07-14"),
        ("en", "this day two months ago", "two months ago", "2026-05-14"),
        ("en", "this day 3 months ago", "3 months ago", "2026-04-14"),
        ("en", "This Day a week ago", "a week ago", "2026-07-07"),
        ("es", "este día hace un año", "hace un año", "2025-07-14"),
        ("es", "la misma fecha hace un año", "hace un año", "2025-07-14"),
        ("nl", "deze dag een jaar geleden", "een jaar geleden", "2025-07-14"),
        ("nl", "dezelfde datum een jaar geleden", "een jaar geleden", "2025-07-14"),
    ] {
        let (rows, _) = one_pass(language, query);
        let found = rows.iter().find(|r| r.0 == offset).unwrap_or_else(|| panic!("{language} {query}: {rows:?}"));
        let end = day(start).map(|s| s + 86_400);
        assert_eq!((found.1, found.3, found.4, found.5), (TimeKind::Date, day(start), end, TimeGrain::Day), "{query}");
    }
    for query in ["this day a year ago", "this time a year ago", "the same day a year ago"] {
        let listed = profile(query);
        let found = listed.iter().find(|r| r.0 == "a year ago").unwrap_or_else(|| panic!("{query}: {listed:?}"));
        assert_eq!((found.1, found.3), (day("2025-07-14"), TimeGrain::Day), "{query}");
    }
    // Another word before the offset leaves it its period.
    for (query, start, end) in [
        ("birthday a year ago", "2025-01-01", "2026-01-01"),
        ("update a month ago", "2026-06-01", "2026-07-01"),
        ("overtime a week ago", "2026-07-06", "2026-07-13"),
    ] {
        let (rows, _) = one_pass("en", query);
        assert_eq!((rows[0].1, rows[0].3, rows[0].4), (TimeKind::DateRange, day(start), day(end)), "{query}");
    }
}

#[test]
fn a_day_named_before_the_offset_keeps_its_day() {
    let day = |s: &str| Some(local(&format!("{s}T00:00")));
    for (query, start) in [
        ("friday 2 weeks ago", "2026-07-03"),
        ("friday a week ago", "2026-07-10"),
        ("on friday a week ago", "2026-07-10"),
        ("monday 3 months ago", "2026-04-20"),
        ("saturday a year ago", "2025-07-19"),
        ("sunday 3 quarters ago", "2025-10-19"),
        ("friday 3 days ago", "2026-07-10"),
        ("friday in 2 weeks", "2026-07-31"),
        ("a week from friday", "2026-07-24"),
    ] {
        let (rows, free) = one_pass("en", query);
        let [row] = rows.as_slice() else { panic!("{query}: {rows:?}") };
        let end = day(start).map(|s| s + 86_400);
        assert_eq!(
            (row.0.as_str(), row.1, row.2, row.3, row.4, row.5),
            (query, TimeKind::Date, QueryComparisonOp::Range, day(start), end, TimeGrain::Day),
            "{query}"
        );
        assert_eq!(free, "", "{query}");
        let found = profile(query);
        let [(_, from, to, grain)] = found.as_slice() else { panic!("{query}: {found:?}") };
        assert_eq!((*from, *to, *grain), (day(start), end, TimeGrain::Day), "{query}");
    }
    // Where the day is a filter of its own, it stands beside the period
    // the offset lands in: the Friday and the week, not two days.
    for (language, query, offset, start) in [
        ("es", "viernes hace 2 semanas", "hace 2 semanas", "2026-06-29"),
        ("es", "el lunes hace 3 meses", "hace 3 meses", "2026-04-01"),
        ("nl", "vrijdag 2 weken geleden", "2 weken geleden", "2026-06-29"),
        ("nl", "maandag een week geleden", "een week geleden", "2026-07-06"),
    ] {
        let (rows, _) = one_pass(language, query);
        let [_, row] = rows.as_slice() else { panic!("{language} {query}: {rows:?}") };
        assert_eq!((row.0.as_str(), row.1, row.3), (offset, TimeKind::DateRange, day(start)), "{language} {query}");
    }
}

/// `from` before an offset is the word of `logs from 3 weeks ago`: the
/// profile filters on the period, and the one-pass bound starts where
/// the period does, for a digit and for a word alike.
#[test]
fn from_before_an_offset_starts_at_its_period() {
    let day = |s: &str| Some(local(&format!("{s}T00:00")));
    for (query, offset, start, end, grain) in [
        ("logs from 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29", TimeGrain::Week),
        ("logs from three weeks ago", "three weeks ago", "2026-06-22", "2026-06-29", TimeGrain::Week),
        ("logs from a month ago", "a month ago", "2026-06-01", "2026-07-01", TimeGrain::Month),
    ] {
        assert_eq!(profile(query), [(offset.to_owned(), day(start), day(end), grain)], "{query}");
        let (rows, free) = one_pass("en", query);
        let [row] = rows.as_slice() else { panic!("{query}: {rows:?}") };
        assert_eq!(
            (row.0.as_str(), row.2, row.3, row.4),
            (format!("from {offset}").as_str(), QueryComparisonOp::Gte, day(start), None),
            "{query}"
        );
        assert_eq!(free, "logs", "{query}");
    }
}

/// A compound count lands on its day however its parts are joined: a
/// comma, `and`, or a space.
#[test]
fn a_compound_count_keeps_its_day() {
    let day = |s: &str| Some(local(&format!("{s}T00:00")));
    for (language, query, start) in [
        ("en", "2 years, 3 months ago", "2024-04-14"),
        ("en", "a year, a month ago", "2025-06-14"),
        ("en", "in 2 years, 3 months", "2028-10-14"),
        ("en", "2 years 3 months ago", "2024-04-14"),
        ("en", "a year and a month ago", "2025-06-14"),
        ("es", "hace 2 años, 3 meses", "2024-04-14"),
        ("es", "en 2 años, 3 meses", "2028-10-14"),
        ("es", "hace dos años y tres meses", "2024-04-14"),
        ("nl", "2 jaar, 3 maanden geleden", "2024-04-14"),
        ("nl", "over 2 jaar, 3 maanden", "2028-10-14"),
    ] {
        let (rows, free) = one_pass(language, query);
        let [row] = rows.as_slice() else { panic!("{language} {query}: {rows:?}") };
        let end = day(start).map(|s| s + 86_400);
        assert_eq!(
            (row.0.as_str(), row.1, row.3, row.4, row.5),
            (query, TimeKind::Date, day(start), end, TimeGrain::Day),
            "{language} {query}"
        );
        assert_eq!(free, "", "{language} {query}");
    }
}

/// A count of several words is still one count.
#[test]
fn a_count_of_several_words_is_the_period() {
    use TimeGrain::{Month, Week};
    for (language, query, start, end, grain) in [
        ("en", "twenty five weeks ago", "2026-01-19", "2026-01-26", Week),
        ("en", "one hundred and five weeks ago", "2024-07-08", "2024-07-15", Week),
        ("en", "in twenty-five months", "2028-08-01", "2028-09-01", Month),
        ("es", "hace veinticinco semanas", "2026-01-19", "2026-01-26", Week),
        ("es", "hace ciento veinte y cinco meses", "2016-02-01", "2016-03-01", Month),
        ("nl", "vijfentwintig weken geleden", "2026-01-19", "2026-01-26", Week),
        ("nl", "een paar weken geleden", "2026-06-29", "2026-07-06", Week),
    ] {
        period(language, query, query, start, end, grain, "");
    }
}

/// Words that only look like a cue give no period.
#[test]
fn a_cue_without_an_offset_adds_no_period() {
    for (language, query) in [
        ("en", "in 2015"),
        ("en", "in 3 parts"),
        ("en", "half a year ago"),
        ("es", "en 2015"),
        ("es", "en 3 partes"),
        ("es", "hace mes"),
        ("nl", "in 2015"),
        ("nl", "anderhalve maand geleden"),
    ] {
        let (rows, _) = one_pass(language, query);
        assert!(
            rows.iter().all(|r| !matches!(r.5, TimeGrain::Week | TimeGrain::Month | TimeGrain::Quarter)),
            "{language} {query}: {rows:?}"
        );
    }
}

/// In a document the mention stays the day the offset lands on.
#[test]
fn the_document_grammars_mark_the_day() {
    for (grammar, text, day) in [
        (TimeAnnotator::english(), "a month ago", "2026-06-14"),
        (TimeAnnotator::english(), "in a week", "2026-07-21"),
        (TimeAnnotator::spanish(), "hace 3 meses", "2026-04-14"),
        (TimeAnnotator::dutch(), "3 maanden geleden", "2026-04-14"),
        (TimeAnnotator::dutch(), "over 3 weken", "2026-08-04"),
    ] {
        let times = grammar.find(text, ViewId::SOURCE, Some(DateTime::midnight(reference())));
        let found: Vec<_> = times
            .spans
            .iter()
            .map(|(ix, span)| {
                let time = times.get(ix);
                (&text[span.range()], time.grain, time.start, time.timex)
            })
            .collect();
        assert_eq!(found, [(text, TimeGrain::Day, Some(local(&format!("{day}T00:00"))), day)], "{text}");
    }
}

/// A noun of the search that ends in a day word (`release date`, `per day`)
/// and a length beside the offset leave it its period: only `this`, `that`
/// or `same` before the day word, or a time of day, name one day.
#[test]
fn a_field_noun_or_a_length_beside_the_offset_leaves_its_period() {
    let day = |s: &str| Some(local(&format!("{s}T00:00")));
    let rows = [
        ("en", "release date 2 years ago", "2 years ago", "2024-01-01", "2025-01-01"),
        ("en", "start date 2 weeks ago", "2 weeks ago", "2026-06-29", "2026-07-06"),
        ("en", "due date 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("en", "publish date 3 months ago", "3 months ago", "2026-04-01", "2026-05-01"),
        ("en", "response time 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("en", "screen time three weeks ago", "three weeks ago", "2026-06-22", "2026-06-29"),
        ("en", "sales per day 3 months ago", "3 months ago", "2026-04-01", "2026-05-01"),
        ("en", "orders per day 2 weeks ago", "2 weeks ago", "2026-06-29", "2026-07-06"),
        ("en", "last time 3 months ago", "3 months ago", "2026-04-01", "2026-05-01"),
        ("en", "any time 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("en", "every day 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("es", "fecha de entrega hace 3 semanas", "hace 3 semanas", "2026-06-22", "2026-06-29"),
        ("nl", "leverdatum 3 weken geleden", "3 weken geleden", "2026-06-22", "2026-06-29"),
        ("en", "calls over 30 minutes 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("en", "calls longer than 30 minutes 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("en", "calls over 30 minutes a week ago", "a week ago", "2026-07-06", "2026-07-13"),
        ("en", "downtime of 2 hours 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("en", "meetings 2 hours 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("en", "3 hours 1 week ago", "1 week ago", "2026-07-06", "2026-07-13"),
        ("en", "1 week ago 2 hours", "1 week ago", "2026-07-06", "2026-07-13"),
        ("en", "3 weeks ago, 2 hours", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("es", "llamadas de más de 30 minutos hace 3 semanas", "hace 3 semanas", "2026-06-22", "2026-06-29"),
    ];
    for (language, query, offset, start, end) in rows {
        let (found, _) = one_pass(language, query);
        let row = found.iter().find(|r| r.0 == offset).unwrap_or_else(|| panic!("{language} {query}: {found:?}"));
        assert_eq!((row.1, row.3, row.4), (TimeKind::DateRange, day(start), day(end)), "{language} {query}");
        if language == "en" {
            let listed = profile(query);
            let row = listed.iter().find(|r| r.0 == offset).unwrap_or_else(|| panic!("{query}: {listed:?}"));
            assert_eq!((row.1, row.2), (day(start), day(end)), "profile {query}");
        }
    }
    // The pointing word still names the day, with a comma after it too.
    for (language, query, offset, start) in [
        ("en", "that day a year ago", "a year ago", "2025-07-14"),
        ("en", "this day, a year ago", "a year ago", "2025-07-14"),
        ("es", "el mismo día hace un año", "hace un año", "2025-07-14"),
        ("nl", "dezelfde dag een jaar geleden", "een jaar geleden", "2025-07-14"),
    ] {
        let (found, _) = one_pass(language, query);
        let row = found.iter().find(|r| r.0 == offset).unwrap_or_else(|| panic!("{language} {query}: {found:?}"));
        assert_eq!((row.1, row.3, row.5), (TimeKind::Date, day(start), TimeGrain::Day), "{language} {query}");
    }
}
