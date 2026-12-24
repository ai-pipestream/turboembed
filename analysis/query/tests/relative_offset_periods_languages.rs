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
        ("en", "from a month ago", Day, Gte, day("2026-06-14"), None),
        ("en", "from in a week", Day, Gte, day("2026-07-21"), None),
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
        ("en", "a month ago at noon", "a month ago", "2026-06-14", "noon"),
        ("en", "a week ago today", "a week ago", "2026-07-07", "today"),
        ("en", "in a month in june", "in a month", "2026-08-14", "in june"),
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
    // A filter that is only listed beside the offset leaves it its period.
    for (language, query, at, start, end) in [
        ("en", "last week and a month ago", 1, "2026-06-01", "2026-07-01"),
        ("en", "a month ago, 2025", 0, "2026-06-01", "2026-07-01"),
        ("es", "hace 3 meses, 2025", 0, "2026-04-01", "2026-05-01"),
        ("nl", "3 maanden geleden, 2025", 0, "2026-04-01", "2026-05-01"),
    ] {
        let (rows, _) = one_pass(language, query);
        assert_eq!((rows[at].1, rows[at].3, rows[at].4), (TimeKind::DateRange, day(start), day(end)), "{query}");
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
