//! The end of a day said before its day (`end of the day tomorrow`,
//! #3481) or in Spanish (`al final de mañana`, #3480), and the late part
//! of a day (`late tomorrow`, #3479), as query filters.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type Row = (QueryComparisonOp, Option<i64>, Option<i64>, Option<i64>);

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// The comparison, bounds and duration of the query's one temporal filter.
fn row(language: &str, query: &str) -> Row {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(temporal) = &filter.payload else { panic!("{filter:?}") };
    (filter.comparison, temporal.start_epoch_seconds, temporal.end_epoch_seconds, temporal.duration_ms)
}

fn last_second(day: &str, next: &str) -> Row {
    let (start, end) = (local(&format!("{day}T23:59:59")), local(&format!("{next}T00:00")));
    (QueryComparisonOp::Range, Some(start), Some(end), Some(1_000))
}

fn span(start: &str, end: &str) -> Row {
    let (start, end) = (local(start), local(end));
    (QueryComparisonOp::Range, Some(start), Some(end), Some((end - start) * 1_000))
}

#[test]
fn a_day_after_end_of_the_day_is_the_day_that_ends() {
    let tomorrow = last_second("2026-07-15", "2026-07-16");
    assert_eq!(row("en", "end of tomorrow"), tomorrow);
    for query in ["end of the day tomorrow", "end of day tomorrow", "The end of the day tomorrow", "eod tomorrow"] {
        assert_eq!(row("en", query), tomorrow, "{query}");
    }
    let monday = last_second("2026-07-20", "2026-07-21");
    assert_eq!(row("en", "end of the day on monday"), monday);
    assert_eq!(row("en", "end of the day july 20"), monday);
    // A relation before the longer wording bounds the same day.
    let midnight = Some(local("2026-07-16T00:00"));
    for (query, same) in [
        ("before the end of the day tomorrow", "before the end of tomorrow"),
        ("after the end of the day tomorrow", "after the end of tomorrow"),
        ("by end of day tomorrow", "by the end of tomorrow"),
    ] {
        assert_eq!(row("en", query), row("en", same), "{query}");
    }
    assert_eq!(row("en", "before the end of the day tomorrow"), (QueryComparisonOp::Lt, None, midnight, None));
    assert_eq!(row("en", "after the end of the day tomorrow"), (QueryComparisonOp::Gte, midnight, None, None));
}

#[test]
fn a_week_after_end_of_the_day_stays_a_filter_of_its_own() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let plan = analyzer.analyze("end of the day next week").unwrap();
    let surfaces: Vec<_> = plan.filters.iter().map(|f| f.surface.as_str()).collect();
    assert_eq!(surfaces, ["end of the day", "next week"]);
}

#[test]
fn late_before_a_day_is_its_second_half() {
    for (query, noon, midnight) in [
        ("late tomorrow", "2026-07-15T12:00", "2026-07-16T00:00"),
        ("late today", "2026-07-14T12:00", "2026-07-15T00:00"),
        ("late monday", "2026-07-20T12:00", "2026-07-21T00:00"),
        ("the late tomorrow", "2026-07-15T12:00", "2026-07-16T00:00"),
    ] {
        assert_eq!(row("en", query), span(noon, midnight), "{query}");
    }
    assert_eq!(row("en", "late tomorrow"), row("en", "later tomorrow"));
    let midnight = Some(local("2026-07-16T00:00"));
    assert_eq!(row("en", "after late tomorrow"), (QueryComparisonOp::Gte, midnight, None, None));
    // A month keeps its end portion, from the 16th.
    assert_eq!(row("en", "late july"), span("2026-07-16T00:00", "2026-08-01T00:00"));
}

#[test]
fn spanish_portion_words_reach_the_grammar() {
    let tomorrow = last_second("2026-07-15", "2026-07-16");
    for query in [
        "al final de mañana",
        "a final de mañana",
        "del final de mañana",
        "a finales de mañana",
        "final de mañana",
        "fin de mañana",
    ] {
        assert_eq!(row("es", query), tomorrow, "{query}");
    }
    for query in ["al final del día de mañana", "al final del dia mañana"] {
        assert_eq!(row("es", query), tomorrow, "{query}");
    }
    assert_eq!(row("es", "al final del día de hoy"), last_second("2026-07-14", "2026-07-15"));
    assert_eq!(row("es", "al final de hoy"), last_second("2026-07-14", "2026-07-15"));
    assert_eq!(row("es", "al final del lunes"), last_second("2026-07-20", "2026-07-21"));
    for (query, start, end) in [
        ("al final de julio", "2026-07-16T00:00", "2026-08-01T00:00"),
        ("a final de julio", "2026-07-16T00:00", "2026-08-01T00:00"),
        ("del final de julio", "2026-07-16T00:00", "2026-08-01T00:00"),
        ("reuniones a final de julio", "2026-07-16T00:00", "2026-08-01T00:00"),
        ("informe del final de julio", "2026-07-16T00:00", "2026-08-01T00:00"),
        ("a final de mes", "2026-07-16T00:00", "2026-08-01T00:00"),
        ("del final de mes", "2026-07-16T00:00", "2026-08-01T00:00"),
        ("a finales de julio", "2026-07-16T00:00", "2026-08-01T00:00"),
        ("a principios de julio", "2026-07-01T00:00", "2026-07-16T00:00"),
        ("al inicio de julio", "2026-07-01T00:00", "2026-07-16T00:00"),
        ("a comienzos de julio", "2026-07-01T00:00", "2026-07-16T00:00"),
        ("a mediados de julio", "2026-07-10T00:00", "2026-07-21T00:00"),
    ] {
        assert_eq!(row("es", query), span(start, end), "{query}");
    }
    let aug = Some(local("2026-08-01T00:00"));
    assert_eq!(row("es", "antes del final de julio"), (QueryComparisonOp::Lt, None, aug, None));
    assert_eq!(row("es", "después del final de julio"), (QueryComparisonOp::Gte, aug, None, None));
    // The day and the month alone are whole.
    assert_eq!(row("es", "mañana"), span("2026-07-15T00:00", "2026-07-16T00:00"));
    assert_eq!(row("es", "julio"), span("2026-07-01T00:00", "2026-08-01T00:00"));
}

#[test]
fn deadline_prefixes_keep_the_named_day_bound() {
    let midnight = Some(local("2026-07-16T00:00"));
    for query in ["no later than the end of the day tomorrow", "earlier than the end of the day tomorrow"] {
        assert_eq!(row("en", query), (QueryComparisonOp::Lt, None, midnight, None), "{query}");
    }
    assert_eq!(row("en", "later than the end of the day tomorrow"), (QueryComparisonOp::Gte, midnight, None, None),);
}

#[test]
fn spanish_adjectival_final_stays_in_the_search_text() {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    for query in ["informe final de julio", "la final de julio"] {
        assert_eq!(row("es", query), span("2026-07-01T00:00", "2026-08-01T00:00"), "{query}");
        assert!(analyzer.analyze(query).unwrap().free_text.split_whitespace().any(|word| word == "final"), "{query}");
    }
}

#[test]
fn before_the_eod_uses_the_named_day() {
    let midnight = Some(local("2026-07-16T00:00"));
    assert_eq!(row("en", "before the eod tomorrow"), (QueryComparisonOp::Lt, None, midnight, None));
}

/// `fin de semana` is the weekend. With `fin` in the query window it must
/// not become the end of this week, Thursday to Sunday.
#[test]
fn fin_de_semana_is_no_end_of_the_week() {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let saturday = local("2026-07-18T00:00");
    for query in ["fin de semana", "el fin de semana", "fin de semana que viene", "el fin de semana que viene"] {
        for filter in &analyzer.analyze(query).unwrap().filters {
            let StructuredFilterPayload::Temporal(temporal) = &filter.payload else { continue };
            assert!(temporal.start_epoch_seconds.is_none_or(|s| s >= saturday), "{query}: {filter:?}");
        }
    }
    assert_eq!(row("es", "este fin de semana"), span("2026-07-18T00:00", "2026-07-20T00:00"));
    assert_eq!(row("es", "fin de mes"), span("2026-07-16T00:00", "2026-08-01T00:00"));
}

#[test]
fn a_part_of_day_after_end_of_the_day_keeps_its_day() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let today_end = last_second("2026-07-14", "2026-07-15");
    for (query, want_surfaces, want_second) in [
        (
            "end of the day on monday morning",
            ["end of the day", "on monday morning"],
            span("2026-07-20T08:00", "2026-07-20T12:00"),
        ),
        (
            "end of the day tomorrow evening",
            ["end of the day", "tomorrow evening"],
            span("2026-07-15T16:00", "2026-07-15T20:00"),
        ),
        (
            "end of the day on monday in the morning",
            ["end of the day", "on monday in the morning"],
            span("2026-07-20T08:00", "2026-07-20T12:00"),
        ),
        ("eod tomorrow at night", ["eod", "tomorrow at night"], span("2026-07-15T20:00", "2026-07-16T00:00")),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let got: Vec<(String, Row)> = plan
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{f:?}") };
                (f.surface.clone(), (f.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.duration_ms))
            })
            .collect();
        assert_eq!(
            got,
            vec![(want_surfaces[0].to_owned(), today_end), (want_surfaces[1].to_owned(), want_second)],
            "{query}"
        );
    }
    // Without a following part of day (or separated by punctuation), the day ends.
    assert_eq!(row("en", "end of the day on monday"), last_second("2026-07-20", "2026-07-21"));
    let plan = analyzer.analyze("end of the day on monday, morning").unwrap();
    let surfaces: Vec<_> = plan.filters.iter().map(|f| f.surface.as_str()).collect();
    assert_eq!(surfaces, ["end of the day on monday", "morning"]);
}
