//! A Spanish clock takes the part of the day after it with `en la`
//! (`a las 3 en la tarde`) and `pasado el mediodía`, as it does with `de
//! la`, `por la` and `a la`: the hour and the part are one time, and a
//! weekday after them dates it. The clock and the part never stand apart
//! as two filters. Reference: 2026-07-14.

use turbo_analysis::ViewId;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

/// Each text is one time: its surface, TIMEX and start, the same in the
/// document grammar, the query grammar and a query, where it lasts one
/// hour and leaves no free text.
fn check(cases: &[(&str, &str, &str, &str)]) {
    let date = Date::new(2026, 7, 14).unwrap();
    let grammars = [("document", TimeAnnotator::spanish()), ("query", TimeAnnotator::spanish_for_queries())];
    let mut misses = Vec::new();
    for &(text, surface, timex, start) in cases {
        let start = DateTime::parse(start).unwrap().local_seconds();
        for (mode, grammar) in &grammars {
            let times = grammar.find(text, ViewId::SOURCE, Some(DateTime::midnight(date)));
            let got: Vec<_> = times
                .spans
                .iter()
                .map(|(ix, span)| (&text[span.range()], times.get(ix).timex, times.get(ix).start))
                .collect();
            if got != [(surface, timex, Some(start))] {
                misses.push(format!("{mode} grammar {text:?}: got {got:?}"));
            }
        }
        for language in ["en", "es", "nl"] {
            let analyzer = OnePassQueryAnalyzer::builder()
                .with_default_language(language)
                .with_reference_date(date)
                .build()
                .unwrap();
            let plan = analyzer.analyze(text).unwrap();
            let got: Vec<_> = plan
                .filters
                .iter()
                .map(|f| {
                    let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{language} {text:?}: {f:?}") };
                    assert_eq!(&text[f.span.range()], f.surface, "{language} {text:?}");
                    let bounds = (t.start_epoch_seconds, t.end_epoch_seconds);
                    (f.surface.as_str(), f.comparison, t.value_text.as_str(), bounds)
                })
                .collect();
            let want = [(surface, QueryComparisonOp::Range, timex, (Some(start), Some(start + 3600)))];
            if got != want {
                misses.push(format!("{language} query {text:?}: got {got:?}, want {want:?}"));
            }
            if language == "es" && !plan.free_text.is_empty() {
                misses.push(format!("{language} query {text:?}: free {:?}", plan.free_text));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn en_la_and_pasado_el_mediodia_complete_the_clock_before_them() {
    check(&[
        ("a las 3 en la tarde", "3 en la tarde", "T15", "1970-01-01T15:00"),
        ("a las 3 en la noche", "3 en la noche", "T03", "1970-01-01T03:00"),
        ("a las 3 en la mañana", "3 en la mañana", "T03", "1970-01-01T03:00"),
        ("a las 3 en la madrugada", "3 en la madrugada", "T03", "1970-01-01T03:00"),
        ("a las 3 pasado el mediodia", "3 pasado el mediodia", "T15", "1970-01-01T15:00"),
        ("a las 3 pasado el mediodía", "3 pasado el mediodía", "T15", "1970-01-01T15:00"),
        ("a las 3 en la tarde del lunes", "3 en la tarde del lunes", "XXXX-WXX-1T15", "2026-07-20T15:00"),
    ]);
}

/// The shapes `en la` joins read the same time.
#[test]
fn the_other_part_of_day_links_read_the_same_time() {
    check(&[
        ("a las 3 de la tarde", "3 de la tarde", "T15", "1970-01-01T15:00"),
        ("a las 3 por la tarde", "3 por la tarde", "T15", "1970-01-01T15:00"),
        ("a las 3 a la tarde", "3 a la tarde", "T15", "1970-01-01T15:00"),
    ]);
}

/// A spelled hour above twelve composes with the part of the day exactly
/// as its digit does (#4042), in the document grammar, the query grammar
/// and a query.
#[test]
fn spelled_hours_above_twelve_compose_like_their_digits() {
    check(&[
        ("a las quince de la tarde", "quince de la tarde", "T15", "1970-01-01T15:00"),
        ("a las catorce de la tarde", "catorce de la tarde", "T14", "1970-01-01T14:00"),
        ("a las quince por la tarde", "quince por la tarde", "T15", "1970-01-01T15:00"),
    ]);
}
