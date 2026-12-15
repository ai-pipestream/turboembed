//! A day range followed by a time of day reads as the range and the time:
//! `de lunes a viernes a las 5 de la tarde` keeps Monday to Friday and the
//! clock with its own words, in both default profiles, as `monday to
//! friday at 5pm` does. The range is not cut to its first day by a reading
//! of its last day with the clock.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

const HOUR: i64 = 3_600;

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let mut last_end = 0;
    let rows = plan
        .filters
        .iter()
        .map(|f| {
            assert!(f.span.start >= last_end, "{query}: overlapping filters {:?}", plan.filters);
            last_end = f.span.end;
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
            (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

fn monday_to_friday(surface: &str) -> Row {
    (surface.to_owned(), QueryComparisonOp::Range, Some(local("2026-07-13T00:00")), Some(local("2026-07-18T00:00")))
}

fn clock(surface: &str, from: i64, to: i64) -> Row {
    (surface.to_owned(), QueryComparisonOp::Range, Some(from), Some(to))
}

#[test]
fn a_day_range_keeps_both_days_before_a_clock() {
    for (query, range, time, from, to) in [
        (
            "del lunes al viernes a las 5 de la tarde",
            "del lunes al viernes",
            "a las 5 de la tarde",
            17 * HOUR,
            18 * HOUR,
        ),
        ("de lunes a viernes a las 5 de la tarde", "de lunes a viernes", "a las 5 de la tarde", 17 * HOUR, 18 * HOUR),
        ("lunes a viernes a las 5 de la tarde", "lunes a viernes", "a las 5 de la tarde", 17 * HOUR, 18 * HOUR),
        (
            "desde el lunes hasta el viernes a las 5 de la tarde",
            "desde el lunes hasta el viernes",
            "a las 5 de la tarde",
            17 * HOUR,
            18 * HOUR,
        ),
        (
            "entre el lunes y el viernes a las 5 de la tarde",
            "entre el lunes y el viernes",
            "a las 5 de la tarde",
            17 * HOUR,
            18 * HOUR,
        ),
        ("de lunes a viernes, a las 5 de la tarde", "de lunes a viernes", "a las 5 de la tarde", 17 * HOUR, 18 * HOUR),
        ("de lunes a viernes a la 1 de la tarde", "de lunes a viernes", "a la 1 de la tarde", 13 * HOUR, 14 * HOUR),
        ("de lunes a viernes a las 17:30", "de lunes a viernes", "a las 17:30", 17 * HOUR + 1_800, 17 * HOUR + 1_860),
        ("del lunes al viernes a las 5", "del lunes al viernes", "a las 5", 5 * HOUR, 6 * HOUR),
        ("desde el lunes hasta el viernes a las 5", "desde el lunes hasta el viernes", "a las 5", 5 * HOUR, 6 * HOUR),
        ("del lunes al viernes por la tarde", "del lunes al viernes", "por la tarde", 16 * HOUR, 20 * HOUR),
        ("del lunes al viernes de las 9 a las 17", "del lunes al viernes", "de las 9 a las 17", 9 * HOUR, 17 * HOUR),
        ("monday to friday at 5pm", "monday to friday", "at 5pm", 17 * HOUR, 18 * HOUR),
        ("monday to friday at 5 in the afternoon", "monday to friday", "at 5 in the afternoon", 17 * HOUR, 18 * HOUR),
        ("mon to fri at 5:30pm", "mon to fri", "at 5:30pm", 17 * HOUR + 1_800, 17 * HOUR + 1_860),
    ] {
        for lang in ["en", "es"] {
            let (got, free_text) = rows(&analyzer(lang), query);
            assert_eq!(got, vec![monday_to_friday(range), clock(time, from, to)], "{lang}: {query}");
            assert!(
                !free_text.split_whitespace().any(|w| matches!(w, "a" | "la" | "las" | "at" | "por" | "de")),
                "{lang}: {query}: {free_text:?}"
            );
        }
    }
}

#[test]
fn a_range_to_this_or_next_weekday_keeps_both_days_before_a_clock() {
    let next_week = |surface: &str| {
        (surface.to_owned(), QueryComparisonOp::Range, Some(local("2026-07-20T00:00")), Some(local("2026-07-25T00:00")))
    };
    for (query, range, time) in [
        (
            "monday to this friday at 5 in the afternoon",
            monday_to_friday("monday to this friday"),
            "at 5 in the afternoon",
        ),
        ("monday to next friday at 5 in the afternoon", next_week("monday to next friday"), "at 5 in the afternoon"),
        (
            "de lunes a este viernes a las 5 de la tarde",
            monday_to_friday("de lunes a este viernes"),
            "a las 5 de la tarde",
        ),
    ] {
        for lang in ["en", "es"] {
            let (got, free_text) = rows(&analyzer(lang), query);
            assert_eq!(got, vec![range.clone(), clock(time, 17 * HOUR, 18 * HOUR)], "{lang}: {query}");
            assert_eq!(free_text, "", "{lang}: {query}");
        }
    }
}

/// A Spanish date range reserves its own selection (`reserve_time`), so
/// the clock after it is read alone, without its cue words, as `a las
/// 17:00` and `a las 17h` read there.
#[test]
fn a_date_range_keeps_its_last_day_before_a_clock() {
    let query = "del 1 al 3 de julio a las 5 de la tarde";
    for lang in ["en", "es"] {
        let (got, _) = rows(&analyzer(lang), query);
        assert_eq!(
            got,
            vec![
                (
                    "del 1 al 3 de julio".to_owned(),
                    QueryComparisonOp::Range,
                    Some(local("2026-07-01T00:00")),
                    Some(local("2026-07-04T00:00"))
                ),
                clock("5 de la tarde", 17 * HOUR, 18 * HOUR),
            ],
            "{lang}"
        );
    }
}

#[test]
fn a_day_with_a_clock_alone_stays_one_reading() {
    for lang in ["en", "es"] {
        let analyzer = analyzer(lang);
        let (got, _) = rows(&analyzer, "viernes a las 5 de la tarde");
        assert_eq!(
            got,
            vec![clock("viernes a las 5 de la tarde", local("2026-07-17T17:00"), local("2026-07-17T18:00"))],
            "{lang}"
        );
        let (got, _) = rows(&analyzer, "hasta el viernes a las 5 de la tarde");
        assert_eq!(
            got,
            vec![(
                "hasta el viernes a las 5 de la tarde".to_owned(),
                QueryComparisonOp::Lt,
                None,
                Some(local("2026-07-17T17:00"))
            )],
            "{lang}"
        );
    }
}
