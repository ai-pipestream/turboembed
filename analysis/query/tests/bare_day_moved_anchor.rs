//! A bare day of the month after a moved-day cue anchors the move, so
//! `de hoy a 9 días después de 15` is one range bound to the day the move
//! lands on, with no free text, in both public profiles' Spanish path.
//! The invalid day, the clock and duration objects, the month forms and
//! the relative-day anchors keep their readings. Covers the lossy
//! middle ground filed as ai-pipestream/turboembed #4179.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn day(s: &str) -> i64 {
    DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds()
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each temporal filter as (surface, comparison, start, end), after
/// checking that no two filter spans overlap, with the free text.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    for (i, a) in plan.filters.iter().enumerate() {
        for b in &plan.filters[i + 1..] {
            assert!(a.span.end <= b.span.start || b.span.end <= a.span.start, "{query}: {a:?} overlaps {b:?}");
        }
    }
    let rows = plan
        .filters
        .iter()
        .map(|f| {
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
            (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

/// The reference is Tuesday 2026-07-14: the next 15th is 2026-07-15, the
/// next 3rd is 2026-08-03 and the next 10th is 2026-08-10, so nine days
/// after each lands on 2026-07-24, 2026-08-12 and 2026-08-19.
#[test]
fn a_bare_day_of_the_month_binds_the_moved_day_end_to_end() {
    let want: &[(&str, &str)] = &[
        ("de hoy a 9 días después de 15", "2026-07-25"),
        ("de hoy a 9 días después de 3", "2026-08-13"),
        ("de hoy a 9 días después del diez", "2026-08-20"),
        ("de hoy a 9 días después del 15", "2026-07-25"),
        ("desde hoy hasta 9 días después de 15", "2026-07-25"),
        ("entre hoy y 9 días después de 15", "2026-07-25"),
        ("de hoy a 9 días a partir de 15", "2026-07-25"),
    ];
    let mut wrong = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for &(query, end) in want {
            let row = (query.to_owned(), QueryComparisonOp::Range, Some(day("2026-07-14")), Some(day(end)));
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], String::new()) {
                wrong.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: [{row:?}]"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// The cue's object must anchor the move or stay out of the window: an
/// invalid day keeps the cut and never reaches the range end.
#[test]
fn an_invalid_day_keeps_the_cut_and_stays_out_of_the_plan() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        let (got, free) = rows(&analyzer, "de hoy a 9 días después de 32");
        assert!(got.iter().all(|r| r.0 != "de hoy a 9 días después"), "{language}: {got:?}");
        assert!(got.iter().all(|r| r.2 != Some(day("2026-07-24")) || r.0.contains("32")), "{language}: {got:?}");
        assert!(free.contains("32"), "{language}: free {free:?}");
    }
}

/// A backward window plans nothing, as it does with a relative anchor:
/// nine days before the next 15th precedes today, so the whole window
/// stays free text, matching `de hoy a 9 días antes de hoy`. The moved
/// day alone still plans its own range.
#[test]
fn a_backward_window_plans_nothing_like_the_relative_sibling() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for query in ["de hoy a 9 días antes de 15", "de hoy a 9 días antes de hoy"] {
            let (got, free) = rows(&analyzer, query);
            assert!(got.is_empty(), "{language} {query}: {got:?}");
            assert!(!free.is_empty(), "{language} {query}: {free:?}");
        }
        let row = (
            "9 días antes de 15".to_owned(),
            QueryComparisonOp::Range,
            Some(day("2026-07-06")),
            Some(day("2026-07-07")),
        );
        assert_eq!(rows(&analyzer, "9 días antes de 15"), (vec![row], String::new()), "{language}");
    }
}

/// Clock and counted-length objects after the cue keep the cut and their
/// own filters, exactly as the bare clock and bare year do.
#[test]
fn clock_and_duration_objects_keep_the_cut() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        let (got, _) = rows(&analyzer, "de hoy a 9 días después de las 3");
        let surfaces: Vec<&str> = got.iter().map(|r| r.0.as_str()).collect();
        assert_eq!(surfaces, ["hoy", "9 días", "después de las 3"], "{language}: {got:?}");
        assert_eq!((got[2].1, got[2].2), (QueryComparisonOp::Gt, Some(3 * 3600)), "{language}: {got:?}");

        let (got, free) = rows(&analyzer, "de hoy a 9 días después de 15:30");
        let surfaces: Vec<&str> = got.iter().map(|r| r.0.as_str()).collect();
        assert_eq!(surfaces, ["hoy", "9 días", "después de 15:30"], "{language}: {got:?}");
        assert_eq!((got[2].1, got[2].2), (QueryComparisonOp::Gt, Some(15 * 3600 + 30 * 60)), "{language}: {got:?}");
        assert_eq!(free, if language == "en" { "de" } else { "" }, "{language}: {free:?}");
    }
}

/// The article form with its month binds unchanged, and a bare day after
/// a cue alone plans nothing.
#[test]
fn month_forms_and_the_standalone_cue_keep_their_readings() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, end) in [
            ("de hoy a 9 días después de 15 de agosto", "2026-08-25"),
            ("de hoy a 9 días después del 15 de agosto", "2026-08-25"),
            ("de hoy a 9 días después del 10 de julio", "2027-07-20"),
        ] {
            let row = (query.to_owned(), QueryComparisonOp::Range, Some(day("2026-07-14")), Some(day(end)));
            assert_eq!(rows(&analyzer, query), (vec![row], String::new()), "{language}");
        }
        let (got, free) = rows(&analyzer, "después de 15");
        assert!(got.is_empty(), "{language}: {got:?}");
        assert!(!free.is_empty(), "{language}: {free:?}");
    }
}

/// Relative days still anchor the move, the contrast case from the
/// issue: three filters, the relation bound on its own.
#[test]
fn relative_day_and_weekday_objects_keep_their_readings() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        let moved = rows(&analyzer, "de hoy a 9 días después de hoy");
        let row = (
            "de hoy a 9 días después de hoy".to_owned(),
            QueryComparisonOp::Range,
            Some(day("2026-07-14")),
            Some(day("2026-07-24")),
        );
        assert_eq!(moved, (vec![row], String::new()), "{language}");

        let lunes = rows(&analyzer, "de hoy a 9 días después de este lunes");
        let row = (
            "de hoy a 9 días después de este lunes".to_owned(),
            QueryComparisonOp::Range,
            Some(day("2026-07-14")),
            Some(day("2026-07-23")),
        );
        assert_eq!(lunes, (vec![row], String::new()), "{language}");
    }
}
