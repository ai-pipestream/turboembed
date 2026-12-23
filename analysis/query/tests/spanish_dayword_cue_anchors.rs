//! Every Spanish DAYWORD the grammar's lexicon holds anchors a moved-day
//! range (#4175): `antier` (-2, the same reading as `anteayer`) and
//! `anoche` (-1, the same day as `ayer`) join `ahora`, `anteayer`, `ayer`,
//! `hoy` and `mañana` in the `moves_duration` object check, so
//! `de hoy a 9 días después de antier` is one moved-day range exactly like
//! its `anteayer` twin. `anoche` keeps its own night filter, as the
//! grammar reads it as a part of the day, while the counted range absorbs
//! the cue with the night before today as its anchor. `pasado` before a
//! weekday (`del pasado lunes`) binds through the day-picker skip and
//! reads like `del lunes pasado`; non-day objects (`la semana pasada`,
//! a bare year) still cut. The rows run through the one-pass analyzer in
//! the es, en and nl default profiles and through the query analysis
//! profile with exact spans.

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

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

/// A profile temporal filter: surface, span start and end, and the bounds.
type ProfileRow = (String, usize, usize, Option<i64>, Option<i64>);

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

fn moved(surface: &str, start: &str, end: &str) -> Row {
    (surface.to_owned(), QueryComparisonOp::Range, Some(day(start)), Some(day(end)))
}

/// A moved-day range with explicit epoch bounds, for ends the day helper
/// cannot name (the night before today and the weekday-anchor rows).
fn moved_epochs(surface: &str, start: i64, end: i64) -> Row {
    (surface.to_owned(), QueryComparisonOp::Range, Some(start), Some(end))
}

fn eq(surface: &str) -> Row {
    (surface.to_owned(), QueryComparisonOp::Eq, None, None)
}

fn clock(surface: &str, op: QueryComparisonOp, seconds: i64) -> Row {
    let (start, end) = match op {
        QueryComparisonOp::Gt | QueryComparisonOp::Gte => (Some(seconds), None),
        _ => (None, Some(seconds)),
    };
    (surface.to_owned(), op, start, end)
}

/// A case runs in the es, en and nl default profiles, which all reach the
/// Spanish grammar path; the rows are the same and each profile pins its
/// own free text.
fn check(cases: &[(&str, Vec<Row>, &str, &str, &str)]) {
    for (language, free_at) in [("es", 2), ("en", 3), ("nl", 4)] {
        let analyzer = analyzer(language);
        let mut wrong = Vec::new();
        for case in cases {
            let (query, want, frees) = (case.0, &case.1, [&case.2, &case.3, &case.4]);
            let got = rows(&analyzer, query);
            if got != (want.clone(), frees[free_at - 2].to_string()) {
                wrong.push(format!(
                    "{language} {query:?}\n  got:  {got:?}\n  want: {want:?}, free {:?}",
                    frees[free_at - 2]
                ));
            }
        }
        assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
    }
}

/// The DAYWORD anchors: `antier` and `anoche` bind the moved-day range
/// like their twins `anteayer` and `ayer`, `pasado lunes` reads like
/// `lunes pasado`, and the long-standing anchors keep their ranges.
#[test]
fn dayword_objects_bind_the_moved_day() {
    let hoy = day("2026-07-14");
    let cases = [
        (
            "de hoy a 9 días después de anteayer",
            vec![moved("de hoy a 9 días después de anteayer", "2026-07-14", "2026-07-22")],
            "",
            "",
            "",
        ),
        // #4175: `antier` is the same DAYWORD reading as `anteayer`.
        (
            "de hoy a 9 días después de antier",
            vec![moved("de hoy a 9 días después de antier", "2026-07-14", "2026-07-22")],
            "",
            "",
            "",
        ),
        (
            "de hoy a 9 días después de ayer",
            vec![moved("de hoy a 9 días después de ayer", "2026-07-14", "2026-07-23")],
            "",
            "",
            "",
        ),
        // #4175: `anoche` anchors the move as the night before today; the
        // grammar reads it as a part of the day, so it keeps its own night
        // filter next to the range that absorbed the cue.
        (
            "de hoy a 9 días después de anoche",
            vec![
                moved_epochs("de hoy a 9 días después", hoy, hoy + 10 * 86400),
                moved_epochs("anoche", hoy - 4 * 3600, hoy),
            ],
            "",
            "de",
            "",
        ),
        (
            "de hoy a 9 días después de pasado mañana",
            vec![moved("de hoy a 9 días después de pasado mañana", "2026-07-14", "2026-07-26")],
            "",
            "",
            "",
        ),
        // #4175: `pasado` before a weekday binds through the day-picker
        // skip, the same reading as the weekday followed by `pasado`.
        (
            "de hoy a 9 días después del pasado lunes",
            vec![moved("de hoy a 9 días después del pasado lunes", "2026-07-14", "2026-07-16")],
            "",
            "",
            "",
        ),
        (
            "de hoy a 9 días después del lunes pasado",
            vec![moved("de hoy a 9 días después del lunes pasado", "2026-07-14", "2026-07-16")],
            "",
            "",
            "",
        ),
        (
            "entre hoy y 9 días después de antier",
            vec![moved("entre hoy y 9 días después de antier", "2026-07-14", "2026-07-22")],
            "",
            "",
            "",
        ),
        (
            "desde hoy hasta 9 días después de antier",
            vec![moved("desde hoy hasta 9 días después de antier", "2026-07-14", "2026-07-22")],
            "",
            "",
            "",
        ),
    ];
    check(&cases);
}

/// The controls: a period object is no day anchor, so the counted duration
/// before its cue still splits into the day, the length and the relation.
#[test]
fn non_day_objects_still_cut() {
    let hoy = moved("hoy", "2026-07-14", "2026-07-15");
    let cases = [
        (
            "de hoy a 9 días después de la semana pasada",
            vec![
                hoy.clone(),
                eq("9 días"),
                clock("después de la semana pasada", QueryComparisonOp::Gte, day("2026-07-13")),
            ],
            "",
            "de",
            "a",
        ),
        (
            "de hoy a 9 días después de 2026",
            vec![hoy, eq("9 días"), clock("después de 2026", QueryComparisonOp::Gte, day("2027-01-01"))],
            "",
            "de",
            "a",
        ),
    ];
    check(&cases);
}

/// The QueryAnalysisProfile public profile pins the exact spans and epochs:
/// one whole filter for the day anchors, the night beside its range for
/// `anoche`, and three non-overlapping filters for the period object.
#[test]
fn profile_spans_bind_or_cut() {
    let hoy = (Some(day("2026-07-14")), Some(day("2026-07-15")));
    let cases: &[(&str, &str, Vec<ProfileRow>)] = &[
        (
            "de hoy a 9 días después de antier",
            "",
            vec![("de hoy a 9 días después de antier".to_owned(), 0, 35, hoy.0, Some(day("2026-07-22")))],
        ),
        (
            "de hoy a 9 días después de anoche",
            "de",
            vec![
                ("de hoy a 9 días después".to_owned(), 0, 25, hoy.0, Some(day("2026-07-24"))),
                ("anoche".to_owned(), 29, 35, Some(day("2026-07-14") - 4 * 3600), hoy.0),
            ],
        ),
        (
            "de hoy a 9 días después del pasado lunes",
            "",
            vec![("de hoy a 9 días después del pasado lunes".to_owned(), 0, 42, hoy.0, Some(day("2026-07-16")))],
        ),
        (
            "de hoy a 9 días después del lunes pasado",
            "",
            vec![("de hoy a 9 días después del lunes pasado".to_owned(), 0, 42, hoy.0, Some(day("2026-07-16")))],
        ),
        (
            "de hoy a 9 días después de pasado mañana",
            "",
            vec![("de hoy a 9 días después de pasado mañana".to_owned(), 0, 43, hoy.0, Some(day("2026-07-26")))],
        ),
        (
            "de hoy a 9 días después de la semana pasada",
            "de",
            vec![
                ("hoy".to_owned(), 3, 6, hoy.0, hoy.1),
                ("9 días".to_owned(), 9, 16, None, None),
                ("después de la semana pasada".to_owned(), 17, 45, Some(day("2026-07-13")), None),
            ],
        ),
    ];
    let profile = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap());
    for (query, free, want) in cases {
        let analysis = profile.analyze(query).unwrap();
        assert_eq!(analysis.free_text, *free, "{query}");
        let got: Vec<ProfileRow> = analysis
            .temporal_filters()
            .map(|(f, t)| {
                (
                    f.surface.clone(),
                    f.span.start as usize,
                    f.span.end as usize,
                    t.start_epoch_seconds,
                    t.end_epoch_seconds,
                )
            })
            .collect();
        assert_eq!(&got, want, "{query}");
        for w in got.windows(2) {
            assert!(w[0].2 <= w[1].1, "{query}: {:?} overlaps {:?}", w[0], w[1]);
        }
    }
}
