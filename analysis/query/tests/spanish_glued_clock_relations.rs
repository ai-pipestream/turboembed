//! Glued and dotted clock surfaces through both public query APIs (#4231):
//! `a las 15h30`, `después de 15h30` and `después de 3.30` give the same
//! temporal filters as their `15:30` colon controls, and the counted day
//! range `de hoy a 9 días después de 15h30` keeps its cut and re-emerges as
//! three filters. Plain decimals stay free text, and the en and nl
//! profiles keep their own unsupported forms untouched.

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

type ProfileRow = (String, usize, usize, Option<i64>, Option<i64>);

/// The temporal filters as (surface, comparison, start, end) plus the free
/// text, after checking that no two filter spans overlap.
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
        .filter_map(|f| {
            let StructuredFilterPayload::Temporal(t) = &f.payload else { return None };
            Some((f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
        })
        .collect();
    (rows, plan.free_text)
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

/// The glued and dotted clock surfaces read as clocks in every relation
/// and cue shape the colon clock supports, with no free text left over.
#[test]
fn glued_and_dotted_clocks_take_relation_cues() {
    let cases = [
        ("después de 15h30", vec![clock("después de 15h30", QueryComparisonOp::Gt, 15 * 3600 + 30 * 60)], "", "", ""),
        ("después de 9h30", vec![clock("después de 9h30", QueryComparisonOp::Gt, 9 * 3600 + 30 * 60)], "", "", ""),
        ("después de 3.30", vec![clock("después de 3.30", QueryComparisonOp::Gt, 3 * 3600 + 30 * 60)], "", "", ""),
        ("después de 15.30", vec![clock("después de 15.30", QueryComparisonOp::Gt, 15 * 3600 + 30 * 60)], "", "", ""),
        ("antes de 15h30", vec![clock("antes de 15h30", QueryComparisonOp::Lt, 15 * 3600 + 30 * 60)], "", "", ""),
        (
            "a partir de 15h30",
            vec![clock("a partir de 15h30", QueryComparisonOp::Gte, 15 * 3600 + 30 * 60)],
            "",
            "",
            "",
        ),
        ("hasta 3.30", vec![clock("hasta 3.30", QueryComparisonOp::Lt, 3 * 3600 + 30 * 60)], "", "", ""),
        (
            "a las 15h30",
            vec![("15h30".to_owned(), QueryComparisonOp::Range, Some(15 * 3600 + 30 * 60), Some(15 * 3600 + 31 * 60))],
            "",
            "las",
            "a las",
        ),
        // The counted day range keeps its cut and the relation re-emerges.
        (
            "de hoy a 9 días después de 15h30",
            vec![
                ("hoy".to_owned(), QueryComparisonOp::Range, Some(day("2026-07-14")), Some(day("2026-07-15"))),
                ("9 días".to_owned(), QueryComparisonOp::Eq, None, None),
                clock("después de 15h30", QueryComparisonOp::Gt, 15 * 3600 + 30 * 60),
            ],
            "",
            "de",
            "a",
        ),
        (
            "entre hoy y 9 días después de 3.30",
            vec![
                ("hoy".to_owned(), QueryComparisonOp::Range, Some(day("2026-07-14")), Some(day("2026-07-15"))),
                ("9 días".to_owned(), QueryComparisonOp::Eq, None, None),
                clock("después de 3.30", QueryComparisonOp::Gt, 3 * 3600 + 30 * 60),
            ],
            "",
            "entre y",
            "entre y",
        ),
        // The refused hour-24 forms give no filter; the es and en free
        // text keeps `a las`, the nl profile folds it away.
        ("a las 24h30", vec![], "24h30", "las 24h30", "a las 24h30"),
    ];
    check(&cases);
}

/// A plain decimal stays free text in the es and en profiles; the nl
/// profile keeps its own long-standing reading of a bare dotted clock.
#[test]
fn plain_decimal_stays_free_text_in_es_and_en() {
    for language in ["es", "en"] {
        let (rows, free) = rows(&analyzer(language), "bajó 3.30 puntos");
        assert!(rows.is_empty(), "{language}: {rows:?}");
        assert_eq!(free, "bajó 3.30 puntos", "{language}");
    }
    let (rows, free) = rows(&analyzer("nl"), "bajó 3.30 puntos");
    assert_eq!(
        rows,
        vec![("3.30".to_owned(), QueryComparisonOp::Range, Some(3 * 3600 + 30 * 60), Some(3 * 3600 + 31 * 60))],
        "nl"
    );
    assert_eq!(free, "bajó puntos", "nl");
}

/// The public profile shows the same surfaces with exact spans, epochs and
/// free text for the counted day range, the bare relations and the plain
/// decimal control.
#[test]
fn profile_spans_match_the_colon_controls() {
    let hoy = (Some(day("2026-07-14")), Some(day("2026-07-15")));
    let cases: &[(&str, &str, Vec<ProfileRow>)] = &[
        (
            "de hoy a 9 días después de 15h30",
            "de",
            vec![
                ("hoy".to_owned(), 3, 6, hoy.0, hoy.1),
                ("9 días".to_owned(), 9, 16, None, None),
                ("después de 15h30".to_owned(), 17, 34, Some(15 * 3600 + 30 * 60), None),
            ],
        ),
        ("después de 15h30", "", vec![("después de 15h30".to_owned(), 0, 17, Some(15 * 3600 + 30 * 60), None)]),
        ("después de 3.30", "", vec![("después de 3.30".to_owned(), 0, 16, Some(3 * 3600 + 30 * 60), None)]),
        (
            "a las 15h30",
            "las",
            vec![("15h30".to_owned(), 6, 11, Some(15 * 3600 + 30 * 60), Some(15 * 3600 + 30 * 60 + 60))],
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
