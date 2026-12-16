//! `más de N <unidad> después de <punto>` and `antes de <punto>` bound
//! the moved point as one mention, as `more than 3 days after christmas`
//! does, and `menos de N <unidad> después de <punto>` is the strict
//! window after the point, as `less than 3 days after christmas` is: the
//! named day stays out (#3964). Both default profiles read them the same
//! way.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each temporal filter of `query` as its surface, value span,
/// comparison and bounds, with the free text left over.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
            (
                filter.surface.clone(),
                query[filter.value_span.range()].to_owned(),
                filter.comparison,
                t.start_epoch_seconds,
                t.end_epoch_seconds,
            )
        })
        .collect();
    (rows, plan.free_text)
}

/// Each query is one filter over the whole query, with the comparison
/// and bounds given, in both profiles.
fn check(want: &[(&str, QueryComparisonOp, Option<&str>, Option<&str>)]) {
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for &(query, op, start, end) in want {
            let row = (query.to_owned(), query.to_owned(), op, start.map(local), end.map(local));
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], String::new()) {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want [{row:?}]"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn more_than_a_move_after_a_point_is_after_the_day_it_lands_on() {
    use QueryComparisonOp::Gte;
    check(&[
        // The reading these follow.
        ("more than 3 days after christmas", Gte, Some("2026-12-29T00:00"), None),
        ("más de 3 días después de hoy", Gte, Some("2026-07-18T00:00"), None),
        ("mas de 3 dias despues de hoy", Gte, Some("2026-07-18T00:00"), None),
        ("MÁS DE 3 DÍAS DESPUÉS DE HOY", Gte, Some("2026-07-18T00:00"), None),
        ("más de 3 días después de mañana", Gte, Some("2026-07-19T00:00"), None),
        ("más de 2 semanas después de navidad", Gte, Some("2027-01-09T00:00"), None),
        ("más de un mes después del 1 de agosto", Gte, Some("2026-09-02T00:00"), None),
    ]);
}

#[test]
fn more_than_a_move_before_a_point_is_before_the_day_it_lands_on() {
    use QueryComparisonOp::Lt;
    check(&[
        ("more than 3 days before christmas", Lt, None, Some("2026-12-22T00:00")),
        ("más de 3 días antes de navidad", Lt, None, Some("2026-12-22T00:00")),
        ("más de 3 días antes de mañana", Lt, None, Some("2026-07-12T00:00")),
        ("más de 2 semanas antes del 1 de agosto", Lt, None, Some("2026-07-18T00:00")),
    ]);
}

/// Neither the point nor the moved day is in the window: the moved day
/// belongs to `no less than`, and the point is not after itself.
#[test]
fn less_than_a_move_after_a_point_leaves_the_point_out() {
    use QueryComparisonOp::Range;
    check(&[
        ("less than 3 days after christmas", Range, Some("2026-12-26T00:00"), Some("2026-12-28T00:00")),
        ("menos de 3 días después de hoy", Range, Some("2026-07-15T00:00"), Some("2026-07-17T00:00")),
        ("menos de 3 días después de navidad", Range, Some("2026-12-26T00:00"), Some("2026-12-28T00:00")),
    ]);
}

/// A negated head keeps the whole mention and turns the bound around,
/// as `no more than 3 days after christmas` does. The value span keeps
/// a negated head the cue table holds (`no more than`, `no menos de`),
/// read as one cue on the moved point; `no más de` is not a table cue,
/// so its value span starts at `más`.
#[test]
fn a_negated_head_bounds_the_moved_point_the_other_way() {
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, value, end) in [
            ("no more than 3 days after christmas", "no more than 3 days after christmas", "2026-12-29T00:00"),
            ("no más de 3 días después de hoy", "más de 3 días después de hoy", "2026-07-18T00:00"),
        ] {
            let want = (
                vec![(query.to_owned(), value.to_owned(), QueryComparisonOp::Lt, None, Some(local(end)))],
                String::new(),
            );
            let got = rows(&analyzer, query);
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// No two filters of these share a word, whatever the separator or the
/// unit.
#[test]
fn no_two_filters_share_a_word() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for query in [
            "más de 3 días después de hoy",
            "más de 3 días, después de hoy",
            "más de 3 días\ndespués de hoy",
            "menos de 3 días después de hoy",
            "más de 3 horas después de hoy",
            "más de 3 días después del lunes",
            "más de 3 días antes de navidad",
        ] {
            let plan = analyzer.analyze(query).unwrap();
            for (i, a) in plan.filters.iter().enumerate() {
                for b in &plan.filters[i + 1..] {
                    let (a, b) = (a.span.range(), b.span.range());
                    assert!(a.end <= b.start || b.end <= a.start, "{language} {query:?}: {:?}", plan.filters);
                }
            }
        }
    }
}

/// The value span keeps a spaced negated head the cue table holds, read
/// as one cue with the threshold it lands on included; a hyphen-joined
/// `no-` stays outside the value span.
#[test]
fn no_menos_de_includes_the_day_the_move_lands_on() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, value, start) in [
            ("no menos de 3 días después de hoy", "no menos de 3 días después de hoy", "2026-07-17T00:00"),
            ("no menos de 3 días después de navidad", "no menos de 3 días después de navidad", "2026-12-28T00:00"),
            ("no-menos de 3 días después de hoy", "menos de 3 días después de hoy", "2026-07-17T00:00"),
            (
                "no menos de treinta y tres días después de hoy",
                "no menos de treinta y tres días después de hoy",
                "2026-08-16T00:00",
            ),
            ("no menos de 3 horas después de hoy", "no menos de 3 horas después de hoy", "2026-07-14T03:00"),
            ("NO MENOS DE TRES DIAS DESPUES DE HOY", "NO MENOS DE TRES DIAS DESPUES DE HOY", "2026-07-17T00:00"),
        ] {
            let value = value.to_owned();
            let row = (query.to_owned(), value, QueryComparisonOp::Gte, Some(local(start)), None);
            assert_eq!(rows(&analyzer, query), (vec![row], String::new()), "{language} {query}");
        }
    }
}
