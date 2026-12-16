//! Every cue-table head before `a partir de <dia> hasta <dia>` stays a
//! duration beside the whole range, as `mas de` and `menos de` do.
//! `Despues` and `antes` open a day range as `desde` does, so before
//! such a tail the duration stays beside the whole tail. Nothing lands
//! in free text.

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

/// The reference is Tuesday 2026-07-14, so the Monday to Friday range is
/// 2026-07-13 to 2026-07-18, as the `desde` form reads.
#[test]
fn cue_heads_before_day_ranges_stay_durations_beside_them() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte, Range};
    let range = || (Some(day("2026-07-13")), Some(day("2026-07-18")));
    let mut wrong = Vec::new();
    // `como` reads as a place under the `en` profile, so those heads are
    // Spanish-profile only; every other head reads in both profiles.
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, head, op) in [
            ("al menos 3 días a partir del lunes hasta el viernes", "al menos 3 días", Gte),
            ("por lo menos 3 días a partir del lunes hasta el viernes", "por lo menos 3 días", Gte),
            ("mínimo de 3 días a partir del lunes hasta el viernes", "mínimo de 3 días", Gte),
            ("máximo de 3 días a partir del lunes hasta el viernes", "máximo de 3 días", Lte),
            ("un mínimo de 3 días a partir del lunes hasta el viernes", "un mínimo de 3 días", Gte),
            ("un máximo de 3 días a partir del lunes hasta el viernes", "un máximo de 3 días", Lte),
            ("no menos 3 días a partir del lunes hasta el viernes", "no menos 3 días", Gte),
            ("AL MENOS 3 DÍAS A PARTIR DEL LUNES HASTA EL VIERNES", "AL MENOS 3 DÍAS", Gte),
        ] {
            let (start, end) = range();
            let tail = if query.starts_with("AL MENOS") {
                "A PARTIR DEL LUNES HASTA EL VIERNES"
            } else {
                "a partir del lunes hasta el viernes"
            };
            let want = vec![(head.to_owned(), op, None, None), (tail.to_owned(), Range, start, end)];
            let got = rows(&analyzer, query);
            if got != (want.clone(), String::new()) {
                wrong.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: {want:?}"));
            }
        }
        for (query, head, op, tail) in [
            (
                "más de 3 días después del lunes hasta el viernes",
                "más de 3 días",
                Gt,
                "después del lunes hasta el viernes",
            ),
            (
                "menos de 3 días después del lunes hasta el viernes",
                "menos de 3 días",
                Lt,
                "después del lunes hasta el viernes",
            ),
            (
                "al menos 3 días después del lunes hasta el viernes",
                "al menos 3 días",
                Gte,
                "después del lunes hasta el viernes",
            ),
            (
                "por lo menos 3 días después del lunes hasta el viernes",
                "por lo menos 3 días",
                Gte,
                "después del lunes hasta el viernes",
            ),
            (
                "menos de 3 días antes del lunes hasta el viernes",
                "menos de 3 días",
                Lt,
                "antes del lunes hasta el viernes",
            ),
            ("más de 3 días antes del lunes hasta el viernes", "más de 3 días", Gt, "antes del lunes hasta el viernes"),
            (
                "al menos 3 días antes del lunes hasta el viernes",
                "al menos 3 días",
                Gte,
                "antes del lunes hasta el viernes",
            ),
        ] {
            let (start, end) = range();
            let want = vec![(head.to_owned(), op, None, None), (tail.to_owned(), Range, start, end)];
            let got = rows(&analyzer, query);
            if got != (want.clone(), String::new()) {
                wrong.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: {want:?}"));
            }
        }
    }
    let analyzer = analyzer("es");
    for (query, head, op, tail) in [
        (
            "como mínimo 3 días a partir del lunes hasta el viernes",
            "como mínimo 3 días",
            Gte,
            "a partir del lunes hasta el viernes",
        ),
        (
            "como máximo 3 días a partir del lunes hasta el viernes",
            "como máximo 3 días",
            Lte,
            "a partir del lunes hasta el viernes",
        ),
        (
            "como máximo 3 días después del lunes hasta el viernes",
            "como máximo 3 días",
            Lte,
            "después del lunes hasta el viernes",
        ),
    ] {
        let (start, end) = range();
        let want = vec![(head.to_owned(), op, None, None), (tail.to_owned(), Range, start, end)];
        let got = rows(&analyzer, query);
        if got != (want.clone(), String::new()) {
            wrong.push(format!("es {query:?}\n  got:  {got:?}\n  want: {want:?}"));
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn bare_tails_keep_their_reading() {
    use QueryComparisonOp::Range;
    let analyzer = analyzer("es");
    for (query, surface, start, end, free) in [
        (
            "3 días después del lunes hasta el viernes",
            "3 días después del lunes hasta el viernes",
            Some(day("2026-07-16")),
            Some(day("2026-07-18")),
            "",
        ),
        (
            "3 días antes del lunes hasta el viernes",
            "3 días antes del lunes hasta el viernes",
            Some(day("2026-07-17")),
            Some(day("2026-07-18")),
            "",
        ),
        (
            "después del lunes hasta el viernes",
            "después del lunes hasta el viernes",
            Some(day("2026-07-13")),
            Some(day("2026-07-18")),
            "",
        ),
        (
            "antes del lunes hasta el viernes",
            "antes del lunes hasta el viernes",
            Some(day("2026-07-13")),
            Some(day("2026-07-18")),
            "",
        ),
    ] {
        let want = vec![(surface.to_owned(), Range, start, end)];
        assert_eq!(rows(&analyzer, query), (want, free.to_owned()), "{query}");
    }
}
