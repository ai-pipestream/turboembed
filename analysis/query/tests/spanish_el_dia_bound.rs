//! A Spanish bound on `el día` and a number (`desde el día 15`, `hasta el
//! día 15`) names a day of the month with no month, as `desde el 15`
//! does, so it is no reading and the words stay in free text. It never
//! reads `el día` as today and leaves the number behind. `el día 15`
//! alone, a day with its month, and `el día` with no number read as
//! before.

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

/// No filter, and the day number stays in free text with `día`.
#[test]
fn el_dia_and_a_number_with_no_month_is_no_bound() {
    let mut wrong = Vec::new();
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (query, words) in [
            ("desde el día 15", &["día 15"][..]),
            ("hasta el día 15", &["día 15"]),
            ("desde el dia 15", &["dia 15"]),
            ("DESDE EL DÍA 15", &["DÍA 15"]),
            ("desde el día 1", &["día 1"]),
            ("desde el día quince", &["día quince"]),
            ("desde el día 15 hasta el día 20", &["día 15", "día 20"]),
            ("desde del día 15", &["día 15"]),
            ("hasta del día 15", &["día 15"]),
        ] {
            let (rows, free) = rows(&analyzer, query);
            if !rows.is_empty() || !words.iter().all(|w| free.contains(w)) {
                wrong.push(format!("{language} {query:?}: {rows:?} free {free:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// `el día 15` alone is the 15th of the reference month, a day with its
/// month bounds, and `el día` with no number is today.
#[test]
fn the_neighbouring_forms_keep_their_reading() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, op, start, end) in [
            ("el día 15", QueryComparisonOp::Range, Some(day("2026-07-15")), Some(day("2026-07-16"))),
            ("desde el día 15 de julio", QueryComparisonOp::Gte, Some(day("2026-07-15")), None),
            ("desde el día 1 de agosto", QueryComparisonOp::Gte, Some(day("2026-08-01")), None),
            ("desde el día", QueryComparisonOp::Gte, Some(day("2026-07-14")), None),
            ("desde el día de hoy", QueryComparisonOp::Gte, Some(day("2026-07-14")), None),
        ] {
            let (rows, free) = rows(&analyzer, query);
            assert_eq!((rows, free.as_str()), (vec![(query.to_owned(), op, start, end)], ""), "{language} {query}");
        }
    }
}

/// `el día` before a word or numeral that is no day of the month is still
/// today: a clock (`a las 10`, `15:00`), a number past 31 or zero
/// (`cuarenta`, `cero`), `siguiente`, a glued unit (`15km`), three digits
/// (`015`), or a plain word that is also an ordinal ending (`o`, `no`).
#[test]
fn el_dia_before_no_day_number_is_still_today() {
    let (today, tomorrow) = (day("2026-07-14"), day("2026-07-15"));
    let at = |s: &str| DateTime::parse(&format!("2026-07-14T{s}")).unwrap().local_seconds();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, surface, op, start, end) in [
            ("el día a las 10", "el día a las 10", QueryComparisonOp::Range, Some(at("10:00")), Some(at("11:00"))),
            ("desde el día a las 10", "desde el día a las 10", QueryComparisonOp::Gte, Some(at("10:00")), None),
            ("del día a las 10", "del día a las 10", QueryComparisonOp::Range, Some(at("10:00")), Some(at("11:00"))),
            ("el día 15:00", "el día 15:00", QueryComparisonOp::Range, Some(at("15:00")), Some(at("15:01"))),
            ("el día o la noche", "el día", QueryComparisonOp::Range, Some(today), Some(tomorrow)),
            ("el día no termina", "el día", QueryComparisonOp::Range, Some(today), Some(tomorrow)),
            ("el día actual", "el día", QueryComparisonOp::Range, Some(today), Some(tomorrow)),
            ("del día siguiente", "del día", QueryComparisonOp::Range, Some(today), Some(tomorrow)),
            ("del día cero", "del día", QueryComparisonOp::Range, Some(today), Some(tomorrow)),
            ("del día cuarenta", "del día", QueryComparisonOp::Range, Some(today), Some(tomorrow)),
            ("el día 015", "el día", QueryComparisonOp::Range, Some(today), Some(tomorrow)),
        ] {
            let (rows, _) = rows(&analyzer, query);
            assert_eq!(rows, [(surface.to_owned(), op, start, end)], "{language} {query}");
        }
    }
}

/// `el día primero` is `el día 1`, the next first of a month, and leaves
/// no `primero` in free text. A bound on it with no month is none, as on
/// `el día 1`.
#[test]
fn el_dia_primero_is_the_first_of_the_month() {
    let mut wrong = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, surface, start, end, free) in [
            ("el día primero", "el día primero", "2026-08-01", "2026-08-02", ""),
            ("el día 1", "el día 1", "2026-08-01", "2026-08-02", ""),
            ("el dia primero", "el dia primero", "2026-08-01", "2026-08-02", ""),
            ("EL DÍA PRIMERO", "EL DÍA PRIMERO", "2026-08-01", "2026-08-02", ""),
            ("del día primero", "del día primero", "2026-08-01", "2026-08-02", ""),
            ("reunión el día primero", "el día primero", "2026-08-01", "2026-08-02", "reunión"),
            ("el día primero de mayo", "el día primero de mayo", "2027-05-01", "2027-05-02", ""),
        ] {
            let want = vec![(surface.to_owned(), QueryComparisonOp::Range, Some(day(start)), Some(day(end)))];
            let got = rows(&analyzer, query);
            if got != (want.clone(), free.to_owned()) {
                wrong.push(format!("{language} {query:?}: {got:?}, want {want:?} free {free:?}"));
            }
        }
        for (query, words) in [("desde el día primero", "día primero"), ("hasta el día primero", "día primero")] {
            let (got, free) = rows(&analyzer, query);
            if !got.is_empty() || !free.contains(words) {
                wrong.push(format!("{language} {query:?}: {got:?} free {free:?}, want no filter"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}
