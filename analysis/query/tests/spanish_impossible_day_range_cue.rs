//! A Spanish day range whose last day does not exist keeps its first day.
//! The words that open the range (`desde`, `del`, `a partir del`) belong
//! to that kept day, so free text holds only the impossible part, in every
//! default profile.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn day(s: &str) -> Option<i64> {
    Some(DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds())
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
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

#[test]
fn the_kept_first_day_takes_the_words_that_open_the_range() {
    // (query, surface, Spanish free text, English free text, kept day, next day)
    let cases = [
        (
            "desde 28 hasta 30 de febrero de 2028",
            "desde 28",
            "30 febrero 2028",
            "hasta 30 de febrero de 2028",
            "2028-02-28",
            "2028-02-29",
        ),
        (
            "del 28 al 30 de febrero de 2028",
            "del 28",
            "30 febrero 2028",
            "al 30 de febrero de 2028",
            "2028-02-28",
            "2028-02-29",
        ),
        (
            "desde el 28 de febrero hasta el 30 de febrero de 2028",
            "desde el 28 de febrero",
            "30 febrero 2028",
            "hasta el 30 de febrero de 2028",
            "2028-02-28",
            "2028-02-29",
        ),
        (
            "informes desde 28 hasta 30 de febrero de 2028",
            "desde 28",
            "informes 30 febrero 2028",
            "informes hasta 30 de febrero de 2028",
            "2028-02-28",
            "2028-02-29",
        ),
        ("del 30 al 31 de junio", "del 30", "31 junio", "al 31 de junio", "2027-06-30", "2027-07-01"),
        (
            "a partir del 28 al 30 de febrero de 2028",
            "a partir del 28",
            "30 febrero 2028",
            "al 30 de febrero de 2028",
            "2028-02-28",
            "2028-02-29",
        ),
        ("a partir del 30 al 31 de junio", "a partir del 30", "31 junio", "al 31 de junio", "2027-06-30", "2027-07-01"),
        (
            "a partir del 28 de febrero hasta el 30 de febrero de 2028",
            "a partir del 28 de febrero",
            "30 febrero 2028",
            "hasta el 30 de febrero de 2028",
            "2028-02-28",
            "2028-02-29",
        ),
    ];
    let mut wrong = Vec::new();
    for (language, column) in [("es", 0), ("en", 1)] {
        let analyzer = analyzer(language);
        for (query, surface, es_free, en_free, kept, next) in cases {
            let free = [es_free, en_free][column];
            let row = (surface.to_owned(), QueryComparisonOp::Range, day(kept), day(next));
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], free.to_owned()) {
                wrong.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: [{row:?}] free {free:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// An impossible first day keeps the words before it, as the same day
/// does alone: the valid last day is the only filter.
#[test]
fn an_impossible_first_day_keeps_its_cue_as_it_does_alone() {
    let analyzer = analyzer("es");
    for (range, alone) in [
        ("a partir del 30 al 28 de febrero de 2028", "a partir del 30"),
        ("desde 30 hasta 28 de febrero de 2028", "desde 30"),
        ("del 30 al 28 de febrero de 2028", "del 30"),
    ] {
        let row = ("28 de febrero de 2028".to_owned(), QueryComparisonOp::Range, day("2028-02-28"), day("2028-02-29"));
        let (filters, free) = rows(&analyzer, range);
        assert_eq!(filters, vec![row], "{range}");
        let (none, alone_free) = rows(&analyzer, &format!("{alone} de febrero de 2028"));
        assert!(none.is_empty(), "{alone}: {none:?}");
        assert_eq!(format!("{free} febrero 2028"), alone_free, "{range}");
    }
}
