//! A Spanish day range whose last day does not exist keeps its first day.
//! The words that open the range (`desde`, `del`, `a partir del`) belong
//! to that kept day, so free text holds only the impossible part, in every
//! default profile. `desde` and `a partir de` keep the open bound the cue
//! gives alone; `del`, `de` and `entre` keep a single day.

use turbo_analysis_layers::Relation;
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

/// A row with the temporal relation of its bound.
type BoundRow = (String, QueryComparisonOp, Option<i64>, Option<i64>, Relation);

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
    use QueryComparisonOp::{Gte, Range};
    // (query, surface, Spanish free text, English free text, kept day, next day, comparison)
    let cases = [
        (
            "desde 28 hasta 30 de febrero de 2028",
            "desde 28",
            "30 febrero 2028",
            "hasta 30 de febrero de 2028",
            "2028-02-28",
            None,
            Gte,
        ),
        (
            "del 28 al 30 de febrero de 2028",
            "del 28",
            "30 febrero 2028",
            "al 30 de febrero de 2028",
            "2028-02-28",
            Some("2028-02-29"),
            Range,
        ),
        (
            "desde el 28 de febrero hasta el 30 de febrero de 2028",
            "desde el 28 de febrero",
            "30 febrero 2028",
            "hasta el 30 de febrero de 2028",
            "2028-02-28",
            None,
            Gte,
        ),
        (
            "informes desde 28 hasta 30 de febrero de 2028",
            "desde 28",
            "informes 30 febrero 2028",
            "informes hasta 30 de febrero de 2028",
            "2028-02-28",
            None,
            Gte,
        ),
        ("del 30 al 31 de junio", "del 30", "31 junio", "al 31 de junio", "2027-06-30", Some("2027-07-01"), Range),
        (
            "a partir del 28 al 30 de febrero de 2028",
            "a partir del 28",
            "30 febrero 2028",
            "al 30 de febrero de 2028",
            "2028-02-28",
            None,
            Gte,
        ),
        ("a partir del 30 al 31 de junio", "a partir del 30", "31 junio", "al 31 de junio", "2027-06-30", None, Gte),
        (
            "a partir del 28 de febrero hasta el 30 de febrero de 2028",
            "a partir del 28 de febrero",
            "30 febrero 2028",
            "hasta el 30 de febrero de 2028",
            "2028-02-28",
            None,
            Gte,
        ),
    ];
    let mut wrong = Vec::new();
    for (language, column) in [("es", 0), ("en", 1)] {
        let analyzer = analyzer(language);
        for (query, surface, es_free, en_free, kept, next, op) in cases {
            let free = [es_free, en_free][column];
            let row = (surface.to_owned(), op, day(kept), next.and_then(day));
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], free.to_owned()) {
                wrong.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: [{row:?}] free {free:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// A full day range with an impossible last day keeps its first day as
/// the open bound `desde` and `a partir de` give alone, with or without
/// a written year. `del`, `de` and `entre` keep a single day.
#[test]
fn desde_and_a_partir_keep_an_open_bound_while_del_de_and_entre_keep_a_single_day() {
    use QueryComparisonOp::{Gte, Range};
    use Relation::{None as Plain, Since};
    let analyzer = analyzer("es");
    // (query, surface, free text, comparison, kept day, next day, relation)
    let cases = [
        (
            "desde el 30 de enero hasta el 31 de abril",
            "desde el 30 de enero",
            "31 abril",
            Gte,
            "2027-01-30",
            None,
            Since,
        ),
        (
            "desde el 28 de enero hasta el 30 de febrero de 2028",
            "desde el 28 de enero",
            "30 febrero 2028",
            Gte,
            "2028-01-28",
            None,
            Since,
        ),
        (
            "a partir del 28 de enero hasta el 30 de febrero de 2028",
            "a partir del 28 de enero",
            "30 febrero 2028",
            Gte,
            "2028-01-28",
            None,
            Since,
        ),
        ("desde 28 hasta 30 de febrero de 2028", "desde 28", "30 febrero 2028", Gte, "2028-02-28", None, Since),
        (
            "del 28 de enero al 30 de febrero de 2028",
            "del 28 de enero",
            "30 febrero 2028",
            Range,
            "2028-01-28",
            Some("2028-01-29"),
            Plain,
        ),
        (
            "entre el 28 de enero y el 30 de febrero de 2028",
            "entre el 28 de enero",
            "30 febrero 2028",
            Range,
            "2028-01-28",
            Some("2028-01-29"),
            Plain,
        ),
        (
            "de 28 de enero a 30 de febrero de 2028",
            "de 28 de enero",
            "30 febrero 2028",
            Range,
            "2028-01-28",
            Some("2028-01-29"),
            Plain,
        ),
        ("desde el 28 de febrero de 2028", "desde el 28 de febrero de 2028", "", Gte, "2028-02-28", None, Since),
        (
            "a partir del 28 de febrero de 2028",
            "a partir del 28 de febrero de 2028",
            "",
            Gte,
            "2028-02-28",
            None,
            Since,
        ),
    ];
    let mut wrong = Vec::new();
    for (query, surface, free, op, kept, next, relation) in cases {
        let plan = analyzer.analyze(query).unwrap();
        let got: Vec<BoundRow> = plan
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
                (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation)
            })
            .collect();
        let want = vec![(surface.to_owned(), op, day(kept), next.and_then(day), relation)];
        if got != want || plan.free_text != free {
            wrong.push(format!("{query:?}\n  got:  {got:?} free {:?}\n  want: {want:?} free {free:?}", plan.free_text));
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
