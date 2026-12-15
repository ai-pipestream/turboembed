//! A Spanish decade written with its accent (`la década de 1990`,
//! `la próxima década`) reads as the decade, as the unaccented spelling
//! does, and never as the year that names it.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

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

/// Every temporal filter of `query`, and the free text left over.
fn temporal(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                assert_eq!(&query[f.span.range()], f.surface, "{query}");
                Some((f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
            }
            _ => None,
        })
        .collect();
    (rows, plan.free_text)
}

#[test]
fn an_accented_decade_reads_as_the_decade() {
    use QueryComparisonOp::{Gte, Lt, Range};
    let nineties = (Some(local("1990-01-01T00:00")), Some(local("2000-01-01T00:00")));
    let last = (Some(local("2010-01-01T00:00")), Some(local("2020-01-01T00:00")));
    let next = (Some(local("2030-01-01T00:00")), Some(local("2040-01-01T00:00")));
    let two = (Some(local("2000-01-01T00:00")), Some(local("2020-01-01T00:00")));
    let mut misses = Vec::new();
    for lang in ["es", "en"] {
        let analyzer = analyzer(lang);
        for (query, surface, op, (start, end)) in [
            ("la década de 1990", "década de 1990", Range, nineties),
            ("la decada de 1990", "decada de 1990", Range, nineties),
            ("La Década de 1990", "Década de 1990", Range, nineties),
            ("LA DÉCADA DE 1990", "DÉCADA DE 1990", Range, nineties),
            ("la de\u{301}cada de 1990", "de\u{301}cada de 1990", Range, nineties),
            ("década de 1990", "década de 1990", Range, nineties),
            ("la década de 1990.", "década de 1990", Range, nineties),
            ("la década\nde 1990", "década\nde 1990", Range, nineties),
            ("antes de la década de 1990", "antes de la década de 1990", Lt, (None, nineties.0)),
            ("desde la década de 1990", "desde la década de 1990", Gte, (nineties.0, None)),
            ("después de la década de 1990", "después de la década de 1990", Gte, (nineties.1, None)),
            ("la década pasada", "la década pasada", Range, last),
            ("la próxima década", "la próxima década", Range, next),
            ("las últimas dos décadas", "las últimas dos décadas", Range, two),
        ] {
            let want = vec![(surface.to_string(), op, start, end)];
            let (got, free) = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?} free {free:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
}

/// A decade the grammar refuses keeps its year reading: `de 1995` names no
/// decade, and a paragraph break parts the noun from the year.
#[test]
fn a_year_that_names_no_decade_stays_a_year() {
    let range = QueryComparisonOp::Range;
    let analyzer = analyzer("es");
    for (query, surface, start, end) in [
        ("la década de 1995", "1995", "1995-01-01T00:00", "1996-01-01T00:00"),
        ("la década\n\nde 1990", "1990", "1990-01-01T00:00", "1991-01-01T00:00"),
    ] {
        let (got, _) = temporal(&analyzer, query);
        assert_eq!(got, vec![(surface.to_string(), range, Some(local(start)), Some(local(end)))], "{query}");
    }
}
