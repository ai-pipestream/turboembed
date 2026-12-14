//! A Dutch `het jaar` followed by `van` is the year of what follows (`het
//! jaar van de pandemie`), not the reference's own, as `de week van` and
//! `de maand van` already are. A name the grammar does not know stays free
//! text; a time it knows reads on its own. Reference date Tuesday
//! 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, StructuredFilterPayload};

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("nl")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn day(s: &str) -> Option<i64> {
    Some(DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds())
}

/// The temporal filters of `query` as (surface, start, end), after checking
/// that no two filters overlap and that each surface is its span's text.
fn temporal(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<(String, Option<i64>, Option<i64>)> {
    let plan = analyzer.analyze(query).unwrap_or_else(|e| panic!("{query}: {e:?}"));
    for pair in plan.filters.windows(2) {
        assert!(pair[0].span.end <= pair[1].span.start, "{query}: overlapping filters {:?}", plan.filters);
    }
    plan.filters
        .iter()
        .filter_map(|f| {
            assert_eq!(&query[f.span.range()], f.surface, "{query}");
            let StructuredFilterPayload::Temporal(t) = &f.payload else { return None };
            Some((f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
        })
        .collect()
}

#[test]
fn het_jaar_of_a_name_is_not_the_reference_s() {
    let analyzer = analyzer();
    let mut misses = Vec::new();
    for query in [
        "het jaar van de pandemie",
        "Het Jaar van de Pandemie",
        "het jaar van de draak",
        "het jaar van mijn leven",
        "in het jaar van de pandemie",
        "het jaar\nvan de pandemie",
        "het jaar van",
        "het kwartaal van de waarheid",
    ] {
        let got = temporal(&analyzer, query);
        if !got.is_empty() {
            misses.push(format!("{query:?}: {got:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn het_jaar_of_a_time_reads_the_time() {
    let analyzer = analyzer();
    let mut misses = Vec::new();
    for (query, want) in [
        ("het jaar van 2020", vec![("2020", "2020-01-01", "2021-01-01")]),
        // Before a day word the year keeps its reading beside the day's.
        (
            "het jaar van vandaag",
            vec![("het jaar", "2026-01-01", "2027-01-01"), ("vandaag", "2026-07-14", "2026-07-15")],
        ),
        // Neighbours keep their reading.
        ("het jaar", vec![("het jaar", "2026-01-01", "2027-01-01")]),
        ("het jaar 2020", vec![("jaar 2020", "2020-01-01", "2021-01-01")]),
        ("de maand van juli", vec![("juli", "2026-07-01", "2026-08-01")]),
        ("de week", vec![("de week", "2026-07-13", "2026-07-20")]),
    ] {
        let want: Vec<_> = want.into_iter().map(|(s, a, b)| (s.to_owned(), day(a), day(b))).collect();
        let got = temporal(&analyzer, query);
        if got != want {
            misses.push(format!("{query:?}: got {got:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
