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
fn a_named_year_cannot_anchor_a_reference_period() {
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
        "sinds het jaar van de pandemie",
        "voor het jaar van de pandemie",
        "na het jaar van de pandemie",
        "eind van het jaar van de pandemie",
        "begin van het jaar van de pandemie",
        "de eerste maand van het jaar van de pandemie",
        "de laatste week van het jaar van de pandemie",
        "de laatste maand van het jaar van de pandemie",
        "de laatste week van het jr. van de pandemie",
        "het jr. van de pandemie",
        "week 31 van het jr. van de pandemie",
        "week 31 van het jaar van de pandemie",
        "week 31 van het jr van de pandemie",
        "Week 31\nvan het jaar van de pandemie",
        "sinds het kwartaal van de waarheid",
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
        ("de laatste week van het jaar van 2020", vec![("2020", "2020-01-01", "2021-01-01")]),
        ("de laatste week van het jaar", vec![("de laatste week van het jaar", "2026-12-28", "2027-01-04")]),
        ("de laatste week van 2020", vec![("de laatste week van 2020", "2020-12-28", "2021-01-04")]),
        ("het jr.\n\nVan de pandemie", vec![("het jr", "2026-01-01", "2027-01-01")]),
        ("het jaar van 2020", vec![("2020", "2020-01-01", "2021-01-01")]),
        ("voor het jaar van 2020", vec![("2020", "2020-01-01", "2021-01-01")]),
        ("sinds het jaar van 2020", vec![("2020", "2020-01-01", "2021-01-01")]),
        ("na het jaar van 2020", vec![("2020", "2020-01-01", "2021-01-01")]),
        ("het jaar van 2020 tot 2022", vec![("van 2020 tot 2022", "2020-01-01", "2023-01-01")]),
        ("het jaar van 1 januari", vec![("1 januari", "2027-01-01", "2027-01-02")]),
        ("het jaar van pasen", vec![("pasen", "2027-03-28", "2027-03-29")]),
        ("week 31\n\nvan het jaar van de pandemie", vec![("week 31", "2026-07-27", "2026-08-03")]),
        ("week 31", vec![("week 31", "2026-07-27", "2026-08-03")]),
        ("week 31 van het jaar", vec![("week 31 van het jaar", "2026-07-27", "2026-08-03")]),
        ("de eerste maand van het jaar", vec![("de eerste maand van het jaar", "2026-01-01", "2026-02-01")]),
        ("het jaar\n\nvan de pandemie", vec![("het jaar", "2026-01-01", "2027-01-01")]),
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

#[test]
fn today_still_identifies_the_current_year() {
    let query = "het jaar van vandaag";
    let got = temporal(&analyzer(), query);
    let year = |surface: &str| (surface.to_owned(), day("2026-01-01"), day("2027-01-01"));
    let today = ("vandaag".to_owned(), day("2026-07-14"), day("2026-07-15"));
    // The year can include its qualifier or leave it as a separate date.
    assert!(got == [year(query)] || got == [year("het jaar"), today], "{query}: {got:?}");
}

#[test]
fn tomorrow_across_new_year_cannot_add_the_old_year() {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("nl")
        .with_reference_date(Date::new(2026, 12, 31).unwrap())
        .build()
        .unwrap();
    let query = "het jaar van morgen";
    let got = temporal(&analyzer, query);
    let tomorrow = ("morgen".to_owned(), day("2027-01-01"), day("2027-01-02"));
    let next_year = (query.to_owned(), day("2027-01-01"), day("2028-01-01"));
    assert!(got == [tomorrow] || got == [next_year], "{query}: {got:?}");
}

#[test]
fn dutch_documents_do_not_date_qualified_years() {
    use turbo_analysis::ViewId;
    use turbo_grammar::TimeAnnotator;
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    for text in [
        "de laatste week van het jaar van de pandemie",
        "de laatste maand van het jaar van de pandemie",
        "de laatste week van het jr. van de pandemie",
        "het jr. van de pandemie",
        "week 31 van het jr. van de pandemie",
        "week 31 van het jaar van de pandemie",
        "sinds het jaar van de pandemie",
        "de eerste maand van het jaar van de pandemie",
    ] {
        let times = TimeAnnotator::dutch().find(text, ViewId::SOURCE, Some(reference));
        assert!(times.spans.is_empty(), "{text}");
    }
}
