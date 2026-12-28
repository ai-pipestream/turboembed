//! A half written before its year (`H1 2020`, `h2-2019`) reads as the same
//! half written after it, alone and as either end of a range. A season
//! with no year gives no filter; one with a year is bounded (#3931,
//! season_year_bounds.rs). Reference: Tuesday 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, OnePassQueryPlan, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Gte, Range};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// The one temporal filter of a plan with no free text left.
fn read(plan: &OnePassQueryPlan) -> Option<(&str, QueryComparisonOp, Option<i64>, Option<i64>)> {
    let [f] = plan.filters.as_slice() else { return None };
    let StructuredFilterPayload::Temporal(t) = &f.payload else { return None };
    plan.free_text.is_empty().then_some((f.surface.as_str(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
}

fn shown(plan: &OnePassQueryPlan) -> String {
    let filters: Vec<_> = plan.filters.iter().map(|f| (f.surface.as_str(), f.comparison)).collect();
    format!("{filters:?} free {:?}", plan.free_text)
}

#[test]
fn a_half_before_its_year_reads_whole() {
    let rows: &[(&str, QueryComparisonOp, Option<&str>, Option<&str>)] = &[
        ("H1 2020", Range, Some("2020-01-01T00:00"), Some("2020-07-01T00:00")),
        ("h2 2020", Range, Some("2020-07-01T00:00"), Some("2021-01-01T00:00")),
        ("H1-2020", Range, Some("2020-01-01T00:00"), Some("2020-07-01T00:00")),
        ("since H1 2020", Gte, Some("2020-01-01T00:00"), None),
    ];
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for &(query, op, start, end) in rows {
            let plan = analyzer.analyze(query).unwrap();
            if read(&plan) != Some((query, op, start.map(local), end.map(local))) {
                misses.push(format!("{lang} {query:?}: {}", shown(&plan)));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A range between halves written before their years is one range over
/// the whole phrase, with the bounds of the same range with each year
/// first, whose start is checked here too.
#[test]
fn a_range_between_halves_before_their_years_is_one_range() {
    let rows: &[(&str, &str, &str)] = &[
        ("from H1 2020 to H2 2020", "from 2020 H1 to 2020 H2", "2020-01-01T00:00"),
        ("from H2 2019 to H1 2020", "from 2019 H2 to 2020 H1", "2019-07-01T00:00"),
        ("between H1 2020 and H2 2020", "between 2020 H1 and 2020 H2", "2020-01-01T00:00"),
        ("from H1 2020 to 2020 H2", "from 2020 H1 to 2020 H2", "2020-01-01T00:00"),
    ];
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for &(query, twin, start) in rows {
            let twin_plan = analyzer.analyze(twin).unwrap();
            let Some((_, Range, Some(twin_start), Some(end))) = read(&twin_plan) else {
                misses.push(format!("{lang} {twin:?}: {}", shown(&twin_plan)));
                continue;
            };
            assert_eq!(twin_start, local(start), "{lang} {twin:?}");
            let plan = analyzer.analyze(query).unwrap();
            if read(&plan) != Some((query, Range, Some(twin_start), Some(end))) {
                misses.push(format!("{lang} {query:?}: {}", shown(&plan)));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A season with no year, alone or as a range bound, gives no filter,
/// never one with neither bound, and its words stay in the free text.
/// A season with a year is a bounded filter instead (season_year_bounds.rs).
#[test]
fn a_bare_season_gives_no_filter() {
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for query in ["summer", "from summer to fall", "verano", "zomer", "van zomer tot herfst"] {
            let plan = analyzer.analyze(query).unwrap();
            let content = |w: &&str| w.len() >= 4 && !matches!(*w, "from" | "desde" | "hasta" | "tot" | "van");
            if !plan.filters.is_empty()
                || !query.split_whitespace().filter(content).eq(plan.free_text.split_whitespace().filter(content))
            {
                misses.push(format!("{lang} {query:?}: {}", shown(&plan)));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn only_the_seasons_own_year_is_unbound() {
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for query in ["verano\n\n2020", "midsummer 2020", "winter. 2020", "https://example.org/zomer 2020"] {
            let plan = analyzer.analyze(query).unwrap();
            let mut dates = plan.filters.iter().filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)));
            let f = dates.next().unwrap_or_else(|| panic!("{lang} {query}: {}", shown(&plan)));
            assert!(dates.next().is_none(), "{lang} {query}: {}", shown(&plan));
            assert_eq!(f.surface, "2020", "{lang} {query}");
            assert_eq!(&query[f.span.range()], "2020");
        }
    }
}

/// Under a Dutch default `zomer 2019` is a bounded season now, and the
/// year of `2020` after `reports` still filters: only the season's own
/// year is unbound. Under English or Spanish `zomer` is an unknown word
/// and the guard still unbinds its `2019`.
#[test]
fn the_seasons_own_year_stays_unbound_next_to_reports() {
    for lang in ["en", "es", "nl"] {
        let plan = analyzer(lang).analyze("zomer 2019, reports 2020").unwrap();
        let mut dates: Vec<_> =
            plan.filters.iter().filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))).collect();
        if lang == "nl" {
            let season = dates.iter().find(|f| f.surface == "zomer 2019");
            assert!(season.is_some(), "{lang}: {}", shown(&plan));
            dates.retain(|f| f.surface != "zomer 2019");
        } else {
            assert!(plan.free_text.contains("zomer"), "{lang}: {}", shown(&plan));
        }
        let [year] = dates.as_slice() else { panic!("{lang}: {}", shown(&plan)) };
        assert_eq!(year.surface, "2020", "{lang}");
    }
}

/// Only `H1` and `H2` name a half: `H3 2020` and `H0 2020` filter on the
/// year alone and leave their first word in the free text.
#[test]
fn only_h1_and_h2_are_halves() {
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for (query, word) in [("H3 2020", "H3"), ("H0 2020", "H0"), ("h12 2020", "h12")] {
            let plan = analyzer.analyze(query).unwrap();
            let [f] = plan.filters.as_slice() else { panic!("{lang} {query:?}: {}", shown(&plan)) };
            assert_eq!(f.surface, "2020", "{lang} {query:?}: {}", shown(&plan));
            assert!(plan.free_text.contains(word), "{lang} {query:?}: {}", shown(&plan));
        }
    }
}
