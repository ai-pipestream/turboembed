//! A Dutch relation word before an article and a relative period (`sinds
//! de vorige week`, `tot de volgende maand`) keeps its one-sided bound, as
//! it does before the bare period and as `since last week` and `desde la
//! semana pasada` do. `tot` takes in the whole period it bounds (#4191).

use turbo_analysis_layers::Relation;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

/// The surface, comparison, bounds and relation of each temporal filter.
type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>, Relation);
/// A query and the one filter it should read.
type Case = (&'static str, &'static str, QueryComparisonOp, Option<i64>, Option<i64>, Relation);

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn local(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<Row> {
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                assert_eq!(&query[f.span.range()], f.surface, "{query:?}");
                Some((f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn a_relation_before_an_article_and_a_relative_period_keeps_its_bound() {
    use QueryComparisonOp::{Gte, Lt, Range};
    use Relation::{After, Since, Until};
    let nl = analyzer("nl");
    let cases: &[Case] = &[
        ("sinds de vorige week", "sinds de vorige week", Gte, local("2026-07-06T00:00"), None, Since),
        ("Sinds De Vorige Week", "Sinds De Vorige Week", Gte, local("2026-07-06T00:00"), None, Since),
        ("sinds de\nvorige week.", "sinds de\nvorige week", Gte, local("2026-07-06T00:00"), None, Since),
        ("sinds de afgelopen week", "sinds de afgelopen week", Gte, local("2026-07-06T00:00"), None, Since),
        ("sinds het vorige jaar", "sinds het vorige jaar", Gte, local("2025-01-01T00:00"), None, Since),
        ("sinds het vorige decennium", "sinds het vorige decennium", Gte, local("2010-01-01T00:00"), None, Since),
        ("sinds de vorige werkweek", "sinds de vorige werkweek", Gte, local("2026-07-06T00:00"), None, Since),
        ("sinds het vorige weekend", "sinds het vorige weekend", Gte, local("2026-07-11T00:00"), None, Since),
        ("vanaf de volgende week", "vanaf de volgende week", Gte, local("2026-07-20T00:00"), None, Since),
        ("na de vorige week", "na de vorige week", Gte, local("2026-07-13T00:00"), None, After),
        ("tot de volgende maand", "tot de volgende maand", Lt, None, local("2026-09-01T00:00"), Until),
        ("tot de volgende week", "tot de volgende week", Lt, None, local("2026-07-27T00:00"), Until),
        ("tot het volgende jaar", "tot het volgende jaar", Lt, None, local("2028-01-01T00:00"), Until),
        ("sinds de vorige maandag", "sinds de vorige maandag", Gte, local("2026-07-06T00:00"), None, Since),
        // `voor de komende week` is "for the coming week" (Recognizers-Text
        // Dutch DateTimeModel), so `voor` takes no article.
        (
            "voor de vorige week",
            "vorige week",
            Range,
            local("2026-07-06T00:00"),
            local("2026-07-13T00:00"),
            Relation::None,
        ),
    ];
    let misses: Vec<String> = cases
        .iter()
        .filter_map(|&(query, surface, op, start, end, relation)| {
            let got = rows(&nl, query);
            let want = vec![(surface.to_owned(), op, start, end, relation)];
            (got != want).then(|| format!("{query:?}: got {got:?}, want {want:?}"))
        })
        .collect();
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
}

/// The article changes nothing about the bound: `sinds de vorige week` is
/// `sinds vorige week`, `since last week` and `desde la semana pasada`.
#[test]
fn sinds_de_vorige_week_matches_since_last_week() {
    let bound = |lang: &str, query: &str| {
        let got = rows(&analyzer(lang), query);
        let [(_, op, start, end, relation)] = got.as_slice() else { panic!("{lang} {query:?}: {got:?}") };
        (*op, *start, *end, *relation)
    };
    let want = bound("en", "since last week");
    assert_eq!(bound("es", "desde la semana pasada"), want);
    assert_eq!(bound("nl", "sinds vorige week"), want);
    assert_eq!(bound("nl", "sinds de vorige week"), want);
}
