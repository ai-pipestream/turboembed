//! A Dutch interval between two relative periods (`van de vorige week tot
//! de volgende week`, `tussen de vorige week en de volgende week`) reads
//! as one range whether or not either bound carries its article, as
//! `van vorige week tot volgende week` and `from last week to next week`
//! do.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn local(s: &str) -> Option<i64> {
    Some(DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds())
}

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
            assert_eq!(&query[f.span.range()], f.surface, "{query}");
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
            (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

/// The reference is Tuesday 2026-07-14: last week starts on 2026-07-06.
/// A range that ends at a relative period takes in that whole period, so
/// `tot de volgende week` ends before 2026-07-27, as `tot volgende week`
/// and `to next week` do. The bare interval, with no `van` or `tussen`,
/// takes the articles too.
#[test]
fn an_interval_with_articles_reads_as_one_range() {
    let weeks = (local("2026-07-06"), local("2026-07-27"));
    let years = (local("2025-01-01"), local("2028-01-01"));
    let cases = [
        ("van de vorige week tot de volgende week", "van de vorige week tot de volgende week", weeks, ""),
        ("van vorige week tot de volgende week", "van vorige week tot de volgende week", weeks, ""),
        ("van de vorige week tot volgende week", "van de vorige week tot volgende week", weeks, ""),
        ("tussen de vorige week en de volgende week", "tussen de vorige week en de volgende week", weeks, ""),
        ("vanaf de vorige week tot de volgende week", "vanaf de vorige week tot de volgende week", weeks, ""),
        ("Van De Vorige Week Tot De Volgende Week", "Van De Vorige Week Tot De Volgende Week", weeks, ""),
        ("van de vorige week\ntot de volgende week.", "van de vorige week\ntot de volgende week", weeks, ""),
        ("van het vorige jaar tot het volgende jaar", "van het vorige jaar tot het volgende jaar", years, ""),
        ("vorige week tot de volgende week", "vorige week tot de volgende week", weeks, ""),
        ("de vorige week tot de volgende week", "de vorige week tot de volgende week", weeks, ""),
        ("de vorige week tot en met de volgende week", "de vorige week tot en met de volgende week", weeks, ""),
        ("het vorige jaar t/m het volgende jaar", "het vorige jaar t/m het volgende jaar", years, ""),
        (
            "verslagen van de vorige week tot de volgende week",
            "van de vorige week tot de volgende week",
            weeks,
            "verslagen",
        ),
    ];
    let nl = analyzer("nl");
    let mut wrong = Vec::new();
    for (query, surface, (start, end), free) in cases {
        let want = (vec![(surface.to_owned(), QueryComparisonOp::Range, start, end)], free.to_owned());
        let got = rows(&nl, query);
        if got != want {
            wrong.push(format!("{query:?}\n  got:  {got:?}\n  want: {want:?}"));
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// The articles change nothing about the bounds: `van de vorige week tot
/// de volgende week` is `van vorige week tot volgende week` and `from last
/// week to next week`.
#[test]
fn the_articles_change_no_bound() {
    let bounds = |lang: &str, query: &str| {
        let (rows, _) = rows(&analyzer(lang), query);
        rows.into_iter().map(|r| (r.1, r.2, r.3)).collect::<Vec<_>>()
    };
    let want = bounds("en", "from last week to next week");
    assert_eq!(bounds("nl", "van vorige week tot volgende week"), want);
    assert_eq!(bounds("nl", "van het vorige jaar tot het volgende jaar"), bounds("en", "from last year to next year"));
    assert_eq!(bounds("nl", "van de vorige week tot de volgende week"), want);
    assert_eq!(bounds("nl", "tussen de vorige week en de volgende week"), want);
}
