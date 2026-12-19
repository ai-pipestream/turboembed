//! A Spanish decade named by its article and round ten alone, `los
//! noventa`, `los 90`, `los veinte`, reads as the decade only where nothing
//! but the end of the text or punctuation follows the number.
//! A number that counts what follows (`los noventa días`, `los 90 minutos`,
//! `los noventa libros`, `los noventa y dos`) names no decade.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn year(y: i32) -> Option<i64> {
    Some(DateTime::parse(&format!("{y}-01-01T00:00")).unwrap().local_seconds())
}

/// Every filter of `query` as (surface, comparison, start, end), after
/// checking that no two filter spans overlap, and the free text.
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
            match &f.payload {
                StructuredFilterPayload::Temporal(t) => {
                    (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
                }
                _ => (f.surface.clone(), f.comparison, None, None),
            }
        })
        .collect();
    (rows, plan.free_text)
}

/// With no century, the decade is the last one that starts by the
/// reference, as `los años 90` is: the nineties are 1990..2000 and the
/// twenties 2020..2030 on 2026-07-14.
#[test]
fn a_bare_round_ten_after_los_reads_as_the_decade() {
    use QueryComparisonOp::{Gte, Lt, Range};
    let cases = [
        ("los noventa", "los noventa", Range, year(1990), year(2000), ""),
        ("los 90", "los 90", Range, year(1990), year(2000), ""),
        ("los veinte", "los veinte", Range, year(2020), year(2030), ""),
        ("los ochenta", "los ochenta", Range, year(1980), year(1990), ""),
        ("Los Noventa", "Los Noventa", Range, year(1990), year(2000), ""),
        ("los noventa.", "los noventa", Range, year(1990), year(2000), ""),
        ("los 90, música", "los 90", Range, year(1990), year(2000), "música"),
        ("desde los noventa", "desde los noventa", Gte, year(1990), None, ""),
        ("antes de los 90", "antes de los 90", Lt, None, year(1990), ""),
    ];
    let mut wrong = Vec::new();
    for lang in ["es", "en"] {
        let analyzer = analyzer(lang);
        for (query, surface, op, start, end, free) in cases {
            let want = (vec![(surface.to_owned(), op, start, end)], free.to_owned());
            let got = rows(&analyzer, query);
            if got != want {
                wrong.push(format!("{lang} {query:?}\n  got:  {got:?}\n  want: {want:?}"));
            }
        }
    }
    // An English profile keeps the Spanish `en` and `de` in the free text,
    // as it does around `los años noventa`.
    for (lang, query, free) in [
        ("es", "en los noventa", ""),
        ("en", "en los noventa", "en"),
        ("es", "música de los noventa", "música"),
        ("en", "música de los noventa", "música de"),
    ] {
        let want = (vec![("los noventa".to_owned(), Range, year(1990), year(2000))], free.to_owned());
        let got = rows(&analyzer(lang), query);
        if got != want {
            wrong.push(format!("{lang} {query:?}\n  got:  {got:?}\n  want: {want:?}"));
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// A round ten that counts the word after it, or runs on into a larger
/// number, keeps its reading without the decade; `los diez` names no
/// decade on its own.
#[test]
fn a_counting_round_ten_after_los_names_no_decade() {
    use QueryComparisonOp::{Eq, Range};
    let cases: [(&str, &[(&str, QueryComparisonOp)]); 11] = [
        ("los noventa días", &[("noventa días", Eq)]),
        ("los 90 minutos", &[("90 minutos", Eq)]),
        ("los veinte años", &[("veinte años", Eq)]),
        ("los noventa libros", &[]),
        ("los noventa y dos", &[]),
        // The query reads a percent as a quantity (#4119), never as a decade.
        ("los 90%", &[("90%", Eq)]),
        ("los noventa mil", &[]),
        ("los diez", &[]),
        ("los 90 €", &[]),
        ("los 90€", &[]),
        ("hoy los noventa libros", &[("hoy", Range)]),
    ];
    let mut wrong = Vec::new();
    for lang in ["es", "en"] {
        let analyzer = analyzer(lang);
        for (query, want) in cases {
            let (got, free) = rows(&analyzer, query);
            let got: Vec<_> = got.into_iter().map(|r| (r.0, r.1)).collect();
            let want: Vec<_> = want.iter().map(|&(s, op)| (s.to_owned(), op)).collect();
            if got != want {
                wrong.push(format!("{lang} {query:?}: got {got:?} free {free:?}, want {want:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}
