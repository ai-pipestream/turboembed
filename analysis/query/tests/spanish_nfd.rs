//! Canonically equivalent Spanish time words must open the same grammar
//! window, while the filter and its value still slice the original query.

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
    TemporalFilter,
};
use turbo_unicode::normalize::{Form, normalize};

fn analyzers() -> (QueryAnalysisProfile, OnePassQueryAnalyzer) {
    let date = Date::new(2026, 7, 14).unwrap();
    (
        QueryAnalysisProfile::builder().with_default_language("es").with_reference_date(date).build().unwrap(),
        OnePassQueryAnalyzer::builder().with_default_language("es").with_reference_date(date).build().unwrap(),
    )
}

fn nfd(text: &str) -> String {
    let mut out = String::new();
    normalize(Form::Nfd, text, &mut out);
    out
}

fn check(
    (profile, one_pass): &(QueryAnalysisProfile, OnePassQueryAnalyzer),
    query: &str,
    surface: &str,
    value: &str,
    free: &str,
) -> (QueryComparisonOp, TemporalFilter) {
    let result = profile.analyze(query).unwrap();
    let plan = one_pass.analyze(query).unwrap();
    let rows: Vec<_> = result.temporal_filters().collect();
    let ([(filter, t)], [item]) = (rows.as_slice(), plan.filters.as_slice()) else {
        panic!("{query:?}: profile {rows:?}, one pass {:?}", plan.filters);
    };
    let StructuredFilterPayload::Temporal(time) = &item.payload else { panic!("{query:?}: {item:?}") };
    assert_eq!(filter.surface, surface, "{query:?}");
    assert_eq!(&query[filter.span.range()], surface, "{query:?}");
    assert_eq!(item.span, filter.span, "{query:?}");
    assert_eq!(item.surface, surface, "{query:?}");
    assert_eq!(&query[item.value_span.range()], value, "{query:?}");
    assert_eq!(result.free_text, free, "{query:?}");
    assert_eq!(plan.free_text, free, "{query:?}");
    assert_eq!(time, *t, "{query:?}");
    (item.comparison, time.clone())
}

#[test]
fn days_ago_preserve_the_reference_day_and_comparison_bounds() {
    use QueryComparisonOp::{Lt, Range};
    let analyzers = analyzers();
    let midnight = |day| DateTime::midnight(Date::new(2026, 7, day).unwrap()).local_seconds();
    for unit in ["días", "dias", "di\u{301}as", "DI\u{301}AS"] {
        for (head, op, start, end) in [
            ("hace", Range, Some(11), 12),
            ("hace menos de", Range, Some(12), 15),
            ("hace ma\u{301}s de", Lt, None, 11),
        ] {
            let query = format!("{head} 3 {unit}");
            let value = if head == "hace" { query.clone() } else { format!("3 {unit}") };
            let (comparison, time) = check(&analyzers, &query, &query, &value, "");
            assert_eq!(comparison, op, "{query:?}");
            assert_eq!(time.start_epoch_seconds, start.map(midnight), "{query:?}");
            assert_eq!(time.end_epoch_seconds, Some(midnight(end)), "{query:?}");
        }
    }
}

#[test]
fn spans_and_free_text_use_original_bytes() {
    let analyzers = analyzers();
    let surface = "hace menos de 3 di\u{301}as";
    let query = format!("cafe\u{301} {surface} urgente");
    check(&analyzers, &query, surface, "3 di\u{301}as", "cafe\u{301} urgente");
}

#[test]
fn accented_time_words_keep_the_same_reading() {
    let analyzers = analyzers();
    for query in [
        "hace 1 día",
        "hace 3 años",
        "este año",
        "mañana",
        "esta mañana",
        "cada mañana",
        "mediodía",
        "miércoles",
        "sábado",
        "miércoles de ceniza",
        "día del trabajo",
        "próximo año nuevo",
        "de 3 a 5 días después de la próxima navidad",
        "la próxima semana",
        "el último mes",
        "hace dieciséis días",
        "séptimo de julio",
        "el próximo día hábil",
        "3 días después de mañana",
        "de 3 a 5 días a partir del próximo miércoles",
        "sábado a las 3 de la mañana",
    ] {
        let expected = check(&analyzers, query, query, query, "");
        let decomposed = nfd(query);
        assert_eq!(check(&analyzers, &decomposed, &decomposed, &decomposed, ""), expected, "{query}");
    }
}

#[test]
fn unrelated_accents_mornings_and_refused_moves_do_not_become_dates() {
    let (profile, one_pass) = analyzers();
    for query in [
        "hace 3 diás",
        "hace 3 dïas",
        "manana",
        "buena mañana",
        "la mañana",
        "hace 1,5 años",
        "el próximo siglo milésimo",
        "hace de 0,5 a 1 hábil",
        "de 0,0625 a 3 días después de hoy",
        "1 mes y 1,5 años antes de hoy",
        "menos de 1,5 días hábiles después de hoy",
        "más de 1,5 días laborables después de hoy",
        "menos de medio día antes de hace 2 días",
    ] {
        for text in [query, &nfd(query)] {
            let result = profile.analyze(text).unwrap();
            let plan = one_pass.analyze(text).unwrap();
            assert_eq!(result.temporal_filters().count(), 0, "{text:?}");
            assert!(plan.filters.is_empty(), "{text:?}: {:?}", plan.filters);
        }
    }
}

#[test]
fn a_year_list_stays_two_years_and_a_duration_keeps_its_suffix() {
    let (profile, one_pass) = analyzers();
    let list = "los an\u{303}os 2000 y/o el 2001";
    let result = profile.analyze(list).unwrap();
    let plan = one_pass.analyze(list).unwrap();
    let years = ["2000", "2001"];
    assert_eq!(result.temporal_filters().map(|(f, _)| &list[f.span.range()]).collect::<Vec<_>>(), years);
    assert_eq!(plan.filters.iter().map(|f| &list[f.span.range()]).collect::<Vec<_>>(), years);

    let query = "dos horas O MA\u{301}S";
    let result = profile.analyze(query).unwrap();
    let plan = one_pass.analyze(query).unwrap();
    let [item] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!(item.comparison, QueryComparisonOp::Gte);
    assert_eq!(&query[item.span.range()], query);
    assert_eq!(&query[item.value_span.range()], "dos horas");
    assert_eq!(result.temporal_filters().next().unwrap().0.span, item.value_span);
}
