//! A query window that starts inside a bracket or a markup tag keeps the
//! whole text's reading of a comparison sign.
use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn temporal(query: &str) -> Vec<(String, QueryComparisonOp)> {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)))
        .map(|f| (f.surface.clone(), f.comparison))
        .collect()
}

/// `ago` and an attribute value each start a second window after the
/// opening `<`. Read alone, that window shows a `>` with nothing before
/// it. The sign compares only where the whole text says so.
#[test]
fn a_window_inside_a_bracket_or_tag_does_not_sign_the_next_time() {
    use QueryComparisonOp::{Gt, Gte, Lt, Range};
    for (query, want) in [
        ("<2 days ago> 2017", &[("2 days ago", Range), ("2017", Range)][..]),
        ("<3 weeks ago> 2026-07-14T15:00", &[("3 weeks ago", Range), ("2026-07-14T15:00", Range)]),
        (
            "<time datetime=\"2026-07-14\">July 14, 2026</time> at 3pm",
            &[("2026-07-14", Range), ("July 14, 2026", Range), ("3pm", Range)],
        ),
        // The only window that holds the year starts inside the tag.
        ("<td class=\"c 5\">2016</td>", &[("2016", Range)]),
        ("<td> = 2016", &[("2016", Range)]),
        ("<td> = 2026-07-14T15:00", &[("2026-07-14T15:00", Range)]),
        ("<2016> = 2017", &[("<2016", Lt), ("> = 2017", Gte)]),
        ("<2016/x> = 2019", &[("<2016", Lt), ("> = 2019", Gte)]),
        ("<tomorrow> = 2019", &[("<tomorrow", Lt), ("2019", Range)]),
        ("<tomorrow/x> = 2019", &[("<tomorrow", Lt), ("2019", Range)]),
        ("<2016/x>=2017", &[("<2016", Lt), (">=2017", Gte)]),
        ("<tomorrow/x>\n= 2019", &[("tomorrow", Range), ("2019", Range)]),
        // A `<` whose time ends at a glued closing bracket bounds nothing.
        ("<tomorrow>", &[("tomorrow", Range)]),
        ("<tomorrow/release>", &[("tomorrow", Range)]),
        ("<2 days ago>", &[("2 days ago", Range)]),
        ("café: <2016> and > 2017", &[("2016", Range), ("> 2017", Gte)]),
        ("<2026-07-14T15:00/2026-07-14T16:00>", &[("2026-07-14T15:00", Range), ("2026-07-14T16:00", Range)]),
        // Signs the whole text reads as comparisons stay.
        ("<2016 and count>2 days ago", &[("<2016", Lt), (">2 days ago", Gte)]),
        ("2 days ago > 2017", &[("2 days ago", Range), ("> 2017", Gte)]),
        ("<3 4 5 6 7 days ago> 2017", &[("7 days ago", Range), ("> 2017", Gte)]),
        ("<td> > 2026-07-14T15:00", &[("> 2026-07-14T15:00", Gt)]),
    ] {
        let want: Vec<_> = want.iter().map(|&(surface, op)| (surface.to_owned(), op)).collect();
        assert_eq!(temporal(query), want, "{query}");
    }
}

/// English reads `=2016` as the year 2016, so `>= =2016` is `>=` before
/// that year: the first `=` is the sign's and the second the year's. A
/// window that starts at the year gets its sign from the source. A window
/// that starts at an earlier word (`a`, another time, a bracket) shows the
/// grammar the sign too, and the signed mention it returns is checked
/// against the whole text from the year's own `=`. Each row reads as
/// `TimeAnnotator` reads the same text in a document (#3429, #3432).
#[test]
fn a_sign_before_a_year_with_its_own_equals_is_a_bound_in_every_window() {
    use QueryComparisonOp::{Gte, Lt, Range};
    use turbo_analysis_layers::Relation::{self, None as Plain, Since, Until};

    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let grammar = turbo_grammar::TimeAnnotator::english();
    let reference = turbo_query::DateTime::parse("2026-07-14T00:00").unwrap();
    let mut misses = Vec::new();
    for (query, want) in [
        (">= =2016", &[(">= =2016", Since, Gte)][..]),
        ("x >= =2016", &[(">= =2016", Since, Gte)]),
        ("a >= =2016", &[(">= =2016", Since, Gte)]),
        ("a >= = 2016 deploy", &[(">= = 2016", Since, Gte)]),
        ("a > = =2016", &[("> = =2016", Since, Gte)]),
        ("a <= =2016", &[("<= =2016", Until, Lt)]),
        ("a <\t= =\t2016", &[("<\t= =\t2016", Until, Lt)]),
        ("2015 >= =2016", &[("2015", Plain, Range), (">= =2016", Since, Gte)]),
        ("monday >= =2016", &[("monday", Plain, Range), (">= =2016", Since, Gte)]),
        ("<2017> >= =2016", &[("2017", Plain, Range), (">= =2016", Since, Gte)]),
        ("<tomorrow> >= =2016", &[("tomorrow", Plain, Range), (">= =2016", Since, Gte)]),
        ("a >= =2016 and <= =2018", &[(">= =2016", Since, Gte), ("<= =2018", Until, Lt)]),
        ("a >= =2016>", &[(">= =2016", Since, Gte)]),
        // One `=` after the sign is the sign's own, as before.
        ("a > =2016", &[("> =2016", Since, Gte)]),
        ("a < = 2016", &[("< = 2016", Until, Lt)]),
        // A sign that compares nothing leaves the year its own `=`, and a
        // glued `==` is another operator.
        ("a !>= =2016", &[("=2016", Plain, Range)]),
        ("mail\n> = =2016", &[("=2016", Plain, Range)]),
        ("a >==2016", &[("2016", Plain, Range)]),
        ("a >= ==2016", &[("2016", Plain, Range)]),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let in_query: Vec<(&str, Relation, QueryComparisonOp)> = plan
            .filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(t) => {
                    Some((&query[f.span.range()], t.modifier.relation, f.comparison))
                }
                _ => None,
            })
            .collect();
        let times = grammar.find(query, turbo_analysis::ViewId::SOURCE, Some(reference));
        let in_document: Vec<(&str, Relation)> =
            times.spans.iter().map(|(ix, span)| (&query[span.range()], times.get(ix).modifier.relation)).collect();
        let want_document: Vec<(&str, Relation)> =
            want.iter().map(|&(surface, relation, _)| (surface, relation)).collect();
        if in_query != want || in_document != want_document {
            misses.push(format!("{query:?}: query {in_query:?}, document {in_document:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// The one-pass filter can recover a sign from the source. Consumers
/// of the underlying Times layer need the relation on the mention itself.
#[test]
fn on_keeps_a_signed_weekday_in_the_time_layer() {
    use turbo_analysis_layers::Relation;

    let profile = turbo_query::QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap());
    for (query, surface, relation) in [
        ("on >= monday", ">= monday", Relation::Since),
        ("flights on <= monday", "<= monday", Relation::Until),
        ("on<=monday", "<=monday", Relation::Until),
    ] {
        let (doc, _) = profile.analyze_document(query).unwrap();
        let times = doc.get::<turbo_analysis_layers::Times>().unwrap();
        assert_eq!(times.spans.len(), 1, "{query}");
        let (ix, span) = times.spans.iter().next().unwrap();
        assert_eq!((&query[span.range()], times.get(ix).modifier.relation), (surface, relation), "{query}");
    }
}
