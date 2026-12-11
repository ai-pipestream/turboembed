//! Sign guards the Spanish grammar and the query filter step share: a
//! comparison sign that is part of another operator, or that sits across
//! a line break from its clock, bounds nothing in either reader, for a
//! clock on its own and for a clock after a weekday.

use turbo_analysis::ViewId;
use turbo_analysis_layers::Relation;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

#[test]
fn weekday_and_standalone_clocks_share_sign_guards_in_both_readers() {
    use QueryComparisonOp::{Gt, Gte, Range};
    use Relation::{After, None as Plain, Since};

    type FilterRow<'a> = (&'a str, QueryComparisonOp, Relation);

    let reference = Date::new(2026, 7, 14).unwrap();
    let analyzer = OnePassQueryAnalyzer::builder().with_reference_date(reference).build().unwrap();
    let reference = DateTime::midnight(reference);
    let grammar = TimeAnnotator::spanish().with_reference(reference);
    let cases: &[(&str, &[FilterRow<'_>])] = &[
        ("|> las 15:00", &[("15:00", Range, Plain)]),
        ("+> las 15:00", &[("15:00", Range, Plain)]),
        ("%> las 15:00", &[("15:00", Range, Plain)]),
        ("lunes |> las 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        ("lunes +> las 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        ("lunes %> las 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        ("lunes |> las 3", &[("lunes", Range, Plain), ("3", Range, Plain)]),
        ("turno >\nlas 15:00", &[("15:00", Range, Plain)]),
        ("lunes >\nlas 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        ("texto\n> las 15:00", &[("15:00", Range, Plain)]),
        ("texto\n> las 15:00 del lunes", &[("15:00 del lunes", Range, Plain)]),
        ("lunes\n> las 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        ("> las 15:00\n> las 16:00", &[("> las 15:00", Gt, After), ("16:00", Range, Plain)]),
        ("lunes > las 15:00", &[("lunes > las 15:00", Gt, After)]),
        ("lunes >= las 15:00", &[("lunes >= las 15:00", Gte, Since)]),
    ];
    for &(query, want) in cases {
        let plan = analyzer.analyze(query).unwrap();
        let got_query: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(t) => Some((f.surface.as_str(), f.comparison, t.modifier.relation)),
                _ => None,
            })
            .collect();
        assert_eq!(got_query, want, "query: {query:?}");

        let times = grammar.find(query, ViewId::SOURCE, Some(reference));
        let got_grammar: Vec<_> =
            times.spans.iter().map(|(i, sp)| (&query[sp.range()], times.get(i).modifier.relation)).collect();
        let want_grammar: Vec<_> = want.iter().map(|&(s, _, r)| (s, r)).collect();
        assert_eq!(got_grammar, want_grammar, "grammar: {query:?}");
    }

    // English `moded_date` must not wrap a rejected sign across a line break either.
    for (query, want) in [
        ("monday >\n3pm", vec![("monday", Range, Plain), ("3pm", Range, Plain)]),
        ("monday\n> 3pm", vec![("monday", Range, Plain), ("3pm", Range, Plain)]),
        ("monday > 3pm", vec![("monday > 3pm", Gt, After)]),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let got: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(t) => Some((f.surface.as_str(), f.comparison, t.modifier.relation)),
                _ => None,
            })
            .collect();
        assert_eq!(got, want, "en: {query:?}");
    }
}
