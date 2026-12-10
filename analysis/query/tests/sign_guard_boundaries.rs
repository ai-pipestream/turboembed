//! Boundaries of the sign guard that `moded_date` must not bypass.
//!
//! A line break before a bare `>`, a line break after any sign, a
//! continuation quote, and a sign that ends another operator leave the
//! clock or the date plain. A real comparison on one line stays, and so
//! does `<` or `>=` when the break is only before that sign. The query
//! filter and the grammar mention use the same bytes.

use turbo_analysis_layers::Relation;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type Row<'a> = (&'a str, QueryComparisonOp, Relation);

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

fn reference() -> DateTime {
    DateTime::midnight(Date::new(2026, 7, 14).unwrap())
}

/// Byte range of each surface, left to right, so a repeated clock cannot
/// satisfy the check from the wrong occurrence.
fn surfaces(query: &str, rows: &[Row<'_>]) -> Option<Vec<(std::ops::Range<usize>, QueryComparisonOp, Relation)>> {
    let mut from = 0;
    let mut out = Vec::with_capacity(rows.len());
    for &(surface, op, relation) in rows {
        let start = query[from..].find(surface)? + from;
        let end = start + surface.len();
        out.push((start..end, op, relation));
        from = end;
    }
    Some(out)
}

fn check(grammar: &TimeAnnotator, cases: &[(&str, &[Row<'_>])]) -> Vec<String> {
    let analyzer = analyzer();
    let reference = reference();
    let mut misses = Vec::new();
    for &(query, rows) in cases {
        let Some(want) = surfaces(query, rows) else {
            misses.push(format!("{query:?}: a surface is not in the query"));
            continue;
        };
        let plan = analyzer.analyze(query).unwrap();
        let got_query: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(t) => {
                    Some((f.span.range(), f.comparison, t.modifier.relation, f.surface.clone()))
                }
                _ => None,
            })
            .collect();
        let times = grammar.find(query, turbo_analysis::ViewId::SOURCE, Some(reference));
        let got_grammar: Vec<_> = times
            .spans
            .iter()
            .map(|(i, sp)| (sp.range(), times.get(i).modifier.relation, query[sp.range()].to_owned()))
            .collect();
        let want_query: Vec<_> = want
            .iter()
            .map(|(range, op, relation)| (range.clone(), *op, *relation, query[range.clone()].to_owned()))
            .collect();
        let want_grammar: Vec<_> = want
            .iter()
            .map(|(range, _, relation)| (range.clone(), *relation, query[range.clone()].to_owned()))
            .collect();
        if got_query != want_query || got_grammar != want_grammar {
            misses.push(format!(
                "{query:?}\n  query   {got_query:?}\n  grammar {got_grammar:?}\n  want    {want_query:?}"
            ));
        }
    }
    misses
}

#[test]
fn weekday_sign_guard_boundaries_match_in_both_readers() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte, Range};
    use Relation::{After, Before, None as Plain, Since, Until};

    let reference = reference();
    let spanish = TimeAnnotator::spanish().with_reference(reference);
    let english = TimeAnnotator::english().with_reference(reference);

    let es: &[(&str, &[Row<'_>])] = &[
        // A real comparison on one line keeps the sign and its bytes.
        ("lunes > las 15:00", &[("lunes > las 15:00", Gt, After)]),
        ("lunes < las 15:00", &[("lunes < las 15:00", Lt, Before)]),
        ("lunes >= las 15:00", &[("lunes >= las 15:00", Gte, Since)]),
        ("lunes <= las 15:00", &[("lunes <= las 15:00", Lte, Until)]),
        // The following word is outside the span.
        ("lunes > las 15:00 personas", &[("lunes > las 15:00", Gt, After)]),
        ("lunes >\nlas 15:00 personas", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        // Line break after the sign, before it, and on both sides.
        ("lunes >\nlas 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        ("lunes > \n las 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        ("lunes\n> las 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        ("lunes\n>\nlas 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        ("lunes > las\n15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        // Continuation quote: indented, nested, and CRLF.
        ("lunes\n  > las 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        ("lunes\n> > las 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        ("lunes\r\n> las 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        ("lunes >\r\nlas 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        // A sign that is not a time comparison.
        ("lunes -> las 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        ("lunes |> las 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        ("-> las 15:00", &[("15:00", Range, Plain)]),
        // `<` and `>=` stay comparisons when the break is only before them.
        ("lunes\n< las 15:00", &[("lunes\n< las 15:00", Lt, Before)]),
        ("lunes\n>= las 15:00", &[("lunes\n>= las 15:00", Gte, Since)]),
        ("lunes <\nlas 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        ("lunes >=\nlas 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        ("lunes ≥\nlas 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        ("lunes ⩾\nlas 3", &[("lunes", Range, Plain), ("3", Range, Plain)]),
        ("lunes >\n= las 15:00", &[("lunes", Range, Plain), ("15:00", Range, Plain)]),
        // A weekday before a calendar date is one date, including across a
        // single line break. A sign still cannot turn the next line into a clock.
        ("lunes\n15 de julio", &[("lunes\n15 de julio", Range, Plain)]),
        ("lunes\n> 15 de julio", &[("lunes", Range, Plain), ("15 de julio", Range, Plain)]),
        ("lunes >\n15 de julio", &[("lunes", Range, Plain), ("15 de julio", Range, Plain)]),
        ("lunes\n>\n15 de julio", &[("lunes", Range, Plain), ("15 de julio", Range, Plain)]),
        // A clock takes a date on the next line (`14 horas\npróximo lunes`).
        // The sign stays on that clock. `del` does the same, on one line or
        // across the break. The leading weekday is its own date.
        ("lunes > las 15:00\nmartes", &[("lunes", Range, Plain), ("> las 15:00\nmartes", Gt, After)]),
        ("lunes > las 15:00 del martes", &[("lunes", Range, Plain), ("> las 15:00 del martes", Gt, After)]),
        ("lunes > las 15:00\ndel martes", &[("lunes", Range, Plain), ("> las 15:00\ndel martes", Gt, After)]),
    ];
    let en: &[(&str, &[Row<'_>])] = &[
        ("monday > 3pm", &[("monday > 3pm", Gt, After)]),
        ("monday < 3pm", &[("monday < 3pm", Lt, Before)]),
        ("monday >= 3pm", &[("monday >= 3pm", Gte, Since)]),
        ("monday > 3pm please", &[("monday > 3pm", Gt, After)]),
        ("monday >\n3pm", &[("monday", Range, Plain), ("3pm", Range, Plain)]),
        ("monday > \n 3pm", &[("monday", Range, Plain), ("3pm", Range, Plain)]),
        ("monday\n> 3pm", &[("monday", Range, Plain), ("3pm", Range, Plain)]),
        ("monday\n>\n3pm", &[("monday", Range, Plain), ("3pm", Range, Plain)]),
        ("monday\n  > 3pm", &[("monday", Range, Plain), ("3pm", Range, Plain)]),
        ("monday\n> > 3pm", &[("monday", Range, Plain), ("3pm", Range, Plain)]),
        ("monday\r\n> 3pm", &[("monday", Range, Plain), ("3pm", Range, Plain)]),
        ("monday >\r\n3pm", &[("monday", Range, Plain), ("3pm", Range, Plain)]),
        ("monday -> 3pm", &[("monday", Range, Plain), ("3pm", Range, Plain)]),
        ("monday |> 3pm", &[("monday", Range, Plain), ("3pm", Range, Plain)]),
        ("monday >\n3pm please", &[("monday", Range, Plain), ("3pm", Range, Plain)]),
        ("monday\n< 3pm", &[("monday\n< 3pm", Lt, Before)]),
        ("monday\n>= 3pm", &[("monday\n>= 3pm", Gte, Since)]),
        ("monday <\n3pm", &[("monday", Range, Plain), ("3pm", Range, Plain)]),
        ("monday >=\n3pm", &[("monday", Range, Plain), ("3pm", Range, Plain)]),
        ("monday ≥\n3pm", &[("monday", Range, Plain), ("3pm", Range, Plain)]),
        ("monday\nJuly 20", &[("monday\nJuly 20", Range, Plain)]),
        ("monday\n> July 20", &[("monday", Range, Plain), ("July 20", Range, Plain)]),
        ("monday >\nJuly 20", &[("monday", Range, Plain), ("July 20", Range, Plain)]),
        ("monday > 3pm\nTuesday", &[("monday", Range, Plain), ("> 3pm\nTuesday", Gt, After)]),
        ("monday > 3pm on Tuesday", &[("monday", Range, Plain), ("> 3pm on Tuesday", Gt, After)]),
        ("monday > 3pm\non Tuesday", &[("monday", Range, Plain), ("> 3pm\non Tuesday", Gt, After)]),
        ("> 3pm Tuesday", &[("> 3pm Tuesday", Gt, After)]),
    ];

    let mut misses = check(&spanish, es);
    misses.extend(check(&english, en));
    assert!(misses.is_empty(), "{}", misses.join("\n\n"));
}
