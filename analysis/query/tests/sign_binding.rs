//! What a comparison sign binds, read the same way by the document
//! grammar and by a query: a quantity after a Spanish article, an address
//! between the sign and its time, and a sign that only quotes, brackets or
//! ends a line.

use turbo_analysis::ViewId;
use turbo_analysis_layers::Relation::{self, After, Before, None as Plain, Since, Until};
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type Row<'a> = (&'a str, &'a [(&'a str, Relation)]);

/// Every row is read twice with the reference date 2026-07-14: as a
/// document by `grammar` and as a query. Both must find the same time
/// surfaces with the same relations, and every miss is listed.
fn check(grammar: &TimeAnnotator, language: &str, rows: &[Row<'_>]) {
    let reference = DateTime::midnight(Date::new(2026, 7, 14).unwrap());
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language(language)
        .build()
        .unwrap();
    let mut misses = Vec::new();
    for &(text, want) in rows {
        let times = grammar.find(text, ViewId::SOURCE, Some(reference));
        let document: Vec<_> =
            times.spans.iter().map(|(ix, span)| (&text[span.range()], times.get(ix).modifier.relation)).collect();
        if document != want {
            misses.push(format!("document {text:?}: got {document:?}, want {want:?}"));
        }
        let plan = analyzer.analyze(text).unwrap();
        let query: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|filter| match &filter.payload {
                StructuredFilterPayload::Temporal(t) => Some((filter.surface.as_str(), t.modifier.relation)),
                _ => None,
            })
            .collect();
        if query != want {
            misses.push(format!("query {text:?}: got {query:?}, want {want:?}"));
        }
        // A time without a relation is a plain range filter.
        for filter in &plan.filters {
            if let StructuredFilterPayload::Temporal(t) = &filter.payload {
                let plain = t.modifier.relation == Plain;
                if plain != (filter.comparison == QueryComparisonOp::Range) {
                    misses.push(format!("query {text:?}: {:?} with {:?}", filter.comparison, t.modifier.relation));
                }
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// After a sign, `la` or `las` and a bare number are a quantity when a
/// noun, a unit or a percent sign follows, and the weekday before the
/// sign stays a plain day. The one-character signs `≤`, `≥`, `⩽` and `⩾`
/// follow the rule of `<`, `>`, `<=` and `>=`, also where the quantity
/// ends the query.
#[test]
fn an_article_and_a_quantity_after_any_sign_leave_the_weekday_plain() {
    let plain_monday: &[(&str, Relation)] = &[("lunes", Plain)];
    let mut rows: Vec<Row<'_>> = Vec::new();
    let queries: Vec<String> = ["<", ">", "<=", ">=", "\u{2264}", "\u{2265}", "\u{2a7d}", "\u{2a7e}"]
        .iter()
        .flat_map(|sign| {
            [
                format!("avance del lunes {sign} las 3 km"),
                format!("avance del lunes {sign}las 3 km"),
                format!("avance del lunes {sign} la 3 km"),
                format!("avance del lunes {sign} los 3 km"),
                format!("ventas del lunes {sign} las 3%"),
                format!("ventas del lunes {sign} el 3% del total"),
                format!("ventas el lunes {sign} el 5 por ciento"),
                format!("distancia el lunes {sign} las 3 millas"),
                format!("distancia el lunes {sign} las tres millas"),
                format!("ventas el lunes {sign} las tres%"),
                format!("cajas el lunes {sign} las 3 en stock"),
            ]
        })
        .collect();
    rows.extend(queries.iter().map(|query| (query.as_str(), plain_monday)));
    check(&TimeAnnotator::spanish(), "es", &rows);
}

/// The clocks the same signs do bound: the hour ends the clause or is
/// written out as a clock.
#[test]
fn a_clock_after_a_one_character_sign_still_bounds_the_weekday() {
    check(
        &TimeAnnotator::spanish(),
        "es",
        &[
            ("lunes \u{2265} las 3", &[("lunes \u{2265} las 3", Since)]),
            ("lunes \u{2264} la 3", &[("lunes \u{2264} la 3", Until)]),
            ("lunes \u{2a7e} las 15:00", &[("lunes \u{2a7e} las 15:00", Since)]),
            ("lunes \u{2a7d} las 3 de la tarde", &[("lunes \u{2a7d} las 3 de la tarde", Until)]),
            ("lunes \u{2265} las 3 en punto", &[("lunes \u{2265} las 3 en punto", Since)]),
            ("lunes \u{2265} las 3, sin falta", &[("lunes \u{2265} las 3", Since)]),
            ("lunes \u{2265} las 3 pm", &[("lunes \u{2265} las 3 pm", Since)]),
            ("reuni\u{f3}n el lunes \u{2264} las 3 y media", &[("lunes \u{2264} las 3 y media", Until)]),
            ("lunes \u{2265} las 3 y \u{2264} las 5", &[("lunes \u{2265} las 3", Since), ("\u{2264} las 5", Until)]),
            ("lunes > las 3", &[("lunes > las 3", After)]),
            ("fecha \u{2265} el lunes", &[("\u{2265} el lunes", Since)]),
        ],
    );
}

/// A sign binds its time only across spaces and tabs. An address between
/// the sign, its `=`, its article and the time leaves the time unsigned.
#[test]
fn a_sign_does_not_bind_a_time_across_an_address() {
    check(
        &TimeAnnotator::english(),
        "en",
        &[
            ("status > http://x.example/y 2016", &[("2016", Plain)]),
            ("status >= http://x.example/y 2016", &[("2016", Plain)]),
            ("status < http://x.example/y 2016", &[("2016", Plain)]),
            ("status \u{2265} http://x.example/y 2016", &[("2016", Plain)]),
            ("status \u{2264} http://x.example/y 2016", &[("2016", Plain)]),
            ("status \u{2a7e} http://x.example/y 2016", &[("2016", Plain)]),
            ("status > = http://x.example/y 2016", &[("2016", Plain)]),
            ("status > www.x.example 2016", &[("2016", Plain)]),
            ("> http://x.example/y 2016", &[("2016", Plain)]),
            ("status > http://x.example/y tomorrow", &[("tomorrow", Plain)]),
            ("status > http://x.example/y 2026-07-14T15:00", &[("2026-07-14T15:00", Plain)]),
            ("status >http://x.example/y 2026-07-14T15:00", &[("2026-07-14T15:00", Plain)]),
            ("status > the http://x.example/y 1990s", &[("1990s", Plain)]),
            ("status >\t2016", &[(">\t2016", After)]),
            ("status \u{2265} 2016", &[("\u{2265} 2016", Since)]),
        ],
    );
    check(
        &TimeAnnotator::spanish(),
        "es",
        &[
            ("fecha > http://x.example/y el lunes", &[("lunes", Plain)]),
            ("fecha \u{2265} http://x.example/y el lunes", &[("lunes", Plain)]),
            ("fecha > el http://x.example/y lunes", &[("lunes", Plain)]),
            ("fecha \u{2265} el http://x.example/y lunes", &[("lunes", Plain)]),
            ("fecha > las http://x.example/y 15:00", &[("15:00", Plain)]),
            ("fecha > el lunes", &[("> el lunes", After)]),
        ],
    );
}

/// A `>` that starts a quoted line, a `<` whose time ends at a glued `>`
/// and a sign that ends the line before the time compare nothing. A sign
/// that starts the whole text still compares: a query is one line.
#[test]
fn a_quote_marker_a_bracket_and_a_sign_at_a_line_end_compare_nothing() {
    let stamp = "2026-07-14T15:00";
    check(
        &TimeAnnotator::english(),
        "en",
        &[
            ("mail\n> 2026-07-14T15:00 deploy started", &[(stamp, Plain)]),
            ("mail\n> > 2026-07-14T15:00 deploy started", &[(stamp, Plain)]),
            ("> > 2026-07-14T15:00 deploy started", &[(stamp, Plain)]),
            ("mail\n> tomorrow we deploy", &[("tomorrow", Plain)]),
            ("mail\n  > tomorrow we deploy", &[("tomorrow", Plain)]),
            ("<2026-07-14T15:00>", &[(stamp, Plain)]),
            ("<2026-07-14T15:00/2026-07-14T16:00>", &[(stamp, Plain), ("2026-07-14T16:00", Plain)]),
            ("<2016>", &[("2016", Plain)]),
            ("<tomorrow>", &[("tomorrow", Plain)]),
            ("status >\n2026-07-14T15:00 deploy", &[(stamp, Plain)]),
            ("status >\ntomorrow deploy", &[("tomorrow", Plain)]),
            ("status <\r\n2016", &[("2016", Plain)]),
            ("status >=\n2016", &[("2016", Plain)]),
            // One line: the sign compares.
            ("> 2026-07-14T15:00 deploy started", &[("> 2026-07-14T15:00", After)]),
            ("> tomorrow we deploy", &[("> tomorrow", After)]),
            ("status > tomorrow deploy", &[("> tomorrow", After)]),
            ("<2026-07-14T15:00", &[("<2026-07-14T15:00", Before)]),
            ("<2016", &[("<2016", Before)]),
            ("mail\nlimit > 2016", &[("> 2016", After)]),
        ],
    );
}
