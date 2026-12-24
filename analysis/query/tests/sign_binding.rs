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
        // A time without a relation is a plain range filter. The filter
        // span is the same bytes as its surface on the source text, which
        // a non-ASCII sign or weekday makes observable.
        for filter in &plan.filters {
            if let StructuredFilterPayload::Temporal(t) = &filter.payload {
                let plain = t.modifier.relation == Plain;
                if plain != (filter.comparison == QueryComparisonOp::Range) {
                    misses.push(format!("query {text:?}: {:?} with {:?}", filter.comparison, t.modifier.relation));
                }
                if text.get(filter.span.range()) != Some(filter.surface.as_str()) {
                    misses.push(format!(
                        "query {text:?}: span {:?} is {:?}, surface {:?}",
                        filter.span.range(),
                        text.get(filter.span.range()),
                        filter.surface
                    ));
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

/// A weekday the grammar accepts stays bound after every sign, glued or
/// spaced. A line break or punctuation between the sign and the weekday
/// leaves the day plain, and a sign that ends another operator (`->`,
/// `=>`, `!>`, `<>`) does not take the day.
#[test]
fn a_real_weekday_stays_bound_unless_the_sign_cannot_reach_it() {
    check(
        &TimeAnnotator::english(),
        "en",
        &[
            ("status \u{2265} monday", &[("\u{2265} monday", Since)]),
            ("status\u{2265}monday", &[("\u{2265}monday", Since)]),
            ("status <=monday", &[("<=monday", Until)]),
            ("status >= monday", &[(">= monday", Since)]),
            ("status > monday", &[("> monday", After)]),
            ("status < monday", &[("< monday", Before)]),
            ("status \u{2264}\nmonday", &[("monday", Plain)]),
            ("status >=\nmonday", &[("monday", Plain)]),
            ("status >\r\nmonday", &[("monday", Plain)]),
            ("status >, monday", &[("monday", Plain)]),
            ("status \u{2265}, monday", &[("monday", Plain)]),
            ("-> monday", &[("monday", Plain)]),
            ("=>monday", &[("monday", Plain)]),
            ("!> monday", &[("monday", Plain)]),
            ("<>monday", &[("monday", Plain)]),
            ("monday \u{2265} 3pm", &[("monday \u{2265} 3pm", Since)]),
            (">= monday and <= friday", &[(">= monday", Since), ("<= friday", Until)]),
        ],
    );
    check(
        &TimeAnnotator::spanish(),
        "es",
        &[
            ("fecha \u{2265} el lunes", &[("\u{2265} el lunes", Since)]),
            ("fecha \u{2265}el lunes", &[("\u{2265}el lunes", Since)]),
            ("fecha <=el lunes", &[("<=el lunes", Until)]),
            ("fecha >= el lunes", &[(">= el lunes", Since)]),
            ("fecha > el lunes", &[("> el lunes", After)]),
            ("fecha < el lunes", &[("< el lunes", Before)]),
            ("fecha \u{2264} el lunes", &[("\u{2264} el lunes", Until)]),
            ("fecha \u{2a7d} el lunes", &[("\u{2a7d} el lunes", Until)]),
            ("fecha \u{2a7e} el lunes", &[("\u{2a7e} el lunes", Since)]),
            ("fecha \u{2265} el mi\u{00e9}rcoles", &[("\u{2265} el mi\u{00e9}rcoles", Since)]),
            ("fecha \u{2264} el s\u{00e1}bado", &[("\u{2264} el s\u{00e1}bado", Until)]),
            ("fecha \u{2265}\nel lunes", &[("lunes", Plain)]),
            ("fecha >=\nel lunes", &[("lunes", Plain)]),
            ("fecha >\r\nel lunes", &[("lunes", Plain)]),
            ("fecha \u{2265}, el lunes", &[("lunes", Plain)]),
            ("fecha >, el lunes", &[("lunes", Plain)]),
            ("-> el lunes", &[("lunes", Plain)]),
            ("->lunes", &[("lunes", Plain)]),
            ("=> el lunes", &[("lunes", Plain)]),
            ("<>lunes", &[("lunes", Plain)]),
            ("reuni\u{00f3}n el lunes \u{2264} las 3 km", &[("lunes", Plain)]),
            ("no, \u{2265} el lunes", &[("\u{2265} el lunes", Since)]),
            ("fecha (\u{2264} el lunes)", &[("\u{2264} el lunes", Until)]),
            ("> el lunes y \u{2265} las 3 km", &[("> el lunes", After)]),
            ("lunes \u{2265} las 3 km y \u{2264} el martes", &[("lunes", Plain), ("\u{2264} el martes", Until)]),
        ],
    );
}

/// A window that begins at an earlier sign, a bracket or a quote still
/// keeps a later sign's bound, and does not read that later sign when it
/// is glued to the closing mark.
#[test]
fn an_earlier_window_keeps_a_second_sign_and_adds_no_bound() {
    check(
        &TimeAnnotator::english(),
        "en",
        &[
            ("<td class=\"c 5\"> \u{2265} monday", &[("\u{2265} monday", Since)]),
            ("<td class=\"c 5\">\u{2265}monday", &[("monday", Plain)]),
            ("<2 days ago> \u{2265} monday", &[("2 days ago", Plain), ("\u{2265} monday", Since)]),
            ("<2 days ago>\u{2265} monday", &[("2 days ago", Plain), ("monday", Plain)]),
            ("mail\n> \u{2265} monday", &[("\u{2265} monday", Since)]),
            ("mail\n>\u{2265} monday", &[("monday", Plain)]),
            ("seen 5\"> \u{2265} monday", &[("\u{2265} monday", Since)]),
            ("limit <2016 and count> \u{2265} monday", &[("<2016", Before), ("\u{2265} monday", Since)]),
        ],
    );
    check(
        &TimeAnnotator::spanish(),
        "es",
        &[
            ("<td class=\"c 5\"> \u{2265} el lunes", &[("\u{2265} el lunes", Since)]),
            ("<td class=\"c 5\">\u{2265} el lunes", &[("lunes", Plain)]),
            ("mail\n> \u{2265} el lunes", &[("\u{2265} el lunes", Since)]),
            ("mail\n>\u{2265} el lunes", &[("lunes", Plain)]),
            ("visto 5\"> \u{2265} el lunes", &[("\u{2265} el lunes", Since)]),
            ("informe <resumen> lunes \u{2265} las 3", &[("lunes \u{2265} las 3", Since)]),
            ("no avance del lunes \u{2265} las 3 km", &[("lunes", Plain)]),
            ("no el lunes \u{2265} las 3 km", &[("lunes", Plain)]),
        ],
    );
}

/// A time inside a web address opens no filter, in a path, in a query
/// string or as a whole timestamp. A reading that meets an address at
/// either end, a Spanish determiner or a direction word inside one, and
/// a sign at its edge count for nothing either. A year outside the
/// address still reads, and a chunk the document lexer does not treat
/// as an address still reads.
#[test]
fn a_time_inside_an_address_opens_no_filter() {
    check(
        &TimeAnnotator::english(),
        "en",
        &[
            ("status > https://x.example/a?b=2016 tomorrow", &[("tomorrow", Plain)]),
            ("a  https://x.example/a?b=2016 tomorrow", &[("tomorrow", Plain)]),
            ("a www.x.example/2016 tomorrow", &[("tomorrow", Plain)]),
            ("a WWW.X.EXAMPLE/2016 tomorrow", &[("tomorrow", Plain)]),
            ("a ftp://x.example/2016 tomorrow", &[("tomorrow", Plain)]),
            ("a https://x.example/2016/07/14 tomorrow", &[("tomorrow", Plain)]),
            ("a https://x.example/a?t=2026-07-14T15:00 tomorrow", &[("tomorrow", Plain)]),
            ("a https://x.example/3pm tomorrow", &[("tomorrow", Plain)]),
            ("https://x.example/a?b=2016 tomorrow", &[("tomorrow", Plain)]),
            ("tomorrow https://x.example/a?b=2016", &[("tomorrow", Plain)]),
            ("a https://x.example/a?b=2016, tomorrow", &[("tomorrow", Plain)]),
            ("a https://x.example/a?b=2016 https://y.example/c?d=2017 tomorrow", &[("tomorrow", Plain)]),
            ("a https://x.example/a?b=2016 2017", &[("2017", Plain)]),
            ("2017 https://x.example/a?b=2016", &[("2017", Plain)]),
            ("status > https://x.example/a?b=2016 2017 tomorrow", &[("2017", Plain), ("tomorrow", Plain)]),
            ("a https://x.example/2016-07-14 x", &[]),
            ("see www.x.example/2016-07-14 end", &[]),
            ("2017 https://x.example/2016-07-14", &[("2017", Plain)]),
            ("a (https://x.example/a?b=2016) tomorrow", &[("tomorrow", Plain)]),
            ("a x.example/2016 tomorrow", &[("2016", Plain), ("tomorrow", Plain)]),
            ("a www. 2016 tomorrow", &[("2016", Plain), ("tomorrow", Plain)]),
            ("a https://x.example/july 14 2026", &[("2026", Plain)]),
            ("a https://x.example/Q3 2024", &[("2024", Plain)]),
            ("a www.x.example/Q3 2024", &[("2024", Plain)]),
            ("Q3 2024://x", &[("Q3", Plain)]),
            ("a Q3 2024://x.example", &[("Q3", Plain)]),
            ("july 2026://x", &[("july", Plain)]),
            ("a july 2026://x.example", &[("july", Plain)]),
            ("a https://x.example/from 2016 to 2017", &[("2016 to 2017", Plain)]),
            ("a https://x.example/since 2016", &[("2016", Plain)]),
            ("a https://x.example/before 2016", &[("2016", Plain)]),
            ("a https://x.example/prior to 2016", &[("2016", Plain)]),
            ("https://x.example/earlier than 2016", &[("2016", Plain)]),
            ("a https://x.example/in 2016", &[("2016", Plain)]),
            ("a https://x.example/on monday", &[("monday", Plain)]),
            ("a https://x.example> 2016", &[("2016", Plain)]),
            ("a https://x.example>= 2016", &[("2016", Plain)]),
            ("a https://x.example/a?b= 2016", &[("2016", Plain)]),
            ("a https://x.example/not >= monday", &[(">= monday", Since)]),
            ("a https://x.example/will last 2 hours", &[("last 2 hours", Plain)]),
        ],
    );
    check(
        &TimeAnnotator::spanish(),
        "es",
        &[
            ("fecha  https://x.example/a?b=2016 mañana", &[("mañana", Plain)]),
            ("fecha www.x.example/2016 mañana", &[("mañana", Plain)]),
            ("fecha https://x.example/la mañana", &[("mañana", Plain)]),
            ("https://x.example/la mañana", &[("mañana", Plain)]),
            ("https://x.example/una mañana", &[("mañana", Plain)]),
            ("https://x.example/esta mañana", &[("mañana", Plain)]),
            ("a https://x.example/desde 2016", &[("2016", Plain)]),
            ("a https://x.example/hasta 2016", &[("2016", Plain)]),
            ("a https://x.example/antes de 2016", &[("2016", Plain)]),
        ],
    );
}

/// A duration comparison whose cue words sit inside an address stays a
/// plain duration, as the document reads it.
#[test]
fn a_duration_cue_inside_an_address_adds_no_bound() {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language("en")
        .build()
        .unwrap();
    let plan = analyzer.analyze("a https://x.example/more than 2 hours").unwrap();
    let query: Vec<_> = plan
        .filters
        .iter()
        .filter_map(|filter| match &filter.payload {
            StructuredFilterPayload::Temporal(t) => Some((filter.surface.as_str(), t.modifier.relation)),
            _ => None,
        })
        .collect();
    assert_eq!(query, [("2 hours", Plain)]);
}

/// `no` or `not` flips one signed weekday and keeps that day in the same
/// filter. It does not add a second bound.
#[test]
fn negation_flips_one_signed_weekday_and_keeps_the_day() {
    let reference = DateTime::midnight(Date::new(2026, 7, 14).unwrap());
    let spanish = TimeAnnotator::spanish();
    let english = TimeAnnotator::english();
    let es = OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language("es")
        .build()
        .unwrap();
    let en = OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language("en")
        .build()
        .unwrap();
    let mut misses = Vec::new();
    for (grammar, analyzer, text, surface, relation) in [
        (&spanish, &es, "no \u{2265} el lunes", "no \u{2265} el lunes", Before),
        (&spanish, &es, "no > el lunes", "no > el lunes", Before),
        (&spanish, &es, "no >= el lunes", "no >= el lunes", Before),
        (&spanish, &es, "no \u{2264} el lunes", "no \u{2264} el lunes", Since),
        (&spanish, &es, "no\u{2265}el lunes", "no\u{2265}el lunes", Before),
        (&english, &en, "not >= monday", "not >= monday", Before),
        (&english, &en, "not > monday", "not > monday", Before),
        (&english, &en, "not \u{2264} monday", "not \u{2264} monday", Since),
    ] {
        let times = grammar.find(text, ViewId::SOURCE, Some(reference));
        let day = if text.contains("lunes") { "lunes" } else { "monday" };
        let document: Vec<_> =
            times.spans.iter().map(|(ix, span)| (&text[span.range()], times.get(ix).modifier.relation)).collect();
        if !document.iter().any(|(span, _)| span.contains(day)) {
            misses.push(format!("document {text:?} dropped {day}: {document:?}"));
        }
        let plan = analyzer.analyze(text).unwrap();
        let query: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|filter| match &filter.payload {
                StructuredFilterPayload::Temporal(t) => {
                    let round_trip = text.get(filter.span.range()) == Some(filter.surface.as_str());
                    Some((filter.surface.as_str(), t.modifier.relation, round_trip))
                }
                _ => None,
            })
            .collect();
        let want = vec![(surface, relation, true)];
        if query != want {
            misses.push(format!("query {text:?}: got {query:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A sign after a weekday does not bind the clock across an address
/// either, whether the address follows the sign or the article after it:
/// the weekday and the clock are two plain times. With no address
/// between them the sign binds the clock.
#[test]
fn a_sign_after_a_weekday_does_not_bind_a_clock_across_an_address() {
    let signs = [("<", Before), (">", After), ("<=", Until), (">=", Since), ("\u{2264}", Until), ("\u{2265}", Since)];
    for (grammar, language, day, clock, article, templates) in [
        (
            TimeAnnotator::english(),
            "en",
            "monday",
            "3pm",
            "",
            &[
                "monday {} http://x.example/y 3pm",
                "monday {} www.x.example 3pm",
                "monday {} the http://x.example/y 3pm",
            ][..],
        ),
        (
            TimeAnnotator::spanish(),
            "es",
            "lunes",
            "15:00",
            "las ",
            &[
                "lunes {} http://x.example/y las 15:00",
                "lunes {} las www.x.example 15:00",
                "ventas del lunes {} las http://x.example/y 15:00",
            ],
        ),
        (
            TimeAnnotator::spanish(),
            "es",
            "lunes",
            "3 de la tarde",
            "las ",
            &["ventas del lunes {} el http://x.example/y 3 de la tarde", "lunes {} http://x.example/y 3 de la tarde"],
        ),
    ] {
        let plain = [(day, Plain), (clock, Plain)];
        let texts: Vec<String> =
            templates.iter().flat_map(|t| signs.iter().map(|(sign, _)| t.replace("{}", sign))).collect();
        check(&grammar, language, &texts.iter().map(|text| (text.as_str(), &plain[..])).collect::<Vec<_>>());
        let bound: Vec<_> = signs.iter().map(|&(sign, r)| (format!("{day} {sign} {article}{clock}"), r)).collect();
        let bound: Vec<_> = bound.iter().map(|(text, relation)| (text, [(text.as_str(), *relation)])).collect();
        check(&grammar, language, &bound.iter().map(|(text, want)| (text.as_str(), &want[..])).collect::<Vec<_>>());
    }
}

/// The same rows as filters: next Monday and the clock with no date, each
/// a range over its own bounds, and only the other words left in free
/// text. A query keeps `on` with its day, a document does not.
#[test]
fn a_weekday_and_a_clock_around_an_address_are_two_ranges() {
    let at = |s: &str| Some(DateTime::parse(s).unwrap().local_seconds());
    let monday = (at("2026-07-20T00:00"), at("2026-07-21T00:00"));
    let (hour, minute) =
        ((at("1970-01-01T15:00"), at("1970-01-01T16:00")), (at("1970-01-01T15:00"), at("1970-01-01T15:01")));
    for (language, text, day, clock, bounds, free) in [
        ("en", "monday > http://x.example/y 3pm", "monday", "3pm", hour, "http x.example y"),
        ("en", "on monday >= www.x.example 3pm", "on monday", "3pm", hour, "www.x.example"),
        ("es", "lunes > http://x.example/y las 15:00", "lunes", "15:00", minute, "http x.example"),
        ("es", "lunes < las www.x.example 15:00", "lunes", "15:00", minute, "www.x.example"),
        (
            "es",
            "ventas del lunes \u{2264} el http://x.example/y 3 de la tarde",
            "lunes",
            "3 de la tarde",
            hour,
            "ventas http x.example",
        ),
    ] {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .with_default_language(language)
            .build()
            .unwrap();
        let grammar = if language == "en" { TimeAnnotator::english() } else { TimeAnnotator::spanish() };
        let times = grammar.find(text, ViewId::SOURCE, Some(DateTime::midnight(Date::new(2026, 7, 14).unwrap())));
        let document: Vec<_> = times
            .spans
            .iter()
            .map(|(ix, span)| (&text[span.range()], times.get(ix)))
            .map(|(surface, m)| (surface, m.modifier.relation, m.start))
            .collect();
        let want = [(day.trim_start_matches("on "), Plain, monday.0), (clock, Plain, bounds.0)];
        assert_eq!(document, want, "document {text}");
        let plan = analyzer.analyze(text).unwrap();
        let got: Vec<_> = plan
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{text:?}: {f:?}") };
                (&text[f.span.range()], f.comparison, (t.start_epoch_seconds, t.end_epoch_seconds))
            })
            .collect();
        assert_eq!(got, [(day, QueryComparisonOp::Range, monday), (clock, QueryComparisonOp::Range, bounds)], "{text}");
        assert_eq!(plan.free_text, free, "{text}");
    }
}
