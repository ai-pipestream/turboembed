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

/// A sign before a year, and the same sign before an ISO timestamp, keeps
/// one bound in a document and in a query. The sign may be its own token
/// or glued to the year. Whitespace still binds. A line break or a
/// punctuation mark between them does not, and a sign glued into another
/// token (`x=2016`, `2016=`, `->2016`) does not take the year. A glued
/// `>=` at the start of a later line stays a bound. `not >2016` flips
/// that one bound and leaves the year in the span. Every filter span is
/// the same bytes on `ViewId::SOURCE` as its surface, and those bytes
/// round-trip through UTF-16 and code points.
#[test]
fn a_sign_keeps_one_bound_on_a_year_and_on_a_timestamp() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte, Range};
    use turbo_analysis::{OffsetTable, ViewId};
    use turbo_analysis_layers::Relation::{self, After, Before, None as Plain, Since, Until};

    let stamp = "2026-07-14T15:00";
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let grammar = turbo_grammar::TimeAnnotator::english();
    let reference = turbo_query::DateTime::parse("2026-07-14T00:00").unwrap();
    let mut misses = Vec::new();
    type Reading<'a> = (&'a str, Relation, QueryComparisonOp);
    let rows: &[(&str, &[Reading])] = &[
        ("=2016", &[("=2016", Plain, Range)][..]),
        ("= 2016", &[("= 2016", Plain, Range)][..]),
        (">2016", &[(">2016", After, Gte)][..]),
        ("> 2016", &[("> 2016", After, Gte)][..]),
        ("<2016", &[("<2016", Before, Lt)][..]),
        ("< 2016", &[("< 2016", Before, Lt)][..]),
        (">=2016", &[(">=2016", Since, Gte)][..]),
        (">= 2016", &[(">= 2016", Since, Gte)][..]),
        ("<=2016", &[("<=2016", Until, Lt)][..]),
        ("<= 2016", &[("<= 2016", Until, Lt)][..]),
        ("seen >2016", &[(">2016", After, Gte)][..]),
        ("seen >= 2016", &[(">= 2016", Since, Gte)][..]),
        ("monday >2016", &[("monday", Plain, Range), (">2016", After, Gte)][..]),
        ("monday <=2016", &[("monday", Plain, Range), ("<=2016", Until, Lt)][..]),
        (">\t2016", &[(">\t2016", After, Gte)][..]),
        (">= \t2016", &[(">= \t2016", Since, Gte)][..]),
        (">\n2016", &[("2016", Plain, Range)][..]),
        (">=\n2016", &[("2016", Plain, Range)][..]),
        (">=\n=2016", &[("=2016", Plain, Range)][..]),
        ("mail\n>2016", &[("2016", Plain, Range)][..]),
        (">,2016", &[("2016", Plain, Range)][..]),
        ("> , 2016", &[("2016", Plain, Range)][..]),
        (">=,2016", &[("2016", Plain, Range)][..]),
        (">,=2016", &[("=2016", Plain, Range)][..]),
        ("x=2016", &[("=2016", Plain, Range)][..]),
        ("2016=", &[("2016", Plain, Range)][..]),
        ("2016 =", &[("2016", Plain, Range)][..]),
        ("café >2016", &[(">2016", After, Gte)][..]),
        ("café >= =2016", &[(">= =2016", Since, Gte)][..]),
        ("2015 >= =2016", &[("2015", Plain, Range), (">= =2016", Since, Gte)][..]),
        // A glued `>=` that starts a later line stays one bound (#3430).
        // A spaced `>` there is a quote marker, so the year stays plain.
        ("mail\n>=2016", &[(">=2016", Since, Gte)][..]),
        ("mail\n>= 2016", &[(">= 2016", Since, Gte)][..]),
        ("mail\n>= =2016", &[(">= =2016", Since, Gte)][..]),
        ("mail\n> = 2019", &[("2019", Plain, Range)][..]),
        // #3429: a space inside `> =` and `< =` is still one bound.
        ("> = 2019", &[("> = 2019", Since, Gte)][..]),
        ("< =2019", &[("< =2019", Until, Lt)][..]),
        ("< =2016>", &[("< =2016", Until, Lt)][..]),
        // A sign glued into another token does not take the year (#3432).
        ("!>= 2016", &[("2016", Plain, Range)][..]),
        ("<<= 2016", &[("2016", Plain, Range)][..]),
        ("->2016", &[("2016", Plain, Range)][..]),
        ("=>2016", &[("2016", Plain, Range)][..]),
    ];
    type OwnedReading = (String, Relation, QueryComparisonOp);
    let mut owned: Vec<(String, Vec<OwnedReading>)> = Vec::new();
    let mut add = |text: String, want: Vec<Reading<'_>>| {
        owned.push((text, want.into_iter().map(|(s, r, o)| (s.to_owned(), r, o)).collect()));
    };
    let glued_gt = format!(">{stamp}");
    let spaced_gt = format!("> {stamp}");
    let glued_lt = format!("<{stamp}");
    let spaced_lt = format!("< {stamp}");
    let glued_ge = format!(">={stamp}");
    let spaced_ge = format!(">= {stamp}");
    let glued_le = format!("<={stamp}");
    let spaced_le = format!("<= {stamp}");
    let tab_gt = format!(">\t{stamp}");
    add(format!("={stamp}"), vec![(stamp, Plain, Range)]);
    add(format!("= {stamp}"), vec![(stamp, Plain, Range)]);
    add(glued_gt.clone(), vec![(&glued_gt, After, Gt)]);
    add(spaced_gt.clone(), vec![(&spaced_gt, After, Gt)]);
    add(glued_lt.clone(), vec![(&glued_lt, Before, Lt)]);
    add(spaced_lt.clone(), vec![(&spaced_lt, Before, Lt)]);
    add(glued_ge.clone(), vec![(&glued_ge, Since, Gte)]);
    add(spaced_ge.clone(), vec![(&spaced_ge, Since, Gte)]);
    add(glued_le.clone(), vec![(&glued_le, Until, Lte)]);
    add(spaced_le.clone(), vec![(&spaced_le, Until, Lte)]);
    add(format!("seen {glued_gt}"), vec![(&glued_gt, After, Gt)]);
    add(format!("seen {spaced_ge}"), vec![(&spaced_ge, Since, Gte)]);
    add(format!("monday {glued_ge}"), vec![("monday", Plain, Range), (&glued_ge, Since, Gte)]);
    add(tab_gt.clone(), vec![(&tab_gt, After, Gt)]);
    add(format!(">\n{stamp}"), vec![(stamp, Plain, Range)]);
    add(format!(">,{stamp}"), vec![(stamp, Plain, Range)]);
    add(format!("x={stamp}"), vec![(stamp, Plain, Range)]);
    add(format!("{stamp}="), vec![(stamp, Plain, Range)]);
    add(format!("café {glued_ge}"), vec![(&glued_ge, Since, Gte)]);
    add(format!("a >= ={stamp}"), vec![(stamp, Plain, Range)]);
    add(format!("2015 >= ={stamp}"), vec![("2015", Plain, Range), (stamp, Plain, Range)]);
    // A glued `>=` that starts a later line stays one bound on a timestamp.
    // A line break or a comma between `>=` and the timestamp does not.
    let inner_space = format!("> = {stamp}");
    let tab_ge = format!(">=\t{stamp}");
    add(format!("mail\n{glued_ge}"), vec![(&glued_ge, Since, Gte)]);
    add(format!("mail\n{spaced_ge}"), vec![(&spaced_ge, Since, Gte)]);
    add(inner_space.clone(), vec![(&inner_space, Since, Gte)]);
    add(tab_ge.clone(), vec![(&tab_ge, Since, Gte)]);
    add(format!(">=\n{stamp}"), vec![(stamp, Plain, Range)]);
    add(format!(">=,{stamp}"), vec![(stamp, Plain, Range)]);
    add(format!("->{stamp}"), vec![(stamp, Plain, Range)]);
    add(format!("mail\n>= ={stamp}"), vec![(stamp, Plain, Range)]);
    let mut check = |text: &str, want: &[Reading<'_>]| {
        let plan = analyzer.analyze(text).unwrap();
        let in_query: Vec<(&str, Relation, QueryComparisonOp)> = plan
            .filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(t) => {
                    Some((&text[f.span.range()], t.modifier.relation, f.comparison))
                }
                _ => None,
            })
            .collect();
        let times = grammar.find(text, ViewId::SOURCE, Some(reference));
        let in_document: Vec<(&str, Relation)> =
            times.spans.iter().map(|(ix, span)| (&text[span.range()], times.get(ix).modifier.relation)).collect();
        let want_document: Vec<(&str, Relation)> =
            want.iter().map(|&(surface, relation, _)| (surface, relation)).collect();
        let offsets = OffsetTable::build(text);
        let mut bad = in_query != want || in_document != want_document || times.spans.view() != ViewId::SOURCE;
        let filters: Vec<_> =
            plan.filters.iter().filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))).collect();
        if filters.len() != times.spans.len() {
            bad = true;
        }
        for (filter, (_, span)) in filters.iter().zip(times.spans.iter()) {
            if filter.span != span || text[filter.span.range()] != filter.surface {
                bad = true;
            }
            let utf16 = offsets.span_to_utf16_typed(text, filter.span);
            let points = offsets.span_to_code_point_typed(text, filter.span);
            if offsets.span_from_utf16(text, utf16).ok() != Some(filter.span)
                || offsets.span_from_code_point(text, points).ok() != Some(filter.span)
            {
                bad = true;
            }
        }
        if bad {
            misses.push(format!("{text:?}: query {in_query:?}, document {in_document:?}, want {want:?}"));
        }
    };
    for (text, want) in rows {
        check(text, want);
    }
    for (text, want) in &owned {
        let borrowed: Vec<(&str, Relation, QueryComparisonOp)> =
            want.iter().map(|(surface, relation, op)| (surface.as_str(), *relation, *op)).collect();
        check(text, &borrowed);
    }
    // Negation flips the one signed bound and keeps the year in the span.
    let not_stamp = format!("not >{stamp}");
    let plain_stamp = format!(">{stamp}");
    for (plain, negated, flipped_op, flipped_relation, doc_surface, doc_relation) in [
        (">2016", "not >2016", Lt, Before, ">2016", After),
        (">= =2016", "not >= =2016", Lt, Before, ">= =2016", Since),
        (plain_stamp.as_str(), not_stamp.as_str(), Lte, Until, plain_stamp.as_str(), After),
    ] {
        let bare = analyzer.analyze(plain).unwrap();
        let neg = analyzer.analyze(negated).unwrap();
        let bare_filters: Vec<_> =
            bare.filters.iter().filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))).collect();
        let neg_filters: Vec<_> =
            neg.filters.iter().filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))).collect();
        let ok = bare_filters.len() == 1
            && neg_filters.len() == 1
            && neg_filters[0].surface == negated
            && &negated[neg_filters[0].span.range()] == negated
            && neg_filters[0].comparison == flipped_op
            && {
                let StructuredFilterPayload::Temporal(bare_t) = &bare_filters[0].payload else { unreachable!() };
                let StructuredFilterPayload::Temporal(neg_t) = &neg_filters[0].payload else { unreachable!() };
                let value = &negated[neg_filters[0].value_span.range()];
                neg_t.modifier.relation == flipped_relation
                    && neg_t.start_epoch_seconds == bare_t.end_epoch_seconds
                    && neg_t.end_epoch_seconds == bare_t.start_epoch_seconds
                    && (value.contains("2016") || value.contains(stamp))
            };
        let times = grammar.find(negated, ViewId::SOURCE, Some(reference));
        let doc: Vec<_> =
            times.spans.iter().map(|(ix, span)| (&negated[span.range()], times.get(ix).modifier.relation)).collect();
        let offsets = OffsetTable::build(negated);
        let span = neg_filters.first().map(|f| f.span);
        let round = span.is_some_and(|span| {
            offsets.span_from_utf16(negated, offsets.span_to_utf16_typed(negated, span)).ok() == Some(span)
                && offsets.span_from_code_point(negated, offsets.span_to_code_point_typed(negated, span)).ok()
                    == Some(span)
        });
        if !ok || !round || doc != [(doc_surface, doc_relation)] {
            misses.push(format!(
                "{negated:?}: query filters {}, doc {doc:?}, want doc {doc_surface:?} {doc_relation:?}, round {round}",
                neg_filters.len()
            ));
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
