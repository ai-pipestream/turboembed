//! Spanish clocks after a comparison sign in a query: `lunes > las 3`,
//! `> las 15:00`. After a sign, `la` or `las` and an hour are a clock only
//! where the clause ends or the clock is written out, and the sign keeps
//! its strictness. A sign that is part of another operator, a quote mark
//! on a continuation line, or the `>` that closes a markup tag bounds
//! nothing.

use turbo_analysis_layers::Relation;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

/// The surface, comparison, bounds and relation of a temporal filter.
type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>, Relation);

fn local(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

fn on_2026_07_14() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

/// The query's one temporal filter.
fn row(analyzer: &OnePassQueryAnalyzer, query: &str) -> Row {
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
    assert_eq!(&query[filter.span.range()], filter.surface, "{query:?}");
    (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation)
}

type Case = (&'static str, QueryComparisonOp, Option<i64>, Option<i64>, Relation);

/// Each query must be one filter over the whole query; every miss is
/// listed.
fn check(cases: &[Case]) {
    let analyzer = on_2026_07_14();
    let misses: Vec<String> = cases
        .iter()
        .filter_map(|&(query, comparison, start, end, relation)| {
            let got = row(&analyzer, query);
            let want = (query.to_owned(), comparison, start, end, relation);
            (got != want).then(|| format!("{query}: got {got:?}, want {want:?}"))
        })
        .collect();
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

const THREE_PM: Option<i64> = Some(54_000);

#[test]
fn spanish_quantity_comparison_after_a_weekday_preserves_the_day_filter() {
    let analyzer = on_2026_07_14();
    for query in [
        "ventas del lunes > el 3% del total",
        "ventas el lunes > el 5 por ciento",
        "avance del lunes > los 3 km",
        "cajas el lunes > las 3 en stock",
        "distancia el lunes > las 3 millas",
        "distancia el lunes > las 3,5 millas",
        "distancia el lunes > las tres millas",
        "ventas el lunes > las tres%",
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let times: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { return None };
                Some((f.surface.as_str(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
            })
            .collect();
        assert_eq!(
            times,
            [("lunes", QueryComparisonOp::Range, local("2026-07-20T00:00"), local("2026-07-21T00:00"))],
            "{query}"
        );
    }
}

#[test]
fn signed_bare_hour_before_an_hour_word_or_another_comparison() {
    let analyzer = on_2026_07_14();
    for query in ["citas el lunes > las 3 horas", "citas el lunes > las 3 y < las 5"] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(
            plan.filters.iter().any(|f| f.surface == "lunes > las 3"
                && f.comparison == QueryComparisonOp::Gt
                && matches!(&f.payload, StructuredFilterPayload::Temporal(t)
                if t.start_epoch_seconds == local("2026-07-20T03:00") && t.end_epoch_seconds.is_none())),
            "{query}"
        );
    }
}

#[test]
fn signed_spanish_spelled_clock_qualifiers() {
    check(&[
        ("lunes > las tres y media", QueryComparisonOp::Gt, local("2026-07-20T03:30"), None, Relation::After),
        ("lunes > las tres de la tarde", QueryComparisonOp::Gt, local("2026-07-20T15:00"), None, Relation::After),
    ]);
}

#[test]
fn signed_spanish_hour_quantity_with_context() {
    let analyzer = on_2026_07_14();
    for (query, duration) in
        [("lunes > las tres horas de espera", "tres horas"), ("lunes > las 3 horas de espera", "3 horas")]
    {
        let plan = analyzer.analyze(query).unwrap();
        assert_eq!(plan.filters.len(), 2, "{query}: {:?}", plan.filters);
        let day = &plan.filters[0];
        let amount = &plan.filters[1];
        assert_eq!((day.surface.as_str(), day.comparison), ("lunes", QueryComparisonOp::Range), "{query}");
        assert!(
            matches!(&day.payload, StructuredFilterPayload::Temporal(t)
            if t.start_epoch_seconds == local("2026-07-20T00:00")
                && t.end_epoch_seconds == local("2026-07-21T00:00")),
            "{query}"
        );
        assert_eq!(amount.surface, duration, "{query}");
        assert!(
            matches!(&amount.payload, StructuredFilterPayload::Temporal(t)
            if t.duration_ms == Some(10_800_000)
                && t.start_epoch_seconds.is_none() && t.end_epoch_seconds.is_none()),
            "{query}"
        );
    }
}

#[test]
fn standalone_signed_spanish_colon_clock() {
    check(&[
        ("> las 15:00", QueryComparisonOp::Gt, Some(54_000), None, Relation::After),
        (">= la 0:00", QueryComparisonOp::Gte, Some(0), None, Relation::Since),
        ("< LAS 23:59", QueryComparisonOp::Lt, None, Some(86_340), Relation::Before),
        ("<= las 9:30", QueryComparisonOp::Lte, None, Some(34_200), Relation::Until),
        ("> las 3:00 p. m.", QueryComparisonOp::Gt, Some(54_000), None, Relation::After),
        ("<= las 9:30 p. m.", QueryComparisonOp::Lte, None, Some(77_400), Relation::Until),
        ("> las 15.00", QueryComparisonOp::Gt, Some(54_000), None, Relation::After),
        ("> las 9.30", QueryComparisonOp::Gt, Some(34_200), None, Relation::After),
        ("> las15:00", QueryComparisonOp::Gt, Some(54_000), None, Relation::After),
        ("> las15.00", QueryComparisonOp::Gt, Some(54_000), None, Relation::After),
        ("> el 15:00", QueryComparisonOp::Gt, Some(54_000), None, Relation::After),
        ("> los 15:00", QueryComparisonOp::Gt, Some(54_000), None, Relation::After),
        ("<= los 9:30", QueryComparisonOp::Lte, None, Some(34_200), Relation::Until),
        ("lunes > las 15.00", QueryComparisonOp::Gt, local("2026-07-20T15:00"), None, Relation::After),
    ]);
    // Dotted clocks need `la` or `las`, and a trailing noun or bare percentage stays unflagged.
    let analyzer = on_2026_07_14();
    for query in ["> el 15.00", "> los 15.00", "> las 15.00 personas", "> el 3%", "> las 3 personas"] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(
            !plan.filters.iter().any(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))),
            "{query}: {:?}",
            plan.filters
        );
    }
    // Pin the same rows in the whole-text Spanish grammar reader.
    let reference = DateTime::midnight(Date::new(2026, 7, 14).unwrap());
    let grammar = turbo_grammar::TimeAnnotator::spanish().with_reference(reference);
    for (query, want_rel) in [
        ("> las 15.00", Relation::After),
        ("> las 9.30", Relation::After),
        ("> las15:00", Relation::After),
        ("> las15.00", Relation::After),
        ("> el 15:00", Relation::After),
        ("> los 15:00", Relation::After),
        ("<= los 9:30", Relation::Until),
        ("lunes > las 15.00", Relation::After),
    ] {
        let times = grammar.find(query, turbo_analysis::ViewId::SOURCE, Some(reference));
        assert_eq!(times.spans.len(), 1, "{query}");
        let m = times.get(turbo_analysis::Ix::new(0));
        assert_eq!((&query[m.span.range()], m.modifier.relation), (query, want_rel), "{query}");
    }
    for query in ["> el 15.00", "> los 15.00", "> las 15.00 personas", "> el 3%", "> las 3 personas"] {
        let times = grammar.find(query, turbo_analysis::ViewId::SOURCE, Some(reference));
        assert_eq!(times.spans.len(), 0, "{query}");
    }
}

#[test]
fn compound_symbols_do_not_bound_spanish_colon_clocks() {
    let analyzer = on_2026_07_14();
    for query in ["-> las 15:00", "!> las 15:00", "<> las 15:00", "=> las 15:00", "!>= las 15:00"] {
        assert_eq!(
            row(&analyzer, query),
            ("15:00".to_owned(), QueryComparisonOp::Range, Some(54_000), Some(54_060), Relation::None),
            "{query}"
        );
    }
}

#[test]
fn standalone_spanish_clock_uses_the_original_sign_context() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte, Range};
    let analyzer = on_2026_07_14();
    let mut misses = Vec::new();
    for (query, surface, op) in [
        ("café 🚆: |> las 15:00", "15:00", Range),
        ("+> las 15:00", "15:00", Range),
        ("&> las 15:00", "15:00", Range),
        ("turno >\nlas 15:00", "15:00", Range),
        ("turno <=\r\nlas 15:00", "15:00", Range),
        ("> las\u{2028}15:00", "15:00", Range),
        ("mensaje\r\n  > las 15:00", "15:00", Range),
        ("mensaje\n> > las 15:00", "15:00", Range),
        ("café 🚆: > las 15:00", "> las 15:00", Gt),
        (">=\tlas 15:00", ">=\tlas 15:00", Gte),
        ("<las 15:00", "<las 15:00", Lt),
        ("aviso\nturno <= las 15:00", "<= las 15:00", Lte),
        ("aviso\n>= las 15:00", ">= las 15:00", Gte),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query:?}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query:?}: {f:?}") };
        let start = query.find(surface).unwrap();
        let bounds = match op {
            Range => (THREE_PM, Some(54_060)),
            Gt | Gte => (THREE_PM, None),
            Lt | Lte => (None, THREE_PM),
            _ => unreachable!(),
        };
        let got = (f.surface.as_str(), f.span.range(), f.comparison, (t.start_epoch_seconds, t.end_epoch_seconds));
        let expected = (surface, start..start + surface.len(), op, bounds);
        if got != expected {
            misses.push(format!("{query:?}: got {got:?}, expected {expected:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// After a sign, `la` or `las` and a bare hour at the end of a clause are a
/// clock, with the sign's strictness: `>` and `<` leave the hour out, `>=`
/// and `<=` keep it in.
#[test]
fn signed_spanish_bare_hours_keep_their_strictness() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    use Relation::{After, Before, Since, Until};
    check(&[
        ("lunes >= las 3", Gte, local("2026-07-20T03:00"), None, Since),
        ("lunes < las 3", Lt, None, local("2026-07-20T03:00"), Before),
        ("lunes <= la 1", Lte, None, local("2026-07-20T01:00"), Until),
        ("lunes > la una", Gt, local("2026-07-20T01:00"), None, After),
        ("lunes > las doce", Gt, local("2026-07-20T12:00"), None, After),
    ]);
}

/// A bare hour after `>` with nothing or `en punto` after it is a clock,
/// whether the hour is a digit or a word. A merge of main into the branch
/// that added these rows dropped them from `temporal_relations.rs`.
#[test]
fn a_signed_spanish_hour_on_the_dot_is_a_clock() {
    use QueryComparisonOp::Gt;
    use Relation::After;
    check(&[
        ("lunes > las 3", Gt, local("2026-07-20T03:00"), None, After),
        ("lunes > las tres en punto", Gt, local("2026-07-20T03:00"), None, After),
        ("lunes > las 3 en punto", Gt, local("2026-07-20T03:00"), None, After),
    ]);
}

/// `en punto` stays with the hour, so a part of the day after it sets the
/// half of the day, and the filter covers the whole expression.
#[test]
fn a_part_of_the_day_after_en_punto_joins_a_signed_clock() {
    use QueryComparisonOp::{Gt, Lte};
    use Relation::{After, Until};
    check(&[
        ("lunes > las 3 en punto de la tarde", Gt, local("2026-07-20T15:00"), None, After),
        ("lunes <= las 3 en punto de la tarde", Lte, None, local("2026-07-20T15:00"), Until),
    ]);
    let analyzer = on_2026_07_14();
    let plan = analyzer.analyze("café 🚆: citas el lunes > las 3 en punto de la tarde; quedan plazas").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!((filter.span.start, filter.span.end), (21, 55));
    assert_eq!(filter.surface, "lunes > las 3 en punto de la tarde");
    // Only after a signed hour: with no sign, the window around `lunes`
    // reaches back four words and would take `5 en punto del lunes` alone.
    let plan = analyzer.analyze("entre las 3 en punto y las 5 en punto del lunes").unwrap();
    assert!(
        !plan.filters.iter().any(|f| matches!(&f.payload, StructuredFilterPayload::Temporal(t)
            if t.start_epoch_seconds == local("2026-07-20T05:00"))),
        "{:?}",
        plan.filters
    );
}

/// `p. m.` is two words, as `en punto` is: a window that ends on `p` or
/// `a` still hands the grammar the meridiem, so the hour is no count and
/// keeps its half of the day.
#[test]
fn a_spaced_meridiem_joins_a_signed_clock() {
    use QueryComparisonOp::{Gt, Lt, Lte};
    use Relation::{After, Until};
    check(&[
        ("lunes > las 3 p. m.", Gt, local("2026-07-20T15:00"), None, After),
        ("lunes <= las 9 p. m.", Lte, None, local("2026-07-20T21:00"), Until),
        ("lunes > las 3 y media p. m.", Gt, local("2026-07-20T15:30"), None, After),
    ]);
    let analyzer = on_2026_07_14();
    for (query, second, end) in [
        ("lunes > las 3 y < las 5 p. m.", "< las 5 p. m.", 61_200),
        ("lunes > las 3 y < las 5 a. m.", "< las 5 a. m.", 18_000),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let got: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(t) => Some((f.surface.as_str(), f.comparison, t.end_epoch_seconds)),
                _ => None,
            })
            .collect();
        assert_eq!(got, [("lunes > las 3", Gt, None), (second, Lt, Some(end))], "{query}");
    }
}

/// A signed window is parsed a word past its end, so the grammar can see
/// where the clause ends, but a time that starts in that word is not read
/// from the cut text: `medianoche` without `del martes` is no filter.
#[test]
fn a_time_past_a_signed_window_is_not_read_from_the_cut_text() {
    let analyzer = on_2026_07_14();
    for query in ["lunes > las 3 medianoche del martes", "lunes > las 3 medianoche de mañana"] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(!plan.filters.iter().any(|f| f.surface == "medianoche"), "{query}: {:?}", plan.filters);
    }
}

/// The window around a weekday stops after four words, but never on a
/// signed article: the grammar must see the hour and the word after it.
#[test]
fn a_second_signed_hour_is_read_with_the_word_after_it() {
    let analyzer = on_2026_07_14();
    let surfaces = |query: &str| {
        let plan = analyzer.analyze(query).unwrap();
        plan.filters
            .iter()
            .filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)))
            .map(|f| (f.surface.clone(), f.comparison))
            .collect::<Vec<_>>()
    };
    let monday_after_three = ("lunes > las 3".to_owned(), QueryComparisonOp::Gt);
    for query in ["lunes > las 3 y < las 5 personas", "lunes > las 3 y < las cinco personas"] {
        assert_eq!(surfaces(query), std::slice::from_ref(&monday_after_three), "{query}");
    }
    assert_eq!(
        surfaces("lunes > las 3 y < las 5 en punto"),
        [monday_after_three, ("< las 5 en punto".to_owned(), QueryComparisonOp::Lt)]
    );
    let monday_after_three_sharp = ("lunes > las 3 en punto".to_owned(), QueryComparisonOp::Gt);
    let mon_three = local("2026-07-20T03:00");
    let five_am = Some(5 * 3_600);
    for (query, second) in [
        ("lunes > las 3 en punto y < las 5", "< las 5"),
        ("lunes > las 3 en punto y < las 5 en punto", "< las 5 en punto"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let got: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(t) => {
                    Some((f.surface.as_str(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            got,
            [
                ("lunes > las 3 en punto", QueryComparisonOp::Gt, mon_three, None),
                (second, QueryComparisonOp::Lt, None, five_am),
            ],
            "{query}"
        );
    }
    for (query, second, op) in [
        ("lunes > las 3 en punto o < las 5", "< las 5", QueryComparisonOp::Lt),
        ("lunes > las 3 en punto o <= las 5 en punto", "<= las 5 en punto", QueryComparisonOp::Lte),
    ] {
        assert_eq!(surfaces(query), [monday_after_three_sharp.clone(), (second.to_owned(), op)], "{query}");
    }
    for query in ["lunes > las 3 en punto y < las 5 personas", "lunes > las 3 en punto o < las cinco personas"] {
        assert_eq!(surfaces(query), std::slice::from_ref(&monday_after_three_sharp), "{query}");
    }
}

/// The `>` that closes a markup tag is no sign, so a colon clock between
/// tags, or after a line-break tag, stays the plain minute. A spaced sign
/// after a tag still bounds the clock.
#[test]
fn a_spanish_colon_clock_inside_markup_is_not_a_bound() {
    use QueryComparisonOp::{Gt, Gte, Range};
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language("es")
        .build()
        .unwrap();
    let mut misses = Vec::new();
    for (query, surface, comparison) in [
        ("<b>las 15:00</b>", "15:00", Range),
        ("<td>las 15:00</td>", "15:00", Range),
        ("citas <b>las 15:00</b>", "15:00", Range),
        ("<br>las 15:00", "15:00", Range),
        ("<br/>las 15:00", "15:00", Range),
        ("<td class=\"x\">las 15:00</td>", "15:00", Range),
        ("</p>la 1:30", "1:30", Range),
        ("<b> > las 15:00</b>", "> las 15:00", Gt),
        ("<td> >= las 15:00</td>", ">= las 15:00", Gte),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let got: Vec<_> = plan
            .filters
            .iter()
            .filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)))
            .map(|f| (f.surface.as_str(), f.comparison))
            .collect();
        if got != [(surface, comparison)] {
            misses.push(format!("{query:?}: {got:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// Only a sign before a Spanish article and a clock or an amount is left
/// to the grammar. A word cue still reaches the clock across the article,
/// and a sign still reaches a date across it.
#[test]
fn a_word_cue_or_a_date_still_reads_across_a_spanish_article() {
    use QueryComparisonOp::{Gt, Gte, Lt};
    use Relation::{After, Before, Since};
    check(&[
        ("hasta las 15:00", Lt, None, THREE_PM, Before),
        ("desde las 15:00", Gte, THREE_PM, None, Since),
        ("después de las 15:00", Gt, THREE_PM, None, After),
        ("hasta los 15:00", Lt, None, THREE_PM, Before),
        ("> el lunes", Gte, local("2026-07-21T00:00"), None, After),
        ("> el 15 de julio", Gte, local("2026-07-16T00:00"), None, After),
        ("<= los próximos 3 días", Lt, None, local("2026-07-18T00:00"), Relation::Until),
    ]);
    // This cue is one the filter step joins across the article.
    let plan = on_2026_07_14().analyze("tan tarde como las 15:00").unwrap();
    let late = plan.filters.iter().find(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))).unwrap();
    assert_eq!((late.surface.as_str(), late.comparison), ("tan tarde como las 15:00", QueryComparisonOp::Lte));
    // A count of days after a signed article keeps its length: the sign
    // must not leave a bound with nothing in it.
    let plan = on_2026_07_14().analyze("> los 3 días").unwrap();
    let [amount] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!(amount.surface, "3 días");
    assert!(
        matches!(&amount.payload, StructuredFilterPayload::Temporal(t)
            if t.duration_ms == Some(259_200_000) && t.start_epoch_seconds.is_none() && t.end_epoch_seconds.is_none()),
        "{amount:?}"
    );
}

/// Edges shared with `TimeAnnotator::spanish`: articles, signs, glued clocks,
/// hour 0 and 24, seconds, minute width, a following word, and folded accents.
#[test]
fn signed_spanish_clock_edges_match_the_grammar() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte, Range};
    use Relation::{After, Before, Since, Until};
    let whole = [
        ("> la 9.30", Gt, Some(34_200), None, After),
        ("> la 15.00", Gt, Some(54_000), None, After),
        ("< las 15.00", Lt, None, Some(54_000), Before),
        (">= las 15.00", Gte, Some(54_000), None, Since),
        ("<= la 9.30", Lte, None, Some(34_200), Until),
        ("< el 15:00", Lt, None, Some(54_000), Before),
        (">= los 15:00", Gte, Some(54_000), None, Since),
        ("> la15:00", Gt, Some(54_000), None, After),
        ("> la15.00", Gt, Some(54_000), None, After),
        ("> el15:00", Gt, Some(54_000), None, After),
        ("> los15:00", Gt, Some(54_000), None, After),
        ("> las 0.00", Gt, Some(0), None, After),
        ("> las 24:00", Gt, Some(0), None, After),
        (">= el 24:00", Gte, Some(0), None, Since),
        ("> las 15:00:30", Gt, Some(54_030), None, After),
        ("> las15:00:30", Gt, Some(54_030), None, After),
        ("antes de las 15.00", Lt, None, Some(54_000), Before),
        ("despu\u{00e9}s de las 9.30", Gt, Some(34_200), None, After),
        ("> la\u{0301}s 15:00", Gt, Some(54_000), None, After),
        ("> la\u{0301}s 15.00", Gt, Some(54_000), None, After),
        ("> la\u{0301}s15:00", Gt, Some(54_000), None, After),
        ("> la\u{0301}s15.00", Gt, Some(54_000), None, After),
        ("> l\u{00e1}s 15:00", Gt, Some(54_000), None, After),
        ("> e\u{0301}l 15:00", Gt, Some(54_000), None, After),
        ("> \u{00e9}l 15:00", Gt, Some(54_000), None, After),
        ("> lo\u{0301}s 15:00", Gt, Some(54_000), None, After),
        ("> l\u{00f3}s 15:00", Gt, Some(54_000), None, After),
        (">= la\u{0301}s 9.30", Gte, Some(34_200), None, Since),
        ("< lo\u{0301}s 9:30", Lt, None, Some(34_200), Before),
    ];
    check(&whole);
    let reference = DateTime::midnight(Date::new(2026, 7, 14).unwrap());
    let grammar = turbo_grammar::TimeAnnotator::spanish().with_reference(reference);
    let analyzer = on_2026_07_14();
    for (query, _, _, _, relation) in whole {
        let times = grammar.find(query, turbo_analysis::ViewId::SOURCE, Some(reference));
        assert_eq!(times.spans.len(), 1, "{query}");
        let m = times.get(turbo_analysis::Ix::new(0));
        assert_eq!((&query[m.span.range()], m.modifier.relation), (query, relation), "{query}");
    }
    for query in [
        "> las 9:3",
        "> las 9.3",
        "> las 9.300",
        "> las 24.00",
        "> las 25:00",
        "> las 25.00",
        "> el 9.05",
        "> la\u{0301}s 15.00 personas",
        "> l\u{00e1}s 15.00 personas",
    ] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(
            !plan.filters.iter().any(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))),
            "{query}: {:?}",
            plan.filters
        );
        assert_eq!(grammar.find(query, turbo_analysis::ViewId::SOURCE, Some(reference)).spans.len(), 0, "{query}");
    }
    // The following word stays outside the span. A short or impossible
    // second count leaves the signed hour and minute.
    for (query, surface, op, start, end, relation) in [
        ("> las 15:00 personas", "> las 15:00", Gt, Some(54_000), None, After),
        ("> la\u{0301}s 15:00 extra", "> la\u{0301}s 15:00", Gt, Some(54_000), None, After),
        ("nota > las 15:00 extra", "> las 15:00", Gt, Some(54_000), None, After),
        ("> las 15:00:60", "> las 15:00", Gt, Some(54_000), None, After),
        ("> las 15.00.", "> las 15.00", Gt, Some(54_000), None, After),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
        let at = query.find(surface).unwrap();
        assert_eq!(
            (
                filter.surface.as_str(),
                filter.span.range(),
                filter.comparison,
                t.modifier.relation,
                (t.start_epoch_seconds, t.end_epoch_seconds),
            ),
            (surface, at..at + surface.len(), op, relation, (start, end)),
            "{query}"
        );
        let times = grammar.find(query, turbo_analysis::ViewId::SOURCE, Some(reference));
        assert_eq!(times.spans.len(), 1, "{query}");
        let m = times.get(turbo_analysis::Ix::new(0));
        assert_eq!((&query[m.span.range()], m.modifier.relation), (surface, relation), "{query}");
    }
    let query = "> las 15.00 y < los 16:00";
    let plan = analyzer.analyze(query).unwrap();
    let got: Vec<_> = plan
        .filters
        .iter()
        .map(|f| {
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
            (
                f.surface.as_str(),
                f.span.range(),
                f.comparison,
                t.modifier.relation,
                t.start_epoch_seconds,
                t.end_epoch_seconds,
            )
        })
        .collect();
    let second_at = query.find("< los 16:00").unwrap();
    assert_eq!(
        got,
        [
            ("> las 15.00", 0..11, Gt, After, Some(54_000), None),
            ("< los 16:00", second_at..second_at + "< los 16:00".len(), Lt, Before, None, Some(57_600)),
        ]
    );
    let times = grammar.find(query, turbo_analysis::ViewId::SOURCE, Some(reference));
    let read: Vec<_> =
        times.spans.iter().map(|(ix, span)| (&query[span.range()], times.get(ix).modifier.relation)).collect();
    assert_eq!(read, [("> las 15.00", After), ("< los 16:00", Before)]);
    let query = "lunes > las 15.00 extra";
    let plan = analyzer.analyze(query).unwrap();
    let got: Vec<_> = plan
        .filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                Some((f.surface.as_str(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
            }
            _ => None,
        })
        .collect();
    assert_eq!(got, [("lunes", Range, local("2026-07-20T00:00"), local("2026-07-21T00:00"))]);
    let times = grammar.find(query, turbo_analysis::ViewId::SOURCE, Some(reference));
    assert_eq!(times.spans.len(), 1);
    assert_eq!(&query[times.get(turbo_analysis::Ix::new(0)).span.range()], "lunes");
}
