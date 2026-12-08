//! Relational phrases around a temporal filter. Each keeps its
//! relation as the filter's comparison, and a `no` or `not` right before
//! one keeps its bound and flips the comparison, so the named time itself
//! is in: `not before 3pm` is from 3pm on, `no later than 3pm` up to and
//! at 3pm. A clock time is an instant, as for `after 3pm` and `before 3pm`.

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

#[test]
fn negation_accepts_whitespace_between_adjacent_tokens() {
    check(&[
        ("no     later than 3pm", QueryComparisonOp::Lte, None, THREE_PM, Relation::Until),
        ("no\u{2003}\u{2003}later than 3pm", QueryComparisonOp::Lte, None, THREE_PM, Relation::Until),
        ("not     before 3pm", QueryComparisonOp::Gte, THREE_PM, None, Relation::Since),
    ]);
}

const THREE_PM: Option<i64> = Some(54_000);

#[test]
fn english_relations_at_a_clock_time() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    use Relation::{After, Before, Since, Until};
    check(&[
        // As before: the plain relations.
        ("after 3pm", Gt, THREE_PM, None, After),
        ("before 3pm", Lt, None, THREE_PM, Before),
        ("since 3pm", Gte, THREE_PM, None, Since),
        // `later than` is `after`, `earlier than` is `before`.
        ("later than 3pm", Gt, THREE_PM, None, After),
        ("earlier than 3pm", Lt, None, THREE_PM, Before),
        // At or before 3pm: 3pm itself is in.
        ("no later than 3pm", Lte, None, THREE_PM, Until),
        ("not later than 3pm", Lte, None, THREE_PM, Until),
        ("not after 3pm", Lte, None, THREE_PM, Until),
        // At or after 3pm.
        ("no earlier than 3pm", Gte, THREE_PM, None, Since),
        ("not earlier than 3pm", Gte, THREE_PM, None, Since),
        ("not before 3pm", Gte, THREE_PM, None, Since),
        ("not until 3pm", Gte, THREE_PM, None, Since),
        ("3pm or later", Gte, THREE_PM, None, Since),
    ]);
}

#[test]
fn spanish_relations() {
    use QueryComparisonOp::{Gt, Gte, Lt};
    use Relation::{After, Before, Since};
    check(&[
        ("antes de las 3 de la tarde", Lt, None, THREE_PM, Before),
        ("después de las 3 de la tarde", Gt, THREE_PM, None, After),
        ("antes del lunes", Lt, None, local("2026-07-20T00:00"), Before),
        // `después de` a year is after its end, as `after 2016` is.
        ("después de 2016", Gte, local("2017-01-01T00:00"), None, After),
        ("despues de 2016", Gte, local("2017-01-01T00:00"), None, After),
        ("desde 2016", Gte, local("2016-01-01T00:00"), None, Since),
        ("hasta 2016", Lt, None, local("2016-01-01T00:00"), Before),
        ("no antes de las 3 de la tarde", Gte, THREE_PM, None, Since),
    ]);
}

/// `as late as`, `as early as`, `<=` and `>=` reach the grammar, which
/// reads them as `Until` and `Since`. The tokenizer drops `<=` and
/// `>=`, so the window takes them in from the text.
#[test]
fn as_late_as_and_signed_bounds() {
    use QueryComparisonOp::{Gte, Lte};
    use Relation::{Since, Until};
    let end_of_2016 = local("2017-01-01T00:00");
    check(&[
        ("as late as 3pm", Lte, None, THREE_PM, Until),
        ("<= 3pm", Lte, None, THREE_PM, Until),
        ("<=3pm", Lte, None, THREE_PM, Until),
        ("as early as 3pm", Gte, THREE_PM, None, Since),
        (">= 3pm", Gte, THREE_PM, None, Since),
        // A calendar year ends at the first instant of the next year.
        ("as late as 2016", QueryComparisonOp::Lt, None, end_of_2016, Until),
        ("<= 2016", QueryComparisonOp::Lt, None, end_of_2016, Until),
        (">= 2016", Gte, local("2016-01-01T00:00"), None, Since),
        ("as early as tomorrow", Gte, local("2026-07-15T00:00"), None, Since),
        (">= tomorrow", Gte, local("2026-07-15T00:00"), None, Since),
    ]);
    let analyzer = on_2026_07_14();
    use QueryComparisonOp::Lt;
    for (query, surface, op, start, end, relation) in [
        ("as late as tomorrow", "as late as tomorrow", Lt, None, local("2026-07-16T00:00"), Until),
        ("<= tomorrow", "<= tomorrow", Lt, None, local("2026-07-16T00:00"), Until),
        ("<= monday", "<= monday", Lt, None, local("2026-07-21T00:00"), Until),
        ("flights at <= tomorrow", "<= tomorrow", Lt, None, local("2026-07-16T00:00"), Until),
        ("flights at >= tomorrow", ">= tomorrow", Gte, local("2026-07-15T00:00"), None, Since),
        ("not as late as tomorrow", "not as late as tomorrow", Gte, local("2026-07-16T00:00"), None, Since),
    ] {
        assert_eq!(row(&analyzer, query), (surface.to_owned(), op, start, end, relation), "{query}");
    }
}

#[test]
fn strict_signed_bounds_exclude_the_named_time() {
    use QueryComparisonOp::{Gt, Gte, Lt};
    use Relation::{After, Before};
    check(&[
        ("< 2016", Lt, None, local("2016-01-01T00:00"), Before),
        ("> 2016", Gte, local("2017-01-01T00:00"), None, After),
        ("<3pm", Lt, None, THREE_PM, Before),
        ("> 3pm", Gt, THREE_PM, None, After),
        ("< tomorrow", Lt, None, local("2026-07-15T00:00"), Before),
    ]);
    assert_eq!(
        row(&on_2026_07_14(), "café on > tomorrow"),
        ("> tomorrow".to_owned(), Gte, local("2026-07-16T00:00"), None, After)
    );
}

/// A `<` or `>` that ends another operator (`->`, `=>`, `<>`, `!>`,
/// `!>=`, `<<=`) compares nothing: the time stays a plain range, at the
/// start of the window as inside it.
#[test]
fn a_sign_inside_another_operator_is_no_bound() {
    use QueryComparisonOp::Range;
    let analyzer = on_2026_07_14();
    let (y2015, y2016, y2017) = (local("2015-01-01T00:00"), local("2016-01-01T00:00"), local("2017-01-01T00:00"));
    let tomorrow = ("tomorrow".to_owned(), Range, local("2026-07-15T00:00"), local("2026-07-16T00:00"));
    let year = ("2016".to_owned(), Range, y2016, y2017);
    let monday = ("lunes".to_owned(), Range, local("2026-07-20T00:00"), local("2026-07-21T00:00"));
    let ranges = |query: &str| -> Vec<_> {
        let plan = analyzer.analyze(query).unwrap();
        let ranges = plan.filters.iter().map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
            }
            other => panic!("{query}: {other:?}"),
        });
        ranges.collect()
    };
    for (query, want) in [
        ("-> tomorrow", vec![tomorrow.clone()]),
        ("=> 2016", vec![year.clone()]),
        ("<> 2016", vec![year.clone()]),
        ("!> 2016", vec![year.clone()]),
        ("=< 2016", vec![year.clone()]),
        ("!>= 2016", vec![year.clone()]),
        ("<<= 2016", vec![year.clone()]),
        ("!<= el lunes", vec![monday.clone()]),
        ("2015 -> 2016", vec![("2015".to_owned(), Range, y2015, y2016), year.clone()]),
    ] {
        assert_eq!(ranges(query), want, "{query}");
    }
}

/// `a partir de` is `desde` (from the named time on) and `posterior a` is
/// `después de` (after it ends), on a year as on a clock time or a day.
#[test]
fn spanish_a_partir_de_and_posterior_a() {
    use QueryComparisonOp::{Gt, Gte};
    use Relation::{After, Since};
    check(&[
        ("a partir de 2016", Gte, local("2016-01-01T00:00"), None, Since),
        ("posterior a 2016", Gte, local("2017-01-01T00:00"), None, After),
        ("a partir de las 3 de la tarde", Gte, THREE_PM, None, Since),
        ("posterior a las 3 de la tarde", Gt, THREE_PM, None, After),
        ("a partir de mañana", Gte, local("2026-07-15T00:00"), None, Since),
        ("a partir del lunes", Gte, local("2026-07-20T00:00"), None, Since),
        ("posterior al lunes", Gte, local("2026-07-21T00:00"), None, After),
        ("posterior al 15 de julio", Gte, local("2026-07-16T00:00"), None, After),
        ("anterior al lunes", QueryComparisonOp::Lt, None, local("2026-07-20T00:00"), Relation::Before),
        ("2016 o posterior", Gte, local("2016-01-01T00:00"), None, Since),
    ]);
    let analyzer = on_2026_07_14();
    let plan = analyzer.analyze("vuelos a partir de 2016").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!((filter.surface.as_str(), filter.comparison), ("a partir de 2016", Gte));
    // Either word with no time after it is no filter.
    for query in ["la parte posterior del coche", "partir el pan"] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(!plan.filters.iter().any(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))), "{plan:?}");
    }
}

/// A day or a year: the negated phrase has the plain phrase's bound with
/// the other comparison, so the two split the time line between them.
#[test]
fn a_negated_bound_keeps_the_plain_bound() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    let analyzer = on_2026_07_14();
    for (plain, negated) in [
        ("later than tomorrow", "no later than tomorrow"),
        ("after tomorrow", "not after tomorrow"),
        ("earlier than tomorrow", "no earlier than tomorrow"),
        ("before tomorrow", "not before tomorrow"),
        ("later than 2016", "no later than 2016"),
        ("before Monday", "not before Monday"),
        ("después de 2016", "no después de 2016"),
        ("posterior al lunes", "no posterior al lunes"),
    ] {
        let (surface, op, start, end, _) = row(&analyzer, plain);
        assert_eq!(surface, plain);
        let flipped = match op {
            Gt => Lte,
            Gte => Lt,
            Lt => Gte,
            Lte => Gt,
            other => panic!("{plain}: {other:?}"),
        };
        let (surface, op, start_n, end_n, _) = row(&analyzer, negated);
        assert_eq!((surface.as_str(), op, start_n, end_n), (negated, flipped, end, start), "{negated}");
    }
    // The bounds that do not depend on where an `after` day ends.
    check(&[
        ("no earlier than tomorrow", Gte, local("2026-07-15T00:00"), None, Relation::Since),
        ("no later than 2016", Lt, None, local("2017-01-01T00:00"), Relation::Before),
    ]);
}

/// `earlier` reaches the grammar now, so `earlier today` is the first
/// part of today, as `later today` is its second, and not all of today.
#[test]
fn earlier_today_is_the_first_part_of_today() {
    use QueryComparisonOp::Range;
    check(&[
        ("earlier today", Range, local("2026-07-14T00:00"), local("2026-07-14T12:00"), Relation::None),
        ("later today", Range, local("2026-07-14T12:00"), local("2026-07-15T00:00"), Relation::None),
        // This week up to the reference.
        ("earlier this week", Range, local("2026-07-13T00:00"), local("2026-07-14T00:00"), Relation::None),
    ]);
}

#[test]
fn a_no_that_is_not_next_to_the_relation_changes_nothing() {
    let analyzer = on_2026_07_14();
    let plan = analyzer.analyze("no meetings before 3pm").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!((filter.surface.as_str(), filter.comparison), ("before 3pm", QueryComparisonOp::Lt));
    // A Spanish relation word with no time after it is no filter.
    let plan = analyzer.analyze("vuelos desde Madrid").unwrap();
    assert!(!plan.filters.iter().any(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))), "{plan:?}");
}

#[test]
fn spanish_signed_bounds_include_the_article_in_the_span() {
    use QueryComparisonOp::{Gt, Lt};
    use Relation::{After, Before, Until};
    check(&[
        ("< el lunes", Lt, None, local("2026-07-20T00:00"), Before),
        ("< las 3 de la tarde", Lt, None, THREE_PM, Before),
        ("lunes > las 3", Gt, local("2026-07-20T03:00"), None, After),
        ("lunes > las tres en punto", Gt, local("2026-07-20T03:00"), None, After),
        ("lunes > las 3 en punto", Gt, local("2026-07-20T03:00"), None, After),
        ("<= el lunes", Lt, None, local("2026-07-21T00:00"), Until),
    ]);
}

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
    ]);
    // Only the clock articles carry a sign: another article before the
    // same clock leaves it a plain range.
    let analyzer = on_2026_07_14();
    for query in ["> los 15:00", "> el 15:00"] {
        assert_eq!(
            row(&analyzer, query),
            ("15:00".to_owned(), QueryComparisonOp::Range, Some(54_000), Some(54_060), Relation::None),
            "{query}"
        );
    }
    assert_eq!(
        row(&analyzer, "<= los 9:30"),
        ("9:30".to_owned(), QueryComparisonOp::Range, Some(34_200), Some(34_260), Relation::None)
    );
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

/// After any sign, an article and a bare number stay a quantity, and the
/// weekday before the sign stays a plain day.
#[test]
fn spanish_comparison_punctuation_does_not_turn_quantities_into_clocks() {
    let analyzer = on_2026_07_14();
    for (query, quantity) in [
        ("ventas del lunes > el 3% del total", Some("3%")),
        ("ventas el lunes > el 5 por ciento", None),
        ("avance del lunes > los 3 km", Some("3 km")),
        ("ventas del lunes < el 3% del total", Some("3%")),
        ("ventas del lunes >= el 3% del total", Some("3%")),
        ("avance del lunes <= los 3 km", Some("3 km")),
        ("-> el lunes", None),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let temporal: Vec<_> =
            plan.filters.iter().filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))).collect();
        let [filter] = temporal.as_slice() else { panic!("{query}: {temporal:?}") };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { unreachable!() };
        assert_eq!(t.modifier.relation, Relation::None, "{query}: {filter:?}");
        assert_eq!(filter.surface, "lunes", "{query}");
        assert_eq!(filter.comparison, QueryComparisonOp::Range, "{query}");
        assert_eq!(t.start_epoch_seconds, local("2026-07-20T00:00"), "{query}");
        assert_eq!(t.end_epoch_seconds, local("2026-07-21T00:00"), "{query}");
        let quantities: Vec<_> = plan
            .filters
            .iter()
            .filter(|f| matches!(f.payload, StructuredFilterPayload::Quantity { .. }))
            .map(|f| f.surface.as_str())
            .collect();
        assert_eq!(quantities, quantity.as_slice(), "{query}");
    }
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
}
