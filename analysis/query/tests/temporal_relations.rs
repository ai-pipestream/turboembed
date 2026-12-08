//! Relational phrases around a temporal filter (#3299, #3328). Each keeps
//! its relation as the filter's comparison, and a `no` or `not` right
//! before one keeps its bound and flips the comparison, so the named time
//! itself is in: `not before 3pm` is from 3pm on, `no later than 3pm` up to
//! and at 3pm. A clock time is an instant, as for `after 3pm` and `before
//! 3pm`.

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
/// reads them as `Until` and `Since` (#3328). The tokenizer drops `<=` and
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
        // A year runs to its end.
        ("as late as 2016", Lte, None, end_of_2016, Until),
        ("<= 2016", Lte, None, end_of_2016, Until),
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
    ]);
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
        ("café 🚆: > las 15:00", "> las 15:00", Gt),
        (">=\tlas 15:00", ">=\tlas 15:00", Gte),
        ("<las 15:00", "<las 15:00", Lt),
        ("aviso\nturno <= las 15:00", "<= las 15:00", Lte),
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
