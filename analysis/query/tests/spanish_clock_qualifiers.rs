//! A clock qualifier after an hour (a meridiem such as `p. m.` or `p.m.`,
//! or `en punto` before a part of the day) stays in the query's time
//! window, so the filter reads the hour the document grammar reads on
//! the whole text instead of the bare hour twelve hours off. The surface
//! keeps a dotted meridiem's closing period, as the document span does
//! (`p. m.`), on the unsigned rows here and the signed ones alike.

use turbo_analysis_layers::Relation;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>, Relation);

fn local(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

fn on_2026_07_14() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

/// The query's temporal filters.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<Row> {
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                Some((f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation))
            }
            _ => None,
        })
        .collect()
}

type Case = (&'static str, &'static str, QueryComparisonOp, Option<i64>, Option<i64>, Relation);

/// Each query must be exactly the one filter wanted; every miss is listed.
fn check(cases: &[Case]) {
    let analyzer = on_2026_07_14();
    let misses: Vec<String> = cases
        .iter()
        .filter_map(|&(query, surface, comparison, start, end, relation)| {
            let got = rows(&analyzer, query);
            let want = vec![(surface.to_owned(), comparison, start, end, relation)];
            (got != want).then(|| format!("{query}: got {got:?}, want {want:?}"))
        })
        .collect();
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn unsigned_spanish_meridiem_stays_with_its_hour() {
    use QueryComparisonOp::Range;
    let (mon_3pm, mon_4pm) = (local("2026-07-20T15:00"), local("2026-07-20T16:00"));
    let (mon_3am, mon_4am) = (local("2026-07-20T03:00"), local("2026-07-20T04:00"));
    check(&[
        ("lunes a las 3 p. m.", "lunes a las 3 p. m.", Range, mon_3pm, mon_4pm, Relation::None),
        ("lunes a las 3 p.m.", "lunes a las 3 p.m.", Range, mon_3pm, mon_4pm, Relation::None),
        ("lunes a las 3 a. m.", "lunes a las 3 a. m.", Range, mon_3am, mon_4am, Relation::None),
        // The undotted spaced meridiem stays with its hour, as the glued
        // and dotted forms do.
        ("lunes a las 3 p m", "lunes a las 3 p m", Range, mon_3pm, mon_4pm, Relation::None),
        ("lunes a las 3 a m", "lunes a las 3 a m", Range, mon_3am, mon_4am, Relation::None),
        ("lunes a las 3 pm", "lunes a las 3 pm", Range, mon_3pm, mon_4pm, Relation::None),
        ("lunes a las 3 am", "lunes a las 3 am", Range, mon_3am, mon_4am, Relation::None),
    ]);
}

#[test]
fn zona_horaria_after_a_bare_hour_or_spelled_minutes_keeps_the_clock() {
    use QueryComparisonOp::{Gt, Range};
    use Relation::After;
    check(&[
        (
            "lunes a las dos zona horaria del Pacífico",
            "lunes a las dos",
            Range,
            local("2026-07-20T02:00"),
            local("2026-07-20T03:00"),
            Relation::None,
        ),
        (
            "lunes a las dos y treinta y cinco zona horaria del Pacífico",
            "lunes a las dos y treinta y cinco",
            Range,
            local("2026-07-20T02:35"),
            local("2026-07-20T02:36"),
            Relation::None,
        ),
        (
            "lunes > las tres y media zona horaria del Pacífico",
            "lunes > las tres y media",
            Gt,
            local("2026-07-20T03:30"),
            None,
            After,
        ),
        (
            "lunes > las tres y treinta y cinco zona horaria del Pacífico",
            "lunes > las tres y treinta y cinco",
            Gt,
            local("2026-07-20T03:35"),
            None,
            After,
        ),
    ]);
}

#[test]
fn signed_spanish_meridiem_stays_with_its_hour() {
    use QueryComparisonOp::{Gt, Lte};
    use Relation::{After, Until};
    check(&[
        ("lunes > las 3 p. m.", "lunes > las 3 p. m.", Gt, local("2026-07-20T15:00"), None, After),
        ("lunes <= las 9 p. m.", "lunes <= las 9 p. m.", Lte, None, local("2026-07-20T21:00"), Until),
        ("lunes > las 3 y media p. m.", "lunes > las 3 y media p. m.", Gt, local("2026-07-20T15:30"), None, After),
        ("lunes > las 3:00 p. m.", "lunes > las 3:00 p. m.", Gt, local("2026-07-20T15:00"), None, After),
    ]);
}

#[test]
fn en_punto_keeps_the_part_of_the_day_after_it() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte, Range};
    use Relation::{After, Before, Since, Until};
    let (mon_3pm, mon_4pm) = (local("2026-07-20T15:00"), local("2026-07-20T16:00"));
    check(&[
        (
            "lunes a las 3 en punto de la tarde",
            "lunes a las 3 en punto de la tarde",
            Range,
            mon_3pm,
            mon_4pm,
            Relation::None,
        ),
        ("lunes desde las 3 en punto de la tarde", "lunes desde las 3 en punto de la tarde", Gte, mon_3pm, None, Since),
        ("lunes hasta las 3 en punto de la tarde", "lunes hasta las 3 en punto de la tarde", Lt, None, mon_3pm, Before),
        ("lunes > las 3 en punto de la tarde", "lunes > las 3 en punto de la tarde", Gt, mon_3pm, None, After),
        ("lunes <= las 3 en punto de la tarde", "lunes <= las 3 en punto de la tarde", Lte, None, mon_3pm, Until),
        // No second `mañana` (tomorrow) filter: it is the morning of the clock.
        (
            "lunes > las 3 en punto de la mañana",
            "lunes > las 3 en punto de la mañana",
            Gt,
            local("2026-07-20T03:00"),
            None,
            After,
        ),
        // A clock on its own: the window around `tarde` reaches back to its hour.
        ("las 3 en punto de la tarde", "3 en punto de la tarde", Range, Some(54_000), Some(57_600), Relation::None),
        ("> las 3 en punto de la tarde", "> las 3 en punto de la tarde", Gt, Some(54_000), None, After),
        (
            "entre las 3 en punto y las 5 en punto del lunes",
            "entre las 3 en punto y las 5 en punto del lunes",
            Range,
            local("2026-07-20T03:00"),
            local("2026-07-20T05:00"),
            Relation::None,
        ),
    ]);
    let analyzer = on_2026_07_14();
    let got = rows(&analyzer, "vuelos del lunes a las 3 en punto de la tarde a Madrid");
    assert_eq!(got, [("lunes a las 3 en punto de la tarde".to_owned(), Range, mon_3pm, mon_4pm, Relation::None)]);
}

#[test]
fn standalone_signed_colon_clock_keeps_its_meridiem() {
    use QueryComparisonOp::{Gt, Lte};
    use Relation::{After, Until};
    check(&[
        ("> las 3:00 p. m.", "> las 3:00 p. m.", Gt, Some(54_000), None, After),
        ("<= las 9:30 p. m.", "<= las 9:30 p. m.", Lte, None, Some(77_400), Until),
        ("> las 3:00 p.m.", "> las 3:00 p.m.", Gt, Some(54_000), None, After),
    ]);
}

#[test]
fn english_spaced_meridiem_stays_with_its_hour() {
    use QueryComparisonOp::Range;
    check(&[(
        "monday at 3 p. m.",
        "monday at 3 p. m.",
        Range,
        local("2026-07-20T15:00"),
        local("2026-07-20T16:00"),
        Relation::None,
    )]);
}

/// The qualifier words on their own, with no hour before them, make no clock.
#[test]
fn qualifier_words_without_an_hour_make_no_filter() {
    let analyzer = on_2026_07_14();
    for query in ["hoteles en punto de venta", "hoteles en la playa", "la p y la m"] {
        assert_eq!(rows(&analyzer, query), [], "{query}");
    }
    let got = rows(&analyzer, "p m en de la punto lunes");
    assert_eq!(
        got,
        [(
            "lunes".to_owned(),
            QueryComparisonOp::Range,
            local("2026-07-20T00:00"),
            local("2026-07-21T00:00"),
            Relation::None
        )]
    );
}

#[test]
fn punctuation_ends_a_zone_inside_a_query_token() {
    for analyzer in [
        on_2026_07_14(),
        OnePassQueryAnalyzer::builder()
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .with_default_language("es")
            .build()
            .unwrap(),
    ] {
        for clock in ["lunes a las dos", "lunes a las 2", "lunes > las tres y media"] {
            let expected = rows(&analyzer, clock);
            assert_eq!(expected.len(), 1, "{clock}");
            assert_eq!(expected[0].0, clock);
            for suffix in [":reunión", ".Nos vemos", ""] {
                let qualified = format!("{clock} zona horaria del Pacífico{suffix}");
                assert_eq!(rows(&analyzer, &qualified), expected, "{qualified}");
            }
        }
    }
}
