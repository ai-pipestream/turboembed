//! A fractional length that moves a day no filter reads is refused with
//! that day when the length is no exact length, as a month or a year
//! is not, so no quantity filter may read the length back: `1,5
//! maanden na vandaag 3pm` keeps `3pm` only, and `een maand en een
//! half na vandaag` keeps no filter. An exact length, as a day or a
//! week is, moves the day as one temporal filter instead, and still
//! no quantity reads it back. Both default profiles read the rows the
//! same way, and whole lengths next to them still move the day.

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn profile(language: &str) -> QueryAnalysisProfile {
    QueryAnalysisProfile::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn one_pass(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn profile_rows(profile: &QueryAnalysisProfile, query: &str) -> (Vec<(String, String)>, String) {
    let analysis = profile.analyze(query).unwrap();
    let rows = analysis
        .filters
        .iter()
        .map(|filter| {
            let kind = match &filter.kind {
                turbo_query::FilterKind::Temporal(_) => "temporal",
                turbo_query::FilterKind::Money(_) => "money",
                turbo_query::FilterKind::Quantity(_) => "quantity",
                turbo_query::FilterKind::Place(_) => "place",
                turbo_query::FilterKind::Glossary(_) => "glossary",
                turbo_query::FilterKind::Entity(_) => "entity",
            };
            (filter.surface.clone(), kind.to_owned())
        })
        .collect();
    (rows, analysis.free_text)
}

type OnePassRow = (String, QueryComparisonOp, Option<i64>, Option<i64>);

type NoQtyRow<'a> = (&'a str, Vec<(&'a str, &'a str)>, Vec<OnePassRow>);

fn one_pass_rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<OnePassRow>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                let kind = match &filter.payload {
                    StructuredFilterPayload::Temporal(_) => "temporal",
                    StructuredFilterPayload::Money { .. } => "money",
                    StructuredFilterPayload::Quantity { .. } => "quantity",
                    StructuredFilterPayload::Place { .. } => "place",
                    StructuredFilterPayload::Glossary(_) => "glossary",
                    StructuredFilterPayload::Entity { .. } => "entity",
                };
                return (format!("{} ({kind})", filter.surface), filter.comparison, None, None);
            };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

/// Each query keeps no quantity filter in either analyzer: the profile
/// rows name each filter surface and kind, the one-pass rows name each
/// filter surface, comparison and bounds.
fn check_no_quantity(languages: &[&str], want: &[NoQtyRow<'_>]) {
    let mut failures = Vec::new();
    for language in languages {
        let profile = profile(language);
        let one_pass = one_pass(language);
        for (query, profile_want, one_pass_want) in want {
            let (filters, free) = profile_rows(&profile, query);
            let profile_want: Vec<(String, String)> =
                profile_want.iter().map(|(s, k)| ((*s).to_owned(), (*k).to_owned())).collect();
            if filters != profile_want {
                failures.push(format!("profile {language} {query:?}:\n   got {filters:?}\n  want {profile_want:?}"));
            }
            if filters.iter().any(|(_, kind)| kind == "quantity") {
                failures.push(format!("profile {language} {query:?} keeps a quantity: {filters:?} free {free:?}"));
            }
            let (filters, free) = one_pass_rows(&one_pass, query);
            if filters != *one_pass_want {
                failures.push(format!("one-pass {language} {query:?}:\n   got {filters:?}\n  want {one_pass_want:?}"));
            }
            if filters.iter().any(|(surface, _, _, _)| surface.contains("(quantity)")) {
                failures.push(format!("one-pass {language} {query:?} keeps a quantity: {filters:?} free {free:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_refused_dutch_length_keeps_no_quantity() {
    use QueryComparisonOp::{Gte, Range};
    let three_pm = || ("3pm".to_owned(), Range, Some(54_000), Some(57_600));
    // An exact fractional length moves its day as one temporal filter:
    // a week and a half on from today at midday, a day and a half on
    // at midday tomorrow, and so on. No quantity reads it back.
    let moved = |s: &str, start: &str, end: &str| (s.to_owned(), Range, Some(local(start)), Some(local(end)));
    let week_and_a_half_on = |s: &str| moved(s, "2026-07-24T12:00", "2026-07-24T13:00");
    let want = vec![
        (
            "een week en een half na vandaag",
            vec![("een week en een half na vandaag", "temporal")],
            vec![week_and_a_half_on("een week en een half na vandaag")],
        ),
        (
            "EEN WEEK EN EEN HALF NA VANDAAG",
            vec![("EEN WEEK EN EEN HALF NA VANDAAG", "temporal")],
            vec![week_and_a_half_on("EEN WEEK EN EEN HALF NA VANDAAG")],
        ),
        ("een maand en een half na vandaag", vec![], vec![]),
        (
            "1,5 WEKEN NA VANDAAG 3PM",
            vec![("1,5 WEKEN NA VANDAAG", "temporal"), ("3PM", "temporal")],
            vec![week_and_a_half_on("1,5 WEKEN NA VANDAAG"), ("3PM".into(), Range, Some(54_000), Some(57_600))],
        ),
        (
            "1,5 weken na vandaag 3pm",
            vec![("1,5 weken na vandaag", "temporal"), ("3pm", "temporal")],
            vec![week_and_a_half_on("1,5 weken na vandaag"), three_pm()],
        ),
        ("1,5 maand na vandaag 3pm", vec![("3pm", "temporal")], vec![three_pm()]),
        ("1,5 maanden na vandaag 3pm", vec![("3pm", "temporal")], vec![three_pm()]),
        ("1,5 jaar na vandaag 3pm", vec![("3pm", "temporal")], vec![three_pm()]),
        // An inexact length moved from now, with no day named, is
        // refused the same way in both directions.
        ("over 1,5 maanden 3pm", vec![("3pm", "temporal")], vec![three_pm()]),
        ("1,5 maanden geleden 3pm", vec![("3pm", "temporal")], vec![three_pm()]),
        (
            "1,5 dag na vandaag 3pm",
            vec![("1,5 dag na vandaag", "temporal"), ("3pm", "temporal")],
            vec![moved("1,5 dag na vandaag", "2026-07-15T12:00", "2026-07-15T13:00"), three_pm()],
        ),
        (
            "1,5 dagen na vandaag 3pm",
            vec![("1,5 dagen na vandaag", "temporal"), ("3pm", "temporal")],
            vec![moved("1,5 dagen na vandaag", "2026-07-15T12:00", "2026-07-15T13:00"), three_pm()],
        ),
        (
            "1,5 weken na maandag 3pm",
            vec![("1,5 weken na maandag", "temporal"), ("3pm", "temporal")],
            vec![moved("1,5 weken na maandag", "2026-07-30T12:00", "2026-07-30T13:00"), three_pm()],
        ),
        (
            "1,5 weken na volgende maandag 3pm",
            vec![("1,5 weken na volgende maandag", "temporal"), ("3pm", "temporal")],
            vec![moved("1,5 weken na volgende maandag", "2026-07-30T12:00", "2026-07-30T13:00"), three_pm()],
        ),
        (
            "1,5 weken geleden 3pm",
            vec![("1,5 weken geleden", "temporal"), ("3pm", "temporal")],
            vec![moved("1,5 weken geleden", "2026-07-03T12:00", "2026-07-03T13:00"), three_pm()],
        ),
        (
            "over 1,5 weken 3pm",
            vec![("over 1,5 weken", "temporal"), ("3pm", "temporal")],
            vec![week_and_a_half_on("over 1,5 weken"), three_pm()],
        ),
        (
            "verslag 1,5 weken na vandaag 3pm",
            vec![("1,5 weken na vandaag", "temporal"), ("3pm", "temporal")],
            vec![week_and_a_half_on("1,5 weken na vandaag"), three_pm()],
        ),
        // A sentence break after the day still leaves the clock its own
        // filter, and no quantity reads the length back.
        (
            "1,5 weken na vandaag. 3pm",
            vec![("1,5 weken na vandaag", "temporal"), ("3pm", "temporal")],
            vec![week_and_a_half_on("1,5 weken na vandaag"), three_pm()],
        ),
        // An inline comma still joins the length to its day, so the
        // punctuated phrase reads no quantity either.
        ("1,5 weken, na vandaag, 3pm", vec![("3pm", "temporal")], vec![three_pm()]),
        // The singular shared-unit week moves the day as `weken` does,
        // next to the neighbouring clock.
        (
            "1,5 week na vandaag 3pm",
            vec![("1,5 week na vandaag", "temporal"), ("3pm", "temporal")],
            vec![week_and_a_half_on("1,5 week na vandaag"), three_pm()],
        ),
        // A weekend anchor is no day, so the length and the weekend bound
        // keep their own filters, and no quantity reads the length.
        (
            "1,5 week na het weekend 3pm",
            vec![("1,5 week", "temporal"), ("na het weekend", "temporal"), ("3pm", "temporal")],
            vec![
                ("1,5 week".into(), QueryComparisonOp::Eq, None, None),
                ("na het weekend".into(), Gte, Some(local("2026-07-20T00:00")), None),
                three_pm(),
            ],
        ),
        (
            "een week en een half na het weekend",
            vec![("een week en een half", "temporal"), ("na het weekend", "temporal")],
            vec![
                ("een week en een half".into(), QueryComparisonOp::Eq, None, None),
                ("na het weekend".into(), Gte, Some(local("2026-07-20T00:00")), None),
            ],
        ),
    ];
    check_no_quantity(&["nl"], &want);
}

/// The Spanish profile refuses the same inexact fractional lengths
/// with the same rule, so no quantity reads them back either. An
/// exact one moves its day as one temporal filter, at the clock after
/// it when the query names one.
#[test]
fn a_refused_spanish_length_keeps_no_quantity() {
    use QueryComparisonOp::Range;
    let three_pm = || ("3pm".to_owned(), Range, Some(54_000), Some(57_600));
    let moved = |s: &str, start: &str, end: &str| (s.to_owned(), Range, Some(local(start)), Some(local(end)));
    let want = vec![
        ("1,5 meses después de hoy 3pm", vec![("3pm", "temporal")], vec![three_pm()]),
        ("hace 1,5 meses 3pm", vec![("3pm", "temporal")], vec![three_pm()]),
        (
            "1,5 semanas después de hoy 3pm",
            vec![("1,5 semanas después de hoy 3pm", "temporal")],
            vec![moved("1,5 semanas después de hoy 3pm", "2026-07-25T03:00", "2026-07-25T04:00")],
        ),
        (
            "hace 1,5 semanas 3pm",
            vec![("hace 1,5 semanas", "temporal"), ("3pm", "temporal")],
            vec![moved("hace 1,5 semanas", "2026-07-03T12:00", "2026-07-03T13:00"), three_pm()],
        ),
    ];
    check_no_quantity(&["es"], &want);
}

/// Whole lengths still move the day, a length before no day still reads
/// alone, and the English controls keep their readings.
#[test]
fn neighbouring_forms_keep_their_filters() {
    use QueryComparisonOp::{Eq, Range};
    let three_pm = || ("3pm".to_owned(), Range, Some(54_000), Some(57_600));
    let want = vec![
        (
            "2 weken na vandaag 3pm",
            vec![("2 weken na vandaag", "temporal"), ("3pm", "temporal")],
            vec![
                ("2 weken na vandaag".into(), Range, Some(local("2026-07-28T00:00")), Some(local("2026-07-29T00:00"))),
                three_pm(),
            ],
        ),
        (
            "een week na vandaag 3pm",
            vec![("een week na vandaag", "temporal"), ("3pm", "temporal")],
            vec![
                ("een week na vandaag".into(), Range, Some(local("2026-07-21T00:00")), Some(local("2026-07-22T00:00"))),
                three_pm(),
            ],
        ),
        (
            "3 maanden na vandaag 3pm",
            vec![("3 maanden na vandaag", "temporal"), ("3pm", "temporal")],
            vec![
                (
                    "3 maanden na vandaag".into(),
                    Range,
                    Some(local("2026-10-14T00:00")),
                    Some(local("2026-10-15T00:00")),
                ),
                three_pm(),
            ],
        ),
        ("2 weken voor het examen", vec![("2 weken", "temporal")], vec![("2 weken".into(), Eq, None, None)]),
        (
            "een week voor kerst 3pm",
            vec![("een week voor kerst", "temporal"), ("3pm", "temporal")],
            vec![
                ("een week voor kerst".into(), Range, Some(local("2026-12-18T00:00")), Some(local("2026-12-19T00:00"))),
                three_pm(),
            ],
        ),
    ];
    check_no_quantity(&["nl"], &want);
    // The English exact lengths move their day as one temporal filter
    // too, at the clock after the move when the query names one.
    let moved = |s: &str, start: &str, end: &str| (s.to_owned(), Range, Some(local(start)), Some(local(end)));
    let english = vec![
        (
            "1.5 weeks after today 3pm",
            vec![("1.5 weeks after today 3pm", "temporal")],
            vec![moved("1.5 weeks after today 3pm", "2026-07-25T03:00", "2026-07-25T04:00")],
        ),
        (
            "1.5 weeks after monday 3pm",
            vec![("1.5 weeks after monday 3pm", "temporal")],
            vec![moved("1.5 weeks after monday 3pm", "2026-07-31T03:00", "2026-07-31T04:00")],
        ),
        (
            "1.5 weeks ago 3pm",
            vec![("1.5 weeks ago", "temporal"), ("3pm", "temporal")],
            vec![moved("1.5 weeks ago", "2026-07-03T12:00", "2026-07-03T13:00"), three_pm()],
        ),
        ("in 1.5 months 3pm", vec![("3pm", "temporal")], vec![three_pm()]),
        ("1.5 months ago 3pm", vec![("3pm", "temporal")], vec![three_pm()]),
    ];
    check_no_quantity(&["en"], &english);
}

/// An age is a quantity, not a length that moves a day: `over 1.5 years
/// old` beside a clock keeps its quantity filter in both analyzers, as
/// its whole twin does, though Dutch `over` before a length is "in".
#[test]
fn an_age_over_a_fractional_length_keeps_its_quantity() {
    for (language, query, age, free) in [
        ("en", "over 1.5 years old 3pm", "over 1.5 years old", ""),
        ("en", "tickets over 1.5 days old 3pm", "over 1.5 days old", "tickets"),
        ("en", "over 2 years old 3pm", "over 2 years old", ""),
        ("en", "1.5 years old 3pm", "1.5 years old", ""),
        ("nl", "kinderen over 1,5 jaar oud 3pm", "over 1,5 jaar oud", "kinderen"),
        ("nl", "over 1,5 jaar oud 3pm", "over 1,5 jaar oud", ""),
        ("nl", "1,5 jaar oud 3pm", "1,5 jaar oud", ""),
    ] {
        // The profile's surface is the amount and its unit; the one-pass
        // surface takes the comparison word in.
        let (filters, text) = profile_rows(&profile(language), query);
        let amount = age.strip_prefix("over ").unwrap_or(age);
        let want = vec![(amount.to_owned(), "quantity".to_owned()), ("3pm".to_owned(), "temporal".to_owned())];
        assert_eq!(filters, want, "profile {language} {query:?}");
        assert_eq!(text, free, "profile {language} {query:?}");
        let (filters, text) = one_pass_rows(&one_pass(language), query);
        let surfaces: Vec<&str> = filters.iter().map(|(surface, ..)| surface.as_str()).collect();
        assert_eq!(surfaces, [format!("{age} (quantity)").as_str(), "3pm"], "one-pass {language} {query:?}");
        assert_eq!(text, free, "one-pass {language} {query:?}");
    }
    // The length itself, with no age word, is still refused with its move.
    check_no_quantity(
        &["nl"],
        &[(
            "over 1,5 jaar 3pm",
            vec![("3pm", "temporal")],
            vec![("3pm".to_owned(), QueryComparisonOp::Range, Some(54_000), Some(57_600))],
        )],
    );
}
