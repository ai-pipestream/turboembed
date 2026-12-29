//! A Spanish relative word before the weekend of a holiday (`el próximo fin
//! de semana de navidad`).

use super::*;

/// A relative word heading the weekend points at the holiday's own
/// weekend before `de la` too, as it does before `de`: one filter, with
/// the relative word inside it. Past a paragraph break the word heads
/// nothing, and the holiday's weekend stays one filter without it.
#[test]
fn a_relative_word_heading_the_weekend_names_the_holidays_weekend_before_de_la() {
    let rows: &[(&str, &str, &str, &str)] = &[
        (
            "el próximo fin de semana de la navidad",
            "el próximo fin de semana de la navidad",
            "2026-12-25",
            "2026-12-28",
        ),
        ("próximo fin de semana de la navidad", "próximo fin de semana de la navidad", "2026-12-25", "2026-12-28"),
        ("el próximo finde de la navidad", "el próximo finde de la navidad", "2026-12-25", "2026-12-28"),
        (
            "el siguiente fin de semana de la navidad",
            "el siguiente fin de semana de la navidad",
            "2026-12-25",
            "2026-12-28",
        ),
        ("el pasado fin de semana de la navidad", "el pasado fin de semana de la navidad", "2025-12-25", "2025-12-29"),
        ("este fin de semana de la navidad", "este fin de semana de la navidad", "2026-12-25", "2026-12-28"),
        ("el próximo fin de semana de la pascua", "el próximo fin de semana de la pascua", "2027-03-27", "2027-03-29"),
        ("el próximo\n\nfin de semana de la navidad", "fin de semana de la navidad", "2026-12-25", "2026-12-28"),
    ];
    let misses: Vec<String> = ["en", "es"].iter().flat_map(|lang| misses(lang, rows)).collect();
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A relative word before `fin de semana de <holiday>` names that
/// holiday's next or last weekend in one filter, as `next christmas
/// weekend` and `last christmas weekend` do: `próximo` and `siguiente`
/// the next one, `pasado`, `anterior` and `último` the last one, and
/// `este` this year's. No relative word is left over as free text, and
/// no second filter stands beside the weekend. A year said after the
/// holiday names its weekend, with the relative word moving nothing.
const SPANISH_RELATIVE: &[(&str, &str, &str, &str)] = &[
    ("el próximo fin de semana de navidad", "el próximo fin de semana de navidad", "2026-12-25", "2026-12-28"),
    ("próximo fin de semana de navidad", "próximo fin de semana de navidad", "2026-12-25", "2026-12-28"),
    ("El Próximo Fin De Semana De Navidad", "El Próximo Fin De Semana De Navidad", "2026-12-25", "2026-12-28"),
    ("el siguiente fin de semana de navidad", "el siguiente fin de semana de navidad", "2026-12-25", "2026-12-28"),
    ("el pasado fin de semana de navidad", "el pasado fin de semana de navidad", "2025-12-25", "2025-12-29"),
    ("el último fin de semana de navidad", "el último fin de semana de navidad", "2025-12-25", "2025-12-29"),
    ("el anterior fin de semana de navidad", "el anterior fin de semana de navidad", "2025-12-25", "2025-12-29"),
    ("este fin de semana de navidad", "este fin de semana de navidad", "2026-12-25", "2026-12-28"),
    (
        "el próximo fin de semana del día del trabajo",
        "el próximo fin de semana del día del trabajo",
        "2027-05-01",
        "2027-05-03",
    ),
    (
        "el último fin de semana del día del trabajo",
        "el último fin de semana del día del trabajo",
        "2026-05-01",
        "2026-05-04",
    ),
    ("el próximo fin de semana de año nuevo", "el próximo fin de semana de año nuevo", "2027-01-01", "2027-01-04"),
    ("el próximo fin de semana de pascua", "el próximo fin de semana de pascua", "2027-03-27", "2027-03-29"),
    ("el próximo finde de navidad", "el próximo finde de navidad", "2026-12-25", "2026-12-28"),
    ("próximo finde de navidad", "próximo finde de navidad", "2026-12-25", "2026-12-28"),
    ("el pasado finde de navidad", "el pasado finde de navidad", "2025-12-25", "2025-12-29"),
    ("el próximo fin de semana\nde navidad", "el próximo fin de semana\nde navidad", "2026-12-25", "2026-12-28"),
    (
        "el próximo fin de semana de navidad de 2027",
        "el próximo fin de semana de navidad de 2027",
        "2027-12-25",
        "2027-12-27",
    ),
];

#[test]
fn a_relative_word_before_a_spanish_holiday_weekend_names_one_weekend() {
    let mut found: Vec<String> = ["en", "es"].iter().flat_map(|lang| misses(lang, SPANISH_RELATIVE)).collect();
    let es = analyzer("es");
    for query in
        ["el próximo fin de semana de navidad", "el pasado fin de semana de navidad", "este fin de semana de navidad"]
    {
        let plan = es.analyze(query).unwrap();
        if !plan.free_text.is_empty() || plan.filters.len() != 1 {
            found.push(format!("es {query:?}: filters {:?}, free {:?}", plan.filters, plan.free_text));
        }
    }
    assert!(found.is_empty(), "{}", found.join("\n"));
}

type Span3 = (&'static str, &'static str, &'static str);
const SEM: Span3 = ("semana pasada", "2026-07-06", "2026-07-13");
const TRA: Span3 = ("fin de semana del día del trabajo", "2027-05-01", "2027-05-03");
const NAV: Span3 = ("fin de semana de navidad", "2026-12-25", "2026-12-28");
const MES: Span3 = ("el mes pasado", "2026-06-01", "2026-07-01");
const PAS: Span3 = ("fin de semana de pascua", "2027-03-27", "2027-03-29");
const PROX: Span3 = ("el próximo fin de semana de navidad", "2026-12-25", "2026-12-28");
const PROX_CAP: Span3 = ("El próximo fin de semana de navidad", "2026-12-25", "2026-12-28");
const PAST_NAV: Span3 = ("pasado fin de semana de navidad", "2025-12-25", "2025-12-29");

fn check_stolen(rows: &[(&str, &[Span3], &str)]) {
    let es = analyzer("es");
    let mut found = Vec::new();
    for &(query, filters, free) in rows {
        let want: Vec<Row> =
            filters.iter().map(|&(s, a, b)| (s.to_owned(), QueryComparisonOp::Range, day(a), day(b))).collect();
        let got = temporal(&es, query);
        let got_free = es.analyze(query).unwrap().free_text;
        if got != want || got_free != free {
            found.push(format!("es {query:?}: got {got:?} free {got_free:?}, want {want:?} free {free:?}"));
        }
    }
    assert!(found.is_empty(), "{}", found.join("\n"));
}

/// A relative word that tails a preceding period keeps that period,
/// and one that disagrees with singular masculine `fin` never heads it.
#[test]
fn a_relative_word_owned_by_a_preceding_period_is_not_stolen() {
    check_stolen(&[
        ("semana pasada fin de semana del día del trabajo", &[SEM, TRA], ""),
        ("semana pasada, fin de semana del día del trabajo", &[SEM, TRA], ""),
        ("semana pasada\n\nfin de semana del día del trabajo", &[SEM, TRA], ""),
        ("el mes pasado fin de semana de pascua", &[MES, PAS], ""),
        ("el año pasado fin de semana de navidad", &[("el año pasado", "2025-01-01", "2026-01-01"), NAV], ""),
        ("viernes pasado fin de semana de navidad", &[("viernes pasado", "2026-07-10", "2026-07-11"), NAV], ""),
        ("el verano pasado fin de semana de navidad", &[("verano pasado", "2025-06-01", "2025-09-01"), NAV], ""),
        ("el invierno próximo fin de semana de navidad", &[("invierno próximo", "2027-12-01", "2028-03-01"), NAV], ""),
        ("fiesta pasado fin de semana de navidad", &[PAST_NAV], "fiesta"),
        // `la noche pasada` is no mention of its own.
        ("la noche pasada fin de semana de navidad", &[NAV], "noche pasada"),
        // Standalone past, current and next forms still name one weekend.
        ("pasado fin de semana de navidad", &[PAST_NAV], ""),
        ("este fin de semana de navidad", &[("este fin de semana de navidad", "2026-12-25", "2026-12-28")], ""),
        ("el próximo fin de semana de navidad", &[PROX], ""),
        ("semana pasada. El próximo fin de semana de navidad", &[SEM, PROX_CAP], ""),
        // A feminine or plural relative never qualifies `fin`/`finde`;
        // `la próxima` heads a plain next weekend, holiday apart.
        (
            "la próxima fin de semana de navidad",
            &[("la próxima fin de semana", "2026-07-25", "2026-07-27"), ("navidad", "2026-12-25", "2026-12-26")],
            "",
        ),
        ("esta fin de semana de navidad", &[NAV], ""),
        ("próximos fin de semana de navidad", &[NAV], "próximos"),
        ("pasada finde de navidad", &[("finde de navidad", "2026-12-25", "2026-12-28")], "pasada"),
    ]);
    // The stolen row reads the same through the profile API.
    let query = "semana pasada fin de semana del día del trabajo";
    let profile = QueryAnalysisProfile::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let want: Vec<_> = [SEM, TRA].iter().map(|&(s, a, b)| (s.to_owned(), day(a), day(b))).collect();
    let analysis = profile.analyze(query).unwrap();
    assert_eq!((profile_temporal(&profile, query), analysis.free_text.as_str()), (want, ""));
}

/// The temporal filters of `query` under the profile API, as surfaces
/// and bounds.
fn profile_temporal(profile: &QueryAnalysisProfile, query: &str) -> Vec<(String, Option<i64>, Option<i64>)> {
    let analysis = profile.analyze(query).unwrap_or_else(|e| panic!("{query}: {e:?}"));
    analysis
        .filters
        .iter()
        .filter_map(|f| {
            let FilterKind::Temporal(t) = &f.kind else { return None };
            Some((f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
        })
        .collect()
}

/// `este` before a holiday weekend names the reference year's holiday
/// weekend, even after that holiday has passed (#4699): Easter 2026 is
/// April 5, so its weekend is April 4 to 6, the span the explicit-year
/// reading of the same holiday gives. A written year still wins, and
/// `proximo` and `pasado` still move to the next and last weekend.
#[test]
fn este_before_a_spanish_holiday_weekend_names_the_reference_year() {
    let july: &[(&str, &str, &str)] = &[
        ("este fin de semana del día del trabajo", "2026-05-01", "2026-05-04"),
        ("este fin de semana de pascua", "2026-04-04", "2026-04-06"),
        ("este fin de semana de la pascua", "2026-04-04", "2026-04-06"),
        ("este finde de pascua", "2026-04-04", "2026-04-06"),
        ("este fin de semana de navidad", "2026-12-25", "2026-12-28"),
        ("este fin de semana de navidad de 2027", "2027-12-25", "2027-12-27"),
        ("este fin de semana de pascua de 2027", "2027-03-27", "2027-03-29"),
        ("el próximo fin de semana del día del trabajo", "2027-05-01", "2027-05-03"),
        ("el pasado fin de semana de pascua", "2026-04-04", "2026-04-06"),
    ];
    let december: &[(&str, &str, &str)] = &[
        ("este fin de semana de navidad", "2026-12-25", "2026-12-28"),
        ("el próximo fin de semana de navidad", "2027-12-25", "2027-12-27"),
        ("el pasado fin de semana de navidad", "2026-12-25", "2026-12-28"),
    ];
    let mut found = Vec::new();
    for (reference, rows) in [(Date::new(2026, 7, 14).unwrap(), july), (Date::new(2026, 12, 29).unwrap(), december)] {
        for lang in ["en", "es"] {
            let one_pass = OnePassQueryAnalyzer::builder()
                .with_default_language(lang)
                .with_reference_date(reference)
                .build()
                .unwrap();
            let profile = QueryAnalysisProfile::builder()
                .with_default_language(lang)
                .with_reference_date(reference)
                .build()
                .unwrap();
            for &(query, start, end) in rows {
                let want = vec![(query.to_owned(), QueryComparisonOp::Range, day(start), day(end))];
                let got = temporal(&one_pass, query);
                if got != want {
                    found.push(format!("one-pass {lang} {query:?}: got {got:?}, want {want:?}"));
                }
                let want_profile = vec![(query.to_owned(), day(start), day(end))];
                let got_profile = profile_temporal(&profile, query);
                if got_profile != want_profile {
                    found.push(format!("profile {lang} {query:?}: got {got_profile:?}, want {want_profile:?}"));
                }
            }
        }
    }
    assert!(found.is_empty(), "{}", found.join("\n"));
}
