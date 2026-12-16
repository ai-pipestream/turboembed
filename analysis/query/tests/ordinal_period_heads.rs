//! An ordinal that heads a period unit counts that period: `the first
//! quarter`, `the 21st century`, `el primer trimestre`, `de 21e eeuw`. It
//! is never read as a day of the month, alone or inside a longer query.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// Every temporal filter of `query`: its surface, operator and bounds.
fn temporal(
    analyzer: &OnePassQueryAnalyzer,
    query: &str,
) -> Vec<(String, QueryComparisonOp, Option<i64>, Option<i64>)> {
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                assert_eq!(&query[f.span.range()], f.surface, "{query}");
                Some((f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn ordinal_heads_resolve_to_their_period() {
    use QueryComparisonOp::{Gte, Lt, Range};
    let q1 = (Some(local("2027-01-01T00:00")), Some(local("2027-04-01T00:00")));
    let q1_2026 = (Some(local("2026-01-01T00:00")), Some(local("2026-04-01T00:00")));
    let q4 = (Some(local("2026-10-01T00:00")), Some(local("2027-01-01T00:00")));
    let c21 = (Some(local("2000-01-01T00:00")), Some(local("2100-01-01T00:00")));
    let c20 = (Some(local("1900-01-01T00:00")), Some(local("2000-01-01T00:00")));
    let q1_2025 = (Some(local("2025-01-01T00:00")), Some(local("2025-04-01T00:00")));
    let w1_2026 = (Some(local("2025-12-29T00:00")), Some(local("2026-01-05T00:00")));
    let jan_2026 = (Some(local("2026-01-01T00:00")), Some(local("2026-02-01T00:00")));
    let mon_2026_09_07 = (Some(local("2026-09-07T00:00")), Some(local("2026-09-08T00:00")));
    let mut misses = Vec::new();
    for (lang, query, surface, op, (start, end)) in [
        ("en", "the first quarter", "the first quarter", Range, q1),
        ("en", "The First Quarter", "The First Quarter", Range, q1),
        ("en", "the 1st quarter", "the 1st quarter", Range, q1),
        ("en", "THE 1ST QUARTER", "THE 1ST QUARTER", Range, q1),
        ("en", "the fourth quarter", "the fourth quarter", Range, q4),
        ("en", "the 4th quarter", "the 4th quarter", Range, q4),
        ("en", "the first quarter of 2026", "the first quarter of 2026", Range, q1_2026),
        ("en", "the first quarter of this year", "the first quarter of this year", Range, q1_2026),
        ("en", "the first quarter of next year", "the first quarter of next year", Range, q1),
        ("en", "the first quarter next year", "the first quarter next year", Range, q1),
        ("en", "the first quarter last year", "the first quarter last year", Range, q1_2025),
        ("en", "the first quarter 2027", "the first quarter 2027", Range, q1),
        ("en", "the first\nquarter", "the first\nquarter", Range, q1),
        ("en", "the 21st century", "the 21st century", Range, c21),
        ("en", "the twenty-first century", "the twenty-first century", Range, c21),
        ("en", "the 21st-century", "the 21st-century", Range, c21),
        ("en", "21st century", "21st century", Range, c21),
        ("en", "the 20th century", "the 20th century", Range, c20),
        ("en", "before the 21st century", "before the 21st century", Lt, (None, c21.0)),
        ("en", "after the first quarter", "after the first quarter", Gte, (q1.1, None)),
        ("en", "since the first quarter", "since the first quarter", Gte, (q1.0, None)),
        // Spanish keeps the article before a bare period out of the
        // mention, as in `el segundo semestre`.
        ("es", "el primer trimestre", "primer trimestre", Range, q1),
        ("es", "El Primer Trimestre", "Primer Trimestre", Range, q1),
        ("es", "el 1er trimestre", "1er trimestre", Range, q1),
        ("es", "el 1º trimestre", "1º trimestre", Range, q1),
        ("es", "el cuarto trimestre", "cuarto trimestre", Range, q4),
        ("es", "el primer trimestre de 2027", "el primer trimestre de 2027", Range, q1),
        ("es", "el primer trimestre de este año", "el primer trimestre de este año", Range, q1_2026),
        ("es", "el primer trimestre del año que viene", "el primer trimestre del año que viene", Range, q1),
        ("es", "antes del primer trimestre", "antes del primer trimestre", Lt, (None, q1.0)),
        ("es", "desde el primer trimestre", "desde el primer trimestre", Gte, (q1.0, None)),
        ("nl", "de 21e eeuw", "de 21e eeuw", Range, c21),
        ("nl", "de 21 ste eeuw", "de 21 ste eeuw", Range, c21),
        ("nl", "21 ste eeuw", "21 ste eeuw", Range, c21),
        ("nl", "de 20 ste eeuw", "de 20 ste eeuw", Range, c20),
        ("nl", "de 1 ste week van 2026", "de 1 ste week van 2026", Range, w1_2026),
        ("nl", "het 1 ste kwartaal van 2026", "het 1 ste kwartaal van 2026", Range, q1_2026),
        ("nl", "de 1 ste maand van 2026", "de 1 ste maand van 2026", Range, jan_2026),
        ("nl", "de 1 ste maandag van september", "de 1 ste maandag van september", Range, mon_2026_09_07),
    ] {
        let got = temporal(&analyzer(lang), query);
        let want = vec![(surface.to_owned(), op, start, end)];
        if got != want {
            misses.push(format!("{lang} {query}: got {got:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// The ordinal names no day where no period reading stands (`the first
/// week`, `the fifth quarter`, `the first quarter of the game`), nor
/// inside a longer query.
#[test]
fn an_ordinal_before_a_period_unit_is_no_day_of_the_month() {
    let mut misses = Vec::new();
    for (lang, query, ordinal) in [
        ("en", "2 weeks starting the first quarter", "the first"),
        ("en", "2 weeks starting the 1st quarter", "the 1st"),
        ("en", "2 weeks starting the 21st century", "the 21st"),
        ("en", "2 weeks starting the 21st-century", "the 21st"),
        ("en", "2 weeks starting the first week", "the first"),
        ("en", "2 weeks starting the first half", "the first"),
        ("en", "2 weeks starting the fifth quarter", "the fifth"),
        ("en", "2 weeks starting the 31st century", "the 31st"),
        ("en", "the first quarter of the game", "first"),
        ("en", "the fifth quarter", "fifth"),
        ("es", "2 semanas a partir del 1º trimestre", "1º"),
        ("es", "el 1º semestre", "1º"),
        ("es", "el 2º mes", "2º"),
        ("nl", "2 weken vanaf de 21e eeuw", "21e"),
        ("nl", "2 weken vanaf de 21e week", "21e"),
        ("nl", "2 weken vanaf de 21 ste eeuw", "21 ste"),
        ("nl", "2 weken vanaf de 21 ste eeuw", "21"),
        ("nl", "2 weken vanaf de 21 ste week", "21 ste"),
        ("nl", "2 weken vanaf de 21 ste week", "21"),
        ("nl", "2 weken vanaf de 21 ste-eeuw", "21 ste"),
        ("nl", "2 weken vanaf de 21 ste-eeuw", "21"),
    ] {
        let got = temporal(&analyzer(lang), query);
        if got.iter().any(|(surface, ..)| surface.ends_with(ordinal)) {
            misses.push(format!("{lang} {query}: {got:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// The day reading stays where nothing follows the ordinal, or where a
/// break or another word comes between it and the unit.
#[test]
fn ordinal_days_stay_days() {
    let day = |d: &str| (Some(local(&format!("{d}T00:00"))), Some(local(&format!("{d}T00:00")) + 86_400));
    let mut misses = Vec::new();
    for (lang, query, surface, (start, end)) in [
        ("en", "on the 21st", "on the 21st", day("2026-07-21")),
        ("en", "the 3rd of july", "the 3rd of july", day("2027-07-03")),
        ("en", "2 weeks starting the 21st", "2 weeks starting the 21st", (day("2026-07-21").0, day("2026-08-04").0)),
        ("es", "el 1º de julio", "1º de julio", day("2027-07-01")),
        ("nl", "op de 21 ste", "de 21 ste", day("2026-07-21")),
        ("nl", "21 ste juli", "21 ste juli", day("2026-07-21")),
        ("nl", "2 weken vanaf de 21 ste", "2 weken vanaf de 21 ste", day("2026-08-04")),
        ("nl", "op de 2 ste", "de 2 ste", day("2026-08-02")),
    ] {
        let got = temporal(&analyzer(lang), query);
        let want = vec![(surface.to_owned(), QueryComparisonOp::Range, start, end)];
        if got != want {
            misses.push(format!("{lang} {query}: got {got:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A spaced ending that Dutch gives another number is no ordinal: `2`
/// takes `de`, so `de 2 ste eeuw` reads no century. A fitting spaced
/// ordinal moves a window like the glued one does.
#[test]
fn spaced_ending_must_fit_the_number() {
    use QueryComparisonOp::{Eq, Gte};
    let nl = analyzer("nl");
    assert!(temporal(&nl, "de 2 ste eeuw").is_empty());
    assert!(temporal(&nl, "de 11 ste eeuw").is_empty());
    let got = temporal(&nl, "2 weken vanaf de 21 ste eeuw");
    let want = vec![
        ("2 weken".to_owned(), Eq, None, None),
        ("vanaf de 21 ste eeuw".to_owned(), Gte, Some(local("2000-01-01T00:00")), None),
    ];
    assert_eq!(got, want);
}

/// A zero spaced ordinal is no ordinal, like the glued one: the month
/// keeps the year alone and the weekday stays out of the month.
#[test]
fn spaced_zero_matches_glued_zero() {
    let nl = analyzer("nl");
    assert_eq!(temporal(&nl, "de 0 ste maand van 2026"), temporal(&nl, "de 0e maand van 2026"));
    assert_eq!(temporal(&nl, "de 0 ste maandag van september"), temporal(&nl, "de 0e maandag van september"));
}
