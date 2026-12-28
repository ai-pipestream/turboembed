//! A half before one line break starts a count as it does on one line:
//! `1 week and a half` plus a line break plus `a dozen` reads `1 week`,
//! as the one-line text does, in every profile. A paragraph break still
//! starts nothing, so the half there stays with the length before it.

use turbo_query::{Date, OnePassQueryAnalyzer, StructuredFilterPayload};

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Every filter of `query` as its surface and duration in milliseconds,
/// with the free text left over.
fn durations(a: &OnePassQueryAnalyzer, query: &str) -> (Vec<(String, Option<i64>)>, String) {
    let plan = a.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => (f.surface.clone(), t.duration_ms),
            _ => (format!("{} (not temporal)", f.surface), None),
        })
        .collect();
    (rows, plan.free_text)
}

type Want = Vec<(&'static str, i64)>;

/// Each group reads the same on one line and across one line break.
fn check(rows: &[(&str, &str, &str, Want, &str)]) {
    let mut misses = Vec::new();
    for &(lang, one_line, broken, ref want, free) in rows {
        let a = analyzer(lang);
        let want: Vec<(String, Option<i64>)> = want.iter().map(|&(s, ms)| (s.into(), Some(ms))).collect();
        for query in [one_line, broken] {
            let got = durations(&a, query);
            if got != (want.clone(), free.to_string()) {
                misses.push(format!("{lang} {query:?}: got {got:?}, want ({want:?}, {free:?})"));
            }
        }
    }
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
}

const WEEK: i64 = 604_800_000;
const YEAR: i64 = 31_536_000_000;

#[test]
fn a_half_before_one_line_break_starts_a_count_in_every_profile() {
    check(&[
        ("en", "1 week and a half a dozen", "1 week and a half\na dozen", vec![("1 week", WEEK)], "half dozen"),
        ("es", "1 week and a half a dozen", "1 week and a half\na dozen", vec![("1 week", WEEK)], "and half dozen"),
        ("nl", "1 week and a half a dozen", "1 week and a half\na dozen", vec![("1 week", WEEK)], "and a half a dozen"),
        ("en", "2 hours and half a liter", "2 hours and half\na liter", vec![("2 hours", 7_200_000)], "half liter"),
        ("es", "2 hours and half a liter", "2 hours and half\na liter", vec![("2 hours", 7_200_000)], "and half liter"),
        (
            "nl",
            "2 hours and half a liter",
            "2 hours and half\na liter",
            vec![("2 hours", 7_200_000)],
            "and half a liter",
        ),
        ("en", "1 week and a half dozen", "1 week and a half\ndozen", vec![("1 week", WEEK)], "half dozen"),
        ("en", "1 week and a half a million", "1 week and a half\na million", vec![("1 week", WEEK)], "half million"),
        ("en", "1 week and a half  a dozen", "1 week and a half \n a dozen", vec![("1 week", WEEK)], "half dozen"),
        ("es", "1 año y medio millón", "1 año y medio\nmillón", vec![("1 año", YEAR)], "medio millón"),
        ("en", "1 año y medio millón", "1 año y medio\nmillón", vec![("1 año", YEAR)], "y medio millón"),
        ("es", "1 semana y media docena", "1 semana y media\ndocena", vec![("1 semana", WEEK)], "media docena"),
        ("nl", "1 week en een half dozijn", "1 week en een half\ndozijn", vec![("1 week", WEEK)], "half dozijn"),
        ("nl", "1 jaar en half miljoen", "1 jaar en half\nmiljoen", vec![("1 jaar", YEAR)], "half miljoen"),
        // An accent on the half, composed or decomposed, folds as the
        // plain spelling does, on one line and across every one break.
        ("es", "1 semana y média docena", "1 semana y média\ndocena", vec![("1 semana", WEEK)], "média docena"),
        ("es", "1 semana y média docena", "1 semana y média\r\ndocena", vec![("1 semana", WEEK)], "média docena"),
        ("es", "1 semana y média docena", "1 semana y média\rdocena", vec![("1 semana", WEEK)], "média docena"),
        ("es", "1 semana y média docena", "1 semana y média\u{2028}docena", vec![("1 semana", WEEK)], "média docena"),
        ("es", "1 semana y média docena", "1 semana y média \n docena", vec![("1 semana", WEEK)], "média docena"),
        (
            "es",
            "1 semana y me\u{301}dia docena",
            "1 semana y me\u{301}dia\ndocena",
            vec![("1 semana", WEEK)],
            "me\u{301}dia docena",
        ),
        ("es", "1 año y médio millón", "1 año y médio\nmillón", vec![("1 año", YEAR)], "médio millón"),
        (
            "es",
            "1 año y me\u{301}dio millón",
            "1 año y me\u{301}dio\nmillón",
            vec![("1 año", YEAR)],
            "me\u{301}dio millón",
        ),
    ]);
}

/// A paragraph break starts nothing: the half stays with the length
/// before it, and a half with nothing after it joins as it always did.
#[test]
fn a_half_before_a_paragraph_break_stays_with_its_length() {
    let rows: [(&str, &str, Want, &str); 4] = [
        ("en", "1 week and a half\n\na dozen", vec![("1 week and a half", 907_200_000)], "dozen"),
        ("en", "1 week and a half", vec![("1 week and a half", 907_200_000)], ""),
        ("es", "1 año y medio\n\nmillón", vec![("1 año y medio", 47_304_000_000)], "millón"),
        ("nl", "1 week en een half\n\ndozijn", vec![("1 week en een half", 907_200_000)], "dozijn"),
    ];
    let mut misses = Vec::new();
    for (lang, query, want, free) in rows {
        let want: Vec<(String, Option<i64>)> = want.iter().map(|&(s, ms)| (s.into(), Some(ms))).collect();
        let got = durations(&analyzer(lang), query);
        if got != (want.clone(), free.to_string()) {
            misses.push(format!("{lang} {query:?}: got {got:?}, want ({want:?}, {free:?})"));
        }
    }
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
}
