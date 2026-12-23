//! A weekend written out before a relative word owns that word through
//! its head `fin`: `el fin de semana pasado fin de semana de navidad`
//! is last weekend and the plain Christmas weekend, never this weekend
//! and last year's Christmas weekend (#4531). The word right before
//! `pasado` is the feminine `semana`, so agreement with that one word
//! cannot find the owner. Reference date Tuesday 2026-07-14, Spanish,
//! on both public profiles.

use turbo_query::{Date, DateTime, FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, StructuredFilterPayload};

type Span = (&'static str, &'static str, &'static str);

const LAST: Span = ("el fin de semana pasado", "2026-07-11", "2026-07-13");
const NAV: Span = ("fin de semana de navidad", "2026-12-25", "2026-12-28");

fn day(s: &str) -> Option<i64> {
    Some(DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds())
}

/// Hold every row's temporal filters and free text on both profiles.
fn check(rows: &[(&str, &[Span], &str)]) {
    let reference = Date::new(2026, 7, 14).unwrap();
    let one_pass =
        OnePassQueryAnalyzer::builder().with_default_language("es").with_reference_date(reference).build().unwrap();
    let profile =
        QueryAnalysisProfile::builder().with_default_language("es").with_reference_date(reference).build().unwrap();
    let mut found = Vec::new();
    for &(query, filters, free) in rows {
        let want: Vec<_> = filters.iter().map(|&(s, a, b)| (s.to_owned(), day(a), day(b))).collect();
        let plan = one_pass.analyze(query).unwrap_or_else(|e| panic!("{query}: {e:?}"));
        let got: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { return None };
                Some((f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
            })
            .collect();
        if got != want || plan.free_text != free {
            found.push(format!(
                "one-pass {query:?}: got {got:?} free {:?}, want {want:?} free {free:?}",
                plan.free_text
            ));
        }
        let doc = profile.analyze(query).unwrap_or_else(|e| panic!("{query}: {e:?}"));
        let got: Vec<_> = doc
            .filters
            .iter()
            .filter_map(|f| {
                let FilterKind::Temporal(t) = &f.kind else { return None };
                Some((f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
            })
            .collect();
        if got != want || doc.free_text != free {
            found.push(format!("profile {query:?}: got {got:?} free {:?}, want {want:?} free {free:?}", doc.free_text));
        }
    }
    assert!(found.is_empty(), "{}", found.join("\n"));
}

/// The weekend before keeps its relative word, in either direction and
/// before either spelling of the holiday weekend's joiner.
#[test]
fn a_written_weekend_keeps_its_relative_word() {
    check(&[
        ("el fin de semana pasado fin de semana de navidad", &[LAST, NAV], ""),
        (
            "fin de semana pasado fin de semana de navidad",
            &[("fin de semana pasado", "2026-07-11", "2026-07-13"), NAV],
            "",
        ),
        (
            "a fin de semana pasado fin de semana de navidad",
            &[("fin de semana pasado", "2026-07-11", "2026-07-13"), NAV],
            "",
        ),
        (
            "este fin de semana pasado fin de semana de navidad",
            &[("fin de semana pasado", "2026-07-11", "2026-07-13"), NAV],
            "",
        ),
        (
            "el fin de semana pasado fin de semana de pascua",
            &[LAST, ("fin de semana de pascua", "2027-03-27", "2027-03-29")],
            "",
        ),
        (
            "el fin de semana pasado fin de semana del día del trabajo",
            &[LAST, ("fin de semana del día del trabajo", "2027-05-01", "2027-05-03")],
            "",
        ),
        (
            "el fin de semana próximo fin de semana de navidad",
            &[("el fin de semana próximo", "2026-07-25", "2026-07-27"), NAV],
            "",
        ),
        (
            "el fin de semana último fin de semana de navidad",
            &[("el fin de semana último", "2026-07-11", "2026-07-13"), NAV],
            "",
        ),
        (
            "fin de la semana pasado fin de semana de navidad",
            &[("fin de la semana pasado", "2026-07-09", "2026-07-13"), NAV],
            "",
        ),
    ]);
}

/// Only a weekend right before the word owns it. A joiner, a comma or
/// another relative word in between leaves the word to head the holiday
/// weekend, and the short `finde` owner still keeps its own.
#[test]
fn a_relative_word_apart_from_the_weekend_still_heads_the_holiday_weekend() {
    let past_nav = ("pasado fin de semana de navidad", "2025-12-25", "2025-12-29");
    check(&[
        (
            "el fin de semana pasado y el próximo fin de semana de navidad",
            &[LAST, ("el próximo fin de semana de navidad", "2026-12-25", "2026-12-28")],
            "",
        ),
        (
            "el fin de semana pasado el próximo fin de semana de navidad",
            &[LAST, ("el próximo fin de semana de navidad", "2026-12-25", "2026-12-28")],
            "",
        ),
        (
            "el fin de semana, pasado fin de semana de navidad",
            &[("el fin de semana", "2026-07-18", "2026-07-20"), past_nav],
            "",
        ),
        ("el finde pasado fin de semana de navidad", &[("el finde pasado", "2026-07-11", "2026-07-13"), NAV], ""),
        (
            "el pasado fin de semana de navidad",
            &[("el pasado fin de semana de navidad", "2025-12-25", "2025-12-29")],
            "",
        ),
    ]);
}
