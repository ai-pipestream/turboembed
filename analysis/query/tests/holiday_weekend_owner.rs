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

/// A holiday right before the word owns it too, whatever its gender:
/// `la navidad anterior`, `halloween pasado`, `el año nuevo pasado`
/// keep their own year and the holiday weekend after them stays
/// plain, as on main. `pasada` already disagrees with `fin`, and
/// `este` still heads the weekend in the reference year.
#[test]
fn a_holiday_keeps_its_relative_word() {
    check(&[
        (
            "la navidad anterior fin de semana de pascua",
            &[
                ("navidad anterior", "2025-12-25", "2025-12-26"),
                ("fin de semana de pascua", "2027-03-27", "2027-03-29"),
            ],
            "",
        ),
        ("la pascua anterior fin de semana de navidad", &[("pascua anterior", "2026-04-05", "2026-04-06"), NAV], ""),
        ("halloween pasado fin de semana de navidad", &[("halloween pasado", "2025-10-31", "2025-11-01"), NAV], ""),
        (
            "el día del trabajo pasado fin de semana de navidad",
            &[("día del trabajo pasado", "2026-05-01", "2026-05-02"), NAV],
            "",
        ),
        ("el año nuevo pasado fin de semana de navidad", &[("año nuevo pasado", "2026-01-01", "2026-01-02"), NAV], ""),
        (
            "el viernes santo pasado fin de semana de navidad",
            &[("viernes santo pasado", "2026-04-03", "2026-04-04"), NAV],
            "",
        ),
        (
            "el día de la independencia pasado fin de semana de navidad",
            &[("día de la independencia pasado", "2026-07-04", "2026-07-05"), NAV],
            "",
        ),
        (
            "el día de la tierra pasado fin de semana de navidad",
            &[("día de la tierra pasado", "2026-04-22", "2026-04-23"), NAV],
            "",
        ),
        (
            "el día de san valentín pasado fin de semana de navidad",
            &[("día de san valentín pasado", "2026-02-14", "2026-02-15"), NAV],
            "",
        ),
        (
            "el día de san patricio pasado fin de semana de navidad",
            &[("día de san patricio pasado", "2026-03-17", "2026-03-18"), NAV],
            "",
        ),
        // Controls already right at the blocked head.
        (
            "la navidad pasada fin de semana de pascua",
            &[("navidad pasada", "2025-12-25", "2025-12-26"), ("fin de semana de pascua", "2027-03-27", "2027-03-29")],
            "",
        ),
        (
            "la navidad este fin de semana de pascua",
            &[("navidad", "2026-12-25", "2026-12-26"), ("este fin de semana de pascua", "2026-04-04", "2026-04-06")],
            "",
        ),
    ]);
}

/// A glued full stop is part of an abbreviated weekday, not a break
/// between that weekday and its relative word.
#[test]
fn an_abbreviated_weekday_keeps_its_relative_word() {
    check(&[("vie. pasado fin de semana de navidad", &[("vie. pasado", "2026-07-10", "2026-07-11"), NAV], "")]);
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
