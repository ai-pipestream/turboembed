//! `max` and `maximum` before a clock length in Dutch and Spanish
//! keep their cap: the shared cue table knows both words in every
//! language, but only the English rules bound a move with them, so
//! no moved point is built after them there. The length reads as a
//! cap and the day keeps its bound, as on main. Dutch `en daarna`
//! bounds the point itself the same way, so it also keeps the
//! length and the day apart. English `max`, and the Dutch and
//! Spanish heads their own rules take, still bound the moved point.

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

use QueryComparisonOp::{Gte, Lt, Lte, Range};

fn at(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                return (format!("{} (not temporal)", filter.surface), filter.comparison, None, None);
            };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

fn row(surface: &str, op: QueryComparisonOp, start: Option<i64>, end: Option<i64>) -> Row {
    (surface.to_owned(), op, start, end)
}

type Case<'a> = (&'a str, &'a str, Vec<Row>, &'a str, Vec<&'a str>, &'a str);

fn check(cases: &[Case<'_>]) {
    let mut failures = Vec::new();
    for &(language, query, ref want, free, ref prof_surfaces, prof_free) in cases {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let got = rows(&analyzer, query);
        if got != (want.clone(), free.to_string()) {
            failures.push(format!("{language} {query:?} one pass:\n   got {got:?}\n  want {:?}", (want, free)));
        }
        let profile = QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let result = profile.analyze(query).unwrap();
        let surfaces: Vec<&str> = result.temporal_filters().map(|(f, _)| f.surface.as_str()).collect();
        if surfaces != *prof_surfaces || result.free_text != prof_free {
            failures.push(format!(
                "{language} {query:?} profile:\n   got {surfaces:?} free {:?}\n  want {prof_surfaces:?} free {prof_free:?}",
                result.free_text
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn max_in_dutch_and_spanish_keeps_its_cap() {
    let july20 = at("2026-07-20T00:00");
    let aug2 = at("2026-08-02T00:00");
    check(&[
        (
            "nl",
            "annuleren max 48 uur voor 20 juli",
            vec![row("max 48 uur", Lte, None, None), row("voor 20 juli", Lt, None, july20)],
            "annuleren",
            vec!["48 uur", "voor 20 juli"],
            "annuleren max",
        ),
        (
            "nl",
            "betaling max 24 uur na 1 augustus",
            vec![row("max 24 uur", Lte, None, None), row("na 1 augustus", Gte, aug2, None)],
            "betaling",
            vec!["24 uur", "na 1 augustus"],
            "betaling max",
        ),
        (
            "nl",
            "annuleren maximum 24 uur na 1 augustus",
            vec![row("maximum 24 uur", Lte, None, None), row("na 1 augustus", Gte, aug2, None)],
            "annuleren",
            vec!["24 uur", "na 1 augustus"],
            "annuleren maximum",
        ),
        (
            "nl",
            "max 90 minuten na 20 juli",
            vec![row("max 90 minuten", Lte, None, None), row("na 20 juli", Gte, at("2026-07-21T00:00"), None)],
            "",
            vec!["90 minuten", "na 20 juli"],
            "max",
        ),
        (
            "nl",
            "max 24 uur na morgen",
            vec![row("max 24 uur", Lte, None, None), row("na morgen", Gte, at("2026-07-16T00:00"), None)],
            "",
            vec!["24 uur", "na morgen"],
            "max",
        ),
        (
            "es",
            "cancelar max 48 horas antes del 20 de julio",
            vec![row("max 48 horas", Lte, None, None), row("antes del 20 de julio", Lt, None, july20)],
            "cancelar",
            vec!["48 horas", "antes del 20 de julio"],
            "cancelar max",
        ),
        (
            "es",
            "max 36 horas después de navidad",
            vec![row("max 36 horas", Lte, None, None), row("después de navidad", Gte, at("2026-12-26T00:00"), None)],
            "",
            vec!["36 horas", "después de navidad"],
            "max",
        ),
        (
            "nl",
            "maximaal 36 uur na kerstmis en daarna",
            vec![row("maximaal 36 uur", Lte, None, None), row("kerstmis en daarna", Gte, at("2026-12-25T00:00"), None)],
            "",
            vec!["maximaal 36 uur", "kerstmis en daarna"],
            "",
        ),
    ]);
}

#[test]
fn heads_their_own_rules_take_still_bound_the_move() {
    let july18 = at("2026-07-18T00:00");
    let xmas_noon = at("2026-12-26T12:00");
    check(&[
        (
            "nl",
            "maximaal 48 uur voor 20 juli",
            vec![row("maximaal 48 uur voor 20 juli", Gte, july18, None)],
            "",
            vec!["maximaal 48 uur voor 20 juli"],
            "",
        ),
        (
            "nl",
            "maximaal 36 uur na kerstmis",
            vec![row("maximaal 36 uur na kerstmis", Lte, None, xmas_noon)],
            "",
            vec!["maximaal 36 uur na kerstmis"],
            "",
        ),
        (
            "es",
            "como máximo 36 horas después de navidad",
            vec![row("como máximo 36 horas después de navidad", Lte, None, xmas_noon)],
            "",
            vec!["como máximo 36 horas después de navidad"],
            "",
        ),
        (
            "en",
            "max 48 hours before july 20",
            vec![row("max 48 hours before july 20", Gte, july18, None)],
            "",
            vec!["max 48 hours before july 20"],
            "",
        ),
        (
            "en",
            "maximum 24 hours after august 1",
            vec![row("maximum 24 hours after august 1", Lte, None, at("2026-08-02T00:00"))],
            "",
            vec!["maximum 24 hours after august 1"],
            "",
        ),
        // A whole-day length was never taken by `max` on main either.
        (
            "nl",
            "max 2 dagen na kerstmis",
            vec![row("2 dagen na kerstmis", Range, at("2026-12-27T00:00"), at("2026-12-28T00:00"))],
            "max",
            vec!["2 dagen na kerstmis"],
            "max",
        ),
    ]);
}
