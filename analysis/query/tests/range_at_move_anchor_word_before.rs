//! A word before a length outside the time window keeps the range from
//! any day (#4867): `open 24 hours from tomorrow to Sunday` and the
//! Spanish `abierto 24 horas a partir de mañana hasta el viernes` read
//! as main reads them, a length and the whole range, on both query
//! APIs. A word that heads no move (`min.`), an amount word (`unas`)
//! and the #4558 splits keep the readings the document grammar gives
//! them. Expected values probed on `origin/main` for the give-way rows
//! and on the #4681 document grammar for the split rows.

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

fn at(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);
type EpochRow = (String, Option<i64>, Option<i64>);

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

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

fn range(surface: &str, start: &str, end: &str) -> Row {
    (surface.to_owned(), QueryComparisonOp::Range, Some(at(start)), Some(at(end)))
}

fn eq(surface: &str) -> Row {
    (surface.to_owned(), QueryComparisonOp::Eq, None, None)
}

fn lt(surface: &str, end: &str) -> Row {
    (surface.to_owned(), QueryComparisonOp::Lt, None, Some(at(end)))
}

fn profile_rows(language: &str, query: &str) -> (Vec<EpochRow>, String) {
    let profile = QueryAnalysisProfile::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let result = profile.analyze(query).unwrap();
    let rows = result
        .temporal_filters()
        .map(|(f, t)| (f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
        .collect();
    (rows, result.free_text)
}

fn epochs(rows: &[Row]) -> Vec<EpochRow> {
    rows.iter().map(|(s, _, a, b)| (s.clone(), *a, *b)).collect()
}

fn check(failures: &mut Vec<String>, language: &str, query: &str, want: Vec<Row>, free: &str) {
    let got = rows(&analyzer(language), query);
    if got != (want.clone(), free.to_string()) {
        failures.push(format!("{language} {query:?} one pass:\n   got {got:?}"));
    }
    let prof = profile_rows(language, query);
    if prof != (epochs(&want), free.to_string()) {
        failures.push(format!("{language} {query:?} profile:\n   got {prof:?}"));
    }
}

/// The issue rows and the follow-up rows: the window that opens on the
/// length and holds a range word starts at the word before the length,
/// so the length keeps its reading and the range stays whole, in
/// English, Spanish and Dutch, for a glued unit (`40h`) too.
#[test]
fn a_word_before_the_length_keeps_the_range() {
    let sunday = ("2026-07-19T00:00:00", "2026-07-20T00:00:00");
    let friday = ("2026-07-17T00:00:00", "2026-07-18T00:00:00");
    let mut failures = Vec::new();
    for (language, query, want, free) in [
        (
            "en",
            "open 24 hours from tomorrow to Sunday",
            vec![eq("24 hours"), range("from tomorrow to Sunday", "2026-07-15T00:00:00", sunday.1)],
            "open",
        ),
        (
            "es",
            "abierto 24 horas a partir de mañana hasta el viernes",
            vec![eq("24 horas"), range("a partir de mañana hasta el viernes", "2026-07-15T00:00:00", friday.1)],
            "abierto",
        ),
        (
            "en",
            "The pool is open 24 hours from tomorrow to Sunday.",
            vec![eq("24 hours"), range("from tomorrow to Sunday", "2026-07-15T00:00:00", sunday.1)],
            "pool open",
        ),
        (
            "en",
            "Volunteers work 8 hours from tomorrow to Friday.",
            vec![eq("8 hours"), range("from tomorrow to Friday", "2026-07-15T00:00:00", friday.1)],
            "Volunteers work",
        ),
        (
            "en",
            "job 40h from today to Friday",
            vec![eq("40h"), range("from today to Friday", "2026-07-14T00:00:00", friday.1)],
            "job",
        ),
        (
            "es",
            "La farmacia abre 24 horas a partir de mañana hasta el viernes.",
            vec![eq("24 horas"), range("a partir de mañana hasta el viernes", "2026-07-15T00:00:00", friday.1)],
            "farmacia abre",
        ),
        (
            "es",
            "Cerrado durante 48 horas a partir de hoy hasta el jueves.",
            vec![
                eq("48 horas"),
                range("a partir de hoy hasta el jueves", "2026-07-14T00:00:00", "2026-07-17T00:00:00"),
            ],
            "Cerrado",
        ),
        (
            "nl",
            "open 24 uur vanaf morgen tot vrijdag",
            vec![eq("24 uur"), range("vanaf morgen tot vrijdag", "2026-07-15T00:00:00", friday.1)],
            "open",
        ),
        (
            "en",
            "open 24 hours from Monday to Friday",
            vec![eq("24 hours"), range("from Monday to Friday", "2026-07-13T00:00:00", friday.1)],
            "open",
        ),
    ] {
        check(&mut failures, language, query, want, free);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A length whose amount is spelled out reads as its figure twin does:
/// after a word it stays a length beside the whole range, in a query as
/// in a document. With no word before it the move stands, as with a
/// figure.
#[test]
fn a_word_before_a_spelled_length_keeps_the_range() {
    let friday = "2026-07-18T00:00:00";
    let tomorrow = "2026-07-15T00:00:00";
    let mut failures = Vec::new();
    for (language, query, want, free) in [
        (
            "en",
            "open two hours from tomorrow to Friday",
            vec![eq("two hours"), range("from tomorrow to Friday", tomorrow, friday)],
            "open",
        ),
        (
            "en",
            "open two and a half hours from tomorrow to Friday",
            vec![eq("two and a half hours"), range("from tomorrow to Friday", tomorrow, friday)],
            "open",
        ),
        (
            "en",
            "shifts an hour from today until tomorrow",
            vec![eq("an hour"), range("from today until tomorrow", "2026-07-14T00:00:00", "2026-07-16T00:00:00")],
            "shifts",
        ),
        (
            "en",
            "open a couple of hours from tomorrow to Friday",
            vec![eq("a couple of hours"), range("from tomorrow to Friday", tomorrow, friday)],
            "open",
        ),
        (
            "en",
            "open a few hours from tomorrow to Friday",
            vec![eq("a few hours"), range("from tomorrow to Friday", tomorrow, friday)],
            "open",
        ),
        (
            "en",
            "open several hours from tomorrow to Friday",
            vec![eq("several hours"), range("from tomorrow to Friday", tomorrow, friday)],
            "open",
        ),
        (
            "en",
            "The pool is open twenty four hours from tomorrow to Friday.",
            vec![eq("twenty four hours"), range("from tomorrow to Friday", tomorrow, friday)],
            "pool open",
        ),
        (
            "es",
            "abierto una hora a partir de mañana hasta el viernes",
            vec![eq("una hora"), range("a partir de mañana hasta el viernes", tomorrow, friday)],
            "abierto",
        ),
        (
            "es",
            "abierto dos horas a partir de mañana hasta el viernes",
            vec![eq("dos horas"), range("a partir de mañana hasta el viernes", tomorrow, friday)],
            "abierto",
        ),
        (
            "nl",
            "open twee uur vanaf morgen tot vrijdag",
            vec![eq("twee uur"), range("vanaf morgen tot vrijdag", tomorrow, friday)],
            "open",
        ),
        // No word before: the move stands, as `36 hours from today to tomorrow` does.
        (
            "en",
            "two hours from today to tomorrow",
            vec![
                range("two hours from today", "2026-07-14T02:00:00", "2026-07-14T03:00:00"),
                range("tomorrow", tomorrow, "2026-07-16T00:00:00"),
            ],
            "",
        ),
    ] {
        check(&mut failures, language, query, want, free);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    // A head is no plain word: the cap stays a cap, as `min 8 hours` does.
    let min_cap = vec![
        ("min two hours".to_owned(), QueryComparisonOp::Gte, None, None),
        range("from today to Friday", "2026-07-14T00:00:00", friday),
    ];
    assert_eq!(rows(&analyzer("en"), "min two hours from today to Friday"), (min_cap, String::new()));
}

/// `min 8 hours from today to Friday` was already right and stays
/// right, on both APIs: a lower cap beside the range. `min.` (a full
/// stop after the word), an amount word (`unas`) and the bare #4558
/// moves keep the split the document grammar gives them.
#[test]
fn min_amount_words_and_bare_moves_keep_their_readings() {
    let mut failures = Vec::new();
    let min_cap = vec![
        ("min 8 hours".to_owned(), QueryComparisonOp::Gte, None, None),
        range("from today to Friday", "2026-07-14T00:00:00", "2026-07-18T00:00:00"),
    ];
    let got = rows(&analyzer("en"), "min 8 hours from today to Friday");
    if got != (min_cap.clone(), String::new()) {
        failures.push(format!("en \"min 8 hours from today to Friday\" one pass:\n   got {got:?}"));
    }
    let prof = profile_rows("en", "min 8 hours from today to Friday");
    let want_prof: Vec<EpochRow> = vec![
        ("8 hours".to_owned(), None, None),
        ("from today to Friday".to_owned(), Some(at("2026-07-14T00:00:00")), Some(at("2026-07-18T00:00:00"))),
    ];
    if prof != (want_prof, "min".to_string()) {
        failures.push(format!("en \"min 8 hours from today to Friday\" profile:\n   got {prof:?}"));
    }
    for (language, query, want, free) in [
        (
            "en",
            "min. 8 hours from today to Friday",
            vec![
                range("8 hours from today", "2026-07-14T08:00:00", "2026-07-14T09:00:00"),
                range("Friday", "2026-07-17T00:00:00", "2026-07-18T00:00:00"),
            ],
            "min",
        ),
        (
            "es",
            "unas 3 horas a partir de hoy hasta el viernes",
            vec![
                range("3 horas a partir de hoy", "2026-07-14T03:00:00", "2026-07-14T04:00:00"),
                lt("hasta el viernes", "2026-07-18T00:00:00"),
            ],
            "unas",
        ),
        (
            "en",
            "36 hours from today to tomorrow",
            vec![
                range("36 hours from today", "2026-07-15T12:00:00", "2026-07-15T13:00:00"),
                range("tomorrow", "2026-07-15T00:00:00", "2026-07-16T00:00:00"),
            ],
            "",
        ),
        (
            "en",
            "36 hours after today to tomorrow",
            vec![
                range("36 hours after today", "2026-07-15T12:00:00", "2026-07-15T13:00:00"),
                range("tomorrow", "2026-07-15T00:00:00", "2026-07-16T00:00:00"),
            ],
            "",
        ),
    ] {
        check(&mut failures, language, query, want, free);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Under a cap a vague amount keeps its article: the move does not start
/// at `few hours` and leave `up to a` behind, so the cap stays on the
/// length and the point keeps its own bound.
#[test]
fn a_cap_before_an_article_keeps_the_vague_amount() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    let cap = |surface: &str, op| (surface.to_owned(), op, None, None);
    let five = Some(61_200);
    for (language, query, want) in [
        (
            "en",
            "up to a few hours after 5pm",
            vec![cap("up to a few hours", Lte), ("after 5pm".to_owned(), Gt, five, None)],
        ),
        (
            "en",
            "at most a few hours from today",
            vec![
                cap("at most a few hours", Lte),
                ("from today".to_owned(), Gte, Some(at("2026-07-14T00:00:00")), None),
            ],
        ),
        (
            "en",
            "less than a few hours before tomorrow",
            vec![cap("less than a few hours", Lt), lt("before tomorrow", "2026-07-15T00:00:00")],
        ),
        (
            "nl",
            "maximaal een paar uur na 17:00",
            vec![cap("maximaal een paar uur", Lte), ("na 17:00".to_owned(), Gt, five, None)],
        ),
        // With no head the whole amount moves, article and all.
        (
            "en",
            "a few hours after today",
            vec![range("a few hours after today", "2026-07-14T03:00:00", "2026-07-14T04:00:00")],
        ),
    ] {
        assert_eq!(rows(&analyzer(language), query), (want, String::new()), "{language} {query}");
    }
}
