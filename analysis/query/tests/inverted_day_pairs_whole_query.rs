//! An inverted day pair (#4160) reads nothing wherever the query's time
//! readers would cut it: a window that starts after the first day
//! (`between the 31st and the 2nd of next month`), another language's
//! grammar reading a year after it (`del 31 al 2 de julio de 2026`), or
//! a spelled first day (`del treinta y uno al dos de julio`). No filter
//! overlaps the pair, in any profile, and its words stay free text (a
//! stopword such as Spanish `uno` aside). A
//! pair in order and one that names both months keep their readings.
//! Reference: 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

const LANGUAGES: [&str; 3] = ["en", "es", "nl"];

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

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
            }
            other => panic!("{query}: {other:?}"),
        })
        .collect();
    (rows, plan.free_text)
}

#[test]
fn an_inverted_pair_the_keep_cannot_see_reads_nothing() {
    let mut failures = Vec::new();
    for lang in LANGUAGES {
        let analyzer = analyzer(lang);
        for (query, words) in [
            ("between the 31st and the 2nd of next month", &["31st", "2nd"][..]),
            ("Between The 31st And The 2nd Of Next Month", &["31st", "2nd"]),
            ("from 3 to 1 in next month", &["3", "1"]),
            ("del 31 al 2 de julio de 2026", &["31", "2", "julio", "2026"]),
            ("van 31 tot 2 juli 2026", &["31", "2", "juli", "2026"]),
            ("between 31 and 2 of july 2026", &["31", "2", "july", "2026"]),
            ("del treinta y uno al dos de julio", &["treinta", "dos", "julio"]),
            ("Del Treinta Y Uno Al Dos De Julio", &["Treinta", "Dos", "Julio"]),
            ("reunión del treinta y uno al dos de julio", &["reunión", "treinta", "dos"]),
            ("del treinta al dos de julio", &["treinta", "dos", "julio"]),
            ("del dos al uno de julio", &["dos", "julio"]),
            ("van 31 tot en met 2 juli 2026", &["31", "2", "juli", "2026"]),
            ("tussen 31 en 2 juli 2026", &["tussen", "31", "2", "juli", "2026"]),
        ] {
            let (got, free) = rows(&analyzer, query);
            if !got.is_empty() || !words.iter().all(|w| free.contains(w)) {
                failures.push(format!("{lang} {query:?}: got {got:?}, free {free:?}; want no filter"));
            }
        }
        // `31 t` can still match as a quantity; no temporal filter may overlap `31 t/m 2 juli`.
        let plan = analyzer.analyze("van 31 t/m 2 juli 2026").unwrap();
        let temporals: Vec<_> =
            plan.filters.iter().filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))).collect();
        if !temporals.is_empty() {
            failures.push(format!("{lang} \"van 31 t/m 2 juli 2026\": got temporal {temporals:?}; want none"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A spaced slash or a Dutch word outside a full connector (`tot en met`,
/// `t/m`, or `en` before a month) does not drop valid dates in any profile.
#[test]
fn non_connector_slashes_and_dutch_words_keep_valid_dates() {
    let mut failures = Vec::new();
    for lang in LANGUAGES {
        let analyzer = analyzer(lang);
        for (query, start, end) in [
            ("september 20 / 2 tickets", "2026-09-20T00:00", "2026-09-21T00:00"),
            ("dec 20 / 2", "2026-12-20T00:00", "2026-12-21T00:00"),
            ("april 20 / 2", "2027-04-20T00:00", "2027-04-21T00:00"),
            ("20 / 2 september", "2026-09-02T00:00", "2026-09-03T00:00"),
        ] {
            let (got, free) = rows(&analyzer, query);
            let bounds: Vec<_> = got.iter().map(|r| (r.1, r.2, r.3)).collect();
            if bounds != [(QueryComparisonOp::Range, Some(local(start)), Some(local(end)))] {
                failures.push(format!("{lang} {query:?}: got {got:?}, free {free:?}; want {start}..{end}"));
            }
        }
    }
    let nl = analyzer("nl");
    for query in ["juli 31 en 2 kaarten", "juli 31 met 2 vrienden", "juli 31 / 2"] {
        let (got, free) = rows(&nl, query);
        let bounds: Vec<_> = got.iter().map(|r| (r.1, r.2, r.3)).collect();
        let want = [(QueryComparisonOp::Range, Some(local("2026-07-31T00:00")), Some(local("2026-08-01T00:00")))];
        if bounds != want {
            failures.push(format!("nl {query:?}: got {got:?}, free {free:?}; want 2026-07-31..2026-08-01"));
        }
    }
    let es = analyzer("es");
    let (got, free) = rows(&es, "del diez y seis de julio al dos de agosto");
    let bounds: Vec<_> = got.iter().map(|r| (r.1, r.2, r.3)).collect();
    if bounds != [(QueryComparisonOp::Range, Some(local("2026-07-06T00:00")), Some(local("2026-08-03T00:00")))] {
        failures.push(format!("es diez y seis: got {got:?}, free {free:?}"));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A filter beside the pair, not on it, stays.
#[test]
fn a_filter_beside_an_inverted_pair_stays() {
    let analyzer = analyzer("en");
    let (got, _) = rows(&analyzer, "between the 31st and the 2nd of next month at 3pm");
    let want = [("3pm".to_owned(), QueryComparisonOp::Range, Some(54000), Some(57600))];
    assert_eq!(got, want);
}

#[test]
fn ordered_and_two_month_pairs_keep_their_readings() {
    let mut failures = Vec::new();
    for lang in LANGUAGES {
        let analyzer = analyzer(lang);
        for (query, start, end) in [
            ("between the 1st and the 2nd of next month", "2026-08-01T00:00", "2026-08-03T00:00"),
            ("from 1 to 3 in next month", "2026-08-01T00:00", "2026-08-04T00:00"),
            ("del 1 al 2 de julio de 2026", "2026-07-01T00:00", "2026-07-03T00:00"),
            ("del uno al dos de julio", "2026-07-01T00:00", "2026-07-03T00:00"),
            ("del treinta y uno de julio al dos de agosto", "2026-07-31T00:00", "2026-08-03T00:00"),
        ] {
            let (got, free) = rows(&analyzer, query);
            let bounds: Vec<_> = got.iter().map(|r| (r.1, r.2, r.3)).collect();
            if bounds != [(QueryComparisonOp::Range, Some(local(start)), Some(local(end)))] {
                failures.push(format!("{lang} {query:?}: got {got:?}, free {free:?}; want {start}..{end}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A pair found only with another language's words (Spanish `a` or
/// `once` after an English date) drops no reading of the English date
/// before it or of a phrase that runs past it.
#[test]
fn a_pair_in_another_languages_words_keeps_the_english_reading() {
    let analyzer = analyzer("en");
    let mut failures = Vec::new();
    for (query, want) in [
        ("may 20 a 3 day trip", &["may 20", "3 day"][..]),
        ("sep 30 a 2 day conference", &["sep 30", "2 day"]),
        ("nov 30 a 2 person room", &["nov 30"]),
        ("jul 20 a 2 hour meeting", &["jul 20", "2 hour"]),
        ("may 20 - once a week", &["may 20", "once a week"]),
    ] {
        // `2 hour` reads as a quantity, so take every filter's surface.
        let plan = analyzer.analyze(query).unwrap();
        let surfaces: Vec<_> = plan.filters.iter().map(|f| f.surface.as_str()).collect();
        if surfaces != want {
            failures.push(format!("en {query:?}: got {surfaces:?}, free {:?}; want {want:?}", plan.free_text));
        }
    }
    let (got, _) = rows(&analyzer, "may 20 a 3 day trip");
    if got.first().map(|r| (r.2, r.3)) != Some((Some(local("2027-05-20T00:00")), Some(local("2027-05-21T00:00")))) {
        failures.push(format!("en \"may 20 a 3 day trip\": got {got:?}; want may 20 as 2027-05-20"));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
