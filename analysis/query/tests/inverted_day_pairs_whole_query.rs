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
        ] {
            let (got, free) = rows(&analyzer, query);
            if !got.is_empty() || !words.iter().all(|w| free.contains(w)) {
                failures.push(format!("{lang} {query:?}: got {got:?}, free {free:?}; want no filter"));
            }
        }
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
