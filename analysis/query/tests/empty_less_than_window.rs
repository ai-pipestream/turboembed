//! `less than N` before or after a named point is the window strictly
//! between the point and the moved day (rule B1/S2, docs/grammar.md,
//! "Comparator heads on a moved point"). A length that leaves no day
//! between the two, `less than 1 day after christmas`, has no reading,
//! and the refusal is explicit: the document layer keeps the whole
//! phrase as one time mention with no start, no end and an empty timex,
//! and the query gives no temporal filter and leaves the whole phrase in
//! its free text, as for any phrase the grammar refuses. No shorter
//! reading inside it (`after today`, the moved day, the point itself)
//! stands in for it. Reference date 2026-07-14.

use turbo_analysis::ViewId;
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

const ENGLISH_AND_SPANISH: &[&str] = &[
    "less than 1 day after christmas",
    "less than one day after christmas",
    "less than a day after christmas",
    "LESS THAN 1 DAY AFTER CHRISTMAS",
    "less than 1 day after christmas 2027",
    "less than 1 day before christmas",
    "less than 1 day after today",
    "less than 1 day after tomorrow",
    "less than 1 day before today",
    "less than 1 business day after monday",
    "less than 1 business day before tuesday",
    "menos de 1 día después de navidad",
    "menos de un día después de navidad",
    "menos de 1 día antes de navidad",
];

const DUTCH: &[&str] =
    &["minder dan 1 dag na kerstmis", "minder dan 1 dag na 25 december", "minder dan 1 dag voor kerstmis"];

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each temporal filter of `query` as its surface, comparison and bounds,
/// with the free text left over.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|f| {
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
            (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

/// The words of the phrase that every profile keeps as free text: the
/// unit and the point, which a filter cut from inside the phrase would take.
fn kept_words(query: &str) -> Vec<String> {
    let lower = query.to_lowercase();
    let words: Vec<&str> = lower.split(' ').collect();
    let unit = words.iter().position(|w| matches!(*w, "day" | "día" | "dag")).unwrap();
    vec![words[unit].to_owned(), words[words.len() - 1].to_owned()]
}

#[test]
fn an_empty_window_gives_no_filter_and_leaves_the_phrase_free_in_the_query() {
    let mut failures = Vec::new();
    for (languages, queries) in [(&["en", "es"][..], ENGLISH_AND_SPANISH), (&["nl"][..], DUTCH)] {
        for &language in languages {
            let analyzer = analyzer(language);
            for &query in queries {
                let (filters, free) = rows(&analyzer, query);
                let free = free.to_lowercase();
                if !filters.is_empty() || kept_words(query).iter().any(|w| !free.split(' ').any(|f| f == w)) {
                    failures.push(format!("{language} {query:?}: {filters:?}, free {free:?}"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn an_empty_window_is_refused_as_a_whole_in_the_document() {
    let reference = DateTime::parse("2026-07-14T00:00");
    let mut failures = Vec::new();
    for (annotator, queries) in [
        (TimeAnnotator::english(), &ENGLISH_AND_SPANISH[..11]),
        (TimeAnnotator::spanish(), &ENGLISH_AND_SPANISH[11..]),
        (TimeAnnotator::dutch(), DUTCH),
    ] {
        for &text in queries {
            let times = annotator.find(text, ViewId::SOURCE, reference);
            let got: Vec<_> = times
                .spans
                .iter()
                .map(|(i, s)| {
                    let m = times.get(i);
                    (&text[s.range()], m.start, m.end, m.timex)
                })
                .collect();
            if got != [(text, None, None, "")] {
                failures.push(format!("{text:?}: {got:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A window with a day in it, `more than`, the window up to now, and a
/// comma that parts the head from the point keep their readings.
#[test]
fn the_neighbouring_forms_keep_their_readings() {
    use QueryComparisonOp::{Gte, Lt, Range};
    let day = |s: &str| Some(local(s));
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, want) in [
            (
                "less than 2 days after christmas",
                vec![("less than 2 days after christmas", Range, day("2026-12-26T00:00"), day("2026-12-27T00:00"))],
            ),
            (
                "less than 1 business day after friday",
                vec![(
                    "less than 1 business day after friday",
                    Range,
                    day("2026-07-18T00:00"),
                    day("2026-07-20T00:00"),
                )],
            ),
            (
                "more than 1 day after christmas",
                vec![("more than 1 day after christmas", Gte, day("2026-12-27T00:00"), None)],
            ),
            (
                "less than 1 day ago",
                vec![("less than 1 day ago", Range, day("2026-07-14T00:00"), day("2026-07-15T00:00"))],
            ),
            (
                "less than 1 day, after christmas",
                vec![("less than 1 day", Lt, None, None), ("after christmas", Gte, day("2026-12-26T00:00"), None)],
            ),
        ] {
            let got = rows(&analyzer, query).0;
            let want: Vec<_> = want.into_iter().map(|(s, op, a, b)| (s.to_owned(), op, a, b)).collect();
            assert_eq!(got, want, "{language} {query:?}");
        }
    }
}
