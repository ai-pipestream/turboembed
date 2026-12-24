//! A quarter and a month written with digits read the same span and the
//! same bounds in a document as in a query. Spanish reads `Q3` as it
//! reads `T3`, a quarter with its year after it (`T3 2026`, `T3 de
//! 2026`), and a year and month (`2026-07`, #4748). A dash glued after a
//! year opens the dashed form, so `=2026-Q3` is the quarter in every
//! language, not the year up to an open quarter, and Dutch reads
//! `2026-Q3` and `Q3-2026` as the quarter too. A quarter with no year
//! (`Q3`, `T3`, `K3`) is the one in the reference's year, and a year
//! before it, spaced or glued (`2026 T3`, `2026T3`), names its year. A
//! bare `T3` is a quarter only in Spanish: in English and Dutch it is
//! free text on both paths (a terminal, a line, a model), also when a
//! year on another line opens the query's window.
//! Reference: 2026-07-14.

use turbo_analysis::ViewId;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, StructuredFilterPayload};

const Q3: (i64, i64) = (1_782_864_000, 1_790_812_800);
const JULY: (i64, i64) = (1_782_864_000, 1_785_542_400);

fn document(lang: &str) -> TimeAnnotator {
    match lang {
        "es" => TimeAnnotator::spanish(),
        "nl" => TimeAnnotator::dutch(),
        _ => TimeAnnotator::english(),
    }
}

type Mention<'a> = (&'a str, Option<i64>, Option<i64>);
type Filter = (String, Option<i64>, Option<i64>);

/// The mentions a document reads in `text` and the temporal filters its
/// query reads, each as its surface and its bounds.
fn read<'a>(lang: &str, text: &'a str, query: &OnePassQueryAnalyzer) -> (Vec<Mention<'a>>, Vec<Filter>) {
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let times = document(lang).find(text, ViewId::SOURCE, Some(reference));
    let doc = times.spans.iter().map(|(i, span)| (&text[span.range()], times.get(i).start, times.get(i).end)).collect();
    let plan = query.analyze(text).unwrap();
    let filters = plan
        .filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                Some((f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
            }
            _ => None,
        })
        .collect();
    (doc, filters)
}

fn query(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Every row must read one mention with `surface` and the bounds
/// `(start, end)` on both paths; every miss is listed.
fn check(lang: &str, rows: &[(&str, &str, (i64, i64))]) {
    let query = query(lang);
    let mut misses = Vec::new();
    for &(text, surface, (start, end)) in rows {
        let (doc, filters) = read(lang, text, &query);
        let want = vec![(surface, Some(start), Some(end))];
        let filters: Vec<_> = filters.iter().map(|(s, a, b)| (s.as_str(), *a, *b)).collect();
        if doc != want || filters != want {
            misses.push(format!("{lang} {text:?}: document {doc:?}, query {filters:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// Every row must read no time on either path; every miss is listed.
fn free_text(lang: &str, rows: &[&str]) {
    let query = query(lang);
    let mut misses = Vec::new();
    for &text in rows {
        let (doc, filters) = read(lang, text, &query);
        if !doc.is_empty() || !filters.is_empty() {
            misses.push(format!("{lang} {text:?}: document {doc:?}, query {filters:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn spanish_reads_a_written_quarter_and_month_as_its_query_does() {
    check(
        "es",
        &[
            ("2026-T3", "2026-T3", Q3),
            ("T3 2026", "T3 2026", Q3),
            ("T3 de 2026", "T3 de 2026", Q3),
            ("T3-2026", "T3-2026", Q3),
            ("2026-Q3", "2026-Q3", Q3),
            ("Q3 2026", "Q3 2026", Q3),
            ("Q3 de 2026", "Q3 de 2026", Q3),
            ("Q3-2026", "Q3-2026", Q3),
            ("ventas T3 2026", "T3 2026", Q3),
            ("2026-07", "2026-07", JULY),
            ("2026/07", "2026/07", JULY),
        ],
    );
}

#[test]
fn an_equals_sign_before_a_dashed_quarter_reads_the_quarter() {
    for lang in ["en", "es", "nl"] {
        check(lang, &[("=2026-Q3", "2026-Q3", Q3), ("= 2026-Q3", "2026-Q3", Q3), ("=2026-07", "2026-07", JULY)]);
    }
}

#[test]
fn dutch_reads_a_dashed_quarter_as_the_quarter() {
    check("nl", &[("2026-Q3", "2026-Q3", Q3), ("Q3-2026", "Q3-2026", Q3), ("2026-K3", "2026-K3", Q3)]);
}

#[test]
fn a_bare_quarter_and_a_year_before_it_read_alike() {
    check("en", &[("Q3", "Q3", Q3), ("q3", "q3", Q3), ("2026 Q3", "2026 Q3", Q3), ("2026Q3", "2026Q3", Q3)]);
    check(
        "es",
        &[
            ("Q3", "Q3", Q3),
            ("T3", "T3", Q3),
            ("t3", "t3", Q3),
            ("2026 T3", "2026 T3", Q3),
            ("2026 Q3", "2026 Q3", Q3),
            ("2026T3", "2026T3", Q3),
            ("2026Q3", "2026Q3", Q3),
        ],
    );
    check(
        "nl",
        &[
            ("Q3", "Q3", Q3),
            ("K3", "K3", Q3),
            ("2026 K3", "2026 K3", Q3),
            ("2026 Q3", "2026 Q3", Q3),
            ("2026K3", "2026K3", Q3),
        ],
    );
}

#[test]
fn a_bare_t_quarter_is_free_text_outside_spanish() {
    let rows = ["T3", "t2", "(T3)", "T1 terminal parking", "nvidia T4 gpu", "the T3 line is closed"];
    free_text("en", &rows);
    free_text("nl", &rows);
    // A year on another line reads as the year alone on both paths.
    for lang in ["en", "nl"] {
        let year = (1_767_225_600, 1_798_761_600);
        check(
            lang,
            &[
                ("2026\n\nT3", "2026", year),
                ("T3\n\n2026", "2026", year),
                ("2026\nT3", "2026", year),
                ("T3\r\n2026", "2026", year),
                (">= T3\n2026", "2026", year),
                ("> T3\n2026", "2026", year),
            ],
        );
    }
}
