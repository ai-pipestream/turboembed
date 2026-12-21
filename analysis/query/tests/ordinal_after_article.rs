//! An ordinal for the second after an indefinite article is the unit
//! word, never the 2nd of a month: `a second` already refuses its day,
//! and the same holds for the numeric spelling `a 2nd`, for Spanish
//! `un segundo`, and when one adjective stands between the article and
//! the word (`a full second`, `un solo segundo`). Other ordinals after
//! an article (`a 4th of july`, `un primero de agosto`), a definite
//! article (`the 2nd`, `el segundo`), and the word `day` or `dia` after
//! the ordinal still name their day, as in `unit_words_not_days.rs`.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Eq, Gt, Lt, Range};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn at(s: &str) -> Option<i64> {
    Some(local(s))
}

fn tod(s: &str) -> Option<i64> {
    Some(local(&format!("1970-01-01T{s}")))
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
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

type Want = (&'static str, Vec<(&'static str, QueryComparisonOp, Option<i64>, Option<i64>)>, &'static str);

fn check(languages: &[&str], wants: &[Want]) {
    let mut failures = Vec::new();
    for language in languages {
        let analyzer = analyzer(language);
        for (query, filters, free) in wants {
            let want: (Vec<Row>, String) =
                (filters.iter().map(|&(s, op, a, b)| (s.to_owned(), op, a, b)).collect(), free.to_string());
            let got = rows(&analyzer, query);
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_numeric_second_after_an_article_is_no_day() {
    check(
        &["en", "es"],
        &[
            ("a 2nd after 5pm", vec![("after 5pm", Gt, tod("17:00:00"), None)], "2nd"),
            ("a 2nd before 5pm", vec![("before 5pm", Lt, None, tod("17:00:00"))], "2nd"),
            ("A 2nd after 5pm", vec![("after 5pm", Gt, tod("17:00:00"), None)], "2nd"),
            ("a-2nd after 5pm", vec![("after 5pm", Gt, tod("17:00:00"), None)], "2nd"),
            ("a\n2nd after 5pm", vec![("after 5pm", Gt, tod("17:00:00"), None)], "2nd"),
        ],
    );
    check(
        &["en"],
        &[
            ("an 2nd after 5pm", vec![("after 5pm", Gt, tod("17:00:00"), None)], "2nd"),
            ("a 2nd of august", vec![("august", Range, at("2026-08-01T00:00"), at("2026-09-01T00:00"))], "2nd"),
        ],
    );
}

#[test]
fn a_numeric_ordinal_keeps_its_day_without_the_indefinite_article() {
    let aug2 = (at("2026-08-02T00:00"), at("2026-08-03T00:00"));
    check(
        &["en", "es"],
        &[
            ("the 2nd after 5pm", vec![("the 2nd after 5pm", Gt, at("2026-08-02T17:00"), None)], ""),
            ("2nd after 5pm", vec![("2nd after 5pm", Gt, at("2026-08-02T17:00"), None)], ""),
            ("a\n\n2nd after 5pm", vec![("2nd after 5pm", Gt, at("2026-08-02T17:00"), None)], ""),
            ("a 2nd day of august", vec![("2nd day of august", Range, aug2.0, aug2.1)], ""),
            ("a 1st of august", vec![("1st of august", Range, at("2026-08-01T00:00"), at("2026-08-02T00:00"))], ""),
            ("a 4th of july", vec![("4th of july", Range, at("2027-07-04T00:00"), at("2027-07-05T00:00"))], ""),
            ("a 22nd of august", vec![("22nd of august", Range, at("2026-08-22T00:00"), at("2026-08-23T00:00"))], ""),
        ],
    );
}

#[test]
fn an_adjective_between_the_article_and_second_is_still_no_day() {
    let no_day = |q: &'static str, free: &'static str| (q, vec![("after 5pm", Gt, tod("17:00:00"), None)], free);
    check(
        &["en", "es"],
        &[
            no_day("a full second after 5pm", "full second"),
            no_day("a whole second after 5pm", "whole second"),
            no_day("a single second after 5pm", "single second"),
            no_day("a brief second after 5pm", "brief second"),
            no_day("a quick second after 5pm", "quick second"),
            no_day("a mere second after 5pm", "mere second"),
            no_day("a full 2nd after 5pm", "full 2nd"),
            ("a full second before 5pm", vec![("before 5pm", Lt, None, tod("17:00:00"))], "full second"),
        ],
    );
    check(&["en"], &[no_day("an entire second after 5pm", "entire second")]);
    // The word `day` after the ordinal still names the day.
    check(
        &["en", "es"],
        &[(
            "a full second day of august",
            vec![("second day of august", Range, at("2026-08-02T00:00"), at("2026-08-03T00:00"))],
            "full",
        )],
    );
}

#[test]
fn a_spanish_second_after_un_is_no_day() {
    let august = vec![("agosto", Range, at("2026-08-01T00:00"), at("2026-09-01T00:00"))];
    check(
        &["es"],
        &[
            // `un segundo` itself reads as the length of one second.
            (
                "un segundo de agosto",
                vec![("un segundo", Eq, None, None), ("agosto", Range, at("2026-08-01T00:00"), at("2026-09-01T00:00"))],
                "",
            ),
            ("un 2º de agosto", august.clone(), "2º"),
            ("un solo segundo de agosto", august.clone(), "solo segundo"),
            ("un único segundo de agosto", august.clone(), "único segundo"),
            ("una segunda de agosto", august, "segunda"),
        ],
    );
}

#[test]
fn a_spanish_ordinal_keeps_its_day_as_its_siblings_do() {
    let day = |q: &'static str, surface: &'static str, from: &'static str, to: &'static str| {
        (q, vec![(surface, Range, at(from), at(to))], "")
    };
    check(
        &["es"],
        &[
            day("el segundo de agosto", "segundo de agosto", "2026-08-02T00:00", "2026-08-03T00:00"),
            day("el 2º de agosto", "2º de agosto", "2026-08-02T00:00", "2026-08-03T00:00"),
            day("un segundo día de agosto", "segundo día de agosto", "2026-08-02T00:00", "2026-08-03T00:00"),
            day("un primero de agosto", "primero de agosto", "2026-08-01T00:00", "2026-08-02T00:00"),
            day("un cuarto de agosto", "cuarto de agosto", "2026-08-04T00:00", "2026-08-05T00:00"),
            day("un tercer día de agosto", "tercer día de agosto", "2026-08-03T00:00", "2026-08-04T00:00"),
        ],
    );
}

/// Dutch `tweede` is no unit word (`seconde` is), so it keeps its day,
/// and the unit word itself reads as a length of one second.
#[test]
fn dutch_neighbours_keep_their_readings() {
    check(
        &["nl"],
        &[
            (
                "de tweede augustus",
                vec![("tweede augustus", Range, at("2026-08-02T00:00"), at("2026-08-03T00:00"))],
                "",
            ),
            ("een seconde na 17:00", vec![("een seconde na 17:00", Range, tod("17:00:01"), tod("17:00:02"))], ""),
        ],
    );
}
