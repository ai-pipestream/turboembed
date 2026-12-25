//! A comparison head that the four-token reach of a query time window
//! cuts off before a spelled length (#4558). In a window that holds a
//! move word the grammar sees the whole head, so `up to a couple of
//! hours after today to Friday` keeps its cap and the range, as `up to
//! 2 hours after today to Friday` does, on both query APIs. With only
//! the end of the head (`to a couple of hours`) the move read bare and
//! the head was left in the free text. Expected values of the capped
//! rows probed on `origin/main`.

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);
type ProfileRow = (String, Option<i64>, Option<i64>);
type Reading = ((Vec<Row>, String), (Vec<ProfileRow>, String));

fn at(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// The one-pass rows and the profile's rows of `query`, each with its
/// free text, read on 2026-07-14.
fn read(language: &str, query: &str) -> Reading {
    let today = Date::new(2026, 7, 14).unwrap();
    let analyzer =
        OnePassQueryAnalyzer::builder().with_default_language(language).with_reference_date(today).build().unwrap();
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
    let profile =
        QueryAnalysisProfile::builder().with_default_language(language).with_reference_date(today).build().unwrap();
    let result = profile.analyze(query).unwrap();
    let profile_rows = result
        .temporal_filters()
        .map(|(f, t)| (f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
        .collect();
    ((rows, plan.free_text), (profile_rows, result.free_text))
}

const TODAY: &str = "2026-07-14T00:00:00";
const FRIDAY_END: &str = "2026-07-18T00:00:00";

/// An upper head of two or three words before `a couple of hours`, and
/// the Spanish `por lo menos` before `dos y media horas`, keep the
/// length and the range from the anchor day, as on main.
#[test]
fn a_cut_cap_keeps_the_length_and_the_range() {
    use QueryComparisonOp::{Gte, Lt, Lte, Range};
    let week = Some(at(FRIDAY_END));
    let day = Some(at(TODAY));
    let mut failures = Vec::new();
    for (language, query, cap, op, days, profile_days) in [
        (
            "en",
            "up to a couple of hours after today to Friday",
            "up to a couple of hours",
            Lte,
            ("after today to Friday", Gte, week, None),
            "today to Friday",
        ),
        (
            "en",
            "at most a couple of hours before today to Friday",
            "at most a couple of hours",
            Lte,
            ("before today to Friday", Lt, None, day),
            "today to Friday",
        ),
        (
            "en",
            "a maximum of a couple of hours after today to Friday",
            "a maximum of a couple of hours",
            Lte,
            ("after today to Friday", Gte, week, None),
            "today to Friday",
        ),
        (
            "es",
            "por lo menos dos y media horas después de hoy hasta el viernes",
            "por lo menos dos y media horas",
            Gte,
            ("después de hoy hasta el viernes", Range, day, week),
            "después de hoy hasta el viernes",
        ),
    ] {
        let want: Reading = (
            (vec![(cap.to_owned(), op, None, None), (days.0.to_owned(), days.1, days.2, days.3)], String::new()),
            (vec![(cap.to_owned(), None, None), (profile_days.to_owned(), day, week)], String::new()),
        );
        let got = read(language, query);
        if got != want {
            failures.push(format!("{language} {query:?}:\n   got {got:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A spelled length under a cut head reads as the same length in
/// figures does: the cap and the range, a move the head bounds
/// (`at least a couple of hours after today`), or a length beside
/// its point, with nothing left in the free text.
#[test]
fn a_spelled_length_under_a_cut_head_reads_as_its_figure_twin() {
    let mut failures = Vec::new();
    for (language, query, spelled, figure) in [
        ("en", "up to a couple of hours after today", "a couple of", "2"),
        ("en", "at most a couple of days before today", "a couple of", "2"),
        ("en", "at least a couple of hours after today to Friday", "a couple of", "2"),
        ("en", "a minimum of a couple of hours before today to Friday", "a couple of", "2"),
        ("en", "no more than a couple of hours after today to Friday", "a couple of", "2"),
        ("en", "a minimum of a few hours after today", "a few", "3"),
        ("es", "un mínimo de dos y media horas antes de hoy", "dos y media", "2,5"),
        ("es", "por lo menos dos y media semanas después de hoy hasta el viernes", "dos y media", "2,5"),
        // A head broken by a line or written with a hyphen is the
        // grammar's to read, so these too read as their figure twins:
        // a plain length before the range, and a move under `maximum of`.
        ("en", "up\nto a couple of hours after today to Friday", "a couple of", "2"),
        ("en", "up to\na couple of hours before today to Friday", "a couple of", "2"),
        ("en", "up-to a couple of hours after today to Friday", "a couple of", "2"),
        ("en", "a\nmaximum of a couple of hours after today to Friday", "a couple of", "2"),
    ] {
        let ((rows, free), (profile, profile_free)) = read(language, query);
        let as_figure: Reading = (
            (rows.into_iter().map(|(s, op, a, b)| (s.replace(spelled, figure), op, a, b)).collect(), free),
            (profile.into_iter().map(|(s, a, b)| (s.replace(spelled, figure), a, b)).collect(), profile_free),
        );
        let twin = read(language, &query.replace(spelled, figure));
        // Only a head on one line leaves nothing in the free text.
        let whole = !query.contains(['\n', '-']);
        if as_figure != twin || whole && !as_figure.0.1.is_empty() {
            failures.push(format!("{language} {query:?}:\n   got  {as_figure:?}\n   twin {twin:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The head joins the window only as the words of a comparison, and
/// only in a window that holds a move word: a comma inside it leaves
/// the bare move, and a `from` window keeps the reading it has, with
/// the head on the length and out of the profile's surface.
#[test]
fn a_broken_head_and_a_range_window_keep_their_readings() {
    let surfaces = |reading: &Reading| -> (Vec<String>, Vec<String>) {
        (reading.0.0.iter().map(|r| r.0.clone()).collect(), reading.1.0.iter().map(|r| r.0.clone()).collect())
    };
    let broken = read("en", "scaled up, to a couple of hours after today to Friday");
    assert_eq!(
        surfaces(&broken),
        (
            vec!["a couple of hours after today".to_owned(), "Friday".to_owned()],
            vec!["a couple of hours after today".to_owned(), "Friday".to_owned()]
        ),
        "{broken:?}"
    );
    let from = read("en", "up to a couple of hours from today to Friday");
    assert_eq!(
        surfaces(&from),
        (
            vec!["up to a couple of hours".to_owned(), "from today to Friday".to_owned()],
            vec!["a couple of hours".to_owned(), "from today to Friday".to_owned()]
        ),
        "{from:?}"
    );
}
