//! An ordinal for the second after an indefinite article is the unit
//! word, never the 2nd of a month: `a second` already refuses its day,
//! and the same holds for the numeric spelling `a 2nd`, for Spanish
//! `un segundo`, and when one adjective stands between the article and
//! the word (`a full second`, `un solo segundo`), spaced or glued to it
//! by a dash (`an-second`, `un-segundo`, `un-solo-segundo`). Other
//! ordinals after an article (`a 4th of july`, `un primero de agosto`),
//! a definite article (`the 2nd`, `el segundo`), and the word `day` or
//! `dia` after the ordinal still name their day, as in
//! `unit_words_not_days.rs`.

use turbo_query::{
    Date, DateTime, FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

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
            // Every ordinal ending of 2 refuses its day, as `2nd` does,
            // so the misspellings `2th` and `2st` refuse bare as well.
            ("a 2th of august", vec![("august", Range, at("2026-08-01T00:00"), at("2026-09-01T00:00"))], "2th"),
            ("a 2st of august", vec![("august", Range, at("2026-08-01T00:00"), at("2026-09-01T00:00"))], "2st"),
            ("a 2rd of august", vec![("august", Range, at("2026-08-01T00:00"), at("2026-09-01T00:00"))], "2rd"),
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
            // Misspelled endings size a second as `2nd` does: the
            // grammar refuses any ordinal ending on the digits 2, so
            // the article must reach it with the adjective too.
            no_day("a full 2th after 5pm", "full 2th"),
            no_day("a full 2st after 5pm", "full 2st"),
            no_day("a full 2rd after 5pm", "full 2rd"),
            no_day("a full 02th after 5pm", "full 02th"),
            ("a FULL 2TH AFTER 5PM", vec![("AFTER 5PM", Gt, tod("17:00:00"), None)], "FULL 2TH"),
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

/// Every spelling the grammar reads as the ordinal 2 pulls the article
/// and its sizing adjective into the window, as `2nd` and `2º` do, in
/// the original source spelling: a decomposed accent on the adjective
/// gives the same surfaces, bounds and free text as its composed twin.
#[test]
fn every_second_spelling_after_an_article_and_adjective_is_no_day() {
    let august = vec![("agosto", Range, at("2026-08-01T00:00"), at("2026-09-01T00:00"))];
    check(
        &["es"],
        &[
            ("un único segundo de agosto", august.clone(), "único segundo"),
            ("un u\u{301}nico segundo de agosto", august.clone(), "u\u{301}nico segundo"),
            (
                "UN U\u{301}NICO SEGUNDO DE AGOSTO",
                vec![("AGOSTO", Range, at("2026-08-01T00:00"), at("2026-09-01T00:00"))],
                "U\u{301}NICO SEGUNDO",
            ),
            ("un u\u{301}nico 2º de agosto", august.clone(), "u\u{301}nico 2º"),
            ("un solo 2.º de agosto", august.clone(), "solo 2 º"),
            ("un solo 2do de agosto", august.clone(), "solo 2do"),
            ("un solo 2o de agosto", august.clone(), "solo 2o"),
            ("un solo 02º de agosto", august, "solo 02º"),
            ("un 2.º de agosto", vec![("agosto", Range, at("2026-08-01T00:00"), at("2026-09-01T00:00"))], "2 º"),
            ("un 2do de agosto", vec![("agosto", Range, at("2026-08-01T00:00"), at("2026-09-01T00:00"))], "2do"),
            ("un 2o de agosto", vec![("agosto", Range, at("2026-08-01T00:00"), at("2026-09-01T00:00"))], "2o"),
        ],
    );
    check(
        &["en"],
        &[
            ("a full 02nd after 5pm", vec![("after 5pm", Gt, tod("17:00:00"), None)], "full 02nd"),
            ("a 02nd after 5pm", vec![("after 5pm", Gt, tod("17:00:00"), None)], "02nd"),
        ],
    );
}

/// The profile API reads the decomposed and zero-padded spellings as
/// the one-pass analyzer does, surface for surface.
#[test]
fn the_profile_agrees_on_the_wider_spellings() {
    type ProfileCase<'a> = (&'a str, &'a str, Vec<(&'a str, Option<i64>, Option<i64>)>, &'a str);
    let cases: [ProfileCase<'_>; 2] = [
        (
            "es",
            "un u\u{301}nico segundo de agosto",
            vec![("agosto", at("2026-08-01T00:00"), at("2026-09-01T00:00"))],
            "u\u{301}nico segundo",
        ),
        ("en", "a full 02nd after 5pm", vec![("after 5pm", tod("17:00:00"), None)], "full 02nd"),
    ];
    for (language, query, want, free) in cases {
        let date = Date::new(2026, 7, 14).unwrap();
        let one_pass = rows(&analyzer(language), query);
        let profile =
            QueryAnalysisProfile::builder().with_default_language(language).with_reference_date(date).build().unwrap();
        let analysis = profile.analyze(query).unwrap();
        let profile_rows: Vec<_> = analysis
            .filters
            .iter()
            .map(|f| {
                let FilterKind::Temporal(t) = &f.kind else { panic!("{query}: {f:?}") };
                (f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds)
            })
            .collect();
        let one_pass_rows: Vec<_> = one_pass.0.iter().map(|r| (r.0.clone(), r.2, r.3)).collect();
        let want: Vec<(String, Option<i64>, Option<i64>)> =
            want.iter().map(|&(s, a, b)| (s.to_owned(), a, b)).collect();
        assert_eq!((&profile_rows, analysis.free_text.as_str()), (&want, free), "{query} profile");
        assert_eq!((one_pass_rows, one_pass.1.as_str()), (want, free), "{query} one pass");
    }
}

/// Only the digits 2 with an ordinal ending refuse after an article
/// and its adjective: a longer ordinal keeps its day, so does the
/// zero-padded `002nd` (whose raw spelling the grammar accepts), a
/// definite article keeps its day, and a trailing word that is no
/// ordinal ending (`2pm`, `2abc`) never pulls the article.
#[test]
fn only_the_second_with_an_ordinal_ending_refuses_with_an_adjective() {
    check(
        &["en"],
        &[
            ("a full 21st after 5pm", vec![("21st after 5pm", Gt, at("2026-07-21T17:00"), None)], "full"),
            ("a full 22nd after 5pm", vec![("22nd after 5pm", Gt, at("2026-07-22T17:00"), None)], "full"),
            ("a full 002nd after 5pm", vec![("002nd after 5pm", Gt, at("2026-08-02T17:00"), None)], "full"),
            ("the 2th after 5pm", vec![("the 2th after 5pm", Gt, at("2026-08-02T17:00"), None)], ""),
            (
                "a full 2pm after 5pm",
                vec![("2pm", Range, tod("14:00:00"), tod("15:00:00")), ("after 5pm", Gt, tod("17:00:00"), None)],
                "full",
            ),
            ("a full 2abc after 5pm", vec![("after 5pm", Gt, tod("17:00:00"), None)], "full 2abc"),
        ],
    );
    // A `th` ending is no Spanish ordinal, so the misspelling names
    // no day in Spanish either; the month stands alone, as in English.
    check(
        &["es"],
        &[(
            "un solo 2th de agosto",
            vec![("agosto", Range, at("2026-08-01T00:00"), at("2026-09-01T00:00"))],
            "solo 2th",
        )],
    );
}

/// A dash-glued `an` is the article, as glued `a` is: `an-2nd` and
/// `an-second` refuse the day as `an 2nd` and `a-2nd` do.
#[test]
fn a_glued_an_before_a_second_is_no_day() {
    check(
        &["en"],
        &[
            ("an-2nd after 5pm", vec![("after 5pm", Gt, tod("17:00:00"), None)], "2nd"),
            // The spelled word is the unit, moved by one second as `a-second` is (#4059).
            ("an-second after 5pm", vec![("an-second after 5pm", Range, tod("17:00:01"), tod("17:00:02"))], ""),
            ("an 2nd after 5pm", vec![("after 5pm", Gt, tod("17:00:00"), None)], "2nd"),
            ("a-2nd after 5pm", vec![("after 5pm", Gt, tod("17:00:00"), None)], "2nd"),
        ],
    );
}

/// A longer spelled ordinal keeps its day after an article, with or
/// without a sizing adjective, as do the definite article and the
/// word for the day after the ordinal.
#[test]
fn longer_spelled_ordinals_keep_their_day() {
    let aug22 = vec![("twenty-second of august", Range, at("2026-08-22T00:00"), at("2026-08-23T00:00"))];
    check(
        &["en"],
        &[
            ("a twenty-second of august", aug22.clone(), ""),
            ("a full twenty-second of august", aug22, "full"),
            (
                "the second of august",
                vec![("the second of august", Range, at("2026-08-02T00:00"), at("2026-08-03T00:00"))],
                "",
            ),
            (
                "a second day of august",
                vec![("second day of august", Range, at("2026-08-02T00:00"), at("2026-08-03T00:00"))],
                "",
            ),
        ],
    );
}

/// A dash glues the Spanish article to the second as it glues the
/// English one: `un-2º`, `un-segundo`, and the adjective form
/// `un-solo-segundo` refuse the day as their spaced forms do. The
/// definite article and a longer ordinal keep theirs, dash or no dash.
#[test]
fn a_glued_un_before_a_second_is_no_day() {
    let august = vec![("agosto", Range, at("2026-08-01T00:00"), at("2026-09-01T00:00"))];
    check(
        &["es"],
        &[
            ("un-2º de agosto", august.clone(), "2º"),
            ("un-segundo de agosto", august.clone(), "segundo"),
            ("un-solo-segundo de agosto", august.clone(), "solo segundo"),
            ("un-2.º de agosto", august, "2 º"),
        ],
    );
    let day = |q: &'static str, surface: &'static str, from: &'static str, to: &'static str| {
        (q, vec![(surface, Range, at(from), at(to))], "")
    };
    check(
        &["es"],
        &[
            day("el-2º de agosto", "2º de agosto", "2026-08-02T00:00", "2026-08-03T00:00"),
            day("el-segundo de agosto", "segundo de agosto", "2026-08-02T00:00", "2026-08-03T00:00"),
            day("el-22º de agosto", "22º de agosto", "2026-08-22T00:00", "2026-08-23T00:00"),
            day("un-primero de agosto", "un-primero de agosto", "2026-08-01T00:00", "2026-08-02T00:00"),
        ],
    );
}

/// An ordinal that opens a day range is a day, never a length: a
/// joiner and a second ordinal follow it, in digits or spelled, with
/// the month before the second day or after it. The range the two
/// days open stands whole, as it does on main and as the definite and
/// longer-ordinal neighbours already read.
#[test]
fn a_second_that_opens_a_day_range_keeps_its_day() {
    let aug25 = (at("2026-08-02T00:00"), at("2026-08-06T00:00"));
    check(
        &["en"],
        &[
            ("a 2nd-5th of august trip", vec![("2nd-5th of august", Range, aug25.0, aug25.1)], "trip"),
            ("a 2nd to 5th august 2026 rental", vec![("2nd to 5th august 2026", Range, aug25.0, aug25.1)], "rental"),
            (
                "a 2nd - 4th september booking",
                vec![("2nd - 4th september", Range, at("2026-09-02T00:00"), at("2026-09-05T00:00"))],
                "booking",
            ),
            ("a 2nd through 5th of august stay", vec![("2nd through 5th of august", Range, aug25.0, aug25.1)], "stay"),
            ("a full 2nd-5th of august", vec![("2nd-5th of august", Range, aug25.0, aug25.1)], "full"),
            ("a 2nd to august 5th trip", vec![("2nd to august 5th", Range, aug25.0, aug25.1)], "trip"),
            ("a 2nd to fifth of august trip", vec![("2nd to fifth of august", Range, aug25.0, aug25.1)], "trip"),
            ("a 3rd-5th of august trip", vec![("3rd-5th of august", Range, at("2026-08-03T00:00"), aug25.1)], "trip"),
            ("the 2nd-5th of august", vec![("the 2nd-5th of august", Range, aug25.0, aug25.1)], ""),
            // No range follows these, so the refusal stands.
            ("a 2nd of august", vec![("august", Range, at("2026-08-01T00:00"), at("2026-09-01T00:00"))], "2nd"),
            ("a second of august", vec![("august", Range, at("2026-08-01T00:00"), at("2026-09-01T00:00"))], "second"),
        ],
    );
    check(
        &["es"],
        &[
            ("un 2º-5º de agosto", vec![("2º-5º de agosto", Range, aug25.0, aug25.1)], ""),
            ("un segundo a quinto de agosto", vec![("segundo a quinto de agosto", Range, aug25.0, aug25.1)], ""),
            ("un 3º-5º de agosto", vec![("3º-5º de agosto", Range, at("2026-08-03T00:00"), aug25.1)], ""),
            ("un 2º a 5º de agosto", vec![("2º a 5º de agosto", Range, aug25.0, aug25.1)], ""),
            ("un 2º de agosto", vec![("agosto", Range, at("2026-08-01T00:00"), at("2026-09-01T00:00"))], "2º"),
        ],
    );
    // The profile API agrees on a range in each language.
    for (language, query, surface) in [
        ("en", "a 2nd-5th of august trip", "2nd-5th of august"),
        ("es", "un segundo a quinto de agosto", "segundo a quinto de agosto"),
    ] {
        let profile = QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let analysis = profile.analyze(query).unwrap();
        let rows: Vec<_> = analysis
            .temporal_filters()
            .map(|(f, t)| (f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
            .collect();
        assert_eq!(rows, [(surface.to_owned(), aug25.0, aug25.1)], "{language} {query} profile");
    }
}

/// The second day of an opened range may carry its own article or
/// stand as a plain number beside its month, and the first day may
/// carry its own month: the range keeps its first day and its year,
/// as the definite neighbour already reads. A joiner with no second
/// day after it still names no day.
#[test]
fn every_second_endpoint_shape_keeps_the_opened_range_whole() {
    let aug25 = (at("2026-08-02T00:00"), at("2026-08-06T00:00"));
    check(
        &["en"],
        &[
            ("a 2nd to the 5th of august trip", vec![("2nd to the 5th of august", Range, aug25.0, aug25.1)], "trip"),
            (
                "a 2nd through the 5th of august trip",
                vec![("2nd through the 5th of august", Range, aug25.0, aug25.1)],
                "trip",
            ),
            ("a 2nd to august 5 trip", vec![("2nd to august 5", Range, aug25.0, aug25.1)], "trip"),
            ("a 2nd-5 august trip", vec![("2nd-5 august", Range, aug25.0, aug25.1)], "trip"),
            ("a 2nd to 5 of august trip", vec![("2nd to 5 of august", Range, aug25.0, aug25.1)], "trip"),
            (
                "a 2nd to 10 june 2026 visit",
                vec![("2nd to 10 june 2026", Range, at("2026-06-02T00:00"), at("2026-06-11T00:00"))],
                "visit",
            ),
            (
                "a 2nd august to 5th september 2026 trip",
                vec![("2nd august to 5th september 2026", Range, at("2026-08-02T00:00"), at("2026-09-06T00:00"))],
                "trip",
            ),
            (
                "a 2nd may to second june stay",
                vec![("2nd may to second june", Range, at("2026-05-02T00:00"), at("2026-06-03T00:00"))],
                "stay",
            ),
            ("a 2nd march to the capitol", vec![], "2nd march capitol"),
            (
                "a 2nd august to remember",
                vec![("august", Range, at("2026-08-01T00:00"), at("2026-09-01T00:00"))],
                "2nd remember",
            ),
        ],
    );
    check(
        &["es"],
        &[
            ("un segundo a 5 de agosto", vec![("segundo a 5 de agosto", Range, aug25.0, aug25.1)], ""),
            ("un segundo al 5 de agosto", vec![("segundo al 5 de agosto", Range, aug25.0, aug25.1)], ""),
            ("un 2º hasta el 5º de agosto", vec![("2º hasta el 5º de agosto", Range, aug25.0, aug25.1)], ""),
            (
                "un 2º de agosto al 5º de septiembre",
                vec![("2º de agosto al 5º de septiembre", Range, at("2026-08-02T00:00"), at("2026-09-06T00:00"))],
                "",
            ),
            ("un 2º al 5 de agosto", vec![("2º al 5 de agosto", Range, aug25.0, aug25.1)], ""),
        ],
    );
    // The profile API agrees on a cardinal-ended range in each language.
    for (language, query, surface) in [
        ("en", "a 2nd to august 5 trip", "2nd to august 5"),
        ("es", "un segundo a 5 de agosto", "segundo a 5 de agosto"),
    ] {
        let profile = QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let analysis = profile.analyze(query).unwrap();
        let rows: Vec<_> = analysis
            .temporal_filters()
            .map(|(f, t)| (f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
            .collect();
        assert_eq!(rows, [(surface.to_owned(), aug25.0, aug25.1)], "{language} {query} profile");
    }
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
