//! A Spanish day range before a cue whose object is a clock keeps the cut
//! (#4082): `de hoy a 9 días después de las 3` is the day `hoy`, the
//! duration `9 días` and the relation `después de las 3`, three filters
//! with no overlapping spans, never a moved-day range that shares the
//! relation's span. A whole-day move still binds the range when the cue's
//! object is a day (`de hoy a 9 días a partir de hoy`), and a window ending
//! in `horas` stays whole as before. The clock object can be bare
//! (`después de 15:30`, `después de 3:30 pm`) and the bare period can be
//! a year (`después de 2026`): neither anchors a moved day, so the cut
//! stays too.

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

fn day(s: &str) -> i64 {
    DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds()
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// A profile temporal filter: surface, span start and end, and the bounds.
type ProfileRow = (String, usize, usize, Option<i64>, Option<i64>);

/// Each temporal filter as (surface, comparison, start, end), after
/// checking that no two filter spans overlap, with the free text.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    for (i, a) in plan.filters.iter().enumerate() {
        for b in &plan.filters[i + 1..] {
            assert!(a.span.end <= b.span.start || b.span.end <= a.span.start, "{query}: {a:?} overlaps {b:?}");
        }
    }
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

fn moved(surface: &str, start: &str, end: &str) -> Row {
    (surface.to_owned(), QueryComparisonOp::Range, Some(day(start)), Some(day(end)))
}

fn eq(surface: &str) -> Row {
    (surface.to_owned(), QueryComparisonOp::Eq, None, None)
}

fn clock(surface: &str, op: QueryComparisonOp, seconds: i64) -> Row {
    let (start, end) = match op {
        QueryComparisonOp::Gt | QueryComparisonOp::Gte => (Some(seconds), None),
        _ => (None, Some(seconds)),
    };
    (surface.to_owned(), op, start, end)
}

/// A case runs in the es, en and nl default profiles, which all reach the
/// Spanish grammar path; the rows are the same and each profile pins its
/// own free text.
fn check(cases: &[(&str, Vec<Row>, &str, &str, &str)]) {
    for (language, free_at) in [("es", 2), ("en", 3), ("nl", 4)] {
        let analyzer = analyzer(language);
        let mut wrong = Vec::new();
        for case in cases {
            let (query, want, frees) = (case.0, &case.1, [&case.2, &case.3, &case.4]);
            let got = rows(&analyzer, query);
            if got != (want.clone(), frees[free_at - 2].to_string()) {
                wrong.push(format!(
                    "{language} {query:?}\n  got:  {got:?}\n  want: {want:?}, free {:?}",
                    frees[free_at - 2]
                ));
            }
        }
        assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
    }
}

/// The blocked family: a counted whole-day duration before a cue whose
/// object is a clock or a bare period splits into the day, the duration
/// and the relation, in both public profiles' Spanish path.
#[test]
fn clock_object_after_a_counted_duration_keeps_the_cut() {
    let hoy = || moved("hoy", "2026-07-14", "2026-07-15");
    let cases = [
        (
            "de hoy a 9 días después de las 3",
            vec![hoy(), eq("9 días"), clock("después de las 3", QueryComparisonOp::Gt, 3 * 3600)],
            "",
            "de",
            "a",
        ),
        (
            "desde hoy hasta 9 días después de las 3",
            vec![
                clock("desde hoy", QueryComparisonOp::Gte, day("2026-07-14")),
                ("hasta 9 días".to_owned(), QueryComparisonOp::Lt, None, None),
                clock("después de las 3", QueryComparisonOp::Gt, 3 * 3600),
            ],
            "",
            "",
            "",
        ),
        (
            "entre hoy y 9 días después de las 3",
            vec![hoy(), eq("9 días"), clock("después de las 3", QueryComparisonOp::Gt, 3 * 3600)],
            "",
            "entre y",
            "entre y",
        ),
        (
            "de mañana a 2 semanas después de las 15",
            vec![
                moved("mañana", "2026-07-15", "2026-07-16"),
                eq("2 semanas"),
                clock("después de las 15", QueryComparisonOp::Gt, 15 * 3600),
            ],
            "",
            "de",
            "a",
        ),
        // Written clocks and written counts read the same.
        (
            "desde hoy hasta 9 días después de las tres",
            vec![
                clock("desde hoy", QueryComparisonOp::Gte, day("2026-07-14")),
                ("hasta 9 días".to_owned(), QueryComparisonOp::Lt, None, None),
                clock("después de las tres", QueryComparisonOp::Gt, 3 * 3600),
            ],
            "",
            "",
            "",
        ),
        (
            "de hoy a nueve días después de las 3",
            vec![hoy(), eq("nueve días"), clock("después de las 3", QueryComparisonOp::Gt, 3 * 3600)],
            "",
            "de",
            "a",
        ),
        (
            "de hoy a un día después de las 3",
            vec![hoy(), eq("un día"), clock("después de las 3", QueryComparisonOp::Gt, 3 * 3600)],
            "",
            "de",
            "a",
        ),
        (
            "de hoy a 9 días antes de las 3",
            vec![hoy(), eq("9 días"), clock("antes de las 3", QueryComparisonOp::Lt, 3 * 3600)],
            "",
            "de",
            "a",
        ),
        // `a partir de` with a clock object keeps the cut as well.
        (
            "de hoy a 9 días a partir de las 3",
            vec![hoy(), eq("9 días"), clock("a partir de las 3", QueryComparisonOp::Gte, 3 * 3600)],
            "",
            "de",
            "a",
        ),
        (
            "entre hoy y 9 días a partir de las 3",
            vec![hoy(), eq("9 días"), clock("a partir de las 3", QueryComparisonOp::Gte, 3 * 3600)],
            "",
            "entre y",
            "entre y",
        ),
        // Noon and one o'clock take the article forms.
        (
            "de hoy a 9 días después del mediodía",
            vec![hoy(), eq("9 días"), clock("después del mediodía", QueryComparisonOp::Gt, 12 * 3600)],
            "",
            "de",
            "a",
        ),
        (
            "de hoy a 9 días después de la 1",
            vec![hoy(), eq("9 días"), clock("después de la 1", QueryComparisonOp::Gt, 3600)],
            "",
            "de",
            "a",
        ),
        // A bare month or a day period is no day anchor either.
        (
            "de hoy a 9 días después de julio",
            vec![hoy(), eq("9 días"), clock("después de julio", QueryComparisonOp::Gte, day("2026-08-01"))],
            "",
            "de",
            "a",
        ),
        (
            "de hoy a 9 días después de esta noche",
            vec![hoy(), eq("9 días"), clock("después de esta noche", QueryComparisonOp::Gte, day("2026-07-15"))],
            "",
            "de",
            "a",
        ),
        // Minutes and seconds never bind a day range, so they always cut.
        (
            "de hoy a 30 minutos después de las 3",
            vec![hoy(), eq("30 minutos"), clock("después de las 3", QueryComparisonOp::Gt, 3 * 3600)],
            "",
            "de",
            "a",
        ),
        (
            "de hoy a 90 segundos después de las 3",
            vec![hoy(), eq("90 segundos"), clock("después de las 3", QueryComparisonOp::Gt, 3 * 3600)],
            "",
            "de",
            "a",
        ),
    ];
    check(&cases);
}

/// The blocked family's bare forms: a counted whole-day duration before a
/// cue whose object is a bare clock (`15:30`, `3:30 pm`, `3 pm`) or a bare
/// year (`2026`) splits into the day, the duration and the relation, in
/// both public profiles' Spanish path. A day-number object stays a genuine
/// anchor only with its month (`del 10 de julio`, covered below).
#[test]
fn bare_clock_and_bare_year_objects_keep_the_cut() {
    let hoy = || moved("hoy", "2026-07-14", "2026-07-15");
    let cases = [
        (
            "de hoy a 9 días después de 15:30",
            vec![hoy(), eq("9 días"), clock("después de 15:30", QueryComparisonOp::Gt, 15 * 3600 + 30 * 60)],
            "",
            "de",
            "a",
        ),
        (
            "de hoy a 9 días después de 3:30 pm",
            vec![hoy(), eq("9 días"), clock("después de 3:30 pm", QueryComparisonOp::Gt, 15 * 3600 + 30 * 60)],
            "",
            "de",
            "a",
        ),
        // The spaced and dotted meridiem surfaces read the same.
        (
            "de hoy a 9 días después de 3:30 p. m.",
            vec![hoy(), eq("9 días"), clock("después de 3:30 p. m.", QueryComparisonOp::Gt, 15 * 3600 + 30 * 60)],
            "",
            "de",
            "a",
        ),
        (
            "de hoy a 9 días después de 3 pm",
            vec![hoy(), eq("9 días"), clock("después de 3 pm", QueryComparisonOp::Gt, 15 * 3600)],
            "",
            "de",
            "a",
        ),
        (
            "de hoy a 9 días después de 3 a m",
            vec![hoy(), eq("9 días"), clock("después de 3 a m", QueryComparisonOp::Gt, 3 * 3600)],
            "",
            "de",
            "a",
        ),
        // A bare year is a bare period, not a moved-day anchor.
        (
            "de hoy a 2 años después de 2026",
            vec![hoy(), eq("2 años"), clock("después de 2026", QueryComparisonOp::Gte, day("2027-01-01"))],
            "",
            "de",
            "a",
        ),
        (
            "de hoy a 9 días antes de 2026",
            vec![hoy(), eq("9 días"), clock("antes de 2026", QueryComparisonOp::Lt, day("2026-01-01"))],
            "",
            "de",
            "a",
        ),
        (
            "de hoy a 9 días a partir de 2027",
            vec![hoy(), eq("9 días"), clock("a partir de 2027", QueryComparisonOp::Gte, day("2027-01-01"))],
            "",
            "de",
            "a",
        ),
        (
            "de hoy a 9 días posterior a 2026",
            vec![hoy(), eq("9 días"), clock("posterior a 2026", QueryComparisonOp::Gte, day("2027-01-01"))],
            "",
            "de",
            "a",
        ),
        // The `desde`/`entre` siblings split the same way.
        (
            "desde hoy hasta 9 días después de 15:30",
            vec![
                clock("desde hoy", QueryComparisonOp::Gte, day("2026-07-14")),
                ("hasta 9 días".to_owned(), QueryComparisonOp::Lt, None, None),
                clock("después de 15:30", QueryComparisonOp::Gt, 15 * 3600 + 30 * 60),
            ],
            "",
            "",
            "",
        ),
        (
            "entre hoy y 9 días después de 15:30",
            vec![hoy(), eq("9 días"), clock("después de 15:30", QueryComparisonOp::Gt, 15 * 3600 + 30 * 60)],
            "",
            "entre y",
            "entre y",
        ),
    ];
    check(&cases);
}

/// The moved-day ranges from #3994 are unchanged: the cue's object is a
/// day, so the whole window is one range and the existing day-range splits
/// keep their shape.
#[test]
fn whole_day_moves_still_bind_the_range() {
    let cases = [
        (
            "de hoy a 9 días a partir de hoy",
            vec![moved("de hoy a 9 días a partir de hoy", "2026-07-14", "2026-07-24")],
            "",
            "",
            "",
        ),
        (
            "de hoy a 9 días después de hoy",
            vec![moved("de hoy a 9 días después de hoy", "2026-07-14", "2026-07-24")],
            "",
            "",
            "",
        ),
        (
            "desde mañana hasta 2 semanas a partir de hoy",
            vec![moved("desde mañana hasta 2 semanas a partir de hoy", "2026-07-15", "2026-07-29")],
            "",
            "",
            "",
        ),
        (
            "entre hoy y 9 días después de mañana",
            vec![moved("entre hoy y 9 días después de mañana", "2026-07-14", "2026-07-25")],
            "",
            "",
            "",
        ),
        (
            "de hoy a 9 días después del 10 de julio",
            vec![moved("de hoy a 9 días después del 10 de julio", "2026-07-14", "2027-07-20")],
            "",
            "",
            "",
        ),
        // The month-first day form anchors the move as well.
        (
            "de hoy a 9 días después de mayo 10",
            vec![moved("de hoy a 9 días después de mayo 10", "2026-07-14", "2027-05-20")],
            "",
            "",
            "",
        ),
        (
            "de hoy a 9 días después de pasado mañana",
            vec![moved("de hoy a 9 días después de pasado mañana", "2026-07-14", "2026-07-26")],
            "",
            "",
            "",
        ),
        (
            "de hoy a 2 semanas posterior al lunes",
            vec![
                moved("hoy", "2026-07-14", "2026-07-15"),
                eq("2 semanas"),
                clock("posterior al lunes", QueryComparisonOp::Gte, day("2026-07-21")),
            ],
            "",
            "de",
            "a",
        ),
        // #3995: a counted range of days moved from a day reads from the
        // lower count's move to the upper count's, one range over the
        // whole phrase, so the counts no longer split around the move.
        (
            "de 3 a 5 días después de hoy",
            vec![moved("de 3 a 5 días después de hoy", "2026-07-17", "2026-07-20")],
            "",
            "",
            "",
        ),
        (
            "del lunes al viernes a partir de las 3",
            vec![
                moved("del lunes al viernes", "2026-07-13", "2026-07-18"),
                clock("a partir de las 3", QueryComparisonOp::Gte, 3 * 3600),
            ],
            "",
            "",
            "",
        ),
        (
            "del lunes al viernes después de las 3",
            vec![
                moved("del lunes al viernes", "2026-07-13", "2026-07-18"),
                clock("después de las 3", QueryComparisonOp::Gt, 3 * 3600),
            ],
            "",
            "",
            "",
        ),
    ];
    check(&cases);
}

/// A window ending in `horas` reaches one word past its end, so it stays
/// whole: in `de hoy a 3 horas después de las 3` the hours move the clock
/// after them, 03:00 to 06:00, as `3 horas después de las 5` is 08:00, and
/// a bare counted clock move is one range.
#[test]
fn hours_window_stays_whole() {
    for language in ["es", "en"] {
        let analyzer = analyzer(language);
        let (got, _) = rows(&analyzer, "de hoy a 3 horas después de las 3");
        assert_eq!(
            got,
            vec![
                moved("hoy", "2026-07-14", "2026-07-15"),
                ("3 horas después de las 3".to_owned(), QueryComparisonOp::Range, Some(6 * 3600), Some(7 * 3600)),
            ],
            "{language}"
        );
        let (got, _) = rows(&analyzer, "2 horas a partir de ahora");
        assert_eq!(got.len(), 1, "{language}: {got:?}");
        assert_eq!(got[0].0, "2 horas a partir de ahora", "{language}");
        assert_eq!(
            (got[0].2, got[0].3),
            (Some(day("2026-07-14") + 2 * 3600), Some(day("2026-07-14") + 3 * 3600)),
            "{language}: {got:?}"
        );
    }
}

/// The QueryAnalysisProfile public profile shows the same non-overlapping
/// spans for the blocked family, and the English control splits a day
/// range from a following clock relation on its own.
#[test]
fn profile_spans_do_not_overlap() {
    let profile = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap());
    let cases: &[(&str, &[&str])] = &[
        ("de hoy a 9 días después de las 3", &["hoy", "9 días", "después de las 3"]),
        ("desde hoy hasta 9 días después de las 3", &["desde hoy", "9 días", "después de las 3"]),
        ("entre hoy y 9 días después de las 3", &["hoy", "9 días", "después de las 3"]),
        ("de mañana a 2 semanas después de las 15", &["mañana", "2 semanas", "después de las 15"]),
        ("de hoy a 3 horas después de las 3", &["hoy", "3 horas después de las 3"]),
        ("de hoy a 9 días a partir de hoy", &["de hoy a 9 días a partir de hoy"]),
        ("from today to 9 days after 3pm", &["today", "9 days", "after 3pm"]),
    ];
    for (query, want) in cases {
        let analysis = profile.analyze(query).unwrap();
        let got: Vec<ProfileRow> = analysis
            .temporal_filters()
            .map(|(f, t)| {
                (
                    f.surface.clone(),
                    f.span.start as usize,
                    f.span.end as usize,
                    t.start_epoch_seconds,
                    t.end_epoch_seconds,
                )
            })
            .collect();
        let surfaces: Vec<&str> = got.iter().map(|r| r.0.as_str()).collect();
        assert_eq!(&surfaces, want, "{query}: {got:?}");
        for w in got.windows(2) {
            assert!(w[0].2 <= w[1].1, "{query}: {:?} overlaps {:?}", w[0], w[1]);
        }
    }
    let analysis = profile.analyze("de hoy a 9 días después de las 3").unwrap();
    let bounds: Vec<_> =
        analysis.temporal_filters().map(|(_, t)| (t.start_epoch_seconds, t.end_epoch_seconds)).collect();
    assert_eq!(bounds, vec![(Some(day("2026-07-14")), Some(day("2026-07-15"))), (None, None), (Some(3 * 3600), None)]);
    let analysis = profile.analyze("from today to 9 days after 3pm").unwrap();
    let bounds: Vec<_> =
        analysis.temporal_filters().map(|(_, t)| (t.start_epoch_seconds, t.end_epoch_seconds)).collect();
    assert_eq!(bounds, vec![(Some(day("2026-07-14")), Some(day("2026-07-15"))), (None, None), (Some(15 * 3600), None)]);
}

/// The public profile pins the exact spans, epochs and free text for the
/// bare clock and bare year family: the relation after the counted
/// duration gets its own filter instead of re-emitting from the moved-day
/// range's window, and the genuine day anchors keep one whole range.
#[test]
fn profile_bare_clock_and_year_spans() {
    let hoy = (Some(day("2026-07-14")), Some(day("2026-07-15")));
    let cases: &[(&str, &str, Vec<ProfileRow>)] = &[
        (
            "de hoy a 9 días después de 15:30",
            "de",
            vec![
                ("hoy".to_owned(), 3, 6, hoy.0, hoy.1),
                ("9 días".to_owned(), 9, 16, None, None),
                ("después de 15:30".to_owned(), 17, 34, Some(15 * 3600 + 30 * 60), None),
            ],
        ),
        (
            "de hoy a 9 días después de 3:30 pm",
            "de",
            vec![
                ("hoy".to_owned(), 3, 6, hoy.0, hoy.1),
                ("9 días".to_owned(), 9, 16, None, None),
                ("después de 3:30 pm".to_owned(), 17, 36, Some(15 * 3600 + 30 * 60), None),
            ],
        ),
        (
            "de hoy a 9 días después de 3 pm",
            "de",
            vec![
                ("hoy".to_owned(), 3, 6, hoy.0, hoy.1),
                ("9 días".to_owned(), 9, 16, None, None),
                ("después de 3 pm".to_owned(), 17, 33, Some(15 * 3600), None),
            ],
        ),
        (
            "de hoy a 2 años después de 2026",
            "de",
            vec![
                ("hoy".to_owned(), 3, 6, hoy.0, hoy.1),
                ("2 años".to_owned(), 9, 16, None, None),
                ("después de 2026".to_owned(), 17, 33, Some(day("2027-01-01")), None),
            ],
        ),
        (
            "de hoy a 9 días antes de 2026",
            "de",
            vec![
                ("hoy".to_owned(), 3, 6, hoy.0, hoy.1),
                ("9 días".to_owned(), 9, 16, None, None),
                ("antes de 2026".to_owned(), 17, 30, None, Some(day("2026-01-01"))),
            ],
        ),
        // The article sibling and the genuine day anchors, as controls.
        (
            "de hoy a 9 días después de las 3:30",
            "de",
            vec![
                ("hoy".to_owned(), 3, 6, hoy.0, hoy.1),
                ("9 días".to_owned(), 9, 16, None, None),
                ("después de las 3:30".to_owned(), 17, 37, Some(3 * 3600 + 30 * 60), None),
            ],
        ),
        (
            "de hoy a 9 días después del 10 de julio",
            "",
            vec![("de hoy a 9 días después del 10 de julio".to_owned(), 0, 41, hoy.0, Some(day("2027-07-20")))],
        ),
        (
            "de hoy a 9 días después de mayo 10",
            "",
            vec![("de hoy a 9 días después de mayo 10".to_owned(), 0, 36, hoy.0, Some(day("2027-05-20")))],
        ),
    ];
    let profile = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap());
    for (query, free, want) in cases {
        let analysis = profile.analyze(query).unwrap();
        assert_eq!(analysis.free_text, *free, "{query}");
        let got: Vec<ProfileRow> = analysis
            .temporal_filters()
            .map(|(f, t)| {
                (
                    f.surface.clone(),
                    f.span.start as usize,
                    f.span.end as usize,
                    t.start_epoch_seconds,
                    t.end_epoch_seconds,
                )
            })
            .collect();
        assert_eq!(&got, want, "{query}");
        for w in got.windows(2) {
            assert!(w[0].2 <= w[1].1, "{query}: {:?} overlaps {:?}", w[0], w[1]);
        }
    }
}
