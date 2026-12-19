//! A counted range of durations moved from a day (`3 to 5 days from
//! today`, `de 3 a 5 días después de hoy`) is one range from the day the
//! lower count lands on to the end of the day the upper count lands on,
//! with nothing left in free text, in both default profiles.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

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

/// Each query is one range filter over the whole query with no free text.
fn check(want: &[(&str, &str, &str)]) {
    let mut wrong = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for &(query, start, end) in want {
            let row = (query.to_owned(), QueryComparisonOp::Range, Some(day(start)), Some(day(end)));
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], String::new()) {
                wrong.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: [{row:?}]"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// The reference is Tuesday 2026-07-14: three days on is 2026-07-17 and
/// five days on 2026-07-19, so the range ends at 2026-07-20 00:00.
#[test]
fn a_counted_move_is_the_days_from_the_lower_to_the_upper_count() {
    check(&[
        ("3 to 5 days from today", "2026-07-17", "2026-07-20"),
        ("3 to 5 days after today", "2026-07-17", "2026-07-20"),
        ("between 3 and 5 days from today", "2026-07-17", "2026-07-20"),
        ("between 3 and 5 days after today", "2026-07-17", "2026-07-20"),
        ("3 To 5 Days From Today", "2026-07-17", "2026-07-20"),
        ("2 to 3 weeks from today", "2026-07-28", "2026-08-05"),
        ("3 to 5 days from tomorrow", "2026-07-18", "2026-07-21"),
        ("3 to 5 days after christmas", "2026-12-28", "2026-12-31"),
        ("de 3 a 5 días después de hoy", "2026-07-17", "2026-07-20"),
        ("de 3 a 5 días a partir de hoy", "2026-07-17", "2026-07-20"),
        ("entre 3 y 5 días después de hoy", "2026-07-17", "2026-07-20"),
        ("entre 3 y 5 días a partir de hoy", "2026-07-17", "2026-07-20"),
        ("3 a 5 días después de hoy", "2026-07-17", "2026-07-20"),
        ("DE 3 A 5 DÍAS DESPUÉS DE HOY", "2026-07-17", "2026-07-20"),
        ("de tres a cinco días después de hoy", "2026-07-17", "2026-07-20"),
        ("de dos a tres semanas a partir de mañana", "2026-07-29", "2026-08-06"),
        ("de 3 a 5 días después de navidad", "2026-12-28", "2026-12-31"),
        ("de 3 a 5 días después de halloween", "2026-11-03", "2026-11-06"),
    ]);
}

/// A yearless named date takes its own upcoming occurrence, the one the
/// single move reads, not the reference year judged by the landed start:
/// `5 days after december 30` is 2027-01-04, so the counted range runs
/// 2027-01-02 to 2027-01-05, and a past-occurring date like july 10 rolls
/// to 2027 the same way.
#[test]
fn a_counted_move_from_a_yearless_named_date_uses_its_own_occurrence() {
    check(&[
        ("3 to 5 days after december 30", "2027-01-02", "2027-01-05"),
        ("3 to 5 days from december 30", "2027-01-02", "2027-01-05"),
        ("3 to 5 days after january 10", "2027-01-13", "2027-01-16"),
        ("between 3 and 5 days after january 10", "2027-01-13", "2027-01-16"),
        ("3 to 5 days after february 28", "2027-03-03", "2027-03-06"),
        ("1 to 2 months after december 30", "2027-01-30", "2027-03-01"),
        ("3 to 5 days after july 10", "2027-07-13", "2027-07-16"),
        // An explicit year stays at its date, the control for the roll.
        ("3 to 5 days after december 30 2026", "2027-01-02", "2027-01-05"),
        ("de 3 a 5 días después del 30 de diciembre", "2027-01-02", "2027-01-05"),
        ("de 3 a 5 días después del 10 de enero", "2027-01-13", "2027-01-16"),
    ]);
}

/// Words around the range stay free text, and the counts stay in it.
#[test]
fn words_around_the_range_stay_free_text() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, surface, free) in [
            ("docs 3 to 5 days from today", "3 to 5 days from today", "docs"),
            ("documentos de 3 a 5 días después de hoy", "de 3 a 5 días después de hoy", "documentos"),
        ] {
            let want = (
                vec![(surface.to_owned(), QueryComparisonOp::Range, Some(day("2026-07-17")), Some(day("2026-07-20")))],
                free.to_owned(),
            );
            assert_eq!(rows(&analyzer, query), want, "{language} {query:?}");
        }
    }
}

/// The move is still one range when the unit is working days (`días
/// hábiles`), when a word picks the weekday it starts from (`del próximo
/// lunes`), when that day is a date in figures, and when a holiday has
/// its article. Three working days on from Tuesday 2026-07-14 is Friday
/// 2026-07-17 and five is Tuesday 2026-07-21; the next Monday is
/// 2026-07-20.
#[test]
fn a_counted_move_in_working_days_or_from_a_picked_day_is_one_range() {
    check(&[
        ("de 3 a 5 días hábiles después de hoy", "2026-07-17", "2026-07-22"),
        ("de 3 a 5 días hábiles a partir de hoy", "2026-07-17", "2026-07-22"),
        ("entre 3 y 5 días hábiles después de hoy", "2026-07-17", "2026-07-22"),
        ("de 3 a 5 días laborables después de hoy", "2026-07-17", "2026-07-22"),
        ("de 3 a 5 días laborales después de hoy", "2026-07-17", "2026-07-22"),
        ("de 3 a 5 dias habiles despues de hoy", "2026-07-17", "2026-07-22"),
        ("de 3 a 5 días ha\u{301}biles después de hoy", "2026-07-17", "2026-07-22"),
        ("DE 3 A 5 DÍAS HÁBILES DESPUÉS DE HOY", "2026-07-17", "2026-07-22"),
        ("de 3 a 5 días después del próximo lunes", "2026-07-23", "2026-07-26"),
        ("de 3 a 5 días después del proximo lunes", "2026-07-23", "2026-07-26"),
        ("de 3 a 5 días después del siguiente lunes", "2026-07-23", "2026-07-26"),
        ("de 3 a 5 días después de este viernes", "2026-07-20", "2026-07-23"),
        ("de 3 a 5 días después del pasado lunes", "2026-07-09", "2026-07-12"),
        ("de 3 a 5 semanas después del próximo lunes", "2026-08-10", "2026-08-25"),
        ("de 3 a 5 días hábiles después del próximo lunes", "2026-07-23", "2026-07-28"),
        ("de 3 a 5 días después de 2026-07-20", "2026-07-23", "2026-07-26"),
        ("de 3 a 5 días después del 2026-07-20", "2026-07-23", "2026-07-26"),
        ("de 3 a 5 días después de 2026-7-5", "2026-07-08", "2026-07-11"),
        ("de 3 a 5 días después de 2026/07/20", "2026-07-23", "2026-07-26"),
        ("de 3 a 5 días después de 2026-07/20", "2026-07-23", "2026-07-26"),
        ("de 3 a 5 días hábiles después de 2026-07-20", "2026-07-23", "2026-07-28"),
        ("de 3 a 5 días después de la navidad", "2026-12-28", "2026-12-31"),
        ("de 3 a 5 días después de la nochebuena", "2026-12-27", "2026-12-30"),
        ("de 3 a 5 días después de la nochevieja", "2027-01-03", "2027-01-06"),
        ("de 3 a 5 días después de la pascua", "2027-03-31", "2027-04-03"),
        ("de 3 a 5 días después de la halloween", "2026-11-03", "2026-11-06"),
        ("de 3 a 5 días después de la próxima navidad", "2026-12-28", "2026-12-31"),
        ("entre 3 y 5 días después de la próxima navidad", "2026-12-28", "2026-12-31"),
        ("de 3 a 5 días a partir de la próxima navidad", "2026-12-28", "2026-12-31"),
        ("de hoy a 9 días a partir de la próxima navidad", "2026-07-14", "2027-01-04"),
        ("de 3 a 5 días después de la pasada navidad", "2025-12-28", "2025-12-31"),
        ("de 3 a 5 días después de la última navidad", "2025-12-28", "2025-12-31"),
        ("de 3 a 5 días después de próxima navidad", "2026-12-28", "2026-12-31"),
        // A year said after the holiday names it, whatever the word before.
        ("de 3 a 5 días después de la próxima navidad de 2027", "2027-12-28", "2027-12-31"),
        // The single move from a day to its moved day reads the same words.
        ("de hoy a 9 días hábiles a partir de hoy", "2026-07-14", "2026-07-28"),
        ("de hoy a 9 días laborables a partir de hoy", "2026-07-14", "2026-07-28"),
        ("de hoy a 1 día hábil a partir de hoy", "2026-07-14", "2026-07-16"),
        ("de hoy a 1 dia habil a partir de hoy", "2026-07-14", "2026-07-16"),
        ("de hoy a 1 día ha\u{301}bil a partir de hoy", "2026-07-14", "2026-07-16"),
        ("de hoy a 1 día laborable a partir de hoy", "2026-07-14", "2026-07-16"),
        ("de hoy a 1 día laboral a partir de hoy", "2026-07-14", "2026-07-16"),
        ("de hoy a 9 días a partir del próximo lunes", "2026-07-14", "2026-07-30"),
        ("de hoy a 9 días a partir de 2026-07-20", "2026-07-14", "2026-07-30"),
        ("de hoy a 9 días a partir de 2026/07/20", "2026-07-14", "2026-07-30"),
    ]);
}

/// The counts and the cue stay two filters where the cue's object is no
/// day: a clock, a part of a day, a period, a week, a holiday or a date a
/// word picks, figures that name no date, and hours, which have no
/// working-day form.
#[test]
fn a_count_before_a_cue_with_no_day_stays_cut_from_it() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, want) in [
            ("de 3 a 5 días hábiles después de las 3", &["5 días hábiles", "después de las 3"][..]),
            ("de 3 a 5 días después de la 1", &["5 días", "después de la 1"]),
            ("de 3 a 5 días después de la mañana del lunes", &["5 días", "después de la mañana del lunes"]),
            ("de 3 a 5 días después del próximo mes", &["5 días", "después del próximo mes"]),
            ("de 3 a 5 días después del próximo 20 de julio", &["5 días", "20 de julio"]),
            ("de 3 a 5 días después de este mes", &["5 días", "después de este mes"]),
            ("de 3 a 5 días después de la próxima semana", &["5 días", "después de la próxima semana"]),
            // `esta navidad` is no dated day in the grammar, so the cut stays.
            ("de 3 a 5 días después de esta navidad", &["5 días", "navidad"]),
            ("de 3 a 5 días después de esta nochebuena", &["5 días", "nochebuena"]),
            ("de 3 a 5 días después de 2026-13-45", &["5 días"]),
            ("de 3 a 5 días después de 2026-02-30", &["5 días"]),
            ("de 3 a 5 días después de 126-07-20", &["5 días"]),
            ("de 3 a 5 días después de 2026-007-20", &["5 días"]),
            ("de 3 a 5 días después de 2026-07-020", &["5 días"]),
            ("de 3 a 5 días después de 2026 07/20", &["5 días", "después de 2026"]),
            ("de 3 a 5 días después de 2026-07 20", &["5 días", "después de 2026-07"]),
            ("de 3 a 5 horas hábiles después de hoy", &["5 horas", "después de hoy"]),
        ] {
            let (rows, _) = rows(&analyzer, query);
            let got: Vec<&str> = rows.iter().map(|row| row.0.as_str()).collect();
            assert_eq!(got, want, "{language} {query:?}");
        }
    }
}
