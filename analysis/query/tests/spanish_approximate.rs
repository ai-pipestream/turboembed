use turbo_analysis_layers::{Relation, TimeKind};
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

#[test]
fn approximate_clocks_keep_the_cue_date_and_grain() {
    let analyzer = analyzer();
    let monday = DateTime::parse("2026-07-20T15:00").unwrap().local_seconds();
    let today = DateTime::parse("2026-07-14T00:00").unwrap().local_seconds();
    for (prefix, surface, kind, start, seconds, free) in [
        ("", "alrededor de las 3 de la tarde", TimeKind::Time, 15 * 3600, 3600, ""),
        ("reunión ", "CERCA de las 3 de la tarde", TimeKind::Time, 15 * 3600, 3600, "reunión"),
        ("el ", "lunes alrededor de las 3 de la tarde", TimeKind::DateTime, monday, 3600, ""),
        ("el ", "lunes cerca de las 3 de la tarde", TimeKind::DateTime, monday, 3600, ""),
        ("el ", "14 de julio alrededor de las 3", TimeKind::DateTime, today + 3 * 3600, 3600, ""),
        ("", "cerca de las tres", TimeKind::Time, 3 * 3600, 3600, ""),
        ("", "alrededor de las dos y media", TimeKind::Time, 9000, 60, ""),
        ("", "cerca de las 3:30", TimeKind::Time, 12600, 60, ""),
        ("", "mañana alrededor de las 10 de la mañana", TimeKind::DateTime, today + 34 * 3600, 3600, ""),
        ("", "alrededor de hoy", TimeKind::Date, today, 86400, ""),
        ("", "cerca de mañana", TimeKind::Date, today + 86400, 86400, ""),
    ] {
        let query = format!("{prefix}{surface}");
        let plan = analyzer.analyze(&query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(f.surface, surface, "{query}");
        assert_eq!(&query[f.span.range()], surface, "{query}");
        assert_eq!(t.kind, kind, "{query}");
        assert_eq!(t.modifier.relation, Relation::Approx, "{query}");
        assert_eq!(f.comparison, QueryComparisonOp::Range, "{query}");
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (Some(start), Some(start + seconds)), "{query}");
        assert_eq!(plan.free_text, free, "{query}");
    }
}

/// An undotted spaced meridiem after the hour stays in the approximate
/// window: the clock reads it like the glued and dotted forms instead of
/// stopping at the hour twelve hours early and orphaning the letters.
#[test]
fn approximate_meridiem_clocks_keep_the_spaced_form() {
    let analyzer = analyzer();
    let monday = DateTime::parse("2026-07-20T15:00").unwrap().local_seconds();
    for (prefix, surface, kind, start, seconds, free) in [
        ("", "cerca de las 3 p m", TimeKind::Time, 15 * 3600, 3600, ""),
        ("reunión ", "CERCA de las 10 p m", TimeKind::Time, 22 * 3600, 3600, "reunión"),
        ("", "cerca de las 3 a m", TimeKind::Time, 3 * 3600, 3600, ""),
        ("", "cerca de las 10 a m", TimeKind::Time, 10 * 3600, 3600, ""),
        ("el ", "lunes alrededor de las 3 p m", TimeKind::DateTime, monday, 3600, ""),
        // Glued and dotted forms keep the reading they had.
        ("", "cerca de las 3 pm", TimeKind::Time, 15 * 3600, 3600, ""),
        ("", "cerca de las 3 am", TimeKind::Time, 3 * 3600, 3600, ""),
        ("", "cerca de las 3 p. m", TimeKind::Time, 15 * 3600, 3600, ""),
        ("", "cerca de las 3 a. m", TimeKind::Time, 3 * 3600, 3600, ""),
    ] {
        let query = format!("{prefix}{surface}");
        let plan = analyzer.analyze(&query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(f.surface, surface, "{query}");
        assert_eq!(&query[f.span.range()], surface, "{query}");
        assert_eq!(t.kind, kind, "{query}");
        assert_eq!(t.modifier.relation, Relation::Approx, "{query}");
        assert_eq!(f.comparison, QueryComparisonOp::Range, "{query}");
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (Some(start), Some(start + seconds)), "{query}");
        assert_eq!(plan.free_text, free, "{query}");
    }
}

#[test]
fn proximity_and_detached_cues_do_not_modify_times() {
    let analyzer = analyzer();
    for query in [
        "cerca de Madrid",
        "cerca de las 3 personas",
        "cerca de las dos y media personas",
        "cerca de las 3 y media personas",
        "cerca de las dos y treinta personas",
        "cerca de las tres y cuarto personas",
        "cerca de las tres menos cuarto personas",
        "alrededor de las tres personas",
        "alrededor de la mesa",
        "cerca\nde hoy",
        "alrededor de\nlas 3 de la tarde",
        "cerca, de mañana",
    ] {
        let plan = analyzer.analyze(query).unwrap();
        for f in plan.filters {
            if let StructuredFilterPayload::Temporal(t) = f.payload {
                assert_ne!(t.modifier.relation, Relation::Approx, "{query}");
            }
        }
    }
}

/// A cue before a count, a choice of hours or the second clock of a range
/// stays a word: the grammar would read it onto a bare clock, giving a
/// clock for a count, or two filters with no time in common.
#[test]
fn counts_choices_and_range_bounds_keep_the_reading_without_the_cue() {
    let analyzer = analyzer();
    for (query, expected, free) in [
        ("cerca de las dos semanas", &[("dos semanas", TimeKind::Duration)][..], "cerca"),
        ("cerca de las 3 horas de espera", &[("3 horas", TimeKind::Duration)], "cerca espera"),
        ("cerca de las 15 horas", &[("15 horas", TimeKind::Duration)], "cerca"),
        ("cerca de las 15 h", &[("15 h", TimeKind::Duration)], "cerca"),
        ("cerca de las 15 hs", &[("15 hs", TimeKind::Duration)], "cerca"),
        ("cerca de los dos días", &[("dos días", TimeKind::Duration)], "cerca"),
        ("cerca de los dos decenios", &[("dos decenios", TimeKind::Duration)], "cerca"),
        ("alrededor de los 3 findes", &[("3 findes", TimeKind::Duration)], "alrededor"),
        ("entre las 2 y media y alrededor de las 4", &[("2 y media", TimeKind::Time)], "alrededor 4"),
        ("entre las 2 en punto y alrededor de las 4", &[("2 en punto", TimeKind::Time)], "alrededor 4"),
        ("entre las 2 y alrededor de las 4", &[], "2 alrededor 4"),
        ("entre las 2 y cerca de las 4", &[], "2 cerca 4"),
        ("de las 2 a alrededor de las 4", &[], "2 alrededor 4"),
        ("entre las 2 de la tarde y alrededor de las 4", &[("2 de la tarde", TimeKind::Time)], "alrededor 4"),
        ("alrededor de las 3 o 4 de la tarde", &[("4 de la tarde", TimeKind::Time)], "alrededor 3"),
        ("alrededor de las 3 o las 4", &[], "alrededor 3 4"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let rows: Vec<_> = plan
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
                (f.surface.as_str(), t.kind, t.modifier.relation)
            })
            .collect();
        let expected: Vec<_> = expected.iter().map(|&(surface, kind)| (surface, kind, Relation::None)).collect();
        assert_eq!(rows, expected, "{query}");
        assert_eq!(plan.free_text, free, "{query}");
    }
}

/// `hs` is the rioplatense abbreviation for hours. The grammar reads it
/// as a count of hours like `h`, `hr` and `hrs`, so the numeric forms
/// filter as durations, with and without the approximate cue. Spelled
/// hours after `las` keep the `las tres horas` reading of the `hrs`
/// control, and the articled clocks of `h` and `horas` are unchanged.
#[test]
fn hs_counts_hours_like_the_other_abbreviations() {
    let analyzer = analyzer();
    for (query, expected, free) in [
        ("las 15 hs", &[("15 hs", TimeKind::Duration)][..], ""),
        ("15 hs", &[("15 hs", TimeKind::Duration)], ""),
        ("cerca de 15 hs", &[("15 hs", TimeKind::Duration)], "cerca"),
        ("cerca de las 15 hs", &[("15 hs", TimeKind::Duration)], "cerca"),
        ("durante las tres hs", &[("tres hs", TimeKind::Duration)], ""),
        ("a las 15 hs", &[("15 hs", TimeKind::Duration)], ""),
        ("las tres hs", &[], "tres hs"),
        ("cerca de las tres hs", &[], "cerca tres hs"),
        ("las 15 h", &[("15 h", TimeKind::Duration)], ""),
        ("las 15 hr", &[("15 hr", TimeKind::Duration)], ""),
        ("las 15 hrs", &[("15 hrs", TimeKind::Duration)], ""),
        ("cerca de las 15 h", &[("15 h", TimeKind::Duration)], "cerca"),
        ("a las 15 h", &[("15 h", TimeKind::Time)], ""),
        ("a las 15 horas", &[("15 horas", TimeKind::Time)], ""),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let rows: Vec<_> = plan
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
                assert_eq!(&query[f.span.range()], f.surface, "{query}");
                (f.surface.as_str(), t.kind)
            })
            .collect();
        let expected: Vec<_> = expected.iter().map(|&(surface, kind)| (surface, kind)).collect();
        assert_eq!(rows, expected, "{query}");
        assert_eq!(plan.free_text, free, "{query}");
    }
}

/// The guard leaves the cue where the filters can meet: a date and a
/// clock, and a clock with a bound after it.
#[test]
fn a_cue_after_a_date_or_before_a_bound_still_approximates() {
    let analyzer = analyzer();
    for (query, surface) in [
        ("el lunes y alrededor de las 3", "alrededor de las 3"),
        ("cerca de las 3 de la tarde o antes", "cerca de las 3 de la tarde"),
        ("cerca de la próxima semana", "cerca de la próxima semana"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let approximate: Vec<_> = plan
            .filters
            .iter()
            .filter(|f| {
                matches!(&f.payload, StructuredFilterPayload::Temporal(t) if t.modifier.relation == Relation::Approx)
            })
            .map(|f| f.surface.as_str())
            .collect();
        assert_eq!(approximate, [surface], "{query}");
    }
}

/// A date before `cerca de` or `alrededor de` must not let the window
/// reach a count of nouns; only a qualified clock stays approximate.
#[test]
fn dated_cue_before_a_count_does_not_approximate_nouns() {
    let analyzer = analyzer();
    let monday = DateTime::parse("2026-07-20T00:00").unwrap().local_seconds();
    let today = DateTime::parse("2026-07-14T00:00").unwrap().local_seconds();
    let friday = DateTime::parse("2026-07-17T00:00").unwrap().local_seconds();
    for (query, expected, free) in [
        (
            "lunes cerca de las 10 personas",
            &[("lunes", TimeKind::Date, Relation::None, Some(monday), Some(monday + 86400))][..],
            "cerca 10 personas",
        ),
        (
            "el lunes cerca de las dos personas",
            &[("lunes", TimeKind::Date, Relation::None, Some(monday), Some(monday + 86400))],
            "cerca dos personas",
        ),
        (
            "hoy cerca de las 3 personas",
            &[("hoy", TimeKind::Date, Relation::None, Some(today), Some(today + 86400))],
            "cerca 3 personas",
        ),
        (
            "el lunes alrededor de las 3 mesas",
            &[("lunes", TimeKind::Date, Relation::None, Some(monday), Some(monday + 86400))],
            "alrededor 3 mesas",
        ),
        (
            "el viernes cerca de las tres y media personas",
            &[("viernes", TimeKind::Date, Relation::None, Some(friday), Some(friday + 86400))],
            "cerca tres media personas",
        ),
        (
            "viernes cerca de las 3 y media personas",
            &[("viernes", TimeKind::Date, Relation::None, Some(friday), Some(friday + 86400))],
            "cerca 3 media personas",
        ),
        (
            "hoy cerca de las tres y media personas",
            &[("hoy", TimeKind::Date, Relation::None, Some(today), Some(today + 86400))],
            "cerca tres media personas",
        ),
        (
            "el lunes cerca de las diez y media personas",
            &[("lunes", TimeKind::Date, Relation::None, Some(monday), Some(monday + 86400))],
            "cerca diez media personas",
        ),
        (
            "el lunes cerca de las tres y media reunión",
            &[
                ("lunes", TimeKind::Date, Relation::None, Some(monday), Some(monday + 86400)),
                ("tres y media", TimeKind::Time, Relation::None, Some(12600), Some(12660)),
            ],
            "cerca reunión",
        ),
        (
            "el lunes cerca de las tres y media citas",
            &[
                ("lunes", TimeKind::Date, Relation::None, Some(monday), Some(monday + 86400)),
                ("tres y media", TimeKind::Time, Relation::None, Some(12600), Some(12660)),
            ],
            "cerca citas",
        ),
        (
            "el lunes cerca de las 10 de la mañana personas",
            &[(
                "lunes cerca de las 10 de la mañana",
                TimeKind::DateTime,
                Relation::Approx,
                Some(monday + 10 * 3600),
                Some(monday + 11 * 3600),
            )],
            "personas",
        ),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let rows: Vec<_> = plan
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
                assert_eq!(&query[f.span.range()], f.surface, "{query}");
                assert_eq!(f.comparison, QueryComparisonOp::Range, "{query}");
                (f.surface.as_str(), t.kind, t.modifier.relation, t.start_epoch_seconds, t.end_epoch_seconds)
            })
            .collect();
        assert_eq!(rows, expected, "{query}");
        assert_eq!(plan.free_text, free, "{query}");
    }
}
