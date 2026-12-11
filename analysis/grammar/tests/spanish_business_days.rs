use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeGrain, TimeKind};
use turbo_grammar::TimeAnnotator;

fn mentions<'a>(
    annotator: &TimeAnnotator,
    text: &'a str,
    reference: &str,
) -> Vec<(&'a str, TimeKind, TimeGrain, String)> {
    let rows = annotator.find(text, ViewId::SOURCE, DateTime::parse(reference));
    rows.spans
        .iter()
        .map(|(i, span)| {
            let row = rows.get(i);
            (&text[span.range()], row.kind, row.grain, row.timex.to_string())
        })
        .collect()
}

#[test]
fn spanish_business_day_shifts_skip_weekends() {
    let annotator = TimeAnnotator::spanish();
    // 2026-07-17 is Friday, 2026-07-19 is Sunday, 2026-07-20 is Monday.
    for (text, reference, expected) in [
        ("hace 3 días hábiles", "2026-07-19T00:00", "2026-07-15"),
        ("hace 3 dias habiles", "2026-07-19T00:00", "2026-07-15"),
        ("hace 1 día hábil", "2026-07-19T00:00", "2026-07-17"),
        ("hace un dia habil", "2026-07-19T00:00", "2026-07-17"),
        ("hace 3 días laborables", "2026-07-19T00:00", "2026-07-15"),
        ("hace 3 dias laborables", "2026-07-19T00:00", "2026-07-15"),
        ("hace 1 día laborable", "2026-07-19T00:00", "2026-07-17"),
        ("hace 3 días laborales", "2026-07-19T00:00", "2026-07-15"),
        ("hace 1 dia laboral", "2026-07-19T00:00", "2026-07-17"),
        ("2 días hábiles después de hoy", "2026-07-17T00:00", "2026-07-21"),
        ("2 dias habiles despues de hoy", "2026-07-17T00:00", "2026-07-21"),
        ("2días hábiles después de hoy", "2026-07-17T00:00", "2026-07-21"),
        ("hace 3 días ha\u{0301}biles", "2026-07-19T00:00", "2026-07-15"),
        ("1 día laborable después de hoy", "2026-07-17T00:00", "2026-07-20"),
        ("1 dia laborable despues de hoy", "2026-07-17T00:00", "2026-07-20"),
        ("2 días laborables antes de hoy", "2026-07-20T00:00", "2026-07-16"),
        ("en 2 días hábiles", "2026-07-17T00:00", "2026-07-21"),
        // Calendar days keep calendar arithmetic.
        ("2 días después de hoy", "2026-07-17T00:00", "2026-07-19"),
        ("hace 3 días", "2026-07-19T00:00", "2026-07-16"),
    ] {
        let expected = [(text, TimeKind::Date, TimeGrain::Day, expected.to_string())];
        assert_eq!(mentions(&annotator, text, reference), expected, "{text} at {reference}");
    }
}

#[test]
fn spanish_business_day_windows_skip_weekends() {
    let annotator = TimeAnnotator::spanish();
    // 2026-07-17 is Friday, 2026-07-18 is Saturday.
    for (text, reference, expected) in [
        ("dentro de 2 días hábiles", "2026-07-17T00:00", "(2026-07-17,2026-07-21,P2BD)"),
        ("dentro de 2 dias habiles", "2026-07-17T00:00", "(2026-07-17,2026-07-21,P2BD)"),
        ("dentro de 2 días ha\u{0301}biles", "2026-07-17T00:00", "(2026-07-17,2026-07-21,P2BD)"),
        ("dentro de 2 días HA\u{0301}BILES", "2026-07-17T00:00", "(2026-07-17,2026-07-21,P2BD)"),
        ("dentro de 1 día hábil", "2026-07-18T00:00", "(2026-07-18,2026-07-21,P1BD)"),
        ("dentro de un dia habil", "2026-07-18T00:00", "(2026-07-18,2026-07-21,P1BD)"),
        ("dentro de 2 días laborables", "2026-07-17T00:00", "(2026-07-17,2026-07-21,P2BD)"),
        ("dentro de 2 dias laborables", "2026-07-17T00:00", "(2026-07-17,2026-07-21,P2BD)"),
        ("dentro de 1 día laborable", "2026-07-18T00:00", "(2026-07-18,2026-07-21,P1BD)"),
        ("dentro de 3 días laborales", "2026-07-17T00:00", "(2026-07-17,2026-07-22,P3BD)"),
        ("dentro de 1 dia laboral", "2026-07-18T00:00", "(2026-07-18,2026-07-21,P1BD)"),
    ] {
        let expected = [(text, TimeKind::DateRange, TimeGrain::Day, expected.to_string())];
        assert_eq!(mentions(&annotator, text, reference), expected, "{text} at {reference}");
    }
}

#[test]
fn spanish_business_day_ranges_skip_weekends() {
    let annotator = TimeAnnotator::spanish();
    // 2026-07-15 is Wednesday, 2026-07-17 is Friday, 2018-08-21 is Tuesday.
    for (text, span, reference, expected) in [
        (
            "los próximos 4 días laborables",
            "próximos 4 días laborables",
            "2026-07-15T00:00",
            "(2026-07-16,2026-07-22,P4BD)",
        ),
        (
            "los proximos 4 dias laborables",
            "proximos 4 dias laborables",
            "2026-07-15T00:00",
            "(2026-07-16,2026-07-22,P4BD)",
        ),
        (
            "los próximos 4 días laborables",
            "próximos 4 días laborables",
            "2026-07-17T00:00",
            "(2026-07-20,2026-07-24,P4BD)",
        ),
        ("los próximos 4 días hábiles", "próximos 4 días hábiles", "2026-07-15T00:00", "(2026-07-16,2026-07-22,P4BD)"),
        ("los proximos 4 dias habiles", "proximos 4 dias habiles", "2026-07-15T00:00", "(2026-07-16,2026-07-22,P4BD)"),
        (
            "los próximos 4 días laborales",
            "próximos 4 días laborales",
            "2026-07-15T00:00",
            "(2026-07-16,2026-07-22,P4BD)",
        ),
        (
            "4 días hábiles siguientes",
            "4 días hábiles siguientes",
            "2018-08-21T10:00:00",
            "(2018-08-22,2018-08-28,P4BD)",
        ),
        (
            "4 días laborables anteriores",
            "4 días laborables anteriores",
            "2018-08-21T10:00:00",
            "(2018-08-15,2018-08-21,P4BD)",
        ),
    ] {
        let expected = [(span, TimeKind::DateRange, TimeGrain::Day, expected.to_string())];
        assert_eq!(mentions(&annotator, text, reference), expected, "{text} at {reference}");
    }
}

#[test]
fn spanish_business_day_sets_and_edge_cases() {
    let annotator = TimeAnnotator::spanish();
    for (text, expected) in [
        ("todos los días laborables", "P1BD"),
        ("todos los dias habiles", "P1BD"),
        ("cada día hábil", "P1BD"),
        ("cada dia laborable", "P1BD"),
    ] {
        let expected = [(text, TimeKind::Set, TimeGrain::Day, expected.to_string())];
        assert_eq!(mentions(&annotator, text, "2026-07-17T00:00"), expected, "{text}");
    }
    // Bare `hábil` without `día` is an adjective, not a business-day unit.
    for text in ["un hábil carpintero", "dos hábiles artesanos"] {
        assert_eq!(mentions(&annotator, text, "2026-07-17T00:00"), [], "{text}");
    }
    // Fractional business-day counts do not open relative ranges or windows.
    for text in ["dentro de 1,5 días hábiles", "próximos 1,5 días laborables"] {
        assert_eq!(mentions(&annotator, text, "2026-07-17T00:00"), [], "{text}");
    }
}
