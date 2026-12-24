use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeKind};
use turbo_grammar::TimeAnnotator;

#[test]
fn numbered_days_keep_their_number_and_optional_month() {
    let annotator = TimeAnnotator::spanish();
    for reference in [DateTime::parse("2024-01-01T12:00"), DateTime::parse("2025-08-22T12:00")] {
        for (text, span, kind, timex) in [
            ("llegó el día 3", "el día 3", TimeKind::Date, "XXXX-XX-03"),
            ("el día 3 de mayo", "el día 3 de mayo", TimeKind::Date, "XXXX-05-03"),
            ("del día 3", "del día 3", TimeKind::Date, "XXXX-XX-03"),
            ("del día 3 de mayo", "del día 3 de mayo", TimeKind::Date, "XXXX-05-03"),
            ("a las 14:00 del día 3", "14:00 del día 3", TimeKind::DateTime, "XXXX-XX-03T14:00"),
            ("a las 14:00 del día 3 de mayo", "14:00 del día 3 de mayo", TimeKind::DateTime, "XXXX-05-03T14:00"),
            ("a las 14 horas del día 3", "14 horas del día 3", TimeKind::DateTime, "XXXX-XX-03T14"),
            ("a las 9 del día 31", "9 del día 31", TimeKind::DateTime, "XXXX-XX-31T09"),
            ("Recibo del día 3 de mayo de 2025", "del día 3 de mayo de 2025", TimeKind::Date, "2025-05-03"),
        ] {
            let times = annotator.find(text, ViewId::SOURCE, reference);
            let rows: Vec<_> =
                times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex)).collect();
            assert_eq!(rows, [(span, kind, timex)], "{text} at {reference:?}");
        }
    }
}

#[test]
fn a_day_number_must_be_in_range() {
    let annotator = TimeAnnotator::spanish();
    for text in ["del día 0", "del día 32", "del día"] {
        let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2024-01-01T12:00"));
        let spans: Vec<_> = times.spans.iter().map(|(_, span)| &text[span.range()]).collect();
        assert_eq!(spans, ["del día"], "{text}");
    }
}

/// `el día` and `del día` stay today before a word or numeral that is no
/// day of the month, in the document grammar as in queries.
#[test]
fn el_dia_before_no_day_number_is_still_today() {
    let annotator = TimeAnnotator::spanish();
    for (text, span, timex) in [
        ("el día a las 10", "el día a las 10", "2026-07-14T10"),
        ("del día a las 10", "del día a las 10", "2026-07-14T10"),
        ("el día 15:00", "el día 15:00", "2026-07-14T15:00"),
        ("el día o la noche", "el día", "2026-07-14"),
        ("el día no termina", "el día", "2026-07-14"),
        ("el día actual", "el día", "2026-07-14"),
        ("el día menos pensado", "el día", "2026-07-14"),
        ("el día medio", "el día", "2026-07-14"),
        ("el día mil", "el día", "2026-07-14"),
        ("del día siguiente", "del día", "2026-07-14"),
        ("del día cero", "del día", "2026-07-14"),
        ("del día cuarenta", "del día", "2026-07-14"),
        ("el día cien", "el día", "2026-07-14"),
        ("el día 15km", "el día", "2026-07-14"),
        ("el día 015", "el día", "2026-07-14"),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T12:00"));
        let rows: Vec<_> = times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).timex)).collect();
        assert_eq!(rows, [(span, timex)], "{text}");
    }
}

/// A day with no month after `desde` or `hasta` is no bound, with `del`
/// as with `el`; with its month it is.
#[test]
fn a_bound_on_del_dia_needs_its_month() {
    let annotator = TimeAnnotator::spanish();
    for (text, expected) in [
        ("desde del día 15", &[][..]),
        ("hasta del día 15", &[]),
        ("desde el día 15", &[]),
        ("desde el día primero", &[]),
        ("hasta el día 15 de julio", &[("hasta el día 15 de julio", "XXXX-07-15")]),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T12:00"));
        let rows: Vec<_> = times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).timex)).collect();
        assert_eq!(rows, expected, "{text}");
    }
}

/// `primero` is how Spanish writes the first of a month, so `el día
/// primero` is `el día 1`: one day, never `el día` as today with
/// `primero` left over.
#[test]
fn el_dia_primero_is_the_first_of_the_month() {
    let day = |s| DateTime::parse(s).map(DateTime::local_seconds);
    let (august, may) = (day("2026-08-01T00:00"), day("2027-05-01T00:00"));
    for (mode, annotator) in [("document", TimeAnnotator::spanish()), ("query", TimeAnnotator::spanish_for_queries())] {
        for (text, span, timex, start) in [
            ("el día primero", "el día primero", "XXXX-XX-01", august),
            ("el día 1", "el día 1", "XXXX-XX-01", august),
            ("el dia primero", "el dia primero", "XXXX-XX-01", august),
            ("EL DÍA PRIMERO", "EL DÍA PRIMERO", "XXXX-XX-01", august),
            ("del día primero", "del día primero", "XXXX-XX-01", august),
            ("reunión el día primero", "el día primero", "XXXX-XX-01", august),
            ("el día primero de mayo", "el día primero de mayo", "XXXX-05-01", may),
        ] {
            let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T12:00"));
            let rows: Vec<_> = times
                .spans
                .iter()
                .map(|(i, s)| (&text[s.range()], times.get(i)))
                .map(|(surface, m)| (surface, m.kind, m.timex, m.start))
                .collect();
            assert_eq!(rows, [(span, TimeKind::Date, timex, start)], "{mode} {text}");
        }
    }
}
