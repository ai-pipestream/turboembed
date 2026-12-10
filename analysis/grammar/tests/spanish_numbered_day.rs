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
