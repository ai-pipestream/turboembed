use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeGrain, TimeKind};
use turbo_grammar::TimeAnnotator;

#[test]
fn spanish_weekends_follow_the_iso_week_across_month_and_year_boundaries() {
    let annotator = TimeAnnotator::spanish();
    for (reference, saturday, monday, timex) in [
        ("2026-07-14T12:00", "2026-07-18T00:00", "2026-07-20T00:00", "2026-W29-WE"),
        ("2026-01-31T12:00", "2026-01-31T00:00", "2026-02-02T00:00", "2026-W05-WE"),
        ("2021-01-03T23:59", "2021-01-02T00:00", "2021-01-04T00:00", "2020-W53-WE"),
    ] {
        for phrase in ["fin de semana", "el fin de semana", "este fin de semana", "finde", "el finde"] {
            let text = format!("¿Reservamos {phrase}?");
            let times = annotator.find(&text, ViewId::SOURCE, DateTime::parse(reference));
            assert_eq!(times.kind, [TimeKind::DateRange], "{text}");
            assert_eq!(times.grain, [TimeGrain::Weekend], "{text}");
            assert_eq!(times.start, [DateTime::parse(saturday).map(|date| date.local_seconds())], "{text}");
            assert_eq!(times.end, [DateTime::parse(monday).map(|date| date.local_seconds())], "{text}");
            let (i, span) = times.spans.iter().next().unwrap();
            assert_eq!(&text[span.range()], phrase);
            assert_eq!(times.get(i).timex, timex);
        }
    }
}

#[test]
fn plural_weekends_keep_recurrence_context() {
    let annotator = TimeAnnotator::spanish();
    let reference = DateTime::parse("2026-07-14T12:00");
    let times = annotator.find("todos los fines de semana", ViewId::SOURCE, reference);
    assert_eq!(times.kind, [TimeKind::Set]);
    assert!(annotator.find("fines de semana", ViewId::SOURCE, reference).kind.is_empty());
}
