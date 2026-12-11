//! A Spanish half past said without an hour unit (`a las 9 y media`) in a
//! query: the clock stays a clock, and a number that counts something
//! (`dos y media personas`) opens none.

use turbo_analysis_layers::TimeKind;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload, TemporalFilter};

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// The one temporal filter of `query`: its surface, comparison and payload.
fn only(analyzer: &OnePassQueryAnalyzer, query: &str) -> (String, QueryComparisonOp, TemporalFilter) {
    let plan = analyzer.analyze(query).unwrap();
    let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
    (f.surface.clone(), f.comparison, t.clone())
}

const fn at(hour: i64, minute: i64) -> i64 {
    hour * 3600 + minute * 60
}

#[test]
fn a_half_past_without_a_unit_is_a_clock() {
    let analyzer = analyzer();
    for (query, surface, start) in [
        ("a las 9 y media", "9 y media", at(9, 30)),
        ("a las nueve y media", "nueve y media", at(9, 30)),
        ("cita a las tres y media", "tres y media", at(3, 30)),
        ("la una y media", "una y media", at(1, 30)),
        ("a las 21 y media", "21 y media", at(21, 30)),
        ("A LAS NUEVE Y MEDIA", "NUEVE Y MEDIA", at(9, 30)),
        ("a las nueve y medi\u{0301}a", "nueve y medi\u{0301}a", at(9, 30)),
        // A part of the day after `de` sets the half of the day, with or
        // without the article before the hour.
        ("las 3 y media de la tarde", "3 y media de la tarde", at(15, 30)),
        ("nueve y media de la noche", "nueve y media de la noche", at(21, 30)),
        ("a las 12 y media pm", "12 y media pm", at(12, 30)),
        // After its article the hour is a clock whatever word follows.
        ("a las tres y media puedes llamarme", "tres y media", at(3, 30)),
        ("vuelos a las 9 y media baratos", "9 y media", at(9, 30)),
        // The grammar reads this as a clock in a document too. The count
        // of hours is said with its unit: see the duration below.
        ("a las seis y media de una cirug\u{00ed}a", "seis y media", at(6, 30)),
        // With no article, the clause may end or a time word may follow.
        ("nueve y media, plaza mayor", "nueve y media", at(9, 30)),
        ("nueve y media\nplaza mayor", "nueve y media", at(9, 30)),
        ("nueve y media con retraso", "nueve y media", at(9, 30)),
        ("12 y media pm", "12 y media pm", at(12, 30)),
    ] {
        let (found, comparison, t) = only(&analyzer, query);
        assert_eq!((found.as_str(), comparison), (surface, QueryComparisonOp::Range), "{query}");
        assert_eq!(
            (t.kind, t.start_epoch_seconds, t.end_epoch_seconds),
            (TimeKind::Time, Some(start), Some(start + 60)),
            "{query}"
        );
    }
    let (surface, _, t) = only(&analyzer, "a las 6 horas y media de una cirug\u{00ed}a");
    assert_eq!((surface.as_str(), t.kind, t.duration_ms), ("6 horas y media", TimeKind::Duration, Some(23_400_000)));
}

#[test]
fn a_half_past_keeps_its_day_and_its_comparison() {
    let analyzer = analyzer();
    let day = |date: &str| DateTime::parse(&format!("{date}T00:00")).unwrap().local_seconds();
    for (query, start) in [
        ("hoy a las nueve y media", day("2026-07-14") + at(9, 30)),
        ("lunes a las 3 y media", day("2026-07-20") + at(3, 30)),
        ("nueve y media del lunes", day("2026-07-20") + at(9, 30)),
        ("nueve y media del 15 de mayo", day("2027-05-15") + at(9, 30)),
        ("nueve y media hoy", day("2026-07-14") + at(9, 30)),
        ("el 15 de mayo a las 9 y media", day("2027-05-15") + at(9, 30)),
    ] {
        let (surface, comparison, t) = only(&analyzer, query);
        assert_eq!(surface, query.trim_start_matches("el "), "{query}");
        assert_eq!(comparison, QueryComparisonOp::Range, "{query}");
        assert_eq!(
            (t.kind, t.start_epoch_seconds, t.end_epoch_seconds),
            (TimeKind::DateTime, Some(start), Some(start + 60)),
            "{query}"
        );
    }

    use QueryComparisonOp::{Gt, Lt, Range};
    for (query, comparison, start, end) in [
        ("antes de las 9 y media", Lt, None, Some(at(9, 30))),
        ("despu\u{00e9}s de las nueve y media", Gt, Some(at(9, 30)), None),
        ("m\u{00e1}s tarde que las 2 y media", Gt, Some(at(2, 30)), None),
        ("entre las tres y media y las cinco", Range, Some(at(3, 30)), Some(at(5, 0))),
        ("entre las 9 y media y las 14 h", Range, Some(at(9, 30)), Some(at(14, 0))),
        ("de 9 y media a 14", Range, Some(at(9, 30)), Some(at(14, 0))),
    ] {
        let (surface, found, t) = only(&analyzer, query);
        assert_eq!((surface.as_str(), found), (query, comparison), "{query}");
        assert_eq!((t.kind, t.start_epoch_seconds, t.end_epoch_seconds), (TimeKind::TimeRange, start, end), "{query}");
    }
}

/// With no article before it the number can count what follows, and a
/// `media` that is not the half of an hour opens nothing.
#[test]
fn a_counted_number_and_a_half_opens_no_clock() {
    let analyzer = analyzer();
    for query in [
        "dos y media personas",
        "tres y media kilos",
        "2 y media kilos",
        "dos y media veces",
        "dos y media\tveces",
        "dos y media\u{00a0}veces",
        "dos y media de az\u{00fa}car",
        "dos y media del total",
        "a las 9 y media %",
        "a las 9 y media % de ocupaci\u{00f3}n",
        "a las 9 o media",
        "a las y media",
    ] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
    }
}
