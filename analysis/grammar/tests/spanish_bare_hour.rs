use turbo_analysis::ViewId;
use turbo_analysis_layers::TimeKind;
use turbo_grammar::TimeAnnotator;
use turbo_grammar::time::zone::Region;

#[test]
fn a_number_before_a_counted_noun_is_no_clock() {
    let annotator = TimeAnnotator::spanish();
    for text in [
        "a las dos personas",
        "dio de comer a las dos personas",
        "a las 2 personas",
        "a las 3 familias",
        "a las dos centrales",
        "a las dos zona norte",
        "A LAS DOS NIÑAS",
        "Se lo entregó a las dos empresas.",
        "a las 2\u{a0}organizaciones",
        "a las 3 por ciento",
        "a las 3%",
    ] {
        let times = annotator.find(text, ViewId::SOURCE, None);
        assert!(times.kind.is_empty(), "{text}: {:?}", times.kind);
    }
}

#[test]
fn bare_hours_keep_clock_endings_and_explicit_times() {
    let annotator = TimeAnnotator::spanish().with_time_zones(Region::Unspecified);
    for (text, span, timex) in [
        ("a las dos", "dos", "T02"),
        ("a las dos.", "dos", "T02"),
        ("¿A las 2?", "2", "T02"),
        ("A las dos, salimos.", "dos", "T02"),
        ("a las dos de la tarde", "dos de la tarde", "T14"),
        ("a las dos y media", "dos y media", "T02:30"),
        ("a las dos menos cuarto", "dos menos cuarto", "T01:45"),
        ("a las dos en punto", "dos en punto", "T02"),
        ("a las 14 en Madrid", "14", "T14"),
        ("a las 14.45 llegaron", "14.45", "T14:45"),
        ("a las 2 UTC+2", "2 UTC+2", "T02+02:00"),
        ("a las dos EST", "dos EST", "T02-05:00"),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, None);
        let rows: Vec<_> =
            times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex)).collect();
        assert_eq!(rows, [(span, TimeKind::Time, timex)], "{text}");
    }
}
