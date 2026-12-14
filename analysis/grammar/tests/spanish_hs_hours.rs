use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeKind};
use turbo_grammar::TimeAnnotator;

#[test]
fn hs_counts_hours_in_the_document_grammar() {
    let annotator = TimeAnnotator::spanish();
    let reference = DateTime::parse("2026-07-14T12:00");
    for (text, surface, value) in [
        ("las 15 hs", "15 hs", "PT15H"),
        ("15 hs", "15 hs", "PT15H"),
        ("15hs", "15hs", "PT15H"),
        ("15 HS", "15 HS", "PT15H"),
        ("tres hs", "tres hs", "PT3H"),
        ("mas de 3 hs", "mas de 3 hs", "PT3H"),
        ("menos de 3 hs", "menos de 3 hs", "PT3H"),
        ("3 hs y media", "3 hs y media", "PT3.5H"),
        // Control: the longer abbreviation keeps its reading.
        ("15 hrs", "15 hrs", "PT15H"),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, reference);
        let rows: Vec<_> =
            times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex)).collect();
        assert_eq!(rows, [(surface, TimeKind::Duration, value)], "{text}");
    }
}
