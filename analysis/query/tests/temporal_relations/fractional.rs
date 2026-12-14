use super::*;

/// A fraction of a second (or of a minute) keeps the sign and the
/// instant at second grain: it never widens to the whole day.
#[test]
fn fractional_timestamps_keep_their_sign_at_the_whole_second() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte, Range};
    use Relation::{After, Before, None as Plain, Since, Until};
    let at = local("2026-07-14T15:00:00");
    check(&[
        ("> 2026-07-14T15:00:00.123Z", Gt, at, None, After),
        ("< 2026-07-14T15:00:00.123Z", Lt, None, at, Before),
        (">=2026-07-14T15:00:00,5", Gte, at, None, Since),
        ("<= 2026-07-14T15:00:00.123+02:00", Lte, None, at, Until),
        ("2026-07-14T15:00:00.123Z", Range, at, local("2026-07-14T15:00:01"), Plain),
        ("> 2026-07-14T09:30,5Z", Gt, local("2026-07-14T09:30:30"), None, After),
    ]);
}

#[test]
fn a_fractional_literal_never_leaves_a_date_prefix_filter() {
    let analyzer = on_2026_07_14();
    for (query, expected) in [
        ("> 2024-01-01T12:00:00.1Z.2; meet at 3pm", &["3pm"][..]),
        ("2024-01-01T12:00:00.1Z,2", &[]),
        ("2024-01-01T12:00:00.1Z,2:35pm", &["2024-01-01T12:00:00.1Z", "2:35pm"]),
        ("2024-01-01T12:00:00.1Z,2pm", &["2024-01-01T12:00:00.1Z", "2pm"]),
        ("2024-01-01T12:00:00.1Z,2pmx", &[]),
        ("2024-01-01T12:00:00.1Z,2p.m.", &["2024-01-01T12:00:00.1Z", "2p.m."]),
        ("2024-01-01T12:00:00.1Z,2p.m", &["2024-01-01T12:00:00.1Z", "2p.m"]),
        ("2024-01-01T12:00:00.1Z,2a.m.", &["2024-01-01T12:00:00.1Z", "2a.m."]),
        ("2024-01-01T12:00:00.1Z,2a.m", &["2024-01-01T12:00:00.1Z", "2a.m"]),
        ("2024-01-01T12:00:00.1Z,2 p. m.", &["2024-01-01T12:00:00.1Z", "2 p. m."]),
        ("2024-01-01T12:00:00.1Z,2:35 p.m.", &["2024-01-01T12:00:00.1Z", "2:35 p.m."]),
        ("2024-01-01T12:00:00.1Z,2\u{a0}pm", &["2024-01-01T12:00:00.1Z", "2\u{a0}pm"]),
        ("2024-01-01; meet at 3pm", &["2024-01-01", "3pm"]),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let got: Vec<_> = plan
            .filters
            .iter()
            .filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)))
            .map(|f| &query[f.span.range()])
            .collect();
        assert_eq!(got, expected, "{query}");
    }
}
