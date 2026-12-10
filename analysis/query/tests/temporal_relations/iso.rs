use super::*;

#[test]
fn on_leaves_the_iso_timestamp_at_its_document_offsets() {
    use turbo_analysis::ViewId;
    use turbo_grammar::TimeAnnotator;

    let analyzer = on_2026_07_14();
    let grammar = TimeAnnotator::english();
    let start = local("2016-07-14T15:00");
    let end = local("2016-07-14T15:01");
    let stamp = "2016-07-14T15:00";
    for prefix in ["on ", "x on ", "mail\n> on ", "café ON "] {
        let text = format!("{prefix}{stamp}");
        let times = grammar.find(&text, ViewId::SOURCE, None);
        assert_eq!(times.spans.len(), 1, "{text}");
        let (_, span) = times.spans.iter().next().unwrap();
        assert_eq!(span.range(), prefix.len()..text.len(), "{text}");
        assert_eq!(row(&analyzer, &text), (stamp.into(), QueryComparisonOp::Range, start, end, Relation::None));
    }
    assert_eq!(row(&analyzer, "on monday").0, "on monday");
}

#[test]
fn timestamp_span_does_not_consume_on_or_drop_a_comparison() {
    let analyzer = on_2026_07_14();
    for stamp in ["2016-07-14T15:00Z", "2016-07-14T15:00:30.5+02:00"] {
        assert_eq!(row(&analyzer, &format!("on {stamp}")), row(&analyzer, stamp));
        assert_eq!(row(&analyzer, &format!("on >= {stamp}")), row(&analyzer, &format!(">= {stamp}")));
    }
    for query in ["on 2016-07-14", "during 2016-07-14T15:00", "in 2016-07-14T15:00"] {
        assert_eq!(row(&analyzer, query).0, query);
    }
}
