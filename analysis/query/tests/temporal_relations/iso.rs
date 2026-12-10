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

/// Relational words on an ISO timestamp agree with its sign and with a clock
/// time: the written timestamp is an instant, and both prefix and trailing
/// relations keep their surface and relation.
#[test]
fn relations_on_an_iso_timestamp_agree_with_its_sign() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    use Relation::{After, Before, Since, Until};
    let at = local("2026-07-14T15:00");
    let at_30 = local("2026-07-14T15:00:30");
    check(&[
        ("> 2026-07-14T15:00", Gt, at, None, After),
        ("after 15:00", Gt, THREE_PM, None, After),
        ("after 2026-07-14T15:00", Gt, at, None, After),
        ("after 2026-07-14T15:00:30", Gt, at_30, None, After),
        ("not > 2026-07-14T15:00", Lte, None, at, Until),
        ("not after 15:00", Lte, None, THREE_PM, Until),
        ("not after 2026-07-14T15:00", Lte, None, at, Until),
        ("no later than 15:00", Lte, None, THREE_PM, Until),
        ("no later than 2026-07-14T15:00", Lte, None, at, Until),
        ("no earlier than 2026-07-14T15:00", Gte, at, None, Since),
        ("2026-07-14T15:00 or later", Gte, at, None, Since),
        ("2026-07-14T15:00 and later", Gte, at, None, Since),
        ("2026-07-14T15:00 or after", Gte, at, None, Since),
        ("2026-07-14T15:00 and after", Gte, at, None, Since),
        ("2026-07-14T15:00 or earlier", Lte, None, at, Until),
        ("later than 2026-07-14T15:00", Gt, at, None, After),
        ("earlier than 2026-07-14T15:00", Lt, None, at, Before),
        ("as late as 2026-07-14T15:00", Lte, None, at, Until),
        ("as early as 2026-07-14T15:00", Gte, at, None, Since),
        ("by 2026-07-14T15:00", Lt, None, at, Before),
        ("since 2026-07-14T15:00", Gte, at, None, Since),
        ("until 2026-07-14T15:00", Lt, None, at, Before),
        ("antes de 2026-07-14T15:00", Lt, None, at, Before),
        ("anterior a 2026-07-14T15:00", Lt, None, at, Before),
        ("después de 2026-07-14T15:00", Gt, at, None, After),
        ("posterior a 2026-07-14T15:00", Gt, at, None, After),
        ("desde 2026-07-14T15:00", Gte, at, None, Since),
        ("a partir de 2026-07-14T15:00", Gte, at, None, Since),
        ("hasta 2026-07-14T15:00", Lt, None, at, Before),
        ("2026-07-14T15:00 o posterior", Gte, at, None, Since),
        ("2026-07-14T15:00 o más tarde", Gte, at, None, Since),
        ("2026-07-14T15:00 y más tarde", Gte, at, None, Since),
        ("2026-07-14T15:00 o después", Gte, at, None, Since),
        ("2026-07-14T15:00 y después", Gte, at, None, Since),
        // Zoned timestamps keep the same instant bounds.
        ("2026-07-14T15:00Z or later", Gte, at, None, Since),
        ("after 2026-07-14T15:00+02:00", Gt, at, None, After),
    ]);
    let spanish = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    for (query, op, start, end, relation) in [
        ("tan tarde como 2026-07-14T15:00", Lte, None, at, Until),
        ("tan temprano como 2026-07-14T15:00", Gte, at, None, Since),
    ] {
        assert_eq!(row(&spanish, query), (query.to_owned(), op, start, end, relation), "{query}");
    }
}

/// Trailing relation words do not attach across a line break or when they
/// open a following phrase (`or later today`, `y después de ...`).
#[test]
fn trailing_iso_timestamp_relations_stop_at_clause_boundaries() {
    use QueryComparisonOp::{Lt, Range};
    use Relation::{Before, None as Plain};
    let analyzer = on_2026_07_14();
    let at = local("2026-07-14T15:00");
    let end = local("2026-07-14T15:01");
    for query in [
        "2026-07-14T15:00\nor later",
        "2026-07-14T15:00 or later meetings",
        "2026-07-14T15:00 or earlier meetings",
        "2026-07-14T15:00 o más tarde meetings",
        "2026-07-14T15:00 o posterior meetings",
    ] {
        assert_eq!(row(&analyzer, query), ("2026-07-14T15:00".to_owned(), Range, at, end, Plain), "{query:?}");
    }
    // A leading `before` takes precedence over a trailing `or earlier`.
    assert_eq!(
        row(&analyzer, "before 2026-07-14T15:00 or earlier"),
        ("before 2026-07-14T15:00".to_owned(), Lt, None, at, Before)
    );
    // `o más tarde hoy` starts the next mention rather than binding the
    // timestamp; the suffix must not swallow it into an overlapping bound.
    let rows = filters(&analyzer, "2026-07-14T15:00 o más tarde hoy");
    assert_eq!(
        rows,
        [
            ("2026-07-14T15:00".to_owned(), Range, at, end),
            ("más tarde hoy".to_owned(), Range, local("2026-07-14T12:00"), local("2026-07-15T00:00")),
        ]
    );
    // `y después de` starts the next mention rather than binding the timestamp.
    let rows = filters(&analyzer, "2026-07-14T15:00 y después de 2016");
    assert_eq!(
        rows,
        [
            ("2026-07-14T15:00".to_owned(), Range, at, end),
            ("después de 2016".to_owned(), QueryComparisonOp::Gte, local("2017-01-01T00:00"), None),
        ]
    );
}
