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
    // `y después de` and `o después de` start the next mention.
    for query in ["2026-07-14T15:00 y después de 2016", "2026-07-14T15:00 o después de 2016"] {
        let rows = filters(&analyzer, query);
        assert_eq!(
            rows,
            [
                ("2026-07-14T15:00".to_owned(), Range, at, end),
                ("después de 2016".to_owned(), QueryComparisonOp::Gte, local("2017-01-01T00:00"), None),
            ],
            "{query}"
        );
    }
}

/// A line break before `or` keeps the relation off the value, for a clock
/// as for a timestamp. One inside `or later` leaves the two words the
/// suffix of a clock. A hyphen joins `later` to the next word, so the
/// timestamp or clock before it stays plain and no filter overlaps another.
#[test]
fn trailing_relations_at_line_breaks_and_hyphens() {
    use QueryComparisonOp::{Gt, Gte, Lte, Range};
    use Relation::{None as Plain, Since};
    let analyzer = on_2026_07_14();
    let (three, four, five) = (Some(54_000), Some(57_600), Some(61_200));
    for query in ["3pm\nor later", "3pm\r\nor later", "3pm\nor\nlater"] {
        assert_eq!(row(&analyzer, query), ("3pm".to_owned(), Range, three, four, Plain), "{query:?}");
    }
    for query in ["3pm or\nlater", "3pm or\r\nlater"] {
        assert_eq!(row(&analyzer, query), (query.to_owned(), Gte, three, None, Since), "{query:?}");
    }
    let stamp = (Range, local("2026-07-14T15:00"), local("2026-07-14T15:01"));
    for (query, first, first_row) in [
        ("3pm or later-than 5pm", "3pm", (Range, three, four)),
        ("2026-07-14T15:00 or later-than 5pm", "2026-07-14T15:00", stamp),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let rows: Vec<_> = plan
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
                (f.surface.as_str(), (f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
            })
            .collect();
        assert_eq!(rows, [(first, first_row), ("later-than 5pm", (Gt, five, None))], "{query}");
    }
    // `or earlier` ends its clause before `and` or `or`, as it does after a clock.
    for query in ["2026-07-14T15:00 or earlier and 2026-07-15", "2026-07-14T15:00 or earlier or 2026-07-15"] {
        let plan = analyzer.analyze(query).unwrap();
        let [bound, day] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        assert_eq!((bound.surface.as_str(), bound.comparison), ("2026-07-14T15:00 or earlier", Lte), "{query}");
        assert_eq!((day.surface.as_str(), day.comparison), ("2026-07-15", Range), "{query}");
    }
}

/// A full ISO instant takes the same relation a clock does, including a
/// combining accent on `más`, and a bare date keeps its year.
#[test]
fn iso_and_spanish_suffixes_match_the_clock_relation() {
    use QueryComparisonOp::{Eq, Gte, Lte, Range};
    use Relation::{After, None as Plain, Since, Until};
    use turbo_analysis_layers::TimeKind;
    let analyzer = on_2026_07_14();
    let instant = local("2026-05-15T14:00:00");
    let day = local("2026-05-15T00:00");
    let day_end = local("2026-05-16T00:00");
    let clock_later = row(&analyzer, "14:00 or later");
    let clock_earlier = row(&analyzer, "14:00 or earlier");
    assert_eq!((clock_later.1, clock_later.4), (Gte, Since));
    assert_eq!((clock_earlier.1, clock_earlier.4), (Lte, Until));
    for (query, op, relation) in [
        ("2026-05-15T14:00:00Z or later", Gte, Since),
        ("2026-05-15T14:00:00Z and later", Gte, Since),
        ("2026-05-15T14:00:00Z and after", Gte, Since),
        ("2026-05-15T14:00:00+02:00 or later", Gte, Since),
    ] {
        assert_eq!(row(&analyzer, query), (query.to_owned(), op, instant, None, relation), "{query}");
        assert_eq!((op, relation), (clock_later.1, clock_later.4), "{query}");
    }
    let earlier = "2026-05-15T14:00:00Z or earlier";
    assert_eq!(row(&analyzer, earlier), (earlier.to_owned(), Lte, None, instant, Until));
    assert_eq!((Lte, Until), (clock_earlier.1, clock_earlier.4));

    let spanish = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    for az in [&analyzer, &spanish] {
        for query in [
            "2026-05-15 o posterior",
            "2026-05-15 o más tarde",
            "2026-05-15 y más tarde",
            "2026-05-15 o después",
            "2026-05-15 y después",
            "2026-05-15 o ma\u{0301}s tarde",
            "2026-05-15 y ma\u{0301}s tarde",
            "2026-05-15 o despue\u{0301}s",
            "2026-05-15 y despue\u{0301}s",
        ] {
            assert_eq!(row(az, query), (query.to_owned(), Gte, day, None, Since), "{query}");
        }
        for query in [
            "2026-05-15\no posterior",
            "2026-05-15\no más tarde",
            "2026-05-15\no ma\u{0301}s tarde",
            "2026-05-15; o posterior",
            "2026-05-15; o más tarde",
            "2026-05-15\nor later",
            "2026-05-15T14:00:00Z\nor earlier",
        ] {
            let (surface, op, start, end, relation) = row(az, query);
            let (want_surface, want_start, want_end) = if query.contains('T') {
                ("2026-05-15T14:00:00Z", instant, local("2026-05-15T14:00:01"))
            } else {
                ("2026-05-15", day, day_end)
            };
            assert_eq!(
                (surface.as_str(), op, start, end, relation),
                (want_surface, Range, want_start, want_end, Plain),
                "{query:?}"
            );
        }
    }

    for (query, op, start, end, relation) in [
        ("anterior a 2026-05-15", QueryComparisonOp::Lt, None, day, Relation::Before),
        ("anterior al 2026-05-15", QueryComparisonOp::Lt, None, day, Relation::Before),
        ("posterior del 2026-05-15", Gte, day_end, None, After),
        ("a partir del 2026-05-15", Gte, day, None, Since),
        ("tan temprano como 2026-05-15", Gte, day, None, Since),
        ("tan pronto como 2026-05-15", Gte, day, None, Since),
    ] {
        assert_eq!(row(&spanish, query), (query.to_owned(), op, start, end, relation), "{query}");
    }
    // A cue that is not a relation stays free text on the plain date.
    for (query, free) in [("tan pronto 2026-05-15", "tan pronto"), ("noticia 2026-05-15", "noticia")] {
        let plan = analyzer.analyze(query).unwrap();
        assert_eq!(row(&analyzer, query), ("2026-05-15".to_owned(), Range, day, day_end, Plain), "{query}");
        assert_eq!(plan.free_text, free, "{query}");
    }

    // `o posterior a` does not swallow the following time.
    let plan = analyzer.analyze("2026-05-15 o posterior a 2016").unwrap();
    let got: Vec<_> = plan
        .filters
        .iter()
        .map(|f| {
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{f:?}") };
            (f.surface.as_str(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation)
        })
        .collect();
    assert_eq!(
        got,
        [("2026-05-15", Range, day, day_end, Plain), ("posterior a 2016", Gte, local("2017-01-01T00:00"), None, After),]
    );
    assert!(plan.filters[0].span.end <= plan.filters[1].span.start);

    for query in ["3 hours or later", "3 hours or earlier", "2 days or later"] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!(filter.comparison, Eq, "{query}");
        assert_eq!(t.kind, TimeKind::Duration, "{query}");
        assert_eq!(t.modifier.relation, Plain, "{query}");
        assert!(
            plan.free_text.split_whitespace().any(|w| w == "later" || w == "earlier"),
            "{query}: {}",
            plan.free_text
        );
    }
    assert_eq!(row(&analyzer, "3 hours or more").1, Gte);

    let marked = "café 2026-05-15 o ma\u{0301}s tarde";
    let plan = analyzer.analyze(marked).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    let table = turbo_analysis::OffsetTable::build(marked);
    for at in [filter.span.start, filter.span.end, filter.value_span.start, filter.value_span.end] {
        assert!(marked.is_char_boundary(at as usize), "{at}");
        let utf16 = table.to_utf16(marked, at);
        let points = table.to_code_point(marked, at);
        assert_eq!(table.from_utf16(marked, utf16).unwrap(), at);
        assert_eq!(table.from_code_point(marked, points).unwrap(), at);
    }
    assert_eq!(&marked[filter.span.range()], filter.surface);
    assert!(filter.surface.contains('\u{0301}'));
}
