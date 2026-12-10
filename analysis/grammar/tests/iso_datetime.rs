use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::{DateTime, TimeGrain, TimeKind};
use turbo_grammar::{TimeAnnotator, time::zone::Region};

#[test]
fn iso_timestamps_are_one_literal_with_the_written_clock() {
    for grammar in [TimeAnnotator::english, TimeAnnotator::spanish, TimeAnnotator::dutch] {
        for zones in [false, true] {
            let a = if zones { grammar().with_time_zones(Region::Unspecified) } else { grammar() };
            for (stamp, expected, clock) in [
                ("2024-01-01T12:00:00", "2024-01-01T12:00:00", "2024-01-01T12:00:00"),
                ("2024-03-05T09:15:00", "2024-03-05T09:15:00", "2024-03-05T09:15:00"),
                ("2024-01-01T12:34:56+02:00", "2024-01-01T12:34:56+02:00", "2024-01-01T12:34:56"),
                ("2024-01-01T12:34:56", "2024-01-01T12:34:56", "2024-01-01T12:34:56"),
                ("2024-01-01T12:00", "2024-01-01T12:00", "2024-01-01T12:00"),
                ("2024-01-01T12:00:00Z", "2024-01-01T12:00:00Z", "2024-01-01T12:00:00"),
                ("2024-01-01T12:00:00.125", "2024-01-01T12:00:00.125", "2024-01-01T12:00:00"),
                ("2024-01-01T12:00:00,5", "2024-01-01T12:00:00.5", "2024-01-01T12:00:00"),
                ("2024-01-01T12:00:00.123Z", "2024-01-01T12:00:00.123Z", "2024-01-01T12:00:00"),
                ("2024-01-01T12:00:00,25+02:00", "2024-01-01T12:00:00.25+02:00", "2024-01-01T12:00:00"),
                ("2024-01-01T12:30,5", "2024-01-01T12:30:30", "2024-01-01T12:30:30"),
                ("2024-01-01T12:30.25Z", "2024-01-01T12:30:15Z", "2024-01-01T12:30:15"),
                ("2024-02-29T00:07-03:30", "2024-02-29T00:07-03:30", "2024-02-29T00:07"),
                (
                    "2024-01-01T12:00:00 UTC",
                    if zones { "2024-01-01T12:00:00Z" } else { "2024-01-01T12:00:00" },
                    "2024-01-01T12:00:00",
                ),
            ] {
                let text = format!("créé ({stamp}) by job");
                let rows = a.find(&text, ViewId::SOURCE, None);
                assert_eq!(rows.check(), Ok(()));
                assert_eq!(rows.len(), 1, "{text}");
                let (i, span) = rows.spans.iter().next().unwrap();
                let row = rows.get(i);
                let source = if zones { stamp } else { stamp.trim_end_matches(" UTC") };
                assert_eq!(
                    (&text[span.range()], row.kind, row.timex),
                    (source, TimeKind::DateTime, expected),
                    "{text}"
                );
                assert_eq!(row.grain, if clock.len() == 16 { TimeGrain::Minute } else { TimeGrain::Second });
                assert_eq!(row.start, Some(DateTime::parse(clock).unwrap().local_seconds()));
                assert!(!row.ambiguous);
            }
        }
    }
}

#[test]
fn invalid_or_embedded_timestamp_never_contributes_a_clock_fragment() {
    for a in [TimeAnnotator::english(), TimeAnnotator::spanish(), TimeAnnotator::dutch()] {
        for invalid in [
            "2024-02-30T12:00:00",
            "2024-01-01T12:99:00",
            "2024-01-01T12:00:00+14:30",
            "2024-01-01T12:00:00+02:6",
            "2024-01-01T12:00:00+2:30",
            "-2024-01-01T12:00:00",
            "2024-01-01T12:00:00.12a",
            "2024-01-01T12:00:00.1.2",
            "2024-01-01T12:30,5x",
            "id2024-01-01T12:00:00",
            "2024-01-01T12:00:00_id",
            "https://example.org/2024-01-01T12:00:00",
        ] {
            let text = format!("{invalid}; 18:35");
            let rows = a.find(&text, ViewId::SOURCE, None);
            let got: Vec<_> = rows.spans.iter().map(|(i, s)| (&text[s.range()], rows.get(i).timex)).collect();
            assert_eq!(got, [("18:35", "T18:35")], "{text}");
        }
        let text = "2024-01-01 12:00:00; 18:35";
        let rows = a.find(text, ViewId::SOURCE, None);
        let got: Vec<_> = rows.spans.iter().map(|(i, s)| (&text[s.range()], rows.get(i).timex)).collect();
        assert_eq!(got, [("2024-01-01 12:00:00", "2024-01-01T12:00:00"), ("18:35", "T18:35")]);
    }
}

#[test]
fn timestamps_and_surrounding_clocks_stay_in_source_order() {
    let text = "À 18:35; 2024-01-01T09:15:00Z,2024-01-02T12:30+0545. 19:45";
    for a in [TimeAnnotator::english(), TimeAnnotator::spanish(), TimeAnnotator::dutch()] {
        let rows = a.find(text, ViewId::SOURCE, None);
        let got: Vec<_> = rows.spans.iter().map(|(i, s)| (&text[s.range()], rows.get(i).timex)).collect();
        assert_eq!(
            got,
            [
                ("18:35", "T18:35"),
                ("2024-01-01T09:15:00Z", "2024-01-01T09:15:00Z"),
                ("2024-01-02T12:30+0545", "2024-01-02T12:30+05:45"),
                ("19:45", "T19:45")
            ]
        );
    }
}

fn assert_malformed_timestamp_is_reserved(stamp: &str) {
    let text = format!("{stamp}; 18:35");
    for grammar in [TimeAnnotator::english, TimeAnnotator::spanish, TimeAnnotator::dutch] {
        for zones in [false, true] {
            let a = if zones { grammar().with_time_zones(Region::Unspecified) } else { grammar() };
            let rows = a.find(&text, ViewId::SOURCE, None);
            let got: Vec<_> = rows.spans.iter().map(|(i, s)| (&text[s.range()], rows.get(i).timex)).collect();
            assert_eq!(got, [("18:35", "T18:35")], "{text}, named zones {zones}");
        }
    }
}

#[test]
fn decimal_inline_offsets_are_reserved() {
    for offset in ["+02:00.125", "+02:00,125", "+02.5", "-0230.5", "+02:00,18", "+02:00,125:00", "+02:00,18:45:99"] {
        assert_malformed_timestamp_is_reserved(&format!("2024-01-01T12:34:56{offset}"));
    }
}

#[test]
fn malformed_fraction_continuations_are_reserved() {
    for stamp in [
        "2024-01-01T12:00:00.1,2",
        "2024-01-01T12:00:00.1Z.2",
        "2024-01-01T12:00:00.1Z,2",
        "2024-01-01T12:00,1.2",
        "2024-01-01T12:00,1+02:00.2",
    ] {
        assert_malformed_timestamp_is_reserved(stamp);
    }
}

#[test]
fn a_fractional_timestamp_can_precede_a_comma_delimited_clock_or_date() {
    for grammar in [TimeAnnotator::english, TimeAnnotator::spanish, TimeAnnotator::dutch] {
        for stamp in ["2024-01-01T12:00:00.1", "2024-01-01T12:00:00.1Z", "2024-01-01T12:00:00.1+02:00"] {
            for next in ["18:45", "2024-01-02", "2024-01-02T12:00:00.2Z"] {
                let text = format!("{stamp},{next}");
                let rows = grammar().find(&text, ViewId::SOURCE, None);
                let spans: Vec<_> = rows.spans.iter().map(|(_, s)| &text[s.range()]).collect();
                assert_eq!(spans, [stamp, next], "{text}");
            }
        }
    }
}

#[test]
fn colon_after_t_is_reserved() {
    assert_malformed_timestamp_is_reserved("2024-01-01T:12:00:00");
}

#[test]
fn a_signed_timestamp_can_precede_a_comma_delimited_clock_or_date() {
    for grammar in [TimeAnnotator::english, TimeAnnotator::spanish, TimeAnnotator::dutch] {
        for zones in [false, true] {
            let a = if zones { grammar().with_time_zones(Region::Unspecified) } else { grammar() };
            for (stamp, timex, next, next_timex) in [
                ("2025-09-07T06:15-03:30", "2025-09-07T06:15-03:30", "18:45", "T18:45"),
                ("2025-09-07T06:15+0545", "2025-09-07T06:15+05:45", "2025-09-08", "2025-09-08"),
                ("2025-09-07T06:15-03:30", "2025-09-07T06:15-03:30", "2025-09-08T09:20Z", "2025-09-08T09:20Z"),
                ("2025-09-07T06:15:00+02", "2025-09-07T06:15:00+02:00", "19:45:30", "T19:45:30"),
            ] {
                for separator in [",", ", "] {
                    let text = format!("À ({stamp}{separator}{next}).");
                    let rows = a.find(&text, ViewId::SOURCE, None);
                    let got: Vec<_> = rows.spans.iter().map(|(i, s)| (&text[s.range()], rows.get(i).timex)).collect();
                    assert_eq!(got, [(stamp, timex), (next, next_timex)], "{text}, zones {zones}");
                }
            }
            let text = "À 2025-09-07T06:15-03:30,18:45: then 2025-09-08T07:15+02,2025-09-09.";
            let rows = a.find(text, ViewId::SOURCE, None);
            let spans: Vec<_> = rows.spans.iter().map(|(_, s)| &text[s.range()]).collect();
            assert_eq!(spans, ["2025-09-07T06:15-03:30", "18:45", "2025-09-08T07:15+02", "2025-09-09"]);
        }
    }
}

#[test]
fn a_zone_suffix_after_a_line_break_stays_off_the_timestamp() {
    for grammar in [TimeAnnotator::english, TimeAnnotator::spanish, TimeAnnotator::dutch] {
        let a = grammar().with_time_zones(Region::Unspecified);
        for (text, expected) in [
            ("Start: 2024-01-01T12:00:00\nEST cutoff applies", ("2024-01-01T12:00:00", "2024-01-01T12:00:00")),
            ("Start: 2024-01-01T12:00:00\n\nUTC time is used", ("2024-01-01T12:00:00", "2024-01-01T12:00:00")),
            ("Start: 2024-01-01T12:00:00\r\nUTC", ("2024-01-01T12:00:00", "2024-01-01T12:00:00")),
            ("Start: 2024-01-01T12:00:00\u{2028}UTC", ("2024-01-01T12:00:00", "2024-01-01T12:00:00")),
            ("Start: 2024-07-01T12:00:00\nLondon time", ("2024-07-01T12:00:00", "2024-07-01T12:00:00")),
            ("Start: 2024-01-01T12:00:00 UTC", ("2024-01-01T12:00:00 UTC", "2024-01-01T12:00:00Z")),
            ("Start: 2024-01-01T12:00:00\tUTC", ("2024-01-01T12:00:00\tUTC", "2024-01-01T12:00:00Z")),
        ] {
            let rows = a.find(text, ViewId::SOURCE, None);
            assert_eq!(rows.check(), Ok(()));
            let first = rows.spans.iter().next().map(|(i, s)| (&text[s.range()], rows.get(i).timex));
            assert_eq!(first, Some(expected), "{text:?}");
        }
    }
}

#[test]
fn compound_punctuation_leaves_an_unsigned_timestamp() {
    use turbo_analysis_layers::Relation;

    let annotator = TimeAnnotator::english();
    let stamp = "2026-07-14T15:00";
    let instant = DateTime::parse(stamp).unwrap().local_seconds();
    for punctuation in ["->", "<>", "=>", ">>="] {
        let text = format!("log {punctuation} {stamp}");
        let rows = annotator.find(&text, ViewId::SOURCE, None);
        assert_eq!(rows.len(), 1, "{text}");
        let (i, span) = rows.spans.iter().next().unwrap();
        let row = rows.get(i);
        assert_eq!(span.range(), text.len() - stamp.len()..text.len(), "{text}");
        assert_eq!(row.kind, TimeKind::DateTime, "{text}");
        assert_eq!(row.modifier.relation, Relation::None, "{text}");
        assert_eq!((row.start, row.end), (Some(instant), None), "{text}");
    }
}

#[test]
fn complete_operators_bound_a_zoned_timestamp() {
    use turbo_analysis_layers::Relation::{After, Before, Since, Until};

    let annotator = TimeAnnotator::english();
    for stamp in ["2026-07-14T15:00Z", "2026-07-14T15:00+02:00", "2026-07-14T15:00:30"] {
        // The row records the written wall time in local seconds; the zone
        // suffix does not shift it, so the expected instant parses the naive part.
        let naive = stamp.trim_end_matches('Z').split('+').next().unwrap();
        let instant = Some(DateTime::parse(naive).unwrap().local_seconds());
        for (operator, relation, start, end) in [
            ("> ", After, instant, None),
            (">=", Since, instant, None),
            ("< ", Before, None, instant),
            ("<=", Until, None, instant),
        ] {
            let text = format!("créé ({operator}{stamp})");
            let rows = annotator.find(&text, ViewId::SOURCE, None);
            assert_eq!(rows.len(), 1, "{text}");
            let (i, span) = rows.spans.iter().next().unwrap();
            let row = rows.get(i);
            assert_eq!(span.range(), "créé (".len()..text.len() - 1, "{text}");
            assert_eq!(row.kind, TimeKind::DateTimeRange, "{text}");
            assert_eq!((row.modifier.relation, row.start, row.end), (relation, start, end), "{text}");
        }
    }
}

#[test]
fn complete_operators_bound_the_written_timestamp() {
    use turbo_analysis_layers::Relation::{After, Before, Since, Until};

    let annotator = TimeAnnotator::english();
    let stamp = "2026-07-14T15:00";
    let instant = Some(DateTime::parse(stamp).unwrap().local_seconds());
    for (operator, relation, start, end) in [
        ("> ", After, instant, None),
        (">=", Since, instant, None),
        ("< ", Before, None, instant),
        ("<=", Until, None, instant),
    ] {
        let text = format!("créé ({operator}{stamp})");
        let rows = annotator.find(&text, ViewId::SOURCE, None);
        assert_eq!(rows.len(), 1, "{text}");
        let (i, span) = rows.spans.iter().next().unwrap();
        let row = rows.get(i);
        assert_eq!(span.range(), "créé (".len()..text.len() - 1, "{text}");
        assert_eq!(row.kind, TimeKind::DateTimeRange, "{text}");
        assert_eq!((row.modifier.relation, row.start, row.end), (relation, start, end), "{text}");
    }
}

/// A timestamp takes the operator rule every other time takes: a sign
/// glued after an operator character compares nothing.
#[test]
fn timestamps_and_other_times_share_the_operator_rule() {
    use turbo_analysis_layers::Relation::{self, After, None as Plain};

    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let relations = |annotator: &TimeAnnotator, text: &str| -> Vec<Relation> {
        let rows = annotator.find(text, ViewId::SOURCE, Some(reference));
        rows.spans.iter().map(|(i, _)| rows.get(i).modifier.relation).collect()
    };
    for annotator in [TimeAnnotator::english(), TimeAnnotator::spanish()] {
        for time in ["2016", "2026-07-14T15:00"] {
            for operator in ["->", "!>", "|>", "~>", "/>", "&>", "*>", "+>", "?>", "^>"] {
                let text = format!("x {operator} {time}");
                assert_eq!(relations(&annotator, &text), [Plain], "{text}");
            }
            let text = format!("x > {time}");
            assert_eq!(relations(&annotator, &text), [After], "{text}");
        }
    }
}

/// A fraction keeps the sign and bounds at the whole second, as the
/// same timestamp without one does.
#[test]
fn fractional_timestamps_keep_their_sign_at_the_whole_second() {
    use turbo_analysis_layers::Relation::{After, Before, Since, Until};

    let annotator = TimeAnnotator::english();
    for (stamp, clock) in [
        ("2026-07-14T15:00:00.123Z", "2026-07-14T15:00:00"),
        ("2026-07-14T15:00:00,5", "2026-07-14T15:00:00"),
        ("2026-07-14T15:00:00.123+02:00", "2026-07-14T15:00:00"),
        ("2026-07-14T09:30,5Z", "2026-07-14T09:30:30"),
    ] {
        let instant = Some(DateTime::parse(clock).unwrap().local_seconds());
        for (operator, relation, start, end) in [
            ("> ", After, instant, None),
            (">=", Since, instant, None),
            ("< ", Before, None, instant),
            ("<=", Until, None, instant),
        ] {
            let text = format!("créé ({operator}{stamp})");
            let rows = annotator.find(&text, ViewId::SOURCE, None);
            assert_eq!(rows.len(), 1, "{text}");
            let (i, span) = rows.spans.iter().next().unwrap();
            let row = rows.get(i);
            assert_eq!(span.range(), "créé (".len()..text.len() - 1, "{text}");
            assert_eq!(row.kind, TimeKind::DateTimeRange, "{text}");
            assert_eq!(row.grain, TimeGrain::Second, "{text}");
            assert_eq!((row.modifier.relation, row.start, row.end), (relation, start, end), "{text}");
        }
    }
}

/// The `>` that closes a markup tag is no sign: an exported timestamp
/// between tags stays the written instant. A `>` after a `<` that opens
/// no tag still compares.
#[test]
fn a_tag_closing_bracket_leaves_the_timestamp_unsigned() {
    use turbo_analysis_layers::Relation;

    for annotator in [TimeAnnotator::english(), TimeAnnotator::spanish()] {
        for (text, stamp) in [
            ("<updated>2026-07-14T15:00:00Z</updated>", "2026-07-14T15:00:00Z"),
            ("<lastmod>2026-07-14T15:00</lastmod>", "2026-07-14T15:00"),
            ("<td>2026-07-14T15:00</td>", "2026-07-14T15:00"),
            ("</b> 2026-07-14T15:00", "2026-07-14T15:00"),
            ("<time datetime=\"x\">2026-07-14T15:00</time>", "2026-07-14T15:00"),
        ] {
            let rows = annotator.find(text, ViewId::SOURCE, None);
            assert_eq!(rows.len(), 1, "{text}");
            let (i, span) = rows.spans.iter().next().unwrap();
            let row = rows.get(i);
            assert_eq!(&text[span.range()], stamp, "{text}");
            assert_eq!((row.kind, row.modifier.relation), (TimeKind::DateTime, Relation::None), "{text}");
        }
        for (text, sign, relation) in [
            ("1 < 2 > 2026-07-14T15:00", ">", Relation::After),
            ("<td> > 2026-07-14T15:00", ">", Relation::After),
            ("<td> <= 2026-07-14T15:00", "<=", Relation::Until),
        ] {
            let rows = annotator.find(text, ViewId::SOURCE, None);
            assert_eq!(rows.len(), 1, "{text}");
            let (i, span) = rows.spans.iter().next().unwrap();
            assert!(text[span.range()].starts_with(sign), "{text}");
            assert_eq!(rows.get(i).modifier.relation, relation, "{text}");
        }
    }
}

#[test]
fn a_fraction_can_precede_a_meridiem_clock() {
    let stamp = "2024-01-01T12:00:00.1Z";
    for clock in ["2pm", "2:35pm", "2:35AM", "2p.m.", "2p.m", "2a.m.", "2a.m", "2 p. m.", "2:35 p.m.", "2\u{a0}pm"] {
        let text = format!("{stamp},{clock}");
        let rows = TimeAnnotator::english().find(&text, ViewId::SOURCE, None);
        assert_eq!(rows.spans.iter().map(|(_, s)| &text[s.range()]).collect::<Vec<_>>(), [stamp, clock]);
    }
    assert_malformed_timestamp_is_reserved("2024-01-01T12:00:00.1Z,2pmx");
}

#[test]
fn date_free_offset_clocks_are_one_time_at_the_written_clock() {
    for grammar in [TimeAnnotator::english, TimeAnnotator::spanish, TimeAnnotator::dutch] {
        for zones in [false, true] {
            let a = if zones { grammar().with_time_zones(Region::Unspecified) } else { grammar() };
            for (stamp, expected, grain) in [
                ("15:00-05:00", "T15:00-05:00", TimeGrain::Minute),
                ("15:00:00-05:00", "T15:00:00-05:00", TimeGrain::Second),
                ("T15:00:00-05:00", "T15:00:00-05:00", TimeGrain::Second),
                ("15:00:00+02:00", "T15:00:00+02:00", TimeGrain::Second),
                ("15:00+02:00", "T15:00+02:00", TimeGrain::Minute),
                ("15:00+02", "T15:00+02:00", TimeGrain::Minute),
                ("15:00+0200", "T15:00+02:00", TimeGrain::Minute),
                ("15:00+14:00", "T15:00+14:00", TimeGrain::Minute),
                ("15:00Z", "T15:00Z", TimeGrain::Minute),
                ("15:00:00Z", "T15:00:00Z", TimeGrain::Second),
            ] {
                for reference in [None, Some(DateTime::parse("2026-07-14T00:00").unwrap())] {
                    let text = format!("créé ({stamp}) by job");
                    let rows = a.find(&text, ViewId::SOURCE, reference);
                    assert_eq!(rows.check(), Ok(()));
                    assert_eq!(rows.len(), 1, "{text}, zones {zones}");
                    let (i, span) = rows.spans.iter().next().unwrap();
                    let row = rows.get(i);
                    assert_eq!(
                        (&text[span.range()], row.kind, row.grain, row.timex),
                        (stamp, TimeKind::Time, grain, expected),
                        "{text}, zones {zones}"
                    );
                    assert_eq!((row.start, row.end), (Some(54_000), None), "{text}");
                    assert!(!row.ambiguous, "{text}");
                }
            }
        }
    }
}

#[test]
fn dash_ranges_and_malformed_offsets_keep_their_readings() {
    for grammar in [TimeAnnotator::english, TimeAnnotator::spanish, TimeAnnotator::dutch] {
        for zones in [false, true] {
            let a = if zones { grammar().with_time_zones(Region::Unspecified) } else { grammar() };
            // A dash whose second clock is a plain later time, stays as
            // written overnight, or is past the largest legal offset is a
            // range separator, and a bare hour after a dash is the range
            // shorthand, never an offset.
            for (text, timex) in [
                ("15:00-16:00", "(T15:00,T16:00,PT1H)"),
                ("07:30-09:30", "(T07:30,T09:30,PT2H)"),
                ("23:00-01:00", "(T23:00,T01:00,PT2H)"),
                ("15:00-5", "(T15:00,T17,PT2H)"),
            ] {
                let rows = a.find(text, ViewId::SOURCE, None);
                let got: Vec<_> =
                    rows.spans.iter().map(|(i, s)| (&text[s.range()], rows.get(i).kind, rows.get(i).timex)).collect();
                assert_eq!(got, [(text, TimeKind::TimeRange, timex)], "{text}, zones {zones}");
            }
            // A dated clock and a prose date composed with one keep the
            // grammar's own reading; only the date-free token changed.
            let text = "2026-07-14 15:00-05:00";
            let rows = a.find(text, ViewId::SOURCE, None);
            let got: Vec<_> =
                rows.spans.iter().map(|(i, s)| (&text[s.range()], rows.get(i).kind, rows.get(i).timex)).collect();
            assert_eq!(
                got,
                [(text, TimeKind::DateTimeRange, "(2026-07-14T15:00,2026-07-14T17:00,PT2H)")],
                "zones {zones}"
            );
            for malformed in ["15:00-25:00", "15:00-05:99", "15:00+14:30", "15:00+25:00", "15:00+2:00"] {
                let text = format!("{malformed}; 18:35");
                let rows = a.find(&text, ViewId::SOURCE, None);
                let got: Vec<_> = rows.spans.iter().map(|(i, s)| (&text[s.range()], rows.get(i).timex)).collect();
                assert_eq!(got, [("18:35", "T18:35")], "{text}, zones {zones}");
            }
            let text = "15:00-05:00,18:45";
            let rows = a.find(text, ViewId::SOURCE, None);
            let got: Vec<_> = rows.spans.iter().map(|(i, s)| (&text[s.range()], rows.get(i).timex)).collect();
            assert_eq!(got, [("15:00-05:00", "T15:00-05:00"), ("18:45", "T18:45")], "zones {zones}");
        }
    }
    let rows = TimeAnnotator::english().find(
        "tomorrow 15:00-05:00",
        ViewId::SOURCE,
        Some(DateTime::parse("2026-07-14T00:00").unwrap()),
    );
    let got: Vec<_> = rows.spans.iter().map(|(i, _)| (rows.get(i).kind, rows.get(i).timex)).collect();
    assert_eq!(got, [(TimeKind::DateTimeRange, "(2026-07-15T15:00,2026-07-15T17:00,PT2H)")]);
}

#[test]
fn complete_operators_bound_a_date_free_offset_clock() {
    use turbo_analysis_layers::Relation::{After, Before, Since, Until};

    let annotator = TimeAnnotator::english();
    for (stamp, timex) in
        [("15:00-05:00", "T15:00-05:00"), ("15:00:00+02:00", "T15:00:00+02:00"), ("15:00Z", "T15:00Z")]
    {
        for (operator, relation, start, end) in [
            ("> ", After, Some(54_000), None),
            (">=", Since, Some(54_000), None),
            ("< ", Before, None, Some(54_000)),
            ("<=", Until, None, Some(54_000)),
        ] {
            let text = format!("créé ({operator}{stamp})");
            let rows = annotator.find(&text, ViewId::SOURCE, None);
            assert_eq!(rows.len(), 1, "{text}");
            let (i, span) = rows.spans.iter().next().unwrap();
            let row = rows.get(i);
            assert_eq!(span.range(), "créé (".len()..text.len() - 1, "{text}");
            assert_eq!(row.kind, TimeKind::TimeRange, "{text}");
            assert_eq!((row.modifier.relation, row.start, row.end, row.timex), (relation, start, end, timex), "{text}");
        }
    }
}

#[test]
fn adjacent_offset_clocks_keep_both_whole_spans() {
    let a = TimeAnnotator::english();
    for (second, timex) in [("18:45+03:00", "T18:45+03:00"), ("18:45Z", "T18:45Z"), ("T18:45-0300", "T18:45-03:00")] {
        let text = format!("15:00+02:00,{second}");
        let rows = a.find(&text, ViewId::SOURCE, None);
        let got: Vec<_> = rows.spans.iter().map(|(i, s)| (&text[s.range()], rows.get(i).timex)).collect();
        assert_eq!(got, [("15:00+02:00", "T15:00+02:00"), (second, timex)], "{text}");
    }
}

#[test]
fn explicit_negative_offsets_own_the_whole_clock() {
    let a = TimeAnnotator::english();
    for text in ["T15:00-05", "T15:00-0500"] {
        let rows = a.find(text, ViewId::SOURCE, None);
        let got: Vec<_> = rows.spans.iter().map(|(i, s)| (&text[s.range()], rows.get(i).timex)).collect();
        assert_eq!(got, [(text, "T15:00-05:00")], "{text}");
    }
    let rows = a.find("T15:00-14:30; 18:35", ViewId::SOURCE, None);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows.get(rows.spans.iter().next().unwrap().0).timex, "T18:35");
}

#[test]
fn date_free_range_nodes_leave_the_offset_clock_whole() {
    let text = "from 15:00-05:00";
    let rows = TimeAnnotator::english().find(text, ViewId::SOURCE, None);
    let got: Vec<_> = rows.spans.iter().map(|(i, s)| (&text[s.range()], rows.get(i).timex)).collect();
    assert_eq!(got, [("15:00-05:00", "T15:00-05:00")]);
}
