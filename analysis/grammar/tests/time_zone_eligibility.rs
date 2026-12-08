use turbo_analysis::{Annotator, Fnv1a, Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::time::zone::Region;
use turbo_grammar::{DUTCH_TIMES, ENGLISH_TIMES, Grammar, SPANISH_TIMES, TimeAnnotator};

#[test]
fn nonclock_readings_keep_their_spans_and_values_with_zones_enabled() {
    for (grammar, texts) in [
        (
            &ENGLISH_TIMES as &dyn Grammar,
            &[
                "this morning CST",
                "this morning EST",
                "tomorrow morning IST",
                "this afternoon UTC+2",
                "tonight London time",
                "tomorrow EST",
                "3 hours EST",
                "every Monday CST",
            ][..],
        ),
        (
            &SPANISH_TIMES,
            &["por la mañana hora de Madrid", "esta mañana CST", "mañana por la tarde UTC+2", "una hora EST"][..],
        ),
        (&DUTCH_TIMES, &["vanmorgen Amsterdamse tijd", "deze ochtend UTC+2", "vanavond CST", "morgen IST"][..]),
    ] {
        for text in texts {
            for reference in [Some(DateTime::parse("2024-07-01T12:00").unwrap()), None] {
                let plain = TimeAnnotator::new(grammar).find(text, ViewId::SOURCE, reference);
                assert!(!plain.is_empty(), "{text}");
                for region in [Region::Unspecified, Region::NorthAmerica, Region::China, Region::India, Region::Ireland]
                {
                    let zoned =
                        TimeAnnotator::new(grammar).with_time_zones(region).find(text, ViewId::SOURCE, reference);
                    assert_eq!(zoned.check(), Ok(()));
                    assert_eq!(zoned.len(), plain.len(), "{text}: {region:?}");
                    for (i, _) in plain.spans.iter() {
                        assert_eq!(zoned.get(i), plain.get(i), "{text}: {region:?}, reference {reference:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn explicit_clock_zones_keep_their_opt_in_region_and_reference_rules() {
    let july = Some(DateTime::parse("2024-07-01T12:00").unwrap());
    for (text, region, reference, expected) in [
        ("3pm EST", Region::Unspecified, None, "T15-05:00"),
        ("3pm CST", Region::Unspecified, july, ""),
        ("3pm CST", Region::China, None, "T15+08:00"),
        ("3pm CST", Region::NorthAmerica, None, "T15-06:00"),
        ("3pm IST", Region::India, None, "T15+05:30"),
        ("3pm London time", Region::Unspecified, None, ""),
        ("3pm London time", Region::Unspecified, july, "T15+01:00"),
        ("tomorrow at 3pm EST", Region::Unspecified, None, ""),
        ("from 2pm to 4pm EST", Region::Unspecified, None, "(T14-05:00,T16-05:00,PT2H)"),
    ] {
        let zoned = TimeAnnotator::english().with_time_zones(region).find(text, ViewId::SOURCE, reference);
        assert_eq!(zoned.check(), Ok(()));
        assert_eq!(zoned.len(), 1, "{text}");
        let (i, span) = zoned.spans.iter().next().unwrap();
        assert_eq!(span.range(), 0..text.len(), "{text}");
        assert_eq!(zoned.get(i).timex, expected, "{text}");
        let plain = TimeAnnotator::english().find(text, ViewId::SOURCE, reference);
        assert_eq!(plain.len(), 1, "{text}");
        assert!(plain.get(i).span.end < span.end, "zone must remain opt-in: {text}");
    }
}

#[test]
fn a_separate_date_mention_does_not_change_the_city_clock_reference() {
    let text = "1:30am London time on 2024-10-27";
    let zoned = TimeAnnotator::english().with_time_zones(Region::Unspecified).find(
        text,
        ViewId::SOURCE,
        Some(DateTime::parse("2024-07-01T12:00").unwrap()),
    );
    let got: Vec<_> = zoned.spans.iter().map(|(i, s)| (&text[s.range()], zoned.get(i).timex)).collect();
    assert_eq!(got, [("1:30am London time", "T01:30+01:00"), ("2024-10-27", "2024-10-27")]);
}

#[test]
fn clock_zone_suffixes_stay_on_the_clock_line() {
    let annotator = TimeAnnotator::english().with_time_zones(Region::NorthAmerica);
    let january = Some(DateTime::parse("2024-01-01T12:00").unwrap());
    for (text, expected) in [
        ("Doors 7pm London\nTime: late", &[("7pm", "T19")][..]),
        ("Meet at 3pm Pacific\n\nTime to go", &[("3pm", "T15")]),
        ("5pm\n\nEST", &[("5pm", "T17")]),
        ("5pm\nEST; 8pm PST", &[("5pm", "T17"), ("8pm PST", "T20-08:00")]),
        ("5pm\r\nEST", &[("5pm", "T17")]),
        ("5pm\r\n\r\nEST", &[("5pm", "T17")]),
        ("5pm\u{2029}EST", &[("5pm", "T17")]),
        ("7pm London\u{2028}Time", &[("7pm", "T19")]),
        ("Doors 7pm London Time: late", &[("7pm London Time", "T19Z")]),
        ("Meet at 3pm Pacific Time to go", &[("3pm Pacific Time", "T15-08:00")]),
        ("5pm\tEST, then 8pm\u{a0}PST.", &[("5pm\tEST", "T17-05:00"), ("8pm\u{a0}PST", "T20-08:00")]),
        ("5pm, EST", &[("5pm", "T17")]),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, january);
        assert_eq!(times.check(), Ok(()));
        let rows: Vec<_> = times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).timex)).collect();
        assert_eq!(rows, expected, "{text:?}");
    }
}

#[test]
fn only_zoned_configurations_invalidate_previous_time_results() {
    let previous = |zone_tag| Fnv1a::new().bytes(ENGLISH_TIMES.name().as_bytes()).i64(i64::MIN).u8(zone_tag).finish();
    let plain = TimeAnnotator::english();
    assert_eq!(plain.config_hash(), previous(0));
    let region = Region::NorthAmerica;
    let zoned_hash = plain.with_time_zones(region).config_hash();
    assert_ne!(zoned_hash, previous(region as u8 + 1));
    let previous_zoned = Fnv1a::new()
        .bytes(ENGLISH_TIMES.name().as_bytes())
        .i64(i64::MIN)
        .u8(region as u8 + 1)
        .bytes(b"same-line-suffix")
        .finish();
    assert_ne!(zoned_hash, previous_zoned);
}

#[test]
fn independent_zone_after_a_line_break_has_its_own_row() {
    for grammar in [TimeAnnotator::english, TimeAnnotator::spanish, TimeAnnotator::dutch] {
        let plain = grammar();
        let zoned = grammar().with_time_zones(Region::NorthAmerica);
        for gap in ["\n", "\r\n", "\u{85}", "\u{2028}", "\u{2029}"] {
            for (text, kind, timex) in [("18:45", "time", "T18:45"), ("2025-06-17", "date", "2025-06-17")] {
                for (zone, offset) in [("UTC", "Z"), ("GMT-03:30", "-03:30")] {
                    let source = format!("{text}{gap}  {zone}");
                    let times = zoned.find(&source, ViewId::SOURCE, None);
                    let rows: Vec<_> = times
                        .spans
                        .iter()
                        .map(|(i, s)| (&source[s.range()], times.get(i).kind.name(), times.get(i).timex))
                        .collect();
                    assert_eq!(rows, [(text, kind, timex), (zone, "timezone", offset)], "{source:?}");
                    if zone == "UTC" {
                        let bare = plain.find(&source, ViewId::SOURCE, None);
                        let rows: Vec<_> =
                            bare.spans.iter().map(|(i, s)| (&source[s.range()], bare.get(i).timex)).collect();
                        assert_eq!(rows, [(text, timex)], "{source:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn standalone_zone_suppression_is_local_to_the_preceding_line() {
    let a = TimeAnnotator::english().with_time_zones(Region::NorthAmerica);
    for (text, expected) in [
        ("TTL: 37\nUTC", &[("UTC", "Z")][..]),
        ("Monday\nUTC", &[("Monday", ""), ("UTC", "Z")]),
        ("TTL: 37 UTC", &[]),
        ("TTL: 37\npt font", &[]),
        ("Monday\tUTC", &[("Monday", "")]),
        ("18:45\tGMT-03:30", &[("18:45\tGMT-03:30", "T18:45-03:30")]),
        ("time: 18:45\nzone: UTC", &[("18:45", "T18:45"), ("UTC", "Z")]),
    ] {
        let times = a.find(text, ViewId::SOURCE, None);
        let rows: Vec<_> = times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).timex)).collect();
        assert_eq!(rows, expected, "{text:?}");
    }
}
