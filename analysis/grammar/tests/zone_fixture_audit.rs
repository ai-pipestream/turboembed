//! The upstream zone cases run even though their fixture marks .NET unsupported.
//! Policy/fixture differences are asserted explicitly, not counted as conformance.
use turbo_analysis::{Annotator, Fnv1a, Layer, ViewId};
use turbo_analysis_layers::{DateTime, TimeKind};
use turbo_grammar::time::zone::{self, Region, Zone};
use turbo_grammar::{ENGLISH_TIMES, Grammar, TimeAnnotator};

fn cases(lang: &str) -> serde_json::Value {
    let file = format!("{}/tests/data/recognizers-text/{lang}/DateTime/DateTimeModel.json", env!("CARGO_MANIFEST_DIR"));
    let source = std::fs::read_to_string(file).unwrap();
    serde_json::from_str(source.trim_start_matches('\u{feff}')).unwrap()
}

#[test]
fn upstream_clock_ranges_have_exact_source_spans_and_preferred_local_readings() {
    for (lang, a, index, start, end, timex) in [
        ("English", TimeAnnotator::english(), 349, 10, 31, "(T06:30-08:00,T09-08:00,PT2H30M)"),
        ("Spanish", TimeAnnotator::spanish(), 392, 11, 29, "(T06:30-08:00,T09-08:00,PT2H30M)"),
        ("Dutch", TimeAnnotator::dutch(), 294, 3, 24, "(T06:30-08:00,T09-08:00,PT2H30M)"),
        ("Dutch", TimeAnnotator::dutch(), 293, 104, 117, "(T09-08:00,T18-08:00,PT9H)"),
    ] {
        let cases = cases(lang);
        let case = &cases[index];
        let text = case["Input"].as_str().unwrap();
        let r = DateTime::parse(case["Context"]["ReferenceDateTime"].as_str().unwrap());
        let t = a.with_time_zones(Region::NorthAmerica).find(text, ViewId::SOURCE, r);
        assert_eq!(t.check(), Ok(()));
        assert_eq!(t.len(), if index == 293 { 4 } else { 1 });
        let m = t.spans.iter().map(|(i, _)| t.get(i)).find(|m| m.kind == TimeKind::TimeRange).unwrap();
        assert_eq!((m.span.start, m.span.end, m.timex), (start, end, timex), "{lang} {index}");
        assert!(m.ambiguous);
        let (s, e) = if index == 293 { (9 * 3600, 18 * 3600) } else { (6 * 3600 + 30 * 60, 9 * 3600) };
        assert_eq!((m.start, m.end, m.duration_ms), (Some(s), Some(e), Some((e - s) * 1000)));
        if lang == "Spanish" {
            // The fixture writes 'past' instead of input 'pst' and gives
            // shifted UTF-16 boundaries. Preserve actual source bytes.
            assert_eq!(case["Results"][0]["Text"], "entre 6:30 a 9 past");
            assert_eq!(&text[m.span.range()], "entre 6:30 a 9 pst");
        }
        if index == 293 {
            assert_eq!(case["Results"][3]["Resolution"]["values"][0]["utcOffsetMins"], "-420");
        }
    }
}

#[test]
fn mountain_fixture_summer_offsets_are_intentional_policy_divergences() {
    for (lang, a, index, span, timex) in [
        ("English", TimeAnnotator::english(), 517, "1pm mountain timezone", "T13-07:00"),
        ("Dutch", TimeAnnotator::dutch(), 494, "om 13.00 Mountain tijdzone", "T13:00-07:00"),
    ] {
        let cases = cases(lang);
        let case = &cases[index];
        let text = case["Input"].as_str().unwrap();
        assert_eq!(case["Results"][0]["Resolution"]["values"][0]["utcOffsetMins"], "-360");
        let r = DateTime::parse(case["Context"]["ReferenceDateTime"].as_str().unwrap());
        let t = a.with_time_zones(Region::NorthAmerica).find(text, ViewId::SOURCE, r);
        assert_eq!(t.len(), 1);
        let m = t.get(t.spans.iter().next().unwrap().0);
        assert_eq!((&text[m.span.range()], m.timex, m.start), (span, timex, Some(13 * 3600)));
        if lang == "Dutch" {
            assert_eq!(case["Results"][0]["Start"], 22);
            assert_eq!(m.span.start, 19); // Native Dutch extraction retains 'om'.
        }
    }
}

#[test]
fn standalone_fixture_zones_have_typed_spans_and_offsets() {
    for (lang, a, index, start) in [
        ("English", TimeAnnotator::english(), 516, 11),
        ("Spanish", TimeAnnotator::spanish(), 556, 12),
        ("Dutch", TimeAnnotator::dutch(), 493, 13),
    ] {
        let cases = cases(lang);
        let case = &cases[index];
        let text = case["Input"].as_str().unwrap();
        // These upstream cases disable zones for .NET. Run the original inputs
        // with native zone recognition enabled, outside the zone-free pass list.
        assert!(case["NotSupported"].as_str().unwrap().contains("dotnet"));
        let z = zone::at(text, start, Region::NorthAmerica).unwrap();
        assert_eq!((z.start, z.end, z.zone), (start, text.len(), Zone::Fixed(-480)));
        assert_eq!(case["Results"][0]["Resolution"]["values"][0]["utcOffsetMins"], "-480");
        assert!(a.find(text, ViewId::SOURCE, None).is_empty(), "zones are opt-in");
        let t = a.with_time_zones(Region::NorthAmerica).find(text, ViewId::SOURCE, None);
        assert_eq!(t.check(), Ok(()));
        assert_eq!(t.len(), 1, "{lang} {index}");
        let m = t.get(t.spans.iter().next().unwrap().0);
        assert_eq!(m.span.range(), start..text.len());
        assert_eq!(&text[m.span.range()], case["Results"][0]["Text"]);
        assert_eq!(case["Results"][0]["TypeName"], "datetimeV2.timezone");
        assert_eq!((m.kind.name(), m.timex), ("timezone", "-08:00"));
        assert_eq!((m.start, m.end, m.duration_ms, m.ambiguous), (None, None, None, false));
    }
}

#[test]
fn independent_zones_and_attached_clocks_keep_distinct_source_spans() {
    let text = "😀 Pacific timezone; at 3pm PST; cst time zone, UTC+05:30 and London time";
    let t = TimeAnnotator::english().with_time_zones(Region::Unspecified).find(text, ViewId::SOURCE, None);
    assert_eq!(t.check(), Ok(()));
    let got: Vec<_> = t
        .spans
        .iter()
        .map(|(i, s)| {
            let m = t.get(i);
            (&text[s.range()], m.kind.name(), m.timex, m.ambiguous)
        })
        .collect();
    assert_eq!(
        got,
        [
            ("Pacific timezone", "timezone", "-08:00", false),
            ("3pm PST", "time", "T15-08:00", false),
            ("cst", "timezone", "", true),
            ("UTC+05:30", "timezone", "+05:30", false),
            ("London time", "timezone", "", false),
        ]
    );
}

#[test]
fn regional_abbreviations_in_prose_leave_the_zone_free_reading_unchanged() {
    let plain = TimeAnnotator::english();
    let zoned = TimeAnnotator::english().with_time_zones(Region::NorthAmerica);
    for text in [
        "est. 1990",
        "Est time remaining: 5 min",
        "est time 3 hours",
        "We have PT time on Fridays",
        "pt time",
        "Founded est 1990 in Ohio",
        "Part 1, pt 2 and pt 3",
        "see pt. 4",
        "Score: 3 pts, pt total",
        "She works in the PT department",
        "The CST exam is in May",
        "The MST tree",
        "the CST-100 Starliner",
        "At 3pm, the PT department closes",
        "Check the timezone. The CST exam starts soon.",
        "Timezone https://example.org/ PT department",
        "time zone\n\nPT department",
        "time zone:\r\n \t\r\nPT department",
        "PT\u{2029}timezone",
        "PT time\n\nzone",
    ] {
        let expected = plain.find(text, ViewId::SOURCE, None);
        let actual = zoned.find(text, ViewId::SOURCE, None);
        assert_eq!(actual.check(), Ok(()));
        assert_eq!(actual.len(), expected.len(), "{text}");
        for (i, _) in expected.spans.iter() {
            assert_eq!(actual.get(i), expected.get(i), "{text}");
        }
    }
}

#[test]
fn designated_abbreviations_universal_zones_and_attached_clocks_keep_their_spans() {
    let plain = TimeAnnotator::english();
    let zoned = TimeAnnotator::english().with_time_zones(Region::NorthAmerica);
    for (text, surface, kind, timex) in [
        ("Time zone: CST", "CST", TimeKind::TimeZone, "-06:00"),
        ("Set the timezone to local; use PDT time zone.", "PDT", TimeKind::TimeZone, "-07:00"),
        ("Time\nzone: CST", "CST", TimeKind::TimeZone, "-06:00"),
        ("PDT time\r\nzone", "PDT", TimeKind::TimeZone, "-07:00"),
        ("timezone: PT", "PT", TimeKind::TimeZone, "-08:00"),
        ("PT timezone", "PT", TimeKind::TimeZone, "-08:00"),
        ("Use UTC", "UTC", TimeKind::TimeZone, "Z"),
        ("Use GMT", "GMT", TimeKind::TimeZone, "Z"),
        ("Use Pacific time", "Pacific time", TimeKind::TimeZone, "-08:00"),
        ("Use Eastern Standard Time", "Eastern Standard Time", TimeKind::TimeZone, "-05:00"),
        ("Meet at 3pm PDT", "3pm PDT", TimeKind::Time, "T15-07:00"),
    ] {
        let actual = zoned.find(text, ViewId::SOURCE, None);
        assert_eq!(actual.check(), Ok(()));
        assert_eq!(actual.len(), 1, "{text}");
        let m = actual.get(actual.spans.iter().next().unwrap().0);
        assert_eq!((&text[m.span.range()], m.kind, m.timex), (surface, kind, timex), "{text}");
        if kind == TimeKind::TimeZone {
            assert!(plain.find(text, ViewId::SOURCE, None).is_empty(), "zones are opt-in: {text}");
        }
    }
    for (a, text) in [
        (TimeAnnotator::spanish(), "Zona horaria: CST"),
        (TimeAnnotator::spanish(), "CST zona horaria"),
        (TimeAnnotator::dutch(), "Tijdzone: CST"),
        (TimeAnnotator::dutch(), "CST tijdzone"),
    ] {
        let actual = a.with_time_zones(Region::NorthAmerica).find(text, ViewId::SOURCE, None);
        assert_eq!(actual.len(), 1, "{text}");
        let m = actual.get(actual.spans.iter().next().unwrap().0);
        assert_eq!((&text[m.span.range()], m.kind, m.timex), ("CST", TimeKind::TimeZone, "-06:00"), "{text}");
    }
}

#[test]
fn a_zone_name_replaces_a_mention_inside_it_and_stays_on_one_line() {
    let rows = |a: &TimeAnnotator, text: &str| {
        let times = a.find(text, ViewId::SOURCE, None);
        assert_eq!(times.check(), Ok(()));
        times.spans.iter().map(|(i, s)| (s.range(), times.get(i).kind.name())).collect::<Vec<_>>()
    };
    let plain = TimeAnnotator::english();
    let zoned = TimeAnnotator::english().with_time_zones(Region::NorthAmerica);
    // The zone-free grammar reads the season; the full name is one zone.
    let text = "Use Central European Summer Time in 2024";
    assert_eq!(rows(&plain, text), [(21..27, "daterange"), (36..40, "daterange")]);
    assert_eq!(rows(&zoned, text), [(4..32, "timezone"), (36..40, "daterange")]);
    let times = zoned.find(text, ViewId::SOURCE, None);
    assert_eq!(times.get(times.spans.iter().next().unwrap().0).timex, "+02:00");
    // A mention that only overlaps the name keeps its reading.
    let text = "una hora de Madrid a Toledo";
    for a in [TimeAnnotator::spanish(), TimeAnnotator::spanish().with_time_zones(Region::NorthAmerica)] {
        assert_eq!(rows(&a, text), [(0..8, "duration")]);
    }
    // A name split over lines is two fields, not a zone.
    for text in [
        "Location: London\nTime: 5pm",
        "City: Madrid\n\nTime: 19:00",
        "Blue Mountain\r\nTime: 3pm",
        "Pacific\u{2028}time",
        "Eastern\u{b}Standard Time",
    ] {
        assert_eq!(rows(&zoned, text), rows(&plain, text), "{text}");
    }
    for text in ["Pacific  time", "Pacific\u{a0}time", "Eastern\tStandard Time"] {
        assert_eq!(rows(&zoned, text), [(0..text.len(), "timezone")], "{text}");
    }
}

#[test]
fn first_words_of_zone_names_in_prose_leave_the_zone_free_reading_unchanged() {
    for (a, text) in [
        (TimeAnnotator::english(), "Central Park is near Eastern Europe, by the Pacific Ocean at 3pm"),
        (TimeAnnotator::english(), "London Bridge, Madrid airport and Mountain bikes on Monday"),
        (TimeAnnotator::english(), "Pacific, time to go"),
        (TimeAnnotator::spanish(), "la hora de comer en la zona norte, cada hora del lunes"),
        (TimeAnnotator::dutch(), "de tijd in de klas is kort, Amsterdamse grachten om 3 uur"),
    ] {
        let expected = a.find(text, ViewId::SOURCE, None);
        let actual = a.with_time_zones(Region::NorthAmerica).find(text, ViewId::SOURCE, None);
        assert_eq!(actual.check(), Ok(()));
        assert_eq!(actual.len(), expected.len(), "{text}");
        for (i, _) in expected.spans.iter() {
            assert_eq!(actual.get(i), expected.get(i), "{text}");
        }
    }
}

#[test]
fn signed_zone_offsets_do_not_supply_clock_digits() {
    let a = TimeAnnotator::english().with_time_zones(Region::Unspecified);
    for (text, expected) in [
        ("UTC+02:30 on Monday", &[("UTC+02:30", "timezone", "+02:30"), ("Monday", "date", "")][..]),
        ("UTC+05:30 UTC", &[("UTC+05:30", "timezone", "+05:30"), ("UTC", "timezone", "Z")][..]),
        ("3pm UTC+05:30", &[("3pm UTC+05:30", "time", "T15+05:30")][..]),
        ("GMT-02:30 to 06:00", &[("GMT-02:30", "timezone", "-02:30"), ("06:00", "time", "T06:00")][..]),
        ("UTC+14:30 on Monday", &[("Monday", "date", "")][..]),
        ("UTC+12:30pm,16:45", &[("16:45", "time", "T16:45")][..]),
        ("GMT-15:00. 14:30 sharp", &[("14:30", "time", "T14:30")][..]),
        ("UTC+2024 and 2025", &[("2025", "daterange", "2025")][..]),
        ("UTC+02:30+15:00; 4pm", &[("4pm", "time", "T16")][..]),
        ("UTC+14:30.5; 4pm", &[("4pm", "time", "T16")][..]),
        ("UTC++ 15:00", &[("15:00", "time", "T15:00")][..]),
        ("GMT--2024 on Monday", &[("Monday", "date", "")][..]),
        ("UTC+02:30++15:00; 2 hours", &[("2 hours", "duration", "PT2H")][..]),
        ("UTC+16:: 07:30; 09:45", &[("07:30", "time", "T07:30"), ("09:45", "time", "T09:45")][..]),
        ("GMT-03:::2025; 2026-04-18", &[("2026-04-18", "date", "2026-04-18")][..]),
        ("UTC+-later, 4pm", &[("4pm", "time", "T16")][..]),
        ("GMT- 15:00", &[("15:00", "time", "T15:00")][..]),
        ("xUTC+14:30", &[("14:30", "time", "T14:30")][..]),
        ("5pm UTC+14:30; 6pm GMT-05:00", &[("5pm", "time", "T17"), ("6pm GMT-05:00", "time", "T18-05:00")][..]),
    ] {
        let times = a.find(text, ViewId::SOURCE, None);
        assert_eq!(times.check(), Ok(()));
        let rows: Vec<_> = times
            .spans
            .iter()
            .map(|(i, span)| {
                let mention = times.get(i);
                (&text[span.range()], mention.kind.name(), mention.timex)
            })
            .collect();
        assert_eq!(rows, expected, "{text}");
    }
}

#[test]
fn refused_signed_offsets_leave_no_standalone_clock_or_year() {
    let zoned = TimeAnnotator::english().with_time_zones(Region::Unspecified);
    let mut leaked = Vec::new();
    for text in [
        "UTC+14:30",
        "GMT-15:00 sharp",
        "UTC+12:30pm",
        "UTC+2024",
        "UTC+02:30+15:00",
        "UTC+02+2024",
        "UTC+02:30-15:00",
        "UTC++15:00",
        "GMT--2024",
        "UTC+-15:00",
        "UTC+02:30++15:00",
        "UTC+:07:30",
        // The year is a lexeme of its own after the second dot.
        "UTC+14.12.2024",
    ] {
        let times = zoned.find(text, ViewId::SOURCE, None);
        assert_eq!(times.check(), Ok(()));
        leaked.extend(times.spans.iter().map(|(_, span)| (text, &text[span.range()])));
    }
    assert!(leaked.is_empty(), "{leaked:?}");
}

#[test]
fn signed_offset_with_an_empty_field_reserves_only_the_attached_clock() {
    let text = "UTC+16::07:30; 07:30";
    for (annotator, expected) in [
        (TimeAnnotator::english(), &[(8, 13), (15, 20)][..]),
        (TimeAnnotator::english().with_time_zones(Region::Unspecified), &[(15, 20)][..]),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, None);
        assert_eq!(times.check(), Ok(()));
        let mut spans = Vec::new();
        for (i, span) in times.spans.iter() {
            let mention = times.get(i);
            assert_eq!((mention.kind, mention.timex), (TimeKind::Time, "T07:30"));
            spans.push((span.start, span.end));
        }
        assert_eq!(spans, expected);
    }
}

/// Refused offsets read differently with zones on, so a zoned annotator's
/// configuration hash differs from each earlier zone policy's: results
/// cached under one are computed again. The plain hash stays.
#[test]
fn refused_offset_reservation_changes_only_the_zoned_configuration_hash() {
    let region = Region::NorthAmerica;
    let previous = |zone_tag: u8, marker: &[u8]| {
        Fnv1a::new().bytes(ENGLISH_TIMES.name().as_bytes()).i64(i64::MIN).u8(zone_tag).bytes(marker).finish()
    };
    let plain = TimeAnnotator::english();
    assert_eq!(plain.config_hash(), previous(0, b""));
    let zoned = plain.with_time_zones(region).config_hash();
    for marker in [&b"same-line-suffix"[..], b"independent-zone-after-line-break", b"refused-offset-fields"] {
        assert_ne!(zoned, previous(region as u8 + 1, marker));
    }
}

#[test]
fn a_zoned_recurrence_keeps_its_pattern_without_picking_an_occurrence() {
    let plain = TimeAnnotator::english();
    let zoned = TimeAnnotator::english().with_time_zones(Region::NorthAmerica);
    for (base, suffix, pattern, expected) in [
        ("every Monday at 9am", " Pacific time", "XXXX-WXX-1T09", "XXXX-WXX-1T09-08:00"),
        ("every Monday at 9am", " PDT", "XXXX-WXX-1T09", "XXXX-WXX-1T09-07:00"),
        ("every day at 9am", " UTC", "T09", "T09Z"),
        ("every day at 9am", " UTC+05:30", "T09", "T09+05:30"),
        ("every day at 9am", " London time", "T09", ""),
        ("every day at 9am", " IST", "T09", ""),
    ] {
        let text = format!("{base}{suffix}");
        for reference in [None, DateTime::parse("2024-01-08T12:00")] {
            for (reader, surface, timex) in [(&plain, base, pattern), (&zoned, text.as_str(), expected)] {
                let times = reader.find(&text, ViewId::SOURCE, reference);
                assert_eq!(times.check(), Ok(()));
                let separate_clock = surface == base && suffix == " UTC+05:30";
                assert_eq!(times.len(), if separate_clock { 2 } else { 1 }, "{text}: {surface}");
                if separate_clock {
                    assert_eq!(times.kind, [TimeKind::Set, TimeKind::Time]);
                }
                let m = times.get(times.spans.iter().next().unwrap().0);
                assert_eq!((&text[m.span.range()], m.kind, m.timex), (surface, TimeKind::Set, timex), "{text}");
                assert_eq!((m.start, m.end, m.duration_ms), (None, None, None));
            }
        }
    }
    for (text, surface) in [("every Monday UTC", "every Monday"), ("every Monday at 9am\nUTC", "every Monday at 9am")] {
        let times = zoned.find(text, ViewId::SOURCE, None);
        let m = times.get(times.spans.iter().next().unwrap().0);
        assert_eq!((&text[m.span.range()], m.kind), (surface, TimeKind::Set), "{text}");
    }
}
