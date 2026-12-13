//! Public language rules keep calendar and numeric limits after the module split.
use turbo_analysis::{Annotator, Layer, ViewId};
use turbo_analysis_layers::{Date, DateTime};
use turbo_grammar::time::{Resolution, resolve};
use turbo_grammar::{
    ENGLISH, ENGLISH_TIMES, ENGLISH_UNITS, Grammar, GrammarAnnotator, Output, Parser, SPANISH, SPANISH_TIMES,
    TimeAnnotator, Value,
};

fn full(text: &str, grammar: &'static dyn Grammar, output: Output) -> Option<Value> {
    let mut parser = Parser::new(grammar);
    parser.parse(text);
    let mut mentions = Vec::new();
    parser.select(text, output, &mut mentions);
    mentions.into_iter().find(|m| m.start == 0 && m.end as usize == text.len()).map(|m| m.value)
}

#[test]
fn fractions_and_ordinals_do_not_overflow_or_divide_by_zero() {
    for grammar in [&ENGLISH as &dyn Grammar, &SPANISH] {
        assert!(full("1/0", grammar, Output::Number).is_none());
        assert!(full("999999999999999999999999999999999999th", grammar, Output::Ordinal).is_none());
        assert!(full("1e2147483648", grammar, Output::Number).is_none());
        assert!(full("1e-2147483648", grammar, Output::Number).is_none());
    }
}

#[test]
fn rates_do_not_accept_a_zero_time_denominator() {
    assert!(full("5 meters per 0 seconds", &ENGLISH_UNITS, Output::Quantity).is_none());
    assert!(full("5 meters per second", &ENGLISH_UNITS, Output::Quantity).is_some());
    assert!(full("minus five years old", &ENGLISH_UNITS, Output::Quantity).is_none());
    assert!(full("five years old", &ENGLISH_UNITS, Output::Quantity).is_some());
}

#[test]
fn explicit_calendar_dates_never_resolve_to_another_day() {
    let reference = DateTime::midnight(Date::from_epoch_day(0).unwrap());
    for grammar in [&ENGLISH_TIMES as &dyn Grammar, &SPANISH_TIMES] {
        for text in ["2023-02-29", "2024-02-29", "2024-13-01", "2024-01-32", "2024-00-01", "2024-01-00"] {
            let mut parser = Parser::new(grammar);
            parser.parse(text);
            let mut mentions = Vec::new();
            parser.select(text, Output::Time, &mut mentions);
            let resolved: Vec<_> = mentions
                .iter()
                .filter(|m| m.start == 0 && m.end as usize == text.len())
                .filter_map(|m| parser.times().get(&m.value))
                .filter_map(|v| resolve(&v, reference))
                .flat_map(|r| r.alternatives)
                .filter_map(|a| match a.value {
                    Resolution::Point(p) => Some(p.to_string()),
                    _ => None,
                })
                .collect();
            if text == "2024-02-29" {
                assert_eq!(resolved, ["2024-02-29"], "{}: {text}", grammar.name());
            } else {
                assert!(resolved.is_empty(), "{}: {text}: {resolved:?}", grammar.name());
            }
        }
    }
}

#[test]
fn date_ranges_and_annotator_versions() {
    let reference = DateTime::midnight(Date::from_epoch_day(0).unwrap());
    let annotator = TimeAnnotator::english();
    for text in ["from 2024 to 2020", "from December 2024 to January 2020"] {
        let times = annotator.find(text, ViewId::SOURCE, Some(reference));
        for (&start, &end) in times.start.iter().zip(&times.end) {
            if let (Some(start), Some(end)) = (start, end) {
                assert!(start <= end, "{text}");
            }
        }
    }
    assert_eq!(GrammarAnnotator::VERSION, "3");
    // `TimeAnnotator::VERSION` is a source fingerprint, checked in time_version.rs.
}

#[test]
fn hyphenated_time_bounds_cover_the_entire_relation() {
    use turbo_analysis_layers::Relation;

    let reference = DateTime::midnight(Date::new(2026, 7, 14).unwrap());
    let annotator = TimeAnnotator::english();
    for (text, relation, start, end) in [
        ("no later than 3pm", Relation::Before, None, Some(54_000)),
        ("no-later-than 3pm", Relation::Before, None, Some(54_000)),
        ("no later-than 3pm", Relation::Before, None, Some(54_000)),
        ("no-later than 3pm", Relation::Before, None, Some(54_000)),
        ("NO-LATER-THAN 3PM", Relation::Before, None, Some(54_000)),
        ("later-than 3pm", Relation::After, Some(54_000), None),
        ("later than mid-July", Relation::After, Some(1_784_592_000), None),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, Some(reference));
        let mut spans = times.spans.iter();
        let (ix, span) = spans.next().expect(text);
        assert!(spans.next().is_none(), "{text}");
        let mention = times.get(ix);
        assert_eq!(
            (&text[span.range()], mention.modifier.relation, mention.start, mention.end),
            (text, relation, start, end),
            "{text}"
        );
    }
}

/// A hyphen joins the cue only when it is glued on both sides. With a
/// space beside it the cue is not read: the clock is plain, or keeps the
/// reading of the spaced words that are left.
#[test]
fn a_spaced_hyphen_does_not_join_a_time_cue() {
    use turbo_analysis_layers::Relation::{After, None as Plain};

    let reference = DateTime::midnight(Date::new(2026, 7, 14).unwrap());
    let annotator = TimeAnnotator::english();
    let mut misses = Vec::new();
    for (text, surface, relation) in [
        ("no later- than 3pm", "3pm", Plain),
        ("no later -than 3pm", "3pm", Plain),
        ("later- than 3pm", "3pm", Plain),
        ("later -than 3pm", "3pm", Plain),
        ("no-later- than 3pm", "3pm", Plain),
        ("no-later -than 3pm", "3pm", Plain),
        ("no-later-than-3pm", "3pm", Plain),
        ("no\u{2013}later\u{2013}than 3pm", "3pm", Plain),
        ("no- later than 3pm", "later than 3pm", After),
        ("no -later than 3pm", "later than 3pm", After),
        ("no - later than 3pm", "later than 3pm", After),
        ("no- later-than 3pm", "later-than 3pm", After),
        ("no, later-than 3pm", "later-than 3pm", After),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, Some(reference));
        let got: Vec<_> =
            times.spans.iter().map(|(ix, span)| (&text[span.range()], times.get(ix).modifier.relation)).collect();
        if got != [(surface, relation)] {
            misses.push(format!("{text:?}: {got:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
    for text in ["no-later-than you think", "later-than expected"] {
        assert!(annotator.find(text, ViewId::SOURCE, Some(reference)).spans.is_empty(), "{text}");
    }
}

#[test]
fn symbolic_time_comparisons_preserve_strictness() {
    use turbo_analysis_layers::Relation::{After, Before, Since, Until};

    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let start = DateTime::parse("2016-01-01T00:00").unwrap().local_seconds();
    let end = DateTime::parse("2017-01-01T00:00").unwrap().local_seconds();
    for annotator in [TimeAnnotator::english(), TimeAnnotator::spanish()] {
        for (text, relation, lower, upper) in [
            ("< 2016", Before, None, Some(start)),
            ("> 2016", After, Some(end), None),
            ("<=2016", Until, None, Some(end)),
            (">=2016", Since, Some(start), None),
        ] {
            let times = annotator.find(text, ViewId::SOURCE, Some(reference));
            let (ix, span) = times.spans.iter().next().unwrap();
            let mention = times.get(ix);
            assert_eq!(
                (span.start, span.end as usize, mention.modifier.relation, mention.start, mention.end),
                (0, text.len(), relation, lower, upper),
                "{text}"
            );
        }
    }
}

#[test]
fn spanish_symbolic_comparisons_accept_articles() {
    use turbo_analysis_layers::Relation::{Before, Until};

    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let monday = DateTime::parse("2026-07-20T00:00").unwrap().local_seconds();
    let annotator = TimeAnnotator::spanish();
    for (text, relation, end) in
        [("< el lunes", Before, monday), ("< las 3 de la tarde", Before, 54_000), ("<= el lunes", Until, monday)]
    {
        let times = annotator.find(text, ViewId::SOURCE, Some(reference));
        let mut spans = times.spans.iter();
        let (ix, span) = spans.next().unwrap();
        assert!(spans.next().is_none(), "{text}");
        let mention = times.get(ix);
        assert_eq!(
            (span.start, span.end as usize, mention.modifier.relation, mention.start, mention.end),
            (0, text.len(), relation, None, Some(end)),
            "{text}"
        );
    }
}

/// A `<` or `>` glued after another operator sign (`->`, `=>`, `<>`,
/// `!>`, `>>`, `=<`, `!>=`, `<<=`) compares nothing: the year stays a
/// plain year.
#[test]
fn a_sign_inside_another_operator_is_no_comparison() {
    use turbo_analysis_layers::Relation::None as Plain;

    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    for annotator in [TimeAnnotator::english(), TimeAnnotator::spanish()] {
        for text in ["2015 -> 2016", "=> 2016", "<> 2016", "!> 2016", ">> 2016", "=< 2016", "!>= 2016", "<<= 2016"] {
            let times = annotator.find(text, ViewId::SOURCE, Some(reference));
            let relations: Vec<_> = times.spans.iter().map(|(ix, _)| times.get(ix).modifier.relation).collect();
            assert!(!relations.is_empty() && relations.iter().all(|&r| r == Plain), "{text}: {relations:?}");
        }
        // A sign after a word, or after a space, is still a comparison.
        for text in ["x> 2016", "up! > 2016"] {
            let times = annotator.find(text, ViewId::SOURCE, Some(reference));
            let relations: Vec<_> = times.spans.iter().map(|(ix, _)| times.get(ix).modifier.relation).collect();
            assert_eq!(relations, [turbo_analysis_layers::Relation::After], "{text}");
        }
    }

    let spanish = TimeAnnotator::spanish();
    for text in [
        "-> el lunes",
        "=> el lunes",
        "<> el lunes",
        "!> el lunes",
        ">> el lunes",
        "=< el lunes",
        "!>= el lunes",
        "<<= el lunes",
    ] {
        let times = spanish.find(text, ViewId::SOURCE, Some(reference));
        let relations: Vec<_> = times.spans.iter().map(|(ix, _)| times.get(ix).modifier.relation).collect();
        assert!(!relations.is_empty() && relations.iter().all(|&r| r == Plain), "{text}: {relations:?}");
    }
    for text in ["x> el lunes", "up! > el lunes"] {
        let times = spanish.find(text, ViewId::SOURCE, Some(reference));
        let relations: Vec<_> = times.spans.iter().map(|(ix, _)| times.get(ix).modifier.relation).collect();
        assert_eq!(relations, [turbo_analysis_layers::Relation::After], "{text}");
    }
}

#[test]
fn after_next_and_que_viene_resolve_forward_periods() {
    let reference = DateTime::midnight(Date::new(2026, 7, 14).unwrap());
    let en = TimeAnnotator::english();
    for (text, want_timex) in [
        ("the month after next", Some("2026-09")),
        ("the year after next", Some("2028")),
        ("the week after next", Some("2026-W31")),
        ("the week after", None),
        ("the day after next", Some("2026-07-16")),
        ("day after next", Some("2026-07-16")),
        ("day after next at 4pm", Some("2026-07-16T16")),
        ("a day after next Monday", Some("2026-07-21")),
        ("day after next week", Some("2026-W30")),
        ("the day after", Some("2026-07-15")),
        ("before the month after next", Some("2026-09")),
        ("<= the month after next", Some("2026-09")),
        ("as late as the month after next", Some("2026-09")),
    ] {
        let times = en.find(text, ViewId::SOURCE, Some(reference));
        let got: Vec<&str> = times.spans.iter().map(|(ix, _)| times.timex.get(ix.get())).collect();
        match want_timex {
            Some(timex) => assert_eq!(got, [timex], "{text}"),
            None => assert!(got.is_empty(), "{text}: {got:?}"),
        }
    }

    let es = TimeAnnotator::spanish();
    for (text, want_timex) in [
        ("el mes que viene", "2026-08"),
        ("el año que viene", "2027"),
        ("la semana que viene", "2026-W30"),
        ("<= el mes que viene", "2026-08"),
        ("hasta el mes que viene", "2026-08"),
        ("antes del mes que viene", "2026-08"),
    ] {
        let times = es.find(text, ViewId::SOURCE, Some(reference));
        let got: Vec<&str> = times.spans.iter().map(|(ix, _)| times.timex.get(ix.get())).collect();
        assert_eq!(got, [want_timex], "{text}");
    }
}

#[test]
fn first_and_second_half_of_year_resolve_to_halves() {
    let reference = DateTime::midnight(Date::new(2026, 7, 14).unwrap());
    let en = TimeAnnotator::english();
    for (text, want) in [
        ("the first half of 2026", "(2026-01-01,2026-07-01,P6M)"),
        ("first half of 2026", "(2026-01-01,2026-07-01,P6M)"),
        ("the second half of 2026", "(2026-07-01,2027-01-01,P6M)"),
    ] {
        let times = en.find(text, ViewId::SOURCE, Some(reference));
        let got: Vec<&str> = times.spans.iter().map(|(ix, _)| times.timex.get(ix.get())).collect();
        assert_eq!(got, [want], "{text}");
    }
    // There is no third half: the phrase does not resolve as one.
    let times = en.find("the third half of 2026", ViewId::SOURCE, Some(reference));
    assert!(times.spans.iter().all(|(ix, _)| !times.timex.get(ix.get()).contains("P6M")));
}

#[test]
fn adjacent_days_use_the_named_calendar_boundary() {
    use turbo_analysis_layers::{TimeGrain, TimeKind};
    let reference = DateTime::midnight(Date::new(2026, 7, 14).unwrap());
    let reader = TimeAnnotator::english();
    for (phrase, day, timex) in [
        ("the day after next monday", "2026-07-21", "2026-07-21"),
        ("the day before next monday", "2026-07-19", "2026-07-19"),
        ("the day after christmas", "2026-12-26", "XXXX-12-26"),
        ("the day before Christmas", "2026-12-24", "XXXX-12-24"),
        ("the day after Christmas 2027", "2027-12-26", "2027-12-26"),
        ("the day after next week", "2026-07-27", "2026-07-27"),
        ("the day before next month", "2026-07-31", "2026-07-31"),
        ("the day after next month", "2026-09-01", "2026-09-01"),
        ("the day after next year", "2028-01-01", "2028-01-01"),
        ("the day after next quarter", "2027-01-01", "2027-01-01"),
        ("the day after next weekend", "2026-07-27", "2026-07-27"),
        ("the day after next fortnight", "2026-08-10", "2026-08-10"),
        ("the day after next workweek", "2026-07-25", "2026-07-25"),
        ("the day after the first half of 2026", "2026-07-01", "2026-07-01"),
        ("the day after 21st century", "2100-01-01", "2100-01-01"),
        ("the day after next decade", "2040-01-01", "2040-01-01"),
        ("the day after February 2028", "2028-03-01", "2028-03-01"),
        ("the day before March 1 2028", "2028-02-29", "2028-02-29"),
        ("the day after December 31 2026", "2027-01-01", "2027-01-01"),
    ] {
        let text = format!("📅 {phrase}.");
        let times = reader.find(&text, ViewId::SOURCE, Some(reference));
        assert_eq!(times.spans.len(), 1, "{phrase}");
        let (ix, span) = times.spans.iter().next().unwrap();
        let m = times.get(ix);
        assert_eq!(
            (&text[span.range()], m.kind, m.grain, m.timex),
            (phrase, TimeKind::Date, TimeGrain::Day, timex),
            "{phrase}"
        );
        assert_eq!(m.start, Some(DateTime::parse(&format!("{day}T00:00")).unwrap().local_seconds()), "{phrase}");
    }
    for separator in ["\n", "\u{2029}", " https://example.org/ "] {
        for text in [
            format!("the day after{separator}next Monday"),
            format!("the day after next{separator}Monday"),
            format!("the day before{separator}Christmas"),
            format!("the day after{separator}tomorrow"),
        ] {
            let times = reader.find(&text, ViewId::SOURCE, Some(reference));
            assert_eq!(times.spans.len(), 2, "{text}");
            assert!(times.spans.iter().all(|(_, span)| !text[span.range()].contains(separator)), "{text}");
        }
    }
}

#[test]
fn a_skipped_web_address_never_joins_two_times() {
    use turbo_analysis_layers::TimeKind;
    let reference = DateTime::midnight(Date::new(2026, 7, 14).unwrap());
    let found = |reader: &TimeAnnotator, text: &str| {
        let times = reader.find(text, ViewId::SOURCE, Some(reference));
        assert_eq!(times.check(), Ok(()), "{text}");
        times
            .spans
            .iter()
            .map(|(ix, span)| (text[span.range()].to_owned(), times.get(ix).kind, times.get(ix).timex.to_owned()))
            .collect::<Vec<_>>()
    };
    let en = TimeAnnotator::english();
    // The two sides of a skipped address read on their own, and no
    // surface covers the address bytes.
    for (text, want) in [
        ("meet at 3pm https://x.example/a?b=2016 tomorrow", &[("3pm", "T15"), ("tomorrow", "2026-07-15")][..]),
        ("meet at 3pm www.x.example/a?b=2016 tomorrow", &[("3pm", "T15"), ("tomorrow", "2026-07-15")]),
        ("meet at 3pm WWW.X.EXAMPLE tomorrow", &[("3pm", "T15"), ("tomorrow", "2026-07-15")]),
        ("3pm on https://x.example tomorrow", &[("3pm", "T15"), ("tomorrow", "2026-07-15")]),
        ("tomorrow https://x.example 3pm", &[("tomorrow", "2026-07-15"), ("3pm", "T15")]),
        ("tomorrow at https://x.example 3pm", &[("tomorrow", "2026-07-15"), ("3pm", "T15")]),
        ("from 3pm https://x.example to 4pm", &[("3pm", "T15"), ("4pm", "T16")]),
        ("from 3pm to https://x.example 4pm", &[("3pm", "T15"), ("4pm", "T16")]),
        ("between 3pm and https://x.example 4pm", &[("3pm", "T15"), ("4pm", "T16")]),
        ("3 days after https://x.example tomorrow", &[("3 days", "P3D"), ("tomorrow", "2026-07-15")]),
        ("2 days https://x.example 1 hour", &[("2 days", "P2D"), ("1 hour", "PT1H")]),
        ("tomorrow https://x.example night", &[("tomorrow", "2026-07-15"), ("night", "TNI")]),
        ("tonight at https://x.example 1am", &[("tonight", "2026-07-14TNI"), ("1am", "T01")]),
        ("July 14 https://x.example 2026", &[("July 14", "XXXX-07-14"), ("2026", "2026")]),
        ("3 https://x.example hours", &[]),
        ("in 5 https://x.example minutes", &[]),
        // Controls: a gap that is not a skipped address reads as before,
        // and joining still works when no address stands in between.
        ("meet at 3pm x.example/a?b=2016 tomorrow", &[("3pm", "T15"), ("=2016", "2016"), ("tomorrow", "2026-07-15")]),
        ("meet at 3pm gap 2016 tomorrow", &[("3pm", "T15"), ("2016", "2016"), ("tomorrow", "2026-07-15")]),
        ("3pm tomorrow", &[("3pm tomorrow", "2026-07-15T15")]),
        ("from 3pm to 4pm", &[("from 3pm to 4pm", "(T15,T16,PT1H)")]),
        ("3 hours", &[("3 hours", "PT3H")]),
    ] {
        let rows = found(&en, text);
        let got: Vec<_> = rows.iter().map(|(surface, _, timex)| (surface.as_str(), timex.as_str())).collect();
        assert_eq!(got, want, "{text}");
        assert!(got.iter().all(|(surface, _)| !surface.contains("://")), "{text}");
    }
    // The split mentions keep their own spans and resolved bounds.
    let text = "meet at 3pm https://x.example/a?b=2016 tomorrow";
    let times = en.find(text, ViewId::SOURCE, Some(reference));
    let rows: Vec<_> = times.spans.iter().map(|(ix, span)| (span.start, span.end, times.get(ix))).collect();
    assert_eq!(rows.len(), 2, "{text}");
    assert_eq!((rows[0].0, rows[0].1, rows[0].2.kind, rows[0].2.start), (8, 11, TimeKind::Time, Some(54_000)));
    assert_eq!(
        (rows[1].0, rows[1].1, rows[1].2.kind, rows[1].2.start),
        (39, 47, TimeKind::Date, Some(DateTime::parse("2026-07-15T00:00").unwrap().local_seconds()))
    );
    let es = TimeAnnotator::spanish();
    for (text, want) in [
        ("a las 15 https://x.example/a?b=2016 mañana", &[("15", "T15"), ("mañana", "2026-07-15")][..]),
        ("de 3 a https://x.example 4 de la tarde", &[("4 de la tarde", "T16")]),
        ("el lunes https://x.example a las 15", &[("lunes", "XXXX-WXX-1"), ("15", "T15")]),
        ("3 https://x.example horas", &[]),
        ("dentro de 5 https://x.example minutos", &[]),
    ] {
        let rows = found(&es, text);
        let got: Vec<_> = rows.iter().map(|(surface, _, timex)| (surface.as_str(), timex.as_str())).collect();
        assert_eq!(got, want, "{text}");
    }
    let nl = TimeAnnotator::dutch();
    for (text, want) in [
        ("morgen https://x.example om 15 uur", &[("morgen", "2026-07-15"), ("15 uur", "T15")][..]),
        ("3 https://x.example uur", &[]),
    ] {
        let rows = found(&nl, text);
        let got: Vec<_> = rows.iter().map(|(surface, _, timex)| (surface.as_str(), timex.as_str())).collect();
        assert_eq!(got, want, "{text}");
    }
    // The break holds for every output of the shared chart, not only
    // for times: a number and its scale or unit stay apart as well.
    fn surfaces<'t>(grammar: &'static dyn Grammar, output: Output, text: &'t str) -> Vec<&'t str> {
        let mut parser = Parser::new(grammar);
        parser.parse(text);
        let mut mentions = Vec::new();
        parser.select(text, output, &mut mentions);
        mentions.iter().map(|m| &text[m.start as usize..m.end as usize]).collect()
    }
    assert_eq!(surfaces(&ENGLISH, Output::Number, "two https://x.example thousand"), ["two"]);
    assert_eq!(surfaces(&ENGLISH, Output::Number, "two thousand"), ["two thousand"]);
    assert_eq!(surfaces(&ENGLISH_UNITS, Output::Quantity, "5 https://x.example euros"), ["euros"]);
}
