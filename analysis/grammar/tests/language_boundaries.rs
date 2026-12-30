//! Public language rules keep calendar and numeric limits after the module split.
use turbo_analysis::{Annotator, ViewId};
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
    assert_eq!(GrammarAnnotator::VERSION, "4");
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
fn cdn_is_a_currency_only_as_part_of_its_mark() {
    let reader = GrammarAnnotator::english();
    for (prefix, surface, iso) in
        [("CDN ", "$40", "USD"), ("cdn ", "$40", "USD"), ("Cdn", "Cdn$40", "CAD"), ("CDN", "CDN$40", "CAD")]
    {
        let text = format!("fast {prefix}$40");
        let amounts = reader.find(&text, ViewId::SOURCE).money;
        assert_eq!(amounts.spans.len(), 1, "{text}");
        let (i, sp) = amounts.spans.iter().next().unwrap();
        assert_eq!((&text[sp.range()], amounts.currency[i.get()].as_str()), (surface, iso), "{text}");
    }
}

#[test]
fn a_reversed_dollar_mark_starts_an_amount() {
    let reader = GrammarAnnotator::english();
    for text in ["books 2024 $A40", "tickets 2 $US40"] {
        let amounts = reader.find(text, ViewId::SOURCE).money;
        assert_eq!(amounts.spans.len(), 1, "{text}");
        let (i, sp) = amounts.spans.iter().next().unwrap();
        assert_eq!(&text[sp.range()], text.split_whitespace().last().unwrap(), "{text}");
        assert_eq!(amounts.amount(i).to_plain_string(), "40");
    }
}

#[test]
fn the_multiplier_stops_before_the_next_price() {
    let reader = GrammarAnnotator::english();
    for text in ["salary 100k $A40", "model 2m $US40", "salary 100k $A500"] {
        let amounts = reader.find(text, ViewId::SOURCE).money;
        assert_eq!(amounts.spans.len(), 1, "{text}");
        let (_, sp) = amounts.spans.iter().next().unwrap();
        assert_eq!(&text[sp.range()], text.split_whitespace().last().unwrap(), "{text}");
    }
}

#[test]
fn the_mark_on_a_non_ascii_price_cannot_label_a_year() {
    let reader = GrammarAnnotator::english();
    for text in ["books 2024 $A４０", "books 2024 $US٤٠"] {
        assert!(reader.find(text, ViewId::SOURCE).money.spans.is_empty(), "{text}");
    }
}

fn check_en_units(cases: &[(&str, &[(&str, f64)])]) {
    for &(text, want) in cases {
        let mut parser = Parser::new(&ENGLISH_UNITS);
        parser.parse(text);
        let mut matches = Vec::new();
        parser.select(text, Output::Quantity, &mut matches);
        let got: Vec<(String, f64)> = matches
            .iter()
            .filter_map(|m| match m.value {
                Value::Quantity(q) => Some((text[m.start as usize..m.end as usize].to_owned(), q.value().to_f64())),
                _ => None,
            })
            .collect();
        let want: Vec<(String, f64)> = want.iter().map(|&(s, a)| (s.to_owned(), a)).collect();
        assert_eq!(got, want, "{text}");
    }
}

#[test]
fn zero_with_a_negation_keeps_its_sign_until_the_minor_unit_is_known() {
    check_en_units(&[
        ("minus $A0 2", &[("minus $A0", 0.0)]),
        ("minus $US0 50", &[("minus $US0", 0.0)]),
        ("-$A0 2", &[("-$A0", 0.0)]),
        ("−$A0 2", &[("−$A0", 0.0)]),
        ("-$US0 50", &[("-$US0", 0.0)]),
        ("-$A0.00 2", &[("-$A0.00", 0.0)]),
        ("-$MX0 and 50", &[("-$MX0 and 50", -0.5)]),
        ("-$0 and 50", &[("-$0 and 50", -0.5)]),
        ("minus $A0.00 2", &[("minus $A0.00", 0.0)]),
        ("negative $MX0 and 50", &[("negative $MX0", 0.0)]),
        ("minus $0 and 50", &[("minus $0", 0.0)]),
        ("minus $A0.00 and 50 cents", &[("minus $A0.00 and 50 cents", -0.5)]),
    ]);
}

#[test]
fn a_count_after_a_regional_dollar_price_does_not_invent_cents() {
    check_en_units(&[
        ("$A1 23 and 50 cents", &[("$A1", 1.0), ("50 cents", 50.0)]),
        ("$A40k 2", &[("$A40k", 40000.0)]),
        ("$A40M 2", &[("$A40M", 40000000.0)]),
        ("$A40bn 2", &[("$A40bn", 40000000000.0)]),
        ("$A40 two", &[("$A40", 40.0)]),
        ("CDN$40 twenty-five", &[("CDN$40", 40.0)]),
        ("A$40 2", &[("A$40", 40.0)]),
        ("US$40k 2", &[("US$40k", 40000.0)]),
        ("CDN$ 1 23 and 50 cents", &[("CDN$ 1", 1.0), ("50 cents", 50.0)]),
        ("A$ 1 23 and 50 cents", &[("A$ 1", 1.0), ("50 cents", 50.0)]),
        ("$A1 and twenty-three", &[("$A1 and twenty-three", 1.23)]),
        ("$US40 2 each", &[("$US40", 40.0)]),
        ("$A1 23 cents", &[("$A1 23 cents", 1.23)]),
        ("$A1 and 23", &[("$A1 and 23", 1.23)]),
    ]);
}

#[test]
fn a_regional_prefix_can_take_explicit_hundredths_but_a_multiplier_cannot() {
    check_en_units(&[
        ("A$1 and 23", &[("A$1 and 23", 1.23)]),
        ("US$1 and 23", &[("US$1 and 23", 1.23)]),
        ("CDN$1 and 23", &[("CDN$1 and 23", 1.23)]),
        ("-CDN$0 and 50", &[("-CDN$0 and 50", -0.5)]),
        ("-A$0 and 50", &[("-A$0 and 50", -0.5)]),
        ("two hundred dollars and 23", &[("two hundred dollars and 23", 200.23)]),
        ("$A40k and twenty-three", &[("$A40k", 40000.0)]),
        ("$A40k and 2", &[("$A40k", 40000.0)]),
        ("A$40k and 2", &[("A$40k", 40000.0)]),
        ("$A40M and 2", &[("$A40M", 40000000.0)]),
        ("$A40bn and 2", &[("$A40bn", 40000000000.0)]),
    ]);
}

#[test]
fn the_start_of_a_range_date_or_fraction_is_not_cents() {
    let reader = GrammarAnnotator::english();
    for (text, mark, value) in [
        ("$5-$10 10-20", "$10", "10"),
        ("50€-$60 and 10-20 dollars", "$60", "60"),
        ("$20 1/２ kg", "$20", "20"),
        ("20 USD 1/٢ kg", "20 USD", "20"),
        ("20$ 1/२ kg", "20$", "20"),
        ("$20 2-３pm", "$20", "20"),
        ("$20 3:４５pm", "$20", "20"),
        ("$20 3.４.2026", "$20", "20"),
        ("20$ 1/2 g", "20$", "20"),
        ("20$ 1/2 l", "20$", "20"),
        ("20$ 1/2 m", "20$", "20"),
        ("20€ 1/2 kg", "20€", "20"),
        ("1 234 € 12/25", "1 234 €", "1234"),
        ("1 234 $ 1/2 hour ago", "1 234 $", "1234"),
        ("20$ 1/2%", "20$", "20"),
        ("$50\n\n5% and 5 percent", "$50", "50"),
        ("20$ 15%", "20$", "20"),
        ("20€ 25%", "20€", "20"),
        ("20 USD 15%", "20 USD", "20"),
        ("12/25$40 day pass", "$40", "40"),
        ("12/25$40 second class", "$40", "40"),
        ("15 dollars 50. 3 seats left", "15 dollars 50", "15.5"),
        ("$60 and 10. 3 seats left", "$60 and 10", "60.1"),
    ] {
        let amounts = reader.find(text, ViewId::SOURCE).money;
        let at = text.find(mark).unwrap();
        let (i, span) = amounts.spans.iter().find(|(_, s)| s.start as usize == at).unwrap_or_else(|| panic!("{text}"));
        assert_eq!(&text[span.range()], mark, "{text}");
        assert_eq!(amounts.amount(i).to_plain_string(), value, "{text}");
    }
}

#[test]
fn a_price_after_a_date_leaves_the_next_fraction_with_its_unit() {
    let reader = GrammarAnnotator::english();
    for prefix in ["12/25", ""] {
        for tail in ["½ hour ago", "1/2 hour ago", "1/2%", "½% off", "1/2 percent off", "½ kg"] {
            let text = format!("{prefix}$40 {tail}");
            let money = reader.find(&text, ViewId::SOURCE).money;
            let (i, span) = money.spans.iter().next().unwrap_or_else(|| panic!("{text}"));
            assert_eq!(&text[span.range()], "$40", "{text}");
            assert_eq!(money.amount(i).to_plain_string(), "40", "{text}");
            assert_eq!(money.per(i), None, "{text}");
        }
    }
    let text = "12/25$40 1/2 per hour";
    let money = reader.find(text, ViewId::SOURCE).money;
    let (i, span) = money.spans.iter().next().unwrap();
    assert_eq!(&text[span.range()], "$40 1/2 per hour");
    assert_eq!(money.amount(i).to_plain_string(), "40.5");
    assert_eq!(money.per(i), Some("h"));
}

#[test]
fn a_mixed_measurement_after_a_closed_price_keeps_its_integer() {
    check_en_units(&[
        ("20 USD 3 1/2 kg", &[("20 USD", 20.0), ("3 1/2 kg", 3.5)]),
        ("20$ 3 1/2 kg", &[("20$", 20.0), ("3 1/2 kg", 3.5)]),
        ("20€ 3 1/2 kg", &[("20€", 20.0), ("3 1/2 kg", 3.5)]),
    ]);
}

#[test]
fn money_stays_in_its_paragraph() {
    check_en_units(&[
        ("20$\n\n3 400€", &[("20$", 20.0), ("3 400€", 3400.0)]),
        ("20 USD\r\n\r\n3 400 EUR", &[("20 USD", 20.0), ("3 400 EUR", 3400.0)]),
        ("20$\u{2029}3 400€", &[("20$", 20.0), ("3 400€", 3400.0)]),
        ("999\n\n$", &[]),
        ("USD\n\n3", &[]),
        ("USD\n3", &[("USD\n3", 3.0)]),
    ]);
}
