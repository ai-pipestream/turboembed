//! A negated `less than` before a moved point, `no less than 3 days after
//! christmas`, Spanish `no menos de 3 días después de navidad` and Dutch
//! `niet minder dan 3 dagen na 25 december`, bounds the day the move lands
//! on with that day included, as `at least 3 days after christmas` does:
//! on or after December 28, and `no less than 3 days before christmas` on
//! or before December 22. English and Spanish read the same in both
//! default profiles.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each temporal filter of `query` as its surface, comparison and bounds,
/// with the free text left over.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

/// Each query is one filter over the whole query with the comparison and
/// bounds given, in every profile named.
fn check(languages: &[&str], want: &[(&str, QueryComparisonOp, Option<&str>, Option<&str>)]) {
    let mut failures = Vec::new();
    for &language in languages {
        let analyzer = analyzer(language);
        for &(query, op, start, end) in want {
            let row = (query.to_owned(), op, start.map(local), end.map(local));
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], String::new()) {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want [{row:?}]"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A business or working day count keeps the negation on the whole
/// surface: the window reaches the cue, so `no` and `niet` stay in the
/// filter instead of the unnegated range reading alone. English and
/// Spanish read the same in both public profiles; Dutch `werkdagen`
/// reads the same in the nl profile.
#[test]
fn business_and_working_day_counts_keep_the_negated_bound() {
    use QueryComparisonOp::{Gte, Lt};
    check(
        &["en", "es"],
        &[
            ("no less than 3 business days after today", Gte, Some("2026-07-17T00:00"), None),
            ("no less than 3 working days after today", Gte, Some("2026-07-17T00:00"), None),
            ("no less than 2 working days after today", Gte, Some("2026-07-16T00:00"), None),
            ("no less than 3 business days before today", Lt, None, Some("2026-07-10T00:00")),
            ("no menos de 3 días hábiles después de hoy", Gte, Some("2026-07-17T00:00"), None),
            ("no menos de 3 días laborables después de hoy", Gte, Some("2026-07-17T00:00"), None),
        ],
    );
    check(&["nl"], &[("niet minder dan 3 werkdagen na vandaag", Gte, Some("2026-07-17T00:00"), None)]);
}

#[test]
fn no_less_than_a_move_after_a_point_is_on_or_after_the_day_it_lands_on() {
    use QueryComparisonOp::Gte;
    let dec28 = Some("2026-12-28T00:00");
    check(
        &["en", "es"],
        &[
            ("no less than 3 days after christmas", Gte, dec28, None),
            ("not less than 3 days after christmas", Gte, dec28, None),
            ("No Less Than 3 Days After Christmas", Gte, dec28, None),
            ("no-less than 3 days after christmas", Gte, dec28, None),
            ("no less than 2 weeks after today", Gte, Some("2026-07-28T00:00"), None),
            ("no menos de 3 días después de navidad", Gte, dec28, None),
            ("NO MENOS DE 3 DÍAS DESPUÉS DE NAVIDAD", Gte, dec28, None),
            ("no menos de 3 dias despues de hoy", Gte, Some("2026-07-17T00:00"), None),
        ],
    );
}

#[test]
fn no_less_than_a_move_before_a_point_is_on_or_before_the_day_it_lands_on() {
    use QueryComparisonOp::Lt;
    let after_dec22 = Some("2026-12-23T00:00");
    check(
        &["en", "es"],
        &[
            ("no less than 3 days before christmas", Lt, None, after_dec22),
            ("not less than 3 days before christmas", Lt, None, after_dec22),
            ("not-less than 3 days before christmas", Lt, None, after_dec22),
            ("no less than 2 weeks before august 1", Lt, None, Some("2026-07-19T00:00")),
            ("no menos de 3 días antes de navidad", Lt, None, after_dec22),
            ("no-menos de 3 días antes de navidad", Lt, None, after_dec22),
            ("no menos-de 3 días antes de navidad", Lt, None, after_dec22),
            ("no menos de 3 dias antes de hoy", Lt, None, Some("2026-07-12T00:00")),
        ],
    );
}

#[test]
fn dutch_niet_minder_dan_bounds_the_day_the_move_lands_on() {
    use QueryComparisonOp::{Gte, Lt};
    check(
        &["nl"],
        &[
            ("niet minder dan 3 dagen na 25 december", Gte, Some("2026-12-28T00:00"), None),
            ("niet minder dan 3 dagen voor 25 december", Lt, None, Some("2026-12-23T00:00")),
        ],
    );
}

/// `no more than` before the same points bounds the other side of the same
/// day, so `no less than` and `no more than` share exactly the day the
/// move lands on. `less than` takes in neither the point nor that day
/// (the B1/S2 rule of #3964), so it and `no less than` share no day.
#[test]
fn the_neighbouring_forms_keep_their_readings() {
    use QueryComparisonOp::{Gte, Lt, Range};
    check(
        &["en", "es"],
        &[
            ("no more than 3 days after christmas", Lt, None, Some("2026-12-29T00:00")),
            ("no more than 3 days before christmas", Gte, Some("2026-12-22T00:00"), None),
            ("no más de 3 días después de navidad", Lt, None, Some("2026-12-29T00:00")),
            ("no más de 3 días antes de navidad", Gte, Some("2026-12-22T00:00"), None),
            ("more than 3 days after christmas", Gte, Some("2026-12-29T00:00"), None),
            ("less than 3 days after christmas", Range, Some("2026-12-26T00:00"), Some("2026-12-28T00:00")),
            ("less than 3 days before christmas", Range, Some("2026-12-23T00:00"), Some("2026-12-25T00:00")),
            ("menos de 3 días después de navidad", Range, Some("2026-12-26T00:00"), Some("2026-12-28T00:00")),
            ("menos de 3 días antes de navidad", Range, Some("2026-12-23T00:00"), Some("2026-12-25T00:00")),
        ],
    );
}

/// No two filters of these share a word, whatever the separator.
#[test]
fn no_two_filters_share_a_word() {
    for (language, query) in [
        ("en", "no less than 3 days after christmas"),
        ("en", "no less than 3 days, after christmas"),
        ("en", "no less than 3 days\nafter christmas"),
        ("en", "no less than\n3 days before christmas"),
        ("en", "no\nless than 3 days after christmas"),
        ("en", "no, less than 3 days after christmas"),
        ("en", "no less than 3 hours after today"),
        ("es", "no less than 3 days, before christmas"),
        ("es", "no menos de 3 días, después de navidad"),
        ("es", "no menos de 3 días\nantes de navidad"),
        ("nl", "niet minder dan 3 dagen, na 25 december"),
    ] {
        let plan = analyzer(language).analyze(query).unwrap();
        for (i, a) in plan.filters.iter().enumerate() {
            for b in &plan.filters[i + 1..] {
                let (a, b) = (a.span.range(), b.span.range());
                assert!(a.end <= b.start || b.end <= a.start, "{language} {query:?}: {:?}", plan.filters);
            }
        }
    }
}

/// A move in business days is one word longer, so the time window's
/// reach stops at `less`: the `no` before it still joins the comparison.
#[test]
fn no_less_than_a_move_in_business_days_keeps_its_negation() {
    use QueryComparisonOp::{Gte, Lt};
    check(
        &["en"],
        &[
            ("no less than 3 business days after christmas", Gte, Some("2026-12-30T00:00"), None),
            ("not less than 3 business days after christmas", Gte, Some("2026-12-30T00:00"), None),
            ("no less than 3 business days before christmas", Lt, None, Some("2026-12-23T00:00")),
        ],
    );
}

/// A line break leaves the plain `less` window and keeps the negation free.
#[test]
fn a_line_break_after_the_negation_leaves_the_plain_window() {
    use QueryComparisonOp::Range;
    for (language, query, free) in [
        ("en", "no\nless than 3 days after christmas", "no"),
        ("en", "not\nless than 3 days after christmas", "not"),
        ("nl", "niet\nminder dan 3 uur na vandaag", "niet"),
    ] {
        let plan = analyzer(language).analyze(query).unwrap();
        assert_eq!(plan.free_text, free, "{language} {query:?}");
        assert_eq!(plan.filters.len(), 1, "{language} {query:?}");
        assert_eq!(plan.filters[0].comparison, Range, "{language} {query:?}");
        assert!(!plan.filters[0].surface.contains(free), "{language} {query:?}");
    }
}

#[test]
fn fractional_negated_moves_keep_their_bounds() {
    use QueryComparisonOp::{Gte, Lte};
    check(
        &["en", "es"],
        &[
            ("no less than 1.5 days after christmas", Gte, Some("2026-12-26T12:00"), None),
            ("no less than 1.5 days before christmas", Lte, None, Some("2026-12-23T12:00")),
            ("not less than 1.5 days before christmas", Lte, None, Some("2026-12-23T12:00")),
            ("no menos de 1,5 días después de hoy", Gte, Some("2026-07-15T12:00"), None),
            ("no menos de 1,5 días antes de hoy", Lte, None, Some("2026-07-12T12:00")),
        ],
    );
    check(&["nl"], &[("niet minder dan 1,5 dag voor 25 december", Lte, None, Some("2026-12-23T12:00"))]);
}

#[test]
fn hyphenated_clock_negation_before_a_day_stays_one_bound() {
    use QueryComparisonOp::Lte;
    check(
        &["en", "es"],
        &[
            ("no-less than 3 hours before today", Lte, None, Some("2026-07-13T21:00")),
            ("not-less than 3 hours before today", Lte, None, Some("2026-07-13T21:00")),
            ("no-menos de 3 horas antes de navidad", Lte, None, Some("2026-12-24T21:00")),
            ("no menos-de 3 horas antes de navidad", Lte, None, Some("2026-12-24T21:00")),
        ],
    );
}

#[test]
fn dutch_no_less_before_keeps_its_bound_before_trailing_words() {
    use QueryComparisonOp::{Lt, Lte};
    let nl = analyzer("nl");
    for (query, want_op, want_end, want_surface, want_free) in [
        (
            "niet minder dan 3 dagen voor kerstmis vliegen",
            Lt,
            "2026-12-23T00:00",
            "niet minder dan 3 dagen voor kerstmis",
            "vliegen",
        ),
        (
            "niet minder dan 3 dagen voor 25 december boeken",
            Lt,
            "2026-12-23T00:00",
            "niet minder dan 3 dagen voor 25 december",
            "boeken",
        ),
        (
            "niet minder dan 1,5 dag voor 25 december vliegen",
            Lte,
            "2026-12-23T12:00",
            "niet minder dan 1,5 dag voor 25 december",
            "vliegen",
        ),
        // `om` and `te` are Dutch stopwords, leaving `vliegen` in free text.
        (
            "niet minder dan 3 dagen voor kerstmis om te vliegen",
            Lt,
            "2026-12-23T00:00",
            "niet minder dan 3 dagen voor kerstmis",
            "vliegen",
        ),
    ] {
        let got = rows(&nl, query);
        let want = (vec![(want_surface.to_owned(), want_op, None, Some(local(want_end)))], want_free.to_owned());
        assert_eq!(got, want, "`{query}`");
    }
}

/// A clock length before a day continued by a clock binds the whole moved
/// point (`om 5 uur` belongs to the day), as the English twin and the
/// Dutch `na` form do. A digit-led or word-led phrase after the day is no
/// clock continuation, so the plain day bound stands and the phrase stays
/// free. Neither may drop `niet` and leave an unnegated `minder dan` head.
#[test]
fn dutch_clock_length_before_a_clock_continued_day_keeps_its_negation() {
    use QueryComparisonOp::{Gte, Lte};
    let nl = analyzer("nl");
    for (query, want_op, want_start, want_end, want_surface, want_free) in [
        (
            "niet minder dan 3 uur voor 25 december om 5 uur",
            Lte,
            None,
            Some("2026-12-25T02:00"),
            "niet minder dan 3 uur voor 25 december om 5 uur",
            "",
        ),
        (
            "niet minder dan 3 uur voor 25 december 3 personen",
            Lte,
            None,
            Some("2026-12-24T21:00"),
            "niet minder dan 3 uur voor 25 december",
            "3 personen",
        ),
        (
            "niet minder dan 3 uur voor 25 december boeken",
            Lte,
            None,
            Some("2026-12-24T21:00"),
            "niet minder dan 3 uur voor 25 december",
            "boeken",
        ),
        (
            "niet minder dan 3 uur na 25 december om 5 uur",
            Gte,
            Some("2026-12-25T08:00"),
            None,
            "niet minder dan 3 uur na 25 december om 5 uur",
            "",
        ),
        (
            "niet minder dan 3 uur na 25 december 3 personen",
            Gte,
            Some("2026-12-25T03:00"),
            None,
            "niet minder dan 3 uur na 25 december",
            "3 personen",
        ),
    ] {
        let got = rows(&nl, query);
        let want = (
            vec![(want_surface.to_owned(), want_op, want_start.map(local), want_end.map(local))],
            want_free.to_owned(),
        );
        assert_eq!(got, want, "`{query}`");
    }
}

#[test]
fn unicode_dash_keeps_negated_comparison() {
    use turbo_unicode::category::{GeneralCategory, general_category};
    // U+058A can remain in the negation token. Others are gaps between tokens.
    let dashes: Vec<_> = (char::MIN..=char::MAX)
        .filter(|&c| c != '-' && (c == '\u{2212}' || general_category(c) == GeneralCategory::Pd))
        .collect();
    for (lang, ascii) in [
        ("en", "no-less than 2 minutes ago"),
        ("en", "not-less than 3 days ago"),
        ("en", "no-less than 2 hours from now"),
        ("es", "no-menos de 2 minutos"),
        ("es", "no-menos de 2min"),
        ("es", "no-menos\u{2060}de 2min"),
        ("en", "not-less\u{2060}than 2 minutes"),
        ("es", "no-menos-de 2 minutos"),
        ("en", "not-less-than 2 minutes"),
        ("en", "no-less than 2min"),
        ("en", "no-less than 3 days after christmas"),
        ("en", "not-less than 2 weeks before today"),
        ("en", "no-less than 3 business days after christmas"),
        ("en", "no-less than 2 minutes before 3pm"),
        ("es", "no-menos de 3 días después de navidad"),
        ("es", "no-menos de 3 días antes de navidad"),
        ("es", "no-menos de 3 días hábiles después de hoy"),
        ("en", "not-less than twenty five hours after today"),
        ("es", "no-menos de veinticinco horas después de hoy"),
    ] {
        let analyzer = analyzer(lang);
        let plan = analyzer.analyze(ascii).unwrap();
        assert_eq!(plan.filters.len(), 1, "{ascii}");
        assert!(plan.free_text.is_empty(), "{ascii}");
        let expected = &plan.filters[0];
        assert_ne!(expected.comparison, QueryComparisonOp::Range, "{ascii}");
        for dash in &dashes {
            let input = ascii.replacen('-', &dash.to_string(), 1);
            let got = analyzer.analyze(&input).unwrap();
            assert_eq!(got.filters.len(), 1, "{input}");
            assert!(got.free_text.is_empty(), "{input}");
            let filter = &got.filters[0];
            assert_eq!(filter.surface, input);
            assert_eq!(&input[filter.span.range()], input);
            assert_eq!(&input[filter.value_span.range()], &ascii[expected.value_span.range()], "{input}");
            assert_eq!(filter.comparison, expected.comparison, "{input}");
            // Compare duration_ms and inclusivity as well as both bounds.
            assert_eq!(filter.payload, expected.payload, "{input}");
        }
    }
}

#[test]
fn unicode_dash_preserves_both_filters_before_another_shift() {
    let analyzer = analyzer("en");
    let input = "no-less than 3 days before 2 days ago";
    let (mut expected, free) = rows(&analyzer, input);
    assert_eq!(expected.len(), 2);
    assert_eq!(expected[0].1, QueryComparisonOp::Gte);
    assert_eq!(expected[1].1, QueryComparisonOp::Lt);
    for dash in ['\u{2013}', '\u{058a}', '\u{3030}', '\u{2212}'] {
        let text = input.replacen('-', &dash.to_string(), 1);
        expected[0].0 = format!("no{dash}less than 3 days");
        assert_eq!(rows(&analyzer, &text), (expected.clone(), free.clone()), "{text}");
    }
}

#[test]
fn dash_not_glued_to_the_comparator_does_not_flip_it() {
    let analyzer = analyzer("en");
    let (expected, _) = rows(&analyzer, "less than 2 minutes ago");
    assert_eq!(expected[0].1, QueryComparisonOp::Range);
    for text in ["no \u{2013} less than 2 minutes ago", "note\u{2013}less than 2 minutes ago"] {
        assert_eq!(rows(&analyzer, text).0, expected, "{text}");
    }
    let (plain, _) = rows(&analyzer, "less than 3 days after christmas");
    for prefix in ["no \u{2013}", "no\u{2013} ", "not\u{2013}\u{2013}", "no\n\u{2013}", "note\u{2013}"] {
        let text = format!("{prefix}less than 3 days after christmas");
        assert_eq!(rows(&analyzer, &text).0, plain, "{text}");
    }
    assert!(rows(&analyzer, "no\u{2011}parking").0.is_empty());
}
