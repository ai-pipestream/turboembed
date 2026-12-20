//! Check the grammar's base unit and numeral style before treating a
//! fractional count as an impossible move.

use super::{Date, LANGUAGES, QueryAnalysisProfile, QueryComparisonOp, analyzer, local, rows};

#[test]
fn scaled_and_grouped_counts_keep_the_same_window_as_whole_counts() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let a = analyzer(language);
        let p = QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        for (query, control) in [
            ("1,001 to 2,000 hr ago", "1001 to 2000 hr ago"),
            ("1,001 to 2,000 hrs ago", "1001 to 2000 hrs ago"),
            ("1,001 to 2,000 min ago", "1001 to 2000 min ago"),
            ("1,001 to 2,000 mins ago", "1001 to 2000 mins ago"),
            ("1,001 to 2,000 wk ago", "1001 to 2000 wk ago"),
            ("1,001 to 2,000 sec ago", "1001 to 2000 sec ago"),
            ("hace de 1.001 a 2.000 hr", "hace de 1001 a 2000 hr"),
            ("hace de 1.001 a 2.000 hrs", "hace de 1001 a 2000 hrs"),
            ("hace de 1.001 a 2.000 min", "hace de 1001 a 2000 min"),
            ("hace de 1.001 a 2.000 mins", "hace de 1001 a 2000 mins"),
            ("1.001 tot 2.000 min geleden", "1001 tot 2000 min geleden"),
            ("1.001 tot 2.000 sec geleden", "1001 tot 2000 sec geleden"),
            ("1.001 tot 2.000 wk geleden", "1001 tot 2000 wk geleden"),
            ("hace entre 1.001 y 2.000 min", "hace entre 1001 y 2000 min"),
            ("1.5 to 3 decades ago", "15 to 30 years ago"),
            ("1.5 to 3 decades from today", "15 to 30 years from today"),
            ("1/2 to 3 decades ago", "5 to 30 years ago"),
            ("one and a half to three decades ago", "15 to 30 years ago"),
            ("0.15 to 2 centuries ago", "15 to 200 years ago"),
            ("1,200 to 2,000 months ago", "1200 to 2000 months ago"),
            ("1,200 to 2,000 months from today", "1200 to 2000 months from today"),
            ("hace de 1,5 a 3 semestres", "hace de 9 a 18 meses"),
            ("hace de 1,5 a 3 décadas", "hace de 15 a 30 años"),
            ("hace de 1.200 a 2.000 meses", "hace de 1200 a 2000 meses"),
            ("1,5 tot 3 decennia geleden", "15 tot 30 jaar geleden"),
            ("1.200 tot 2.000 maanden geleden", "1200 tot 2000 maanden geleden"),
            ("1.200 tot 2.000 weekend geleden", "1200 tot 2000 weekend geleden"),
            ("1.5 to twenty-one days from today", "1.5 to 21 days from today"),
        ] {
            // Only the Dutch profile includes the Dutch time grammar.
            if language != "nl" && query.contains(" tot ") {
                continue;
            }
            let (mut expected, _) = rows(&a, control);
            if let [r] = expected.as_mut_slice() {
                r.0 = query.into();
            }
            let (got, free) = rows(&a, query);
            let plan = p.analyze(query).unwrap();
            let whole = p.analyze(control).unwrap();
            if expected.len() != 1
                || got != expected
                || !free.is_empty()
                || plan.filters.len() != 1
                || plan.filters[0].surface != query
                || whole.filters.len() != 1
                || plan.filters[0].kind != whole.filters[0].kind
            {
                failures.push(format!(
                    "{language} {query}: got {got:?}, expected {expected:?}, profile {} filters",
                    plan.filters.len()
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn an_inexact_count_stays_free_text_after_scaling_or_reading_a_hyphen() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let a = analyzer(language);
        let p = QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        for query in [
            "1.001 to 3 hr ago",
            "1.001 to 3 hrs ago",
            "1.001 to 3 min ago",
            "1.001 to 3 mins ago",
            "1.001 to 3 wk ago",
            "1.001 to 3 sec ago",
            "hace de 1,001 a 3 hr",
            "hace de 1,001 a 3 hrs",
            "hace de 1,001 a 3 min",
            "hace de 1,001 a 3 mins",
            "1,001 tot 3 min geleden",
            "1,001 tot 3 sec geleden",
            "1,001 tot 3 wk geleden",
            "hace de 0,5 a 1 hábil",
            "de 0,5 a 1 hábil después de hoy",
            "hace de 0,5 a 1 habil",
            "hace 1,001-3 min",
            "1,001-3 min después de hoy",
            "entre 1,001 y 3 min después de hoy",
            "tussen 1,001 en 3 sec geleden",
            "1,001 tot en met 3 sec geleden",
            "1.25 to 3 decades ago",
            "0.005 to 2 centuries ago",
            "hace de 1,2 a 3 semestres",
            "1,25 tot 3 decennia geleden",
            "1.200 to 2.000 months ago",
            "1,200.5 to 2,000 months ago",
            "hace de 1,200 a 2,000 meses",
            "1,200 tot 2,000 maanden geleden",
            "1,200 tot 2,000 weekend geleden",
            "0,001 tot 3 week geleden",
            "1.5 to twenty-one months from today",
            "1.5 to thirty-two months from today",
            "between 1/2 and 3 months from today",
            "1/2-3 months from today",
            "1/2 to 3.5 months from today",
            "between 1/2 and 3.5 months after July 15",
            "1/3 to 3 hours from today",
            "1/2 tot 3 maanden vanaf vandaag",
            "7/14-3.5 months from today",
            "1.5 to 3 months and 30 minutes from today",
            "1.5 to 3 months and 30 minutes ago",
            "0.001 to 3 hours and 30 minutes before 5pm",
            "entre 1/2 y 3 meses después de hoy",
        ] {
            let (got, free) = rows(&a, query);
            let plan = p.analyze(query).unwrap();
            if !got.is_empty() || !plan.filters.is_empty() || free.is_empty() || plan.free_text.is_empty() {
                failures.push(format!("{language} {query}: got {got:?}, profile {} filters", plan.filters.len()));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn entre_keeps_a_complete_calendar_range() {
    let query = "entre 15/06 y 3 meses después de hoy";
    let expected = vec![(
        query.to_owned(),
        QueryComparisonOp::Range,
        Some(local("2026-06-15T00:00")),
        Some(local("2026-10-15T00:00")),
    )];
    assert_eq!(rows(&analyzer("es"), query), (expected, String::new()));
}

#[test]
fn bare_habil_needs_a_numeral() {
    let a = analyzer("es");
    let query = "hace de 1 a 2 hábil";
    let (valid, free) = rows(&a, query);
    assert_eq!(valid.len(), 1);
    assert_eq!(valid[0].0, query);
    assert_eq!(valid[0].1, QueryComparisonOp::Range);
    assert!(free.is_empty());
    let (adjective, _) = rows(&a, "de 0,5 a un hábil después de hoy");
    assert_eq!(adjective, rows(&a, "después de hoy").0);
}

#[test]
fn an_unambiguous_slash_date_opens_the_same_window_across_connectors() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let a = analyzer(language);
        let p = QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        for (day, first) in [("7/14", "2026-07-14T00:00"), ("2/15", "2026-02-15T00:00")] {
            let control = p.analyze(&format!("{day} to 3 months from today")).unwrap();
            assert_eq!(control.filters.len(), 1);
            for prefix in [
                format!("{day}-3"),
                format!("{day}- 3"),
                format!("{day} -3"),
                format!("{day} - 3"),
                format!("{day}\u{2013}3"),
                format!("{day}~3"),
                format!("between {day} and 3"),
                format!("BETWEEN {day} AND 3"),
            ] {
                let query = format!("{prefix} months from today");
                let expected = vec![(
                    query.clone(),
                    QueryComparisonOp::Range,
                    Some(local(first)),
                    Some(local("2026-10-15T00:00")),
                )];
                let (got, free) = rows(&a, &query);
                let plan = p.analyze(&query).unwrap();
                if got != expected
                    || !free.is_empty()
                    || plan.filters.len() != 1
                    || plan.filters[0].kind != control.filters[0].kind
                    || plan.filters[0].surface != query
                    || query[plan.filters[0].span.range()] != query
                {
                    failures.push(format!(
                        "{language} {query}: got {got:?}, free {free:?}, profile {} filters",
                        plan.filters.len()
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_clock_does_not_anchor_a_duration_with_calendar_units() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let a = analyzer(language);
        let p = QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        for tail in [
            "3 months and 30 minutes before 5pm",
            "3 months and 30 minutes after 5pm",
            "3 months and 30 minutes from 5pm",
            "3 months and 2 hours and 30 minutes before 5pm",
            "3 years and 30 minutes before 5pm",
        ] {
            let query = format!("1.5 to {tail}");
            let (got, free) = rows(&a, &query);
            let expected = rows(&a, tail).0;
            let plan = p.analyze(&query).unwrap();
            let control = p.analyze(tail).unwrap();
            if expected.len() != 2
                || got != expected
                || !free.contains("1.5")
                || plan.filters.len() != 2
                || !plan
                    .filters
                    .iter()
                    .zip(&control.filters)
                    .all(|(f, c)| f.kind == c.kind && f.surface == c.surface && query[f.span.range()] == f.surface)
            {
                failures.push(format!("{language} {query}: got {got:?}, expected {expected:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_slash_range_after_a_multibyte_prefix_keeps_its_original_surface() {
    let query = "café between 7/14 and 3 months from today and 30 dollars";
    let p = QueryAnalysisProfile::builder()
        .with_default_language("en")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = p.analyze(query).unwrap();
    let surfaces: Vec<_> = plan
        .filters
        .iter()
        .map(|f| {
            assert_eq!(f.surface, query[f.span.range()]);
            f.surface.as_str()
        })
        .collect();
    assert_eq!(surfaces, ["between 7/14 and 3 months from today", "30 dollars"]);
    assert_eq!(plan.free_text, "café");
}

#[test]
fn an_exact_slash_count_keeps_its_window_even_when_it_can_name_a_day() {
    for language in LANGUAGES {
        let a = analyzer(language);
        let p = QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let check = |query: String, start: &str, end: &str| {
            let bounds = (Some(local(start)), Some(local(end)));
            let (got, free) = rows(&a, &query);
            assert_eq!(got, [(query.clone(), QueryComparisonOp::Range, bounds.0, bounds.1)], "{language} {query}");
            assert!(free.is_empty(), "{language} {query}: {free}");
            let plan = p.analyze(&query).unwrap();
            assert_eq!(plan.filters.len(), 1, "{language} {query}");
            let f = &plan.filters[0];
            let turbo_query::FilterKind::Temporal(t) = &f.kind else { panic!("{language} {query}") };
            assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), bounds, "{language} {query}");
            assert_eq!(f.surface, query);
            assert_eq!(&query[f.span.range()], query);
            assert!(plan.free_text.is_empty(), "{language} {query}");
        };
        for (unit, start, end) in [
            ("days", "2026-07-14T12:00", "2026-07-18T00:00"),
            ("weeks", "2026-07-17T12:00", "2026-08-05T00:00"),
            ("decades", "2031-07-14T00:00", "2056-07-15T00:00"),
        ] {
            for count in ["7/14", "1/2"] {
                check(format!("between {count} and 3 {unit} from today"), start, end);
                check(format!("{count} to 3 {unit} from today"), start, end);
            }
            for day in ["July 14", "7/14/2026"] {
                check(format!("{day} to 3 {unit} from today"), "2026-07-14T00:00", end);
            }
        }
    }
}

#[test]
fn an_independent_range_or_clock_after_the_upper_count_keeps_its_filters() {
    for language in LANGUAGES {
        let a = analyzer(language);
        let p = QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let range = "from 2026-07-14 until 2026-09-14";
        for (ending, expected) in [
            (range, vec!["7/14", range]),
            ("after 5pm", vec!["7/14", "3.5 months", "after 5pm"]),
            ("from Boston", vec!["7/14", "3.5 months", "Boston"]),
        ] {
            let query = format!("between 7/14 and 3.5 months {ending}");
            let one = a.analyze(&query).unwrap();
            let plan = p.analyze(&query).unwrap();
            let surfaces = one.filters.iter().map(|f| f.surface.as_str()).collect::<Vec<_>>();
            assert_eq!(surfaces, expected, "{language} {query}");
            let surfaces = plan.filters.iter().map(|f| f.surface.as_str()).collect::<Vec<_>>();
            assert_eq!(surfaces, expected, "{language} {query}");
        }
    }
}

#[test]
fn a_separate_slash_date_keeps_its_day_and_any_independent_filters() {
    type Bound<'a> = (&'a str, Option<&'a str>, Option<&'a str>);
    let july = ("7/14", Some("2026-07-14T00:00"), Some("2026-07-15T00:00"));
    let june = ("15/06", Some("2027-06-15T00:00"), Some("2027-06-16T00:00"));
    let january = ("1/16", Some("2027-01-16T00:00"), Some("2027-01-17T00:00"));
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let a = analyzer(language);
        let p = QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let mut check = |query: &str, expected: &[Bound<'_>]| {
            let one = a.analyze(query).unwrap();
            let plan = p.analyze(query).unwrap();
            let matches = |surface: &str, span: &str, start, end, &(s, lo, hi): &Bound<'_>| {
                surface == s && span == s && start == lo.map(local) && end == hi.map(local)
            };
            if one.filters.len() != expected.len()
                || plan.filters.len() != expected.len()
                || !one.filters.iter().zip(expected).all(|(f, e)| {
                    let turbo_query::StructuredFilterPayload::Temporal(t) = &f.payload else { return false };
                    matches(&f.surface, &query[f.span.range()], t.start_epoch_seconds, t.end_epoch_seconds, e)
                })
                || !plan.filters.iter().zip(expected).all(|(f, e)| {
                    let turbo_query::FilterKind::Temporal(t) = &f.kind else { return false };
                    matches(&f.surface, &query[f.span.range()], t.start_epoch_seconds, t.end_epoch_seconds, e)
                })
            {
                failures.push(format!(
                    "{language} {query}: got {:?}, profile {} filters",
                    rows(&a, query).0,
                    plan.filters.len()
                ));
            }
        };
        for query in [
            "between 7/14 and 3.5 months from today",
            "between 7/14 and 1.5 months from today",
            "between 7/14 and 3.5 months from 2026-07-14",
            "between 7/14 and 3.5 months from 7/14/2026",
            "between 7/14 and 3.5 months after July 15",
            "between 7/14 and 3.5 months after July 15, 2026",
            "between 7/14 and 3.5 years after tomorrow",
            "7/14 to 3.5 months from today",
            "7/14~3.5 months from today",
        ] {
            check(query, &[july]);
        }
        check("entre 15/06 y 3,5 meses después de hoy", &[june]);
        let short_date = if language == "nl" {
            ("1/2", Some("2027-02-01T00:00"), Some("2027-02-02T00:00"))
        } else {
            ("1/2", Some("2027-01-02T00:00"), Some("2027-01-03T00:00"))
        };
        check(
            "fecha 1/2 a 3 meses después de hoy",
            &[short_date, ("3 meses después de hoy", Some("2026-10-14T00:00"), Some("2026-10-15T00:00"))],
        );
        check("July 14 to 3.5 months from today", &[("July 14", july.1, july.2)]);
        check("Jan 2 to half a month from today", &[("Jan 2", Some("2027-01-02T00:00"), Some("2027-01-03T00:00"))]);
        for (clock, surface, start, end) in [
            ("at 4pm", "after January 3 at 4pm", Some("2027-01-03T16:00"), None),
            ("@ 4pm", "after January 3 @ 4pm", Some("2027-01-03T16:00"), None),
            ("14:00", "after January 3 14:00", Some("2027-01-03T14:00"), None),
            ("around 4pm", "January 3 around 4pm", Some("2027-01-03T16:00"), Some("2027-01-03T17:00")),
            ("by 4pm", "January 3 by 4pm", None, Some("2027-01-03T16:00")),
        ] {
            check(
                &format!("between 7/14 and 3 months after January 3 {clock}"),
                &[july, ("3 months", None, None), (surface, start, end)],
            );
        }
        check(
            "between 7/14 and 3 hours after breakfast",
            &[july, ("3 hours", None, None), ("after breakfast", Some("1970-01-01T12:00"), None)],
        );
        check("desde 15/06 hasta 3,5 meses después de hoy", &[("desde 15/06", Some("2027-06-15T00:00"), None)]);
        check(
            "between 7/14 and 3 months ago",
            &[july, ("3 months ago", Some("2026-04-01T00:00"), Some("2026-05-01T00:00"))],
        );
        check(
            "between 7/14 and 3 months before today",
            &[july, ("3 months", None, None), ("before today", None, Some("2026-07-14T00:00"))],
        );
        check(
            "1/16 to 3 hours from today",
            &[january, ("3 hours from today", Some("2026-07-14T03:00"), Some("2026-07-14T04:00"))],
        );
        for prefix in ["15/06 tot", "15/06 tot en met", "15/06 t/m", "van 15/06 tot", "tussen 15/06 en"] {
            let query = format!("{prefix} 3 maanden vanaf vandaag");
            if language == "nl" {
                check(&query, &[(&query, Some("2026-06-15T00:00"), Some("2026-10-15T00:00"))]);
            } else {
                check(&query, &[june]);
            }
            check(&format!("{prefix} 3,5 maanden vanaf vandaag"), &[june]);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_calendar_cue_or_padding_distinguishes_a_date_from_a_slash_count() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let a = analyzer(language);
        let p = QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        for query in [
            "01/02 to 3 months from today",
            "1/02 to 3 months from today",
            "01/2 to 3 months from today",
            "reports dated 1/2 to 3 months from today",
            "released on 1/2 to 3 months from today",
            "as of 1/2 to 3 months from today",
            "since 1/2 to 3 months from today",
            "from Monday 1/2 to 3 months from today",
            "1/2/2026 to 3 months from today",
            "01/02/2026 to 3 months from today",
            "between 1/2 and 10/14",
            "01/02 to 10/14",
            "01/02 a 3 meses después de hoy",
            "01/02 tot 3 maanden vanaf vandaag",
            "op 1/2 tot 3 maanden vanaf vandaag",
        ] {
            if language != "nl" && query.contains(" tot ") {
                continue;
            }
            let one = a.analyze(query).unwrap();
            let plan = p.analyze(query).unwrap();
            let day_first = query.contains(" meses ") || query.contains(" maanden ");
            let start = Some(local(if day_first { "2026-02-01T00:00" } else { "2026-01-02T00:00" }));
            let end = Some(local("2026-10-15T00:00"));
            if one.filters.len() != 1
                || plan.filters.len() != 1
                || !one.filters.iter().all(|f| {
                    let turbo_query::StructuredFilterPayload::Temporal(t) = &f.payload else { return false };
                    t.start_epoch_seconds == start
                        && t.end_epoch_seconds == if query.starts_with("since ") { None } else { end }
                        && f.surface == query[f.span.range()]
                })
                || !plan.filters.iter().all(|f| {
                    let turbo_query::FilterKind::Temporal(t) = &f.kind else { return false };
                    (t.start_epoch_seconds, t.end_epoch_seconds) == (start, end) && f.surface == query[f.span.range()]
                })
            {
                failures.push(format!("{language} {query}: got {:?}, profile {:?}", rows(&a, query).0, plan.filters));
            }
        }
        for query in [
            "1/2 to 3 months from today",
            "from 1/2 to 3 months from today",
            "dated. 1/2 to 3 months from today",
            "on\n\n1/2 to 3 months from today",
        ] {
            assert!(rows(&a, query).0.is_empty(), "{language} {query}");
            assert!(p.analyze(query).unwrap().filters.is_empty(), "{language} {query}");
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_day_that_opens_its_own_range_keeps_the_later_bound() {
    let date = Date::new(2026, 7, 14).unwrap();
    let clock = super::DateTime::parse("2026-07-14T15:20:00").unwrap();
    let today = Some(local("2026-07-14T00:00"));
    let tomorrow = Some(local("2026-07-15T00:00"));
    let saturday = Some(local("2026-07-25T00:00"));
    let mut failures = Vec::new();
    for language in LANGUAGES {
        for timed in [false, true] {
            let a = super::OnePassQueryAnalyzer::builder().with_default_language(language);
            let p = QueryAnalysisProfile::builder().with_default_language(language);
            let a = if timed { a.with_reference_datetime(clock) } else { a.with_reference_date(date) }.build().unwrap();
            let p = if timed { p.with_reference_datetime(clock) } else { p.with_reference_date(date) }.build().unwrap();
            // At 15:20 the next July 14 starts in the following year.
            let july = if timed {
                (Some(local("2027-07-14T00:00")), Some(local("2027-07-15T00:00")))
            } else {
                (today, tomorrow)
            };
            for link in ["by", "and before", "up to"] {
                let suffix = format!("from today {link} next friday");
                let query = format!("between 7/14 and 3 months {suffix}");
                let one = a.analyze(&query).unwrap();
                let plan = p.analyze(&query).unwrap();
                let one_suffix = rows(&a, &suffix).0;
                let plan_suffix = p.analyze(&suffix).unwrap();
                assert_eq!(one.filters.len(), 4, "{language} {query}");
                assert_eq!(plan.filters.len(), 4, "{language} {query}");
                assert_eq!(one_suffix.len(), 2);
                assert_eq!(plan_suffix.filters.len(), 2);
                assert_eq!(rows(&a, &query).0[2..], one_suffix, "{language} {query}");
                for (f, expected) in plan.filters[2..].iter().zip(plan_suffix.filters) {
                    let turbo_query::FilterKind::Temporal(t) = &f.kind else { panic!("{query}") };
                    let turbo_query::FilterKind::Temporal(e) = &expected.kind else { panic!("{suffix}") };
                    assert_eq!(
                        (t.start_epoch_seconds, t.end_epoch_seconds),
                        (e.start_epoch_seconds, e.end_epoch_seconds)
                    );
                    assert_eq!(&query[f.span.range()], expected.surface);
                }
            }
            for (relation, day) in [("from today", today), ("after tomorrow", tomorrow)] {
                for connector in ["until", "through"] {
                    let suffix = format!("{relation} {connector} next friday");
                    let query = format!("between 7/14 and 3 months {suffix}");
                    let one = a.analyze(&query).unwrap();
                    let plan = p.analyze(&query).unwrap();
                    // The one-pass analyzer applies `after` to the whole
                    // period. The profile keeps the period itself.
                    let profile_tail = suffix.strip_prefix("after ").unwrap_or(&suffix);
                    let one_tail = if relation == "from today" { (today, saturday) } else { (saturday, None) };
                    let one_expected = [("7/14", july), ("3 months", (None, None)), (&suffix, one_tail)];
                    let plan_expected = [("7/14", july), ("3 months", (None, None)), (profile_tail, (day, saturday))];
                    if one.filters.len() != 3
                        || plan.filters.len() != 3
                        || !one.filters.iter().zip(one_expected).all(|(f, (surface, bounds))| {
                            let super::StructuredFilterPayload::Temporal(t) = &f.payload else { return false };
                            f.surface == surface
                                && (surface != "3 months" || t.value_text == "P3M")
                                && query[f.span.range()] == *surface
                                && (t.start_epoch_seconds, t.end_epoch_seconds) == bounds
                        })
                        || !plan.filters.iter().zip(plan_expected).all(|(f, (surface, bounds))| {
                            let turbo_query::FilterKind::Temporal(t) = &f.kind else { return false };
                            f.surface == surface
                                && (surface != "3 months" || t.value_text == "P3M")
                                && query[f.span.range()] == *surface
                                && (t.start_epoch_seconds, t.end_epoch_seconds) == bounds
                        })
                    {
                        failures.push(format!(
                            "{language} timed={timed} {query}: got {:?}, profile {:?}",
                            rows(&a, &query).0,
                            plan.filters
                        ));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
