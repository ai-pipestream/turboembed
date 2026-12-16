//! A length written as a unit and a half (`a month and a half`, `un mes
//! y medio`, `una semana y media`) or as a number and a half before its
//! unit (`one and a half months`, `dos y medio meses`) is one length, as
//! its decimal is: the grammar moves a day by it when it is exact, and
//! when it is not the whole phrase stays free text. No part of it reads
//! alone, so `un mes` is not the length of `un mes y medio después de
//! hoy`, the day after the relation does not bound the query by itself,
//! and `hace un mes y medio` is not `hace un mes`.

use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each filter of `query` as its surface, comparison and bounds, with
/// the free text left over. A filter that is not temporal says so in its
/// surface and has no bounds.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                return (format!("{} (not temporal)", filter.surface), filter.comparison, None, None);
            };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

/// Each query has no filter in any of `languages`, and its free text
/// keeps the unit of the length and the word it is moved from.
fn check_refused(languages: &[&str], want: &[(&str, &str, &str)]) {
    let mut failures = Vec::new();
    for language in languages {
        let analyzer = analyzer(language);
        for &(query, unit, day) in want {
            let (filters, free) = rows(&analyzer, query);
            if !filters.is_empty() || !free.contains(unit) || !free.contains(day) {
                failures.push(format!(
                    "{language} {query:?}:\n   got {filters:?}, free {free:?}\n  want no filter, free text with {unit:?} and {day:?}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Each `template` with the length and a half in it reads as with the
/// decimal length: the same comparisons and bounds, and either no filter
/// or one over the whole query.
fn check_like_decimal(languages: &[&str], templates: &[&str], amounts: &[(&str, &str)]) {
    let mut failures = Vec::new();
    for language in languages {
        let analyzer = analyzer(language);
        for template in templates {
            for &(written, decimal) in amounts {
                let (query, twin) = (template.replace("{}", written), template.replace("{}", decimal));
                let (got, free) = rows(&analyzer, &query);
                let (want, _) = rows(&analyzer, &twin);
                let bounds = |r: &[Row]| r.iter().map(|&(_, op, s, e)| (op, s, e)).collect::<Vec<_>>();
                let whole = got.is_empty() || got.len() == 1 && got[0].0 == query && free.is_empty();
                if bounds(&got) != bounds(&want) || !whole {
                    failures.push(format!(
                        "{language} {query:?}:\n   got {got:?}, free {free:?}\n  want the bounds of {twin:?}: {want:?}"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_month_and_a_half_moving_a_day_is_refused() {
    check_refused(
        &["en", "es"],
        &[
            ("un mes y medio después de hoy", "mes", "hoy"),
            ("1 mes y medio después de hoy", "mes", "hoy"),
            ("UN MES Y MEDIO DESPUÉS DE HOY", "MES", "HOY"),
            ("un mes y medio antes de hoy", "mes", "hoy"),
            ("dos meses y medio después de hoy", "meses", "hoy"),
            ("un año y medio antes de hoy", "año", "hoy"),
            ("menos de un mes y medio después de hoy", "mes", "hoy"),
            ("más de un mes y medio después de hoy", "mes", "hoy"),
            ("hace un mes y medio", "mes", "hace"),
            ("en un mes y medio", "mes", "medio"),
            ("a month and a half ago", "month", "ago"),
            ("one and a half months ago", "months", "ago"),
            ("a month and a half after today", "month", "today"),
            ("a month and half after today", "month", "today"),
            ("1 month and a half before today", "month", "today"),
            ("less than a month and a half after today", "month", "today"),
            ("a year and a half ago", "year", "ago"),
        ],
    );
}

#[test]
fn a_unit_and_a_half_reads_as_its_decimal() {
    check_like_decimal(
        &["en", "es"],
        &[
            "{} después de hoy",
            "{} antes de hoy",
            "hace {}",
            "en {}",
            "menos de {} después de hoy",
            "más de {} después de hoy",
            "más de {} antes de hoy",
        ],
        &[
            ("un mes y medio", "1,5 meses"),
            ("1 mes y medio", "1,5 meses"),
            ("dos meses y medio", "2,5 meses"),
            ("una semana y media", "1,5 semanas"),
            ("un día y medio", "1,5 días"),
            ("un año y medio", "1,5 años"),
        ],
    );
    check_like_decimal(
        &["en", "es"],
        &[
            "{} ago",
            "{} after today",
            "{} before today",
            "{} from today",
            "less than {} after today",
            "more than {} after today",
            "more than {} before today",
            "in {}",
        ],
        &[
            ("a month and a half", "1.5 months"),
            ("one month and a half", "1.5 months"),
            ("one and a half months", "1.5 months"),
            ("2 and a half months", "2.5 months"),
            ("a week and a half", "1.5 weeks"),
            ("a day and a half", "1.5 days"),
            ("a year and a half", "1.5 years"),
        ],
    );
}

/// A length and a half on its own is one duration, as its decimal is.
#[test]
fn a_month_and_a_half_alone_is_one_duration() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, length) in [
            ("un mes y medio", "un mes y medio"),
            ("proyectos de un mes y medio", "un mes y medio"),
            ("menos de un mes y medio", "menos de un mes y medio"),
            ("a month and a half", "a month and a half"),
        ] {
            let (got, _) = rows(&analyzer, query);
            let surfaces: Vec<&str> = got.iter().map(|r| r.0.as_str()).collect();
            assert_eq!(surfaces, [length], "{language} {query:?}: {got:?}");
        }
    }
}

#[test]
fn a_digit_with_a_trailing_half_includes_the_half() {
    check_like_decimal(
        &["en", "es"],
        &["in {}", "{} ago", "{} from now"],
        &[
            ("1 month and a half", "1.5 months"),
            ("3 years and a half", "3.5 years"),
            ("2 weeks and a half", "2.5 weeks"),
            ("1 day and a half", "1.5 days"),
            ("1 hour and a half", "1.5 hours"),
        ],
    );
}

#[test]
fn a_half_after_a_number_word_does_not_leave_a_month() {
    check_refused(
        &["en", "es"],
        &[
            ("eleven and a half months ago", "months", "ago"),
            ("nineteen and a half years ago", "years", "ago"),
            ("ninety and a half months ago", "months", "ago"),
            ("month and a half from now", "month", "now"),
        ],
    );
}

#[test]
fn no_quantity_ends_before_a_spanish_half() {
    check_like_decimal(
        &["en", "es"],
        &[
            "{} después de hoy",
            "{} antes de hoy",
            "hace {}",
            "en {}",
            "menos de {} después de hoy",
            "más de {} antes de hoy",
        ],
        &[("once meses y medio", "11,5 meses")],
    );
}

#[test]
fn a_half_with_a_clock_unit_reads_the_whole_length() {
    check_like_decimal(
        &["en", "es"],
        &["{} ago", "in {}", "{} from now"],
        &[("a second and a half", "1.5 seconds"), ("a minute and a half", "1.5 minutes")],
    );
}

#[test]
fn exact_lengths_include_the_half_in_the_range() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, start, end) in [
            ("menos de una semana y media después de hoy", "2026-07-14T00:00", "2026-07-24T12:00"),
            // Three whole weeks use the day rule: after today starts tomorrow.
            ("less than 1.5 fortnights after today", "2026-07-15T00:00", "2026-08-04T00:00"),
            ("less than a fortnight and a half after today", "2026-07-15T00:00", "2026-08-04T00:00"),
            ("in an hour and a half", "2026-07-14T01:30", "2026-07-14T02:30"),
            ("less than a week and a half after today", "2026-07-14T00:00", "2026-07-24T12:00"),
        ] {
            let local = |s| Some(turbo_query::DateTime::parse(s).unwrap().local_seconds());
            let want = (query.to_owned(), QueryComparisonOp::Range, local(start), local(end));
            assert_eq!(rows(&analyzer, query), (vec![want], String::new()), "{language} {query}");
        }
    }
}

#[test]
fn a_dutch_quantity_cannot_take_the_first_part_of_a_duration() {
    check_like_decimal(
        &["nl"],
        &["{}", "{} na vandaag", "{} voor vandaag", "over {}"],
        &[("een maand en een half", "1,5 maanden")],
    );
}

#[test]
fn a_fraction_in_the_next_phrase_keeps_the_calendar_range() {
    let local = |s| Some(turbo_query::DateTime::parse(s).unwrap().local_seconds());
    let this_week = (local("2026-07-13T00:00"), local("2026-07-20T00:00"));
    let last_week = (local("2026-07-06T00:00"), local("2026-07-13T00:00"));
    for (language, query, surface, (start, end)) in [
        ("es", "esta semana y media docena de informes", "esta semana", this_week),
        ("es", "informes de esta semana y medio ambiente", "esta semana", this_week),
        ("en", "sales last week and half a dozen refunds", "last week", last_week),
        ("en", "last week and half of this week", "last week", last_week),
        ("en", "last week and half of this week", "this week", this_week),
    ] {
        let (filters, _) = rows(&analyzer(language), query);
        assert!(filters.contains(&(surface.into(), QueryComparisonOp::Range, start, end)), "{query}: {filters:?}");
    }
}

#[test]
fn a_separate_count_cannot_add_to_a_duration() {
    let year = 31_536_000_000;
    for language in ["es", "en"] {
        let analyzer = analyzer(language);
        for (query, surface, ms, money) in [
            (
                "un año y medio millón de dólares",
                "un año",
                year,
                (language == "es").then_some("medio millón de dólares"),
            ),
            (
                "one year and half a million dollars",
                "one year",
                year,
                (language == "en").then_some("half a million dollars"),
            ),
            ("dos años y medio millón de euros", "dos años", 2 * year, None),
            ("un año y medio millón de visitantes", "un año", year, None),
            ("un año y medio ambiente", "un año", year, None),
            ("un año y media docena de informes", "un año", year, None),
            ("one year and half a dozen refunds", "one year", year, None),
            ("un año y medio", "un año y medio", year + year / 2, None),
        ] {
            let plan = analyzer.analyze(query).unwrap();
            let first = plan.filters.first().unwrap_or_else(|| panic!("{language} {query}"));
            assert_eq!(first.surface, surface, "{language} {query}");
            let StructuredFilterPayload::Temporal(t) = &first.payload else { panic!("{language} {query}") };
            assert_eq!(t.duration_ms, Some(ms), "{language} {query}");
            if let Some(money) = money {
                let second = &plan.filters[1];
                assert_eq!(second.surface, money, "{language} {query}");
                assert!(matches!(second.payload, StructuredFilterPayload::Money { amount_f64: 500_000.0, .. }));
            }
        }
    }
}
