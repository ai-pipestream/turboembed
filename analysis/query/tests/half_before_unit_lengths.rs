//! A length with a half written before its unit (`half a month`, `medio
//! año`, `media semana`, `een halve maand`) is one length, as its decimal
//! is: the grammar moves a day by it when it is exact, and when it is not
//! the whole phrase stays free text. No part of it reads alone, so the day
//! after the relation does not bound the query by itself and a bare `ago`
//! is not a month. In a length position `medio día` is half a day, as
//! `0,5 días` is; alone or after `a` it is noon.

use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

const LANGUAGES: [&str; 3] = ["en", "es", "nl"];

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

/// Each query has no filter in any profile, and its free text keeps the
/// unit of the length and the word it is moved from.
fn check_refused(want: &[(&str, &str, &str)]) {
    let mut failures = Vec::new();
    for language in LANGUAGES {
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

/// Each `template` with the half length in it reads as with the decimal
/// length: the same comparisons and bounds, and either no filter or one
/// over the whole query.
fn check_like_decimal(templates: &[&str], amounts: &[(&str, &str)]) {
    let mut failures = Vec::new();
    for language in LANGUAGES {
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
fn a_half_before_its_unit_moving_a_day_is_refused() {
    check_refused(&[
        ("medio año después de hoy", "año", "hoy"),
        ("MEDIO AÑO DESPUÉS DE HOY", "AÑO", "HOY"),
        ("medio mes antes de hoy", "mes", "hoy"),
        ("menos de medio año después de hoy", "año", "hoy"),
        ("más de medio año antes de hoy", "año", "hoy"),
        ("hace medio año", "año", "hace"),
        ("half a month ago", "month", "ago"),
        ("HALF A MONTH AGO", "MONTH", "AGO"),
        ("half a year ago", "year", "ago"),
        ("a half month ago", "month", "ago"),
        ("half a month after today", "month", "today"),
        ("less than half a month after today", "month", "today"),
        ("een halve maand geleden", "maand", "geleden"),
        ("een halve maand na vandaag", "maand", "vandaag"),
        ("half a weekend after today", "weekend", "today"),
        ("a half weekend after today", "weekend", "today"),
        ("half a weekend before today", "weekend", "today"),
        ("in half a weekend", "weekend", "half"),
        ("a weekend and a half after today", "weekend", "today"),
    ]);
}

/// A half after `and` or `y` that opens a length of another unit is that
/// length's, not half of the length before it: `half a day and half a
/// week ago` reads as `0.5 days and 0.5 weeks ago`, and no filter ends in
/// the half that opens `media semana`.
#[test]
fn a_half_opening_a_length_of_another_unit_is_its_own() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, twin) in [
            ("hace medio día y media semana", "hace 0,5 días y 0,5 semanas"),
            ("half a day and half a week ago", "0.5 days and 0.5 weeks ago"),
            ("medio día y media semana de trabajo", "medio día y 0,5 semanas de trabajo"),
            ("een halve dag en een half jaar", "0,5 dag en 0,5 jaar"),
        ] {
            let (got, free) = rows(&analyzer, query);
            let (want, _) = rows(&analyzer, twin);
            let bounds = |r: &[Row]| r.iter().map(|&(_, op, s, e)| (op, s, e)).collect::<Vec<_>>();
            let joined = got.iter().any(|r| {
                r.0.ends_with(" y media")
                    || r.0.ends_with(" y medio")
                    || r.0.ends_with(" and half")
                    || r.0.ends_with(" en een half")
            });
            if bounds(&got) != bounds(&want) || joined {
                failures.push(format!(
                    "{language} {query:?}:\n   got {got:?}, free {free:?}\n  want the bounds of {twin:?}: {want:?}"
                ));
            }
        }
        // `hace medio día y medio día` must not fold `y medio` into a 1-day-ago
        // date filter; `minder dan een half jaar na vandaag` and `een halve dag
        // en een half jaar na vandaag` must not leak a bare `na vandaag` bound.
        for query in [
            "hace medio día y medio día",
            "minder dan een half jaar na vandaag",
            "een halve dag en een half jaar na vandaag",
        ] {
            let (got, free) = rows(&analyzer, query);
            let bad = got.iter().any(|r| {
                r.0.ends_with(" y medio") || r.0.ends_with(" en een half") || r.2.is_some_and(|s| s >= 86_400)
            });
            if bad {
                failures.push(format!("{language} {query:?}: unexpected joined or date filter {got:?}, free {free:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// In English a sum of two halves keeps its first part: `half a day and
/// half a week ago` keeps `half a day`, as `0.5 days and 0.5 weeks ago`
/// keeps `0.5 days`.
#[test]
fn a_sum_of_two_halves_keeps_its_first_part_in_english() {
    let analyzer = analyzer("en");
    for (query, surface, free) in [
        ("half a day and half a week ago", "half a day", "half week ago"),
        ("0.5 days and 0.5 weeks ago", "0.5 days", "0.5 weeks ago"),
    ] {
        let want = vec![(surface.to_owned(), QueryComparisonOp::Eq, None, None)];
        assert_eq!(rows(&analyzer, query), (want, free.to_owned()), "{query}");
    }
}

/// A sum of lengths is refused as a whole when one part is a half and
/// another opens with a written count or ends with a half: no part is cut
/// out and a bare `ago` is not a month, as with `2 months and 0.5 days
/// ago`.
#[test]
fn a_sum_with_a_half_or_a_written_count_is_refused() {
    check_refused(&[
        ("half a day and a half week ago", "week", "ago"),
        ("half a month and a half week ago", "month", "ago"),
        ("a day and a half week ago", "day", "ago"),
        ("and a half weeks ago", "weeks", "ago"),
        ("two months and half a day ago", "months", "ago"),
        ("one month and 1.5 days ago", "month", "ago"),
        ("one day and 1.5 weeks after today", "day", "today"),
        ("1.5 months and one day after today", "day", "today"),
        ("twenty one days and 1.5 weeks after today", "twenty", "today"),
        ("less than one month and 1.5 days after today", "month", "today"),
        ("dos meses y medio día después de hoy", "meses", "hoy"),
        ("twee maanden en een halve dag na vandaag", "maanden", "vandaag"),
    ]);
}

/// A sum of whole lengths with written counts still moves the day.
#[test]
fn a_whole_sum_with_written_counts_still_moves_the_day() {
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for query in ["a week and one day after today", "1 week and 1 day after today"] {
            let (got, free) = rows(&analyzer, query);
            let want = (query.to_owned(), QueryComparisonOp::Range, Some(1_784_678_400), Some(1_784_764_800));
            assert_eq!(got, [want], "{language} {query:?}, free {free:?}");
        }
    }
}

/// The exact readings, as bounds: a twin that broke the same way would
/// not show in the tests above.
#[test]
fn exact_half_lengths_have_their_bounds() {
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, op, start, end) in [
            ("less than half a day after today", QueryComparisonOp::Range, Some(1_783_987_200), Some(1_784_030_400)),
            ("half an hour ago", QueryComparisonOp::Range, Some(1_783_985_400), Some(1_783_989_000)),
            ("antes del medio día de hoy", QueryComparisonOp::Lt, None, Some(1_784_030_400)),
        ] {
            let (got, free) = rows(&analyzer, query);
            assert_eq!(got, [(query.to_owned(), op, start, end)], "{language} {query:?}, free {free:?}");
        }
    }
}

#[test]
fn a_half_before_its_unit_reads_as_its_decimal() {
    check_like_decimal(
        &[
            "{} después de hoy",
            "{} antes de hoy",
            "hace {}",
            "en {}",
            "dentro de {}",
            "menos de {}",
            "más de {}",
            "menos de {} después de hoy",
            "más de {} después de hoy",
        ],
        &[
            ("medio día", "0,5 días"),
            ("medio mes", "0,5 meses"),
            ("medio año", "0,5 años"),
            ("media semana", "0,5 semanas"),
        ],
    );
    check_like_decimal(
        &[
            "{} ago",
            "{} after today",
            "{} before today",
            "in {}",
            "less than {} after today",
            "more than {} after today",
        ],
        &[
            ("half a day", "0.5 days"),
            ("half a week", "0.5 weeks"),
            ("half a month", "0.5 months"),
            ("half a year", "0.5 years"),
        ],
    );
    check_like_decimal(
        &["{} na vandaag", "{} geleden", "over {}", "minder dan {} na vandaag"],
        &[("een halve dag", "0,5 dag"), ("een halve maand", "0,5 maand")],
    );
}

/// `medio día` alone, after `a` or in `pasado el medio día` is noon, as
/// `mediodía` is, and other uses of `medio` keep their readings.
#[test]
fn medio_dia_outside_a_length_is_noon() {
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, twin) in [
            ("medio día", "mediodía"),
            ("a medio día", "a mediodía"),
            ("reunión a medio día", "reunión a mediodía"),
            ("pasado el medio día", "pasado el mediodía"),
        ] {
            let (got, _) = rows(&analyzer, query);
            let (want, _) = rows(&analyzer, twin);
            let bounds = |r: &[Row]| r.iter().map(|&(_, op, s, e)| (op, s, e)).collect::<Vec<_>>();
            assert!(
                !want.is_empty() && bounds(&got) == bounds(&want),
                "{language} {query:?}: got {got:?}, want {want:?}"
            );
        }
    }
    let analyzer = analyzer("es");
    for (query, surfaces) in [
        ("medio ambiente hoy", &["hoy"][..]),
        ("en medio de la semana", &["semana"][..]),
        ("media hora", &["media hora"][..]),
        ("hace media hora", &["hace media hora"][..]),
        ("un mes y medio", &["un mes y medio"][..]),
    ] {
        let (got, _) = rows(&analyzer, query);
        let got: Vec<&str> = got.iter().map(|r| r.0.as_str()).collect();
        assert_eq!(got, surfaces, "{query:?}");
    }
}
