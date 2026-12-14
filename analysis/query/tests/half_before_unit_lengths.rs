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
    ]);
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
        &[("een halve dag", "0,5 dag"), ("een halve maand", "0,5 maand"), ("een half jaar", "0,5 jaar")],
    );
}

/// `medio día` alone, after `a` or in `pasado el medio día` is noon, as
/// `mediodía` is, and other uses of `medio` keep their readings.
#[test]
fn medio_dia_outside_a_length_is_noon() {
    let analyzer = analyzer("es");
    for (query, twin) in [
        ("medio día", "mediodía"),
        ("a medio día", "a mediodía"),
        ("reunión a medio día", "reunión a mediodía"),
        ("pasado el medio día", "pasado el mediodía"),
    ] {
        let (got, _) = rows(&analyzer, query);
        let (want, _) = rows(&analyzer, twin);
        let bounds = |r: &[Row]| r.iter().map(|&(_, op, s, e)| (op, s, e)).collect::<Vec<_>>();
        assert!(!want.is_empty() && bounds(&got) == bounds(&want), "{query:?}: got {got:?}, want {want:?}");
    }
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
