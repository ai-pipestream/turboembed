//! A quantity whose unit has a half after it (`3 meter en een half`, `2
//! miles and a half`, `een maand en een half`) is not read as its whole
//! unit alone: `3 meter` is not the amount of `3 meter en een half`, and
//! `een maand` is not the quantity of `een maand en een half na vandaag`,
//! which reads as `1,5 maand na vandaag` does.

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

const LANGUAGES: [&str; 3] = ["en", "es", "nl"];

/// Each `template` with the length and a half in it reads as with the
/// decimal length: the same comparisons and bounds, and either no filter
/// or one over the whole query.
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
fn a_dutch_length_and_a_half_moving_a_day_reads_as_its_decimal() {
    check_like_decimal(
        &[
            "{} na vandaag",
            "{} voor vandaag",
            "over {}",
            "{} geleden",
            "minder dan {} na vandaag",
            "meer dan {} na vandaag",
        ],
        &[
            ("een maand en een half", "1,5 maand"),
            ("EEN MAAND EN EEN HALF", "1,5 MAAND"),
            ("1 maand en een half", "1,5 maand"),
            ("een maand en half", "1,5 maand"),
            ("twee maanden en een half", "2,5 maanden"),
            ("een jaar en een half", "1,5 jaar"),
            ("een dag en een half", "1,5 dag"),
        ],
    );
}

/// A quantity with a half after its unit leaves no filter that reads the
/// whole unit alone, and its words stay in the free text.
#[test]
fn a_quantity_with_a_half_after_its_unit_is_not_cut() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, unit, half) in [
            ("3 meter en een half", "meter", "half"),
            ("3 METER EN EEN HALF", "METER", "HALF"),
            ("3 meter\nen een half", "meter", "half"),
            ("2 miles and a half", "miles", "half"),
            ("2 miles and half", "miles", "half"),
            ("3 km y medio", "km", "medio"),
            ("een maand en een half na vandaag", "maand", "half"),
            ("over een maand en een half", "maand", "half"),
        ] {
            let (got, free) = rows(&analyzer, query);
            if !got.is_empty() || !free.contains(unit) || !free.contains(half) {
                failures.push(format!("{language} {query:?}: got {got:?}, free {free:?}; want no filter"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A half that starts another unit (`a half liter`, `medio litro`, `een
/// half liter`), or sits after a paragraph break, leaves the quantity
/// before it whole: the query's first filter is the one its first part
/// reads alone.
#[test]
fn a_quantity_before_another_half_keeps_its_unit() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, first) in [
            ("3 meter", "3 meter"),
            ("3 meter en een halve liter", "3 meter"),
            ("3 meter\n\nen een half", "3 meter"),
            ("3 meter and a half liter", "3 meter"),
            ("3 meter AND A HALF LITER", "3 meter"),
            ("2 miles and a half liter", "2 miles"),
            ("3 km y medio litro", "3 km"),
            ("3 km y media libra", "3 km"),
            ("3 meter en een half liter", "3 meter"),
        ] {
            let (got, _) = rows(&analyzer, query);
            let (want, _) = rows(&analyzer, first);
            if got.first() != want.first() {
                failures.push(format!("{language} {query:?}: got {got:?}; want first {want:?}, as {first:?}"));
            }
        }
    }
    let (got, _) = rows(&analyzer("en"), "3 meter and a half liter");
    let surfaces: Vec<&str> = got.iter().map(|r| r.0.as_str()).collect();
    if surfaces != ["3 meter (not temporal)", "a half liter (not temporal)"] {
        failures.push(format!("en \"3 meter and a half liter\": got {surfaces:?}"));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
