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
            // The word after the half is no unit of the joining word's
            // language: no inch, no Spanish `ºF`, no degree sign.
            ("2 cups and a half of flour", "cups", "half"),
            ("3 meters and a half of rope", "meters", "half"),
            ("3 meters and a half in length", "meters", "half"),
            ("3 meters and a half in the box", "meters", "half"),
            ("3 meter en een half in de tuin", "meter", "half"),
            ("3 km y medio in length", "km", "medio"),
            ("3 km y medio o más", "km", "medio"),
            ("3 meters and a half all told", "meters", "half"),
            // Nor is a unit word after a comma the half's.
            ("3 meters and a half, liter bottles", "meters", "half"),
            ("3 km y medio, litro", "km", "medio"),
            // A quantity that ends in a sign has a half after it too.
            ("50% and a half", "50", "half"),
            ("50 % and a half", "50", "half"),
            ("50% y medio", "50", "medio"),
            ("50% en een half", "50", "half"),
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
            // A unit word that is also a common word stands after the half.
            ("3 meters and a half cup", "3 meters"),
            // A length of time the unit words do not list.
            ("2 miles and a half fortnight", "2 miles"),
            // An article of the other language makes no half phrase.
            ("3 meter and een half", "3 meter"),
            ("3 meter en a half", "3 meter"),
        ] {
            let (got, _) = rows(&analyzer, query);
            let (want, _) = rows(&analyzer, first);
            // A first part with a unit word the language's grammar does
            // not list (`2 miles` in Spanish and Dutch) reads nothing
            // alone, and no filter of the query starts there either.
            let kept = match want.first() {
                Some(alone) => got.first() == Some(alone),
                None => got.iter().all(|r| !r.0.starts_with(first)),
            };
            if !kept {
                failures.push(format!("{language} {query:?}: got {got:?}; want first {want:?}, as {first:?}"));
            }
        }
        // A quantity that ends in a sign, which reads nothing alone.
        for (query, first) in
            [("50% and a half liter", "50%"), ("50 % y medio litro", "50 %"), ("50%\n\nand a half", "50%")]
        {
            let (got, _) = rows(&analyzer, query);
            if got.first().map(|r| r.0.as_str()) != Some(format!("{first} (not temporal)").as_str()) {
                failures.push(format!("{language} {query:?}: got {got:?}; want first {first:?}"));
            }
        }
    }
    // The grammar reads the half in a quantity of its own, also when
    // more than a unit word follows it.
    for (query, first, second) in [
        ("3 meter and a half liter", "3 meter", "a half liter"),
        ("3 meters and a half square meter", "3 meters", "a half square meter"),
        ("3 meters and a half cubic meter", "3 meters", "a half cubic meter"),
        ("3 meters and a half metric ton", "3 meters", "a half metric ton"),
        ("3 meters and a half cup", "3 meters", "a half cup"),
        ("50% and a half liter", "50%", "a half liter"),
    ] {
        let (got, _) = rows(&analyzer("en"), query);
        let surfaces: Vec<&str> = got.iter().map(|r| r.0.as_str()).collect();
        if surfaces != [format!("{first} (not temporal)"), format!("{second} (not temporal)")] {
            failures.push(format!("en {query:?}: got {surfaces:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A phrase after the refused half still reads, and does not keep the
/// quantity before the half: `in 3 days` is not the inches of the half,
/// and `4 meters` is not the half's unit.
#[test]
fn a_phrase_after_a_refused_half_still_reads() {
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, rest, unit, half) in [
            ("2 miles and a half in 3 days", "in 3 days", "miles", "half"),
            ("3 km y medio in 3 days", "in 3 days", "km", "medio"),
            ("3 meters and a half to 4 meters", "4 meters", "3 meters", "half"),
        ] {
            let (got, free) = rows(&analyzer, query);
            let (want, _) = rows(&analyzer, rest);
            assert_eq!(got, want, "{language} {query:?}: free {free:?}");
            assert!(free.contains(unit) && free.contains(half), "{language} {query:?}: free {free:?}");
        }
    }
}

/// One line break between a half and the article after it reads as a
/// space: `half\na liter` starts a quantity of its own as `half a liter`
/// does, and the quantity before it stays whole.
#[test]
fn a_half_and_its_article_across_one_line_break_read_as_on_one_line() {
    let mut failures = Vec::new();
    // The Spanish grammar lists no English unit word (`meters`, `liter`,
    // `dozen`), so a Spanish query reads none of these quantities, on one
    // line or two.
    for language in ["en", "nl"] {
        let analyzer = analyzer(language);
        for template in [
            "3 meters and half{}a liter",
            "2 miles and half{}an hour",
            "3 meters and half{}a dozen",
            "3 meters and half{}dozen",
            "3 meters AND HALF{}A LITER",
        ] {
            let twin = &template.replace("{}", " ");
            let (want, _) = rows(&analyzer, twin);
            let spaced = |r: &[Row]| {
                r.iter()
                    .map(|(s, op, a, b)| (s.split_whitespace().collect::<Vec<_>>().join(" "), *op, *a, *b))
                    .collect::<Vec<_>>()
            };
            for line_break in ["\n", "\r\n", " \n "] {
                let query = template.replace("{}", line_break);
                let (got, _) = rows(&analyzer, &query);
                if want.is_empty() || spaced(&got) != spaced(&want) {
                    failures.push(format!("{language} {query:?}: got {got:?}; want as {twin:?}: {want:?}"));
                }
            }
            // A paragraph break is no space: the half there starts nothing.
            let query = template.replace("{}", "\n\n");
            let (got, _) = rows(&analyzer, &query);
            if spaced(&got) == spaced(&want) {
                failures.push(format!("{language} {query:?}: got {got:?}, read as on one line"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
