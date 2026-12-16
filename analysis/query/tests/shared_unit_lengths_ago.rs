//! A fraction of a length whose unit one language shares with another
//! (`week` is English and Dutch) before Dutch `geleden` (`1,5 week
//! geleden`) is refused as a whole, as `1.5 weeks ago`, `1,5 weken
//! geleden` and `1,5 maand geleden` are: the length is not read apart
//! from the `geleden` that moves it, across any space, a comma or a dash
//! on one line. A sentence mark (`1,5 week; geleden`, `1,5 wk. geleden`)
//! or a line break separates the two, as it does before every other
//! relation. A whole length (also `1,0 week`) and a length alone are
//! unchanged.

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

/// Each filter of `query` as its surface, comparison and bounds, with
/// the free text left over.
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

/// Each query has no filter in any profile, and its free text keeps the
/// length and `geleden`.
#[test]
fn a_shared_unit_fraction_before_geleden_is_refused() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, length, ago) in [
            ("1,5 week geleden", "1,5", "geleden"),
            ("1,5 WEEK GELEDEN", "1,5", "GELEDEN"),
            ("1,5 week  geleden", "1,5", "geleden"),
            ("1.5 week geleden", "1.5", "geleden"),
            ("1 1/2 week geleden", "2 week", "geleden"),
            ("1,5 week geleden.", "1,5", "geleden"),
            ("het was 1,5 week geleden", "1,5", "geleden"),
            ("1,5 weken geleden", "1,5", "geleden"),
            ("1,5 maand geleden", "1,5", "geleden"),
            ("1.5 weeks ago", "1.5", "ago"),
            ("1,5 week\u{a0}geleden", "1,5", "geleden"),
            ("1,5 week\u{2009}geleden", "1,5", "geleden"),
            ("1,5 week, geleden", "1,5", "geleden"),
            ("1,5 week - geleden", "1,5", "geleden"),
            ("minder dan 1,5 week, geleden", "1,5", "geleden"),
            ("1.5 weeks, ago", "1.5", "ago"),
            ("2 dagen en 1,5 week geleden", "2 dagen", "geleden"),
            ("2 days and 1.5 weeks ago", "2 days", "ago"),
        ] {
            let (got, free) = rows(&analyzer, query);
            if !got.is_empty() || !free.contains(length) || !free.contains(ago) {
                failures.push(format!("{language} {query:?}: got {got:?}, free {free:?}; want no filter"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A whole length before `geleden` reads as the Dutch grammar moves it,
/// or as a length where no Dutch grammar runs, and so does a fraction of
/// a clock unit, which the Dutch grammar moves the present by (`1,5 min
/// geleden`). A length alone, on the line before `geleden` or cut from
/// it by a sentence mark stays a length, and a day after `geleden` is
/// read on its own, as `today` is in `1.5 weeks ago today`.
#[test]
fn neighbouring_forms_keep_their_filters() {
    let mut failures = Vec::new();
    let length = |s: &str| (s.to_owned(), QueryComparisonOp::Eq, None, None);
    let day =
        |s: &str, from: &str, to: &str| (s.to_owned(), QueryComparisonOp::Range, Some(local(from)), Some(local(to)));
    for language in LANGUAGES {
        let dutch = language == "nl";
        let analyzer = analyzer(language);
        // A whole length written with a decimal mark is whole: `1,0 week`.
        let one_week_ago = |len: &str| {
            let phrase = format!("{len} geleden");
            if dutch { vec![day(&phrase, "2026-07-07T00:00", "2026-07-08T00:00")] } else { vec![length(len)] }
        };
        let two_weeks_ago =
            if dutch { vec![day("2 weken geleden", "2026-06-30T00:00", "2026-07-01T00:00")] } else { vec![] };
        let today = if dutch { vec![day("vandaag", "2026-07-14T00:00", "2026-07-15T00:00")] } else { vec![] };
        let minutes_ago = if dutch {
            vec![day("1,5 min geleden", "2026-07-13T23:58:30", "2026-07-13T23:59:30")]
        } else {
            vec![length("1,5 min")]
        };
        let day_and_tomorrow = vec![length("1 day"), day("tomorrow", "2026-07-15T00:00", "2026-07-16T00:00")];
        let week_and_morgen = if dutch {
            vec![length("1 week"), day("morgen", "2026-07-15T00:00", "2026-07-16T00:00")]
        } else {
            vec![length("1 week")]
        };
        for (query, want) in [
            ("1 week geleden", one_week_ago("1 week")),
            ("2 weken geleden", two_weeks_ago),
            ("1,5 week", vec![length("1,5 week")]),
            ("1,5 week\ngeleden", vec![length("1,5 week")]),
            ("1,5 week,\ngeleden", vec![length("1,5 week")]),
            ("1,5 week; geleden", vec![length("1,5 week")]),
            ("1,5 wk. geleden", vec![length("1,5 wk")]),
            ("1,0 week geleden", one_week_ago("1,0 week")),
            ("1,00 week geleden", one_week_ago("1,00 week")),
            ("1,5 week geleden vandaag", today),
            ("1,5 min geleden", minutes_ago),
            ("1,5 hours geleden", vec![length("1,5 hours")]),
            ("1 day and tomorrow 1.5 weeks ago", day_and_tomorrow),
            ("1 week en morgen 1,5 week geleden", week_and_morgen),
        ] {
            let (got, _) = rows(&analyzer, query);
            if got != want {
                failures.push(format!("{language} {query:?}: got {got:?}; want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
