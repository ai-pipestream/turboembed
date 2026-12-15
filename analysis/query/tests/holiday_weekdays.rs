//! A weekday after a holiday's leading word (`cyber monday`, `ash
//! wednesday`) is the holiday, never this week's weekday. The grammar
//! reads the holidays it knows; the others stay free text. Reference date
//! Tuesday 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn day(s: &str) -> Option<i64> {
    Some(DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds())
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// The temporal filters of `query`, after checking that no two filters
/// overlap and that each surface is its span's text.
fn temporal(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<Row> {
    let plan = analyzer.analyze(query).unwrap_or_else(|e| panic!("{query}: {e:?}"));
    for pair in plan.filters.windows(2) {
        assert!(pair[0].span.end <= pair[1].span.start, "{query}: overlapping filters {:?}", plan.filters);
    }
    plan.filters
        .iter()
        .filter_map(|f| {
            assert_eq!(&query[f.span.range()], f.surface, "{query}");
            let StructuredFilterPayload::Temporal(t) = &f.payload else { return None };
            Some((f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
        })
        .collect()
}

const LANGS: [&str; 3] = ["en", "es", "nl"];

/// Cyber Monday is the Monday after Thanksgiving.
#[test]
fn cyber_monday_is_the_monday_after_thanksgiving() {
    let mut misses = Vec::new();
    for lang in LANGS {
        let analyzer = analyzer(lang);
        for (query, surface, start, end) in [
            ("cyber monday", "cyber monday", "2026-11-30", "2026-12-01"),
            ("Cyber Monday", "Cyber Monday", "2026-11-30", "2026-12-01"),
            ("cyber monday deals", "cyber monday", "2026-11-30", "2026-12-01"),
            ("laptops cyber monday", "cyber monday", "2026-11-30", "2026-12-01"),
            ("cyber monday 2027", "cyber monday 2027", "2027-11-29", "2027-11-30"),
            ("cyber monday 2025", "cyber monday 2025", "2025-12-01", "2025-12-02"),
            ("cyber\nmonday", "cyber\nmonday", "2026-11-30", "2026-12-01"),
            // Neighbours keep their reading.
            ("monday", "monday", "2026-07-20", "2026-07-21"),
            ("black friday", "black friday", "2026-11-27", "2026-11-28"),
            ("easter monday", "easter monday", "2027-03-29", "2027-03-30"),
            ("have a good monday", "monday", "2026-07-20", "2026-07-21"),
        ] {
            let want = vec![(surface.to_owned(), QueryComparisonOp::Range, day(start), day(end))];
            let got = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A holiday the grammar does not know stays free text: its weekday is no
/// weekday of this week.
#[test]
fn an_unknown_holiday_weekday_is_no_weekday() {
    let mut misses = Vec::new();
    for lang in LANGS {
        let analyzer = analyzer(lang);
        for query in [
            "black monday",
            "Black Monday",
            "giving tuesday",
            "fat tuesday",
            "shrove tuesday",
            "ash wednesday",
            "Ash Wednesday service",
            "maundy thursday",
            "holy saturday",
            "palm sunday",
            "super bowl sunday",
            "whit monday",
            "ash-wednesday",
        ] {
            let got = temporal(&analyzer, query);
            if !got.is_empty() {
                misses.push(format!("{lang} {query:?}: {got:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A Unicode hyphen (U+2010), an en dash (U+2013) or an em dash (U+2014)
/// between the words of a holiday's name reads as the ASCII hyphen does:
/// the weekday inside the name is no weekday of this week. An en dash
/// between two weekdays is still a range.
#[test]
fn a_dash_in_a_holiday_name_reads_as_the_hyphen_does() {
    let mut misses = Vec::new();
    for lang in LANGS {
        let analyzer = analyzer(lang);
        for dash in ['\u{2010}', '\u{2013}', '\u{2014}'] {
            for name in [
                "cyber-monday",
                "black-friday",
                "good-friday",
                "ash-wednesday",
                "Ash-Wednesday service",
                "deals cyber-monday 2027",
                "viernes-negro",
                "viernes-santo",
            ] {
                let dashed = name.replace('-', &dash.to_string());
                let mut got = temporal(&analyzer, &dashed);
                for row in &mut got {
                    row.0 = row.0.replace(dash, "-");
                }
                let want = temporal(&analyzer, name);
                if got != want {
                    misses.push(format!("{lang} {dashed:?}: got {got:?}, the hyphen reads {want:?}"));
                }
            }
        }
        let got = temporal(&analyzer, "monday\u{2013}friday");
        let week = ("monday\u{2013}friday".to_owned(), QueryComparisonOp::Range, day("2026-07-13"), day("2026-07-18"));
        if got != vec![week] {
            misses.push(format!("{lang} monday to friday: {got:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
