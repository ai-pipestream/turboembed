//! Edge-case coverage for adjacent bare relative offsets and Dutch
//! `miljoen` counts. Read on Tuesday 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, StructuredFilterPayload, TimeGrain, TimeKind};

type Row = (String, TimeKind, Option<i64>, Option<i64>, TimeGrain);

fn reference() -> Date {
    Date::new(2026, 7, 14).unwrap()
}

fn day(s: &str) -> Option<i64> {
    if let Some(rest) = s.strip_prefix('-') {
        let mut p = rest.split('-');
        let y = -(p.next().unwrap().parse::<i32>().unwrap());
        let m = p.next().unwrap().parse::<u8>().unwrap();
        let d = p.next().unwrap().parse::<u8>().unwrap();
        return Some(Date::new(y, m, d).unwrap().epoch_day() * 86_400);
    }
    Some(DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds())
}

fn one_pass(language: &str, query: &str) -> Vec<Row> {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_reference_date(reference())
        .with_default_language(language)
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .into_iter()
        .filter_map(|f| match f.payload {
            StructuredFilterPayload::Temporal(t) => {
                Some((f.surface, t.kind, t.start_epoch_seconds, t.end_epoch_seconds, t.grain))
            }
            _ => None,
        })
        .collect()
}

/// Two bare period offsets side by side each keep their own period rather
/// than the first collapsing to a single day before the second settles.
#[test]
fn adjacent_bare_offsets_each_keep_their_period() {
    for (query, first, f_start, f_end, f_grain, second, s_start, s_end, s_grain) in [
        (
            "a month ago in a week",
            "a month ago",
            "2026-06-01",
            "2026-07-01",
            TimeGrain::Month,
            "in a week",
            "2026-07-20",
            "2026-07-27",
            TimeGrain::Week,
        ),
        (
            "in a week a month ago",
            "in a week",
            "2026-07-20",
            "2026-07-27",
            TimeGrain::Week,
            "a month ago",
            "2026-06-01",
            "2026-07-01",
            TimeGrain::Month,
        ),
        (
            "a month ago a week ago",
            "a month ago",
            "2026-06-01",
            "2026-07-01",
            TimeGrain::Month,
            "a week ago",
            "2026-07-06",
            "2026-07-13",
            TimeGrain::Week,
        ),
    ] {
        let rows = one_pass("en", query);
        assert_eq!(rows.len(), 2, "{query}: {rows:?}");
        assert_eq!(
            (rows[0].0.as_str(), rows[0].1, rows[0].2, rows[0].3, rows[0].4),
            (first, TimeKind::DateRange, day(f_start), day(f_end), f_grain),
            "{query} first"
        );
        assert_eq!(
            (rows[1].0.as_str(), rows[1].1, rows[1].2, rows[1].3, rows[1].4),
            (second, TimeKind::DateRange, day(s_start), day(s_end), s_grain),
            "{query} second"
        );
    }
}

/// Dutch `miljoen` counts as a written count alongside `duizend`.
#[test]
fn dutch_miljoen_offset_is_its_period() {
    let rows = one_pass("nl", "een miljoen jaar geleden");
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(
        (rows[0].0.as_str(), rows[0].1, rows[0].2, rows[0].3, rows[0].4),
        ("een miljoen jaar geleden", TimeKind::DateRange, day("-997974-01-01"), day("-997973-01-01"), TimeGrain::Year)
    );
}
