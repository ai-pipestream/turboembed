//! `tot` before a counted stretch is a bound in a Dutch query, as it is
//! before a named period: the stretch is taken in up to its end, as
//! English `until` and Spanish `hasta` take in a counted range. `voor`
//! and `na` keep their bounds before the same stretch, and the document
//! grammar reads the same relations. Reference: Tuesday 2026-07-14.

use turbo_analysis_layers::Relation;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Gte, Lt};
use Relation::{After, Before, Until};

type Want = (&'static str, &'static str, QueryComparisonOp, Option<&'static str>, Option<&'static str>, Relation);

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Every row that differs from its one temporal filter.
fn misses(lang: &str, rows: &[Want]) -> Vec<String> {
    let analyzer = analyzer(lang);
    let mut misses = Vec::new();
    for &(query, surface, op, start, end, relation) in rows {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else {
            misses.push(format!("{lang} {query}: {:?}", plan.filters));
            continue;
        };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else {
            misses.push(format!("{lang} {query}: {filter:?}"));
            continue;
        };
        let got = (
            filter.surface.as_str(),
            filter.comparison,
            t.start_epoch_seconds,
            t.end_epoch_seconds,
            t.modifier.relation,
        );
        let want = (surface, op, start.map(local), end.map(local), relation);
        if got != want {
            misses.push(format!("{lang} {query}: got {got:?}, want {want:?}"));
        }
    }
    misses
}

#[test]
fn dutch_tot_bounds_a_counted_stretch() {
    let rows: &[Want] = &[
        ("tot volgende 3 dagen", "tot volgende 3 dagen", Lt, None, Some("2026-07-18T00:00"), Until),
        ("tot komende 3 dagen", "tot komende 3 dagen", Lt, None, Some("2026-07-18T00:00"), Until),
        ("tot de komende 3 dagen", "tot de komende 3 dagen", Lt, None, Some("2026-07-18T00:00"), Until),
        ("tot afgelopen 2 weken", "tot afgelopen 2 weken", Lt, None, Some("2026-07-14T00:00"), Until),
        ("tot de afgelopen 2 weken", "tot de afgelopen 2 weken", Lt, None, Some("2026-07-14T00:00"), Until),
        // A named period stays the bound it was: the week is taken in.
        ("tot komende week", "tot komende week", Lt, None, Some("2026-07-27T00:00"), Until),
        // A counted move was already a bound's point: its day is taken in.
        ("tot 3 dagen na vandaag", "tot 3 dagen na vandaag", Lt, None, Some("2026-07-18T00:00"), Until),
    ];
    assert!(misses("nl", rows).is_empty(), "{:?}", misses("nl", rows));
}

#[test]
fn dutch_voor_and_na_keep_their_bounds_before_a_counted_stretch() {
    let rows: &[Want] = &[
        ("voor komende 3 dagen", "voor komende 3 dagen", Lt, None, Some("2026-07-15T00:00"), Before),
        ("voor afgelopen 2 weken", "voor afgelopen 2 weken", Lt, None, Some("2026-06-30T00:00"), Before),
        ("na komende 3 dagen", "na komende 3 dagen", Gte, Some("2026-07-18T00:00"), None, After),
        ("na afgelopen 2 weken", "na afgelopen 2 weken", Gte, Some("2026-07-14T00:00"), None, After),
    ];
    assert!(misses("nl", rows).is_empty(), "{:?}", misses("nl", rows));
}

#[test]
fn english_until_and_spanish_hasta_keep_their_counted_range_bounds() {
    let until: &[Want] =
        &[("until the next 3 days", "until the next 3 days", Lt, None, Some("2026-07-18T00:00"), Until)];
    assert!(misses("en", until).is_empty(), "{:?}", misses("en", until));
    let hasta: &[Want] =
        &[("hasta los proximos 3 dias", "hasta los proximos 3 dias", Lt, None, Some("2026-07-18T00:00"), Until)];
    assert!(misses("es", hasta).is_empty(), "{:?}", misses("es", hasta));
}
