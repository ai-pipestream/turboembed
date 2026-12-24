//! An upper and a lower bound on one portion of a period meet (#3759).
//! The start of a period is the instant it begins at, which `<=` takes in
//! and `>` leaves out. Its middle is a stretch: `<=` ends at the end of
//! it, where `>` starts. Read on Tuesday 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// The signs meet at the instant a period starts and at the end of its
/// middle. The worded bounds and the Dutch and Spanish signs read the
/// same instants.
#[test]
fn an_upper_and_a_lower_bound_on_one_portion_meet() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    let july = Some(local("2026-07-01T00:00"));
    let after_mid = Some(local("2026-07-21T00:00"));
    for (language, query, want) in [
        ("en", "<= the start of july", (Lte, None, july, true)),
        ("en", "> the start of july", (Gt, july, None, false)),
        ("en", "not <= the start of july", (Gt, july, None, false)),
        ("en", "as late as the start of july", (Lte, None, july, true)),
        ("en", "no later than the start of july", (Lte, None, july, true)),
        ("en", "<= mid july", (Lt, None, after_mid, false)),
        ("en", "> mid july", (Gte, after_mid, None, false)),
        ("en", "not <= mid july", (Gte, after_mid, None, false)),
        ("en", "no later than mid july", (Lt, None, after_mid, false)),
        ("nl", "<= begin juli", (Lte, None, july, true)),
        ("nl", "<= het begin van juli", (Lte, None, july, true)),
        ("nl", "niet later dan begin juli", (Lte, None, july, true)),
        ("nl", "> begin juli", (Gt, july, None, false)),
        ("nl", "<= half juli", (Lt, None, after_mid, false)),
        ("es", "<= principios de julio", (Lte, None, july, true)),
        ("es", "> principios de julio", (Gt, july, None, false)),
        ("es", "<= mediados de julio", (Lt, None, after_mid, false)),
    ] {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        assert_eq!(filter.surface, query, "{query}");
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
        let got = (filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.end_inclusive);
        assert_eq!(got, want, "{language} {query}");
    }
}
