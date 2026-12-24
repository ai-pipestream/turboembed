//! Prefix money with a half before an article and a time word is a
//! rate, as its word twin is: `$5 and a half an hour` reads 5.5 USD
//! per hour over the whole query, as `5 dollars and a half an hour`
//! and `$5 and a half per hour` do, in both query APIs. A half
//! before a time word that names a reference (`an hour ago`), or
//! before a word that is no time word (`a liter`, `a dozen`), keeps
//! its split reading: the money stands whole beside it. So does a
//! half that opens a clock (`half past six`).
//! Reference date 2026-07-14.

use turbo_query::{
    Currency, Date, FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("en")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn profile() -> QueryAnalysisProfile {
    QueryAnalysisProfile::builder()
        .with_default_language("en")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// The decimal, currency and rate of a money filter.
type Money = Option<(String, Currency, Option<String>)>;

/// The decimal and rate of a profile money filter.
type ProfileMoney = Option<(String, Option<String>)>;

/// Each one-pass filter of `query` as (surface, comparison, money),
/// with the free text left over.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<(String, QueryComparisonOp, Money)>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let money = match &filter.payload {
                StructuredFilterPayload::Money { raw, .. } => {
                    Some((raw.decimal_text.clone(), raw.currency, raw.per.clone()))
                }
                _ => None,
            };
            (filter.surface.clone(), filter.comparison, money)
        })
        .collect();
    (rows, plan.free_text)
}

/// Each profile filter of `query` as (surface, money decimal and
/// rate), with the free text left over.
fn profile_rows(profile: &QueryAnalysisProfile, query: &str) -> (Vec<(String, ProfileMoney)>, String) {
    let analysis = profile.analyze(query).unwrap();
    let rows = analysis
        .filters
        .iter()
        .map(|filter| {
            let money = match &filter.kind {
                FilterKind::Money(m) => Some((m.decimal_text.clone(), m.per.clone())),
                _ => None,
            };
            (filter.surface.clone(), money)
        })
        .collect();
    (rows, analysis.free_text)
}

fn money(decimal: &str, code: &str, per: Option<&str>) -> Money {
    Some((decimal.to_owned(), Currency::parse(code).unwrap(), per.map(str::to_owned)))
}

/// One money rate in both APIs: `surface` at `op` in the one-pass
/// planner, `profile_surface` in the profile, `free` left over.
struct Rate<'a> {
    query: &'a str,
    surface: &'a str,
    op: QueryComparisonOp,
    decimal: &'a str,
    code: &'a str,
    per: &'a str,
    profile_surface: &'a str,
    free: &'a str,
}

#[test]
fn symbol_money_with_a_half_before_a_time_word_reads_as_a_rate() {
    use QueryComparisonOp::{Eq, Lt};
    let analyzer = analyzer();
    let profile = profile();
    let cases = [
        Rate {
            query: "$5 and a half an hour",
            surface: "$5 and a half an hour",
            op: Eq,
            decimal: "5.5",
            code: "USD",
            per: "h",
            profile_surface: "$5 and a half an hour",
            free: "",
        },
        Rate {
            query: "$7 and a half an hour",
            surface: "$7 and a half an hour",
            op: Eq,
            decimal: "7.5",
            code: "USD",
            per: "h",
            profile_surface: "$7 and a half an hour",
            free: "",
        },
        Rate {
            query: "jobs paying $15 and a half an hour",
            surface: "$15 and a half an hour",
            op: Eq,
            decimal: "15.5",
            code: "USD",
            per: "h",
            profile_surface: "$15 and a half an hour",
            free: "jobs paying",
        },
        Rate {
            query: "$5 and a half a day",
            surface: "$5 and a half a day",
            op: Eq,
            decimal: "5.5",
            code: "USD",
            per: "d",
            profile_surface: "$5 and a half a day",
            free: "",
        },
        Rate {
            query: "$5 and a half a month",
            surface: "$5 and a half a month",
            op: Eq,
            decimal: "5.5",
            code: "USD",
            per: "mo",
            profile_surface: "$5 and a half a month",
            free: "",
        },
        Rate {
            query: "$5 and a half a week",
            surface: "$5 and a half a week",
            op: Eq,
            decimal: "5.5",
            code: "USD",
            per: "wk",
            profile_surface: "$5 and a half a week",
            free: "",
        },
        Rate {
            query: "$5 and a half a year",
            surface: "$5 and a half a year",
            op: Eq,
            decimal: "5.5",
            code: "USD",
            per: "yr",
            profile_surface: "$5 and a half a year",
            free: "",
        },
        Rate {
            query: "$5 and a half a minute",
            surface: "$5 and a half a minute",
            op: Eq,
            decimal: "5.5",
            code: "USD",
            per: "min",
            profile_surface: "$5 and a half a minute",
            free: "",
        },
        Rate {
            query: "€5 and a half an hour",
            surface: "€5 and a half an hour",
            op: Eq,
            decimal: "5.5",
            code: "EUR",
            per: "h",
            profile_surface: "€5 and a half an hour",
            free: "",
        },
        Rate {
            query: "USD 5 and a half an hour",
            surface: "USD 5 and a half an hour",
            op: Eq,
            decimal: "5.5",
            code: "USD",
            per: "h",
            profile_surface: "USD 5 and a half an hour",
            free: "",
        },
        Rate {
            query: "US$5 and a half an hour",
            surface: "US$5 and a half an hour",
            op: Eq,
            decimal: "5.5",
            code: "USD",
            per: "h",
            profile_surface: "US$5 and a half an hour",
            free: "",
        },
        Rate {
            query: "under $12 and a half an hour",
            surface: "under $12 and a half an hour",
            op: Lt,
            decimal: "12.5",
            code: "USD",
            per: "h",
            profile_surface: "$12 and a half an hour",
            free: "",
        },
        Rate {
            query: "$5 and half an hour",
            surface: "$5 and half an hour",
            op: Eq,
            decimal: "5.5",
            code: "USD",
            per: "h",
            profile_surface: "$5 and half an hour",
            free: "",
        },
        // The word twins and the `per` spelling, unchanged.
        Rate {
            query: "5 dollars and a half an hour",
            surface: "5 dollars and a half an hour",
            op: Eq,
            decimal: "5.5",
            code: "USD",
            per: "h",
            profile_surface: "5 dollars and a half an hour",
            free: "",
        },
        Rate {
            query: "$5 and a half per hour",
            surface: "$5 and a half per hour",
            op: Eq,
            decimal: "5.5",
            code: "USD",
            per: "h",
            profile_surface: "$5 and a half per hour",
            free: "",
        },
    ];
    let mut failures = Vec::new();
    for case in &cases {
        let want = (
            vec![(case.surface.to_owned(), case.op, money(case.decimal, case.code, Some(case.per)))],
            case.free.to_owned(),
        );
        let got = rows(&analyzer, case.query);
        let want_profile = (
            vec![(case.profile_surface.to_owned(), Some((case.decimal.to_owned(), Some(case.per.to_owned()))))],
            case.free.to_owned(),
        );
        let got_profile = profile_rows(&profile, case.query);
        if got != want || got_profile != want_profile {
            failures.push(format!("{:?}:\n  onepass got {got:?}\n  onepass want {want:?}\n  profile got {got_profile:?}\n  profile want {want_profile:?}", case.query));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn negated_symbol_money_with_a_half_before_a_time_word_reads_as_a_rate() {
    let analyzer = analyzer();
    let profile = profile();
    let mut failures = Vec::new();
    for (query, decimal) in [("minus $5 and a half an hour", "-5.5"), ("minus 5 dollars and a half an hour", "-5.5")] {
        let want = (vec![(query.to_owned(), QueryComparisonOp::Eq, money(decimal, "USD", Some("h")))], String::new());
        let got = rows(&analyzer, query);
        let want_profile = (vec![(query.to_owned(), Some((decimal.to_owned(), Some("h".to_owned()))))], String::new());
        let got_profile = profile_rows(&profile, query);
        if got != want || got_profile != want_profile {
            failures.push(format!("{query:?}:\n  onepass got {got:?}\n  onepass want {want:?}\n  profile got {got_profile:?}\n  profile want {want_profile:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_half_before_a_reference_or_no_time_word_keeps_its_split_reading() {
    use QueryComparisonOp::{Eq, Range};
    let analyzer = analyzer();
    let profile = profile();
    let five = money("5", "USD", None);
    let five_profile = Some(("5".to_owned(), None));
    let mut failures = Vec::new();
    for (query, tail) in
        [("$5 and a half an hour ago", "half an hour ago"), ("$5 and a half an hour later", "half an hour later")]
    {
        let want = (vec![("$5".to_owned(), Eq, five.clone()), (tail.to_owned(), Range, None)], String::new());
        let got = rows(&analyzer, query);
        let want_profile = (vec![("$5".to_owned(), five_profile.clone()), (tail.to_owned(), None)], String::new());
        let got_profile = profile_rows(&profile, query);
        if got != want || got_profile != want_profile {
            failures.push(format!("{query:?}:\n  onepass got {got:?}\n  onepass want {want:?}\n  profile got {got_profile:?}\n  profile want {want_profile:?}"));
        }
    }
    for (query, free) in [
        ("$5 and a half a liter", "half liter"),
        ("$5 and a half a dozen", "half dozen"),
        ("$5 and a half a million", "half million"),
        ("$5 and a half an apple", "half apple"),
        ("$5 and a half an ounce", "half ounce"),
    ] {
        let want = (vec![("$5".to_owned(), Eq, five.clone())], free.to_owned());
        let got = rows(&analyzer, query);
        let want_profile = (vec![("$5".to_owned(), five_profile.clone())], free.to_owned());
        let got_profile = profile_rows(&profile, query);
        if got != want || got_profile != want_profile {
            failures.push(format!("{query:?}:\n  onepass got {got:?}\n  onepass want {want:?}\n  profile got {got_profile:?}\n  profile want {want_profile:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A half before `past` and an hour is the clock's, as after word
/// money: `$5 and a half past six` is 5 USD and half past six, under
/// either sign. `past due` reads no clock, and the half stays the
/// money's.
#[test]
fn a_half_before_a_clock_is_the_clocks() {
    use QueryComparisonOp::{Eq, Range};
    let analyzer = analyzer();
    let profile = profile();
    let mut failures = Vec::new();
    let mut check = |query: &str, amounts: &[(&str, &str)], clock: Option<&str>, free: &str| {
        let mut want: Vec<_> =
            amounts.iter().map(|&(s, decimal)| (s.to_owned(), Eq, money(decimal, "USD", None))).collect();
        want.extend(clock.map(|c| (c.to_owned(), Range, None)));
        let mut want_profile: Vec<_> =
            amounts.iter().map(|&(s, decimal)| (s.to_owned(), Some((decimal.to_owned(), None)))).collect();
        want_profile.extend(clock.map(|c| (c.to_owned(), None)));
        let (got, got_profile) = (rows(&analyzer, query), profile_rows(&profile, query));
        if got != (want.clone(), free.to_owned()) || got_profile != (want_profile.clone(), free.to_owned()) {
            failures.push(format!(
                "{query:?}:\n  onepass got {got:?}\n  onepass want {want:?}\n  profile got {got_profile:?}\n  profile want {want_profile:?}"
            ));
        }
    };
    for (money, decimal) in [("minus $5", "-5"), ("negative $5", "-5"), ("minus USD 5", "-5"), ("$5", "5")] {
        for clock in ["half past six", "half past 6", "half past noon"] {
            check(&format!("{money} and a {clock}"), &[(money, decimal)], Some(clock), "");
            check(&format!("{money} and {clock}"), &[(money, decimal)], Some(clock), "");
        }
        let halved = format!("{money} and a half");
        check(&format!("{halved} past due"), &[(&halved, &format!("{decimal}.5"))], None, "past due");
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
