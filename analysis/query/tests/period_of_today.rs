//! `the week of today` and Dutch `de week van vandaag` are the week that
//! holds today, as Spanish `la semana de hoy` is; the same for a month and
//! a year. Reference date Tuesday 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, StructuredFilterPayload};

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

/// The temporal filters of `query` as (surface, start, end), after checking
/// that no two filters overlap and that each surface is its span's text.
fn temporal(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<(String, Option<i64>, Option<i64>)> {
    let plan = analyzer.analyze(query).unwrap_or_else(|e| panic!("{query}: {e:?}"));
    for pair in plan.filters.windows(2) {
        assert!(pair[0].span.end <= pair[1].span.start, "{query}: overlapping filters {:?}", plan.filters);
    }
    plan.filters
        .iter()
        .filter_map(|f| {
            assert_eq!(&query[f.span.range()], f.surface, "{query}");
            let StructuredFilterPayload::Temporal(t) = &f.payload else { return None };
            Some((f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
        })
        .collect()
}

type Case<'a> = (&'a str, &'a [(&'a str, &'a str, &'a str)]);

fn check(langs: &[&str], cases: &[Case<'_>]) {
    let mut misses = Vec::new();
    for lang in langs {
        let analyzer = analyzer(lang);
        for &(query, filters) in cases {
            let want: Vec<_> = filters.iter().map(|&(s, a, b)| (s.to_owned(), day(a), day(b))).collect();
            let got = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

const WEEK: (&str, &str) = ("2026-07-13", "2026-07-20");
const MONTH: (&str, &str) = ("2026-07-01", "2026-08-01");
const YEAR: (&str, &str) = ("2026-01-01", "2027-01-01");

#[test]
fn the_week_of_today_is_this_week() {
    check(
        &["en", "es", "nl"],
        &[
            ("the week of today", &[("the week of today", WEEK.0, WEEK.1)]),
            ("The Week Of Today", &[("The Week Of Today", WEEK.0, WEEK.1)]),
            ("the week of\ntoday", &[("the week of\ntoday", WEEK.0, WEEK.1)]),
            ("sales the week of today", &[("the week of today", WEEK.0, WEEK.1)]),
            ("the month of today", &[("the month of today", MONTH.0, MONTH.1)]),
            ("the year of today", &[("the year of today", YEAR.0, YEAR.1)]),
            // The week beside a day the text moves from today.
            ("the week of tomorrow", &[("the week", WEEK.0, WEEK.1), ("tomorrow", "2026-07-15", "2026-07-16")]),
            ("the week of yesterday", &[("the week", WEEK.0, WEEK.1), ("yesterday", "2026-07-13", "2026-07-14")]),
            // Neighbours keep their reading.
            ("the week", &[("the week", WEEK.0, WEEK.1)]),
            ("today", &[("today", "2026-07-14", "2026-07-15")]),
            ("the week of july 4", &[("the week of july 4", "2027-06-28", "2027-07-05")]),
            ("the year of 2008", &[("2008", "2008-01-01", "2009-01-01")]),
            ("the week of today until friday", &[("today until friday", "2026-07-14", "2026-07-18")]),
            ("the week of today - friday", &[("today - friday", "2026-07-14", "2026-07-18")]),
            ("the week of tomorrow to friday", &[("tomorrow to friday", "2026-07-15", "2026-07-18")]),
            ("the week of tomorrow - friday", &[("tomorrow - friday", "2026-07-15", "2026-07-18")]),
        ],
    );
}

#[test]
fn de_week_van_vandaag_is_this_week() {
    check(
        &["nl"],
        &[
            ("de week van vandaag", &[("de week van vandaag", WEEK.0, WEEK.1)]),
            ("De Week Van Vandaag", &[("De Week Van Vandaag", WEEK.0, WEEK.1)]),
            ("de week van\nvandaag", &[("de week van\nvandaag", WEEK.0, WEEK.1)]),
            ("de maand van vandaag", &[("de maand van vandaag", MONTH.0, MONTH.1)]),
            ("het jaar van vandaag", &[("het jaar van vandaag", YEAR.0, YEAR.1)]),
            // The week beside a day the text moves from today.
            ("de week van morgen", &[("de week", WEEK.0, WEEK.1), ("morgen", "2026-07-15", "2026-07-16")]),
            ("de week van gisteren", &[("de week", WEEK.0, WEEK.1), ("gisteren", "2026-07-13", "2026-07-14")]),
            // Neighbours keep their reading.
            ("de week", &[("de week", WEEK.0, WEEK.1)]),
            ("vandaag", &[("vandaag", "2026-07-14", "2026-07-15")]),
            ("de week van 10 april", &[("de week van 10 april", "2027-04-05", "2027-04-12")]),
            ("de week van vandaag tot vrijdag", &[("van vandaag tot vrijdag", "2026-07-14", "2026-07-18")]),
            ("de week van vandaag - vrijdag", &[("van vandaag - vrijdag", "2026-07-14", "2026-07-18")]),
            ("de week van vandaag ~ vrijdag", &[("van vandaag ~ vrijdag", "2026-07-14", "2026-07-18")]),
            ("de maand van vandaag t/m vrijdag", &[("van vandaag t/m vrijdag", "2026-07-14", "2026-07-18")]),
            ("de week van morgen tot vrijdag", &[("van morgen tot vrijdag", "2026-07-15", "2026-07-18")]),
            ("de week van morgen - vrijdag", &[("van morgen - vrijdag", "2026-07-15", "2026-07-18")]),
            ("de week van morgen \u{2013} vrijdag", &[("van morgen \u{2013} vrijdag", "2026-07-15", "2026-07-18")]),
        ],
    );
}

#[test]
fn modifiers_and_no_reference_date() {
    let en = analyzer("en");
    assert_eq!(
        temporal(&en, "after the week of today"),
        vec![("after the week of today".to_owned(), day(WEEK.1), None)]
    );
    assert_eq!(
        temporal(&en, "during the week of today"),
        vec![("during the week of today".to_owned(), day(WEEK.0), day(WEEK.1))]
    );
    let nl = analyzer("nl");
    assert_eq!(temporal(&nl, "na de week van vandaag"), vec![("na de week van vandaag".to_owned(), day(WEEK.1), None)]);

    let no_ref_en = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    assert_eq!(temporal(&no_ref_en, "the week of today"), vec![("the week of today".to_owned(), None, None)]);
    let no_ref_nl = OnePassQueryAnalyzer::builder().with_default_language("nl").build().unwrap();
    assert_eq!(temporal(&no_ref_nl, "de week van vandaag"), vec![("de week van vandaag".to_owned(), None, None)]);
}
