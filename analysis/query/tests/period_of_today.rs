//! English and Dutch periods containing a relative day. The default
//! reference for these examples is Tuesday 2026-07-14.

use turbo_analysis::ViewId;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, StructuredFilterPayload, TimeGrain};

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
            // The week containing a shifted day.
            ("the week of tomorrow", &[("the week of tomorrow", WEEK.0, WEEK.1)]),
            ("the week of yesterday", &[("the week of yesterday", WEEK.0, WEEK.1)]),
            // Neighbours keep their reading.
            ("the week", &[("the week", WEEK.0, WEEK.1)]),
            ("today", &[("today", "2026-07-14", "2026-07-15")]),
            ("the week of july 4", &[("the week of july 4", "2027-06-28", "2027-07-05")]),
            ("the year of 2008", &[("2008", "2008-01-01", "2009-01-01")]),
            ("the fortnight of today", &[("today", "2026-07-14", "2026-07-15")]),
            ("the fortnight of tomorrow", &[("tomorrow", "2026-07-15", "2026-07-16")]),
            ("the week of today thru friday", &[("today thru friday", "2026-07-14", "2026-07-18")]),
            ("the week of today til friday", &[("today til friday", "2026-07-14", "2026-07-18")]),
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
            // The week containing a shifted day.
            ("de week van morgen", &[("de week van morgen", WEEK.0, WEEK.1)]),
            ("de week van gisteren", &[("de week van gisteren", WEEK.0, WEEK.1)]),
            // Neighbours keep their reading.
            ("de week", &[("de week", WEEK.0, WEEK.1)]),
            ("vandaag", &[("vandaag", "2026-07-14", "2026-07-15")]),
            ("de week van 10 april", &[("de week van 10 april", "2027-04-05", "2027-04-12")]),
            ("het jaar van vandaag tot vrijdag", &[("van vandaag tot vrijdag", "2026-07-14", "2026-07-18")]),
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
fn modifiers_on_composed_periods() {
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

    assert_eq!(
        temporal(&en, "after the week of tomorrow"),
        vec![("after the week of tomorrow".to_owned(), day(WEEK.1), None)]
    );
    assert_eq!(
        temporal(&en, "until the month of tomorrow"),
        vec![("until the month of tomorrow".to_owned(), None, day(MONTH.1))]
    );
}

#[test]
fn without_a_reference_the_document_keeps_the_span_and_the_query_keeps_the_text() {
    for (lang, grammar, cases) in [
        (
            "en",
            TimeAnnotator::english(),
            [("the week of today", "week today"), ("the week of tomorrow", "week tomorrow")],
        ),
        (
            "nl",
            TimeAnnotator::dutch(),
            [("de week van vandaag", "week vandaag"), ("de week van morgen", "week morgen")],
        ),
    ] {
        let analyzer = OnePassQueryAnalyzer::builder().with_default_language(lang).build().unwrap();
        for (query, free) in cases {
            let plan = analyzer.analyze(query).unwrap();
            assert!(plan.filters.is_empty(), "{query}");
            assert_eq!(plan.free_text, free);
            let times = grammar.find(query, ViewId::SOURCE, None);
            let mut spans = times.spans.iter();
            let (id, span) = spans.next().unwrap();
            assert!(spans.next().is_none());
            assert_eq!(&query[span.range()], query);
            let t = times.get(id);
            assert_eq!((t.grain, t.start, t.end), (TimeGrain::Week, None, None));
        }
    }
}

#[test]
fn document_weeks_cross_midnight_on_monday() {
    for (grammar, tomorrow, yesterday) in [
        (TimeAnnotator::english(), "the week of tomorrow", "the week of yesterday"),
        (TimeAnnotator::dutch(), "de week van morgen", "de week van gisteren"),
    ] {
        for (query, reference, start, end) in [
            (tomorrow, "2026-07-19T23:59", "2026-07-20", "2026-07-27"),
            (yesterday, "2026-07-20T00:00", "2026-07-13", "2026-07-20"),
        ] {
            let times = grammar.find(query, ViewId::SOURCE, Some(DateTime::parse(reference).unwrap()));
            let mut spans = times.spans.iter();
            let (id, span) = spans.next().unwrap();
            assert!(spans.next().is_none());
            assert_eq!(&query[span.range()], query);
            let t = times.get(id);
            assert_eq!(t.grain, TimeGrain::Week);
            assert_eq!(t.start, day(start));
            assert_eq!(t.end, day(end));
        }
    }
}

#[test]
fn the_period_contains_the_date_even_across_boundaries() {
    let mut misses = Vec::new();
    for (lang, reference, query, start, end) in [
        ("en", "2026-07-19", "the week of tomorrow", "2026-07-20", "2026-07-27"),
        ("en", "2026-07-19", "the wk of tomorrow", "2026-07-20", "2026-07-27"),
        ("en", "2026-07-19", "the week of the day after tomorrow", "2026-07-20", "2026-07-27"),
        ("en", "2026-07-20", "the week of yesterday", "2026-07-13", "2026-07-20"),
        ("nl", "2026-07-19", "de week van morgen", "2026-07-20", "2026-07-27"),
        ("nl", "2026-07-20", "de wk van gisteren", "2026-07-13", "2026-07-20"),
        ("en", "2026-07-31", "the month of tomorrow", "2026-08-01", "2026-09-01"),
        ("nl", "2026-07-31", "de mnd van morgen", "2026-08-01", "2026-09-01"),
        ("nl", "2026-08-01", "de maand van eergisteren", "2026-07-01", "2026-08-01"),
        ("en", "2026-12-31", "the year of tomorrow", "2027-01-01", "2028-01-01"),
        ("en", "2026-12-31", "the yr of tomorrow", "2027-01-01", "2028-01-01"),
        ("nl", "2026-12-31", "het jaar van morgen", "2027-01-01", "2028-01-01"),
        ("nl", "2027-01-01", "het jr van gisteren", "2026-01-01", "2027-01-01"),
        ("en", "2028-02-28", "the month of tomorrow", "2028-02-01", "2028-03-01"),
    ] {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_default_language(lang)
            .with_reference_date(Date::parse(reference).unwrap())
            .build()
            .unwrap();
        let got = temporal(&analyzer, query);
        let want = [(query.to_owned(), day(start), day(end))];
        if got != want {
            misses.push(format!("{lang} {reference} {query:?}: got {got:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
