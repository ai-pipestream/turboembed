//! The shorter spelling of "till" keeps the same bound and the original
//! UTF-8 surface in a document and in both query APIs (#4922).
use std::ops::Range;

use turbo_analysis::ViewId;
use turbo_analysis_layers::TimeMention;
use turbo_grammar::TimeAnnotator;
use turbo_query::{
    Date, DateTime, FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

const CASES: &[&str] = &[
    "til friday",
    "til 5pm",
    "til the end of the day",
    "til the end of tomorrow",
    "til 1.5 days ago",
    "til lunch",
    "monday til 7pm",
    "til next week",
    "til july 20",
    "til the end of the month",
    "til next 3 days",
    "til around 5pm",
    "café til the next friday",
    "not til tomorrow",
    "til date",
    "til the year to date",
    "til year to date",
    "til the end of the year",
    "til the first of the year",
    "til the year 2027",
    "til the week to date",
    "til the month to date",
    "til 7a",
    "til may",
    "til 2026-07-20T17:43:07+02:00",
    "til 20.07.2026",
    "til 3pm or earlier",
    "til 1.5 days after today",
    "til 5pm or later",
    "til 3 days from now",
    "monday til friday",
];

// Only offsets after the added letter move, including the end of the cue.
fn same_span(text: &str, a: Range<usize>, b: Range<usize>) -> bool {
    let after = text.find("til").unwrap() + 3;
    let shift = |i| i + usize::from(i >= after);
    (shift(a.start)..shift(a.end)) == b
}

#[test]
fn document_bounds() {
    let reader = TimeAnnotator::english();
    let at = Some(DateTime::parse("2026-07-14T00:00").unwrap());
    let mut misses = Vec::new();
    for &text in CASES {
        let twin = text.replace("til", "till");
        let short = reader.find(text, ViewId::SOURCE, at);
        let long = reader.find(&twin, ViewId::SOURCE, at);
        let same = short.spans.len() == long.spans.len()
            && short.spans.iter().zip(long.spans.iter()).all(|((i, s), (j, t))| {
                let b = long.get(j);
                same_span(text, s.range(), t.range()) && (TimeMention { span: b.span, ..short.get(i) }) == b
            });
        if !same {
            misses.push(text);
        }
    }
    assert!(misses.is_empty(), "{misses:?}");
}

#[test]
fn query_bounds() {
    let day = Date::new(2026, 7, 14).unwrap();
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let query =
            OnePassQueryAnalyzer::builder().with_default_language(lang).with_reference_date(day).build().unwrap();
        let profile =
            QueryAnalysisProfile::builder().with_default_language(lang).with_reference_date(day).build().unwrap();
        for &text in CASES {
            let twin = text.replace("til", "till");
            let a = query.analyze(text).unwrap();
            let b = query.analyze(&twin).unwrap();
            if a.free_text.replace("til", "till") != b.free_text
                || a.filters.len() != b.filters.len()
                || !a.filters.iter().zip(&b.filters).all(|(x, y)| {
                    same_span(text, x.span.range(), y.span.range())
                        && x.surface == text[x.span.range()]
                        && x.surface.replace("til", "till") == y.surface
                        && same_span(text, x.value_span.range(), y.value_span.range())
                        && x.comparison == y.comparison
                        && x.payload == y.payload
                })
            {
                misses.push((lang, "one-pass", text));
            }
            let a = profile.analyze(text).unwrap();
            let b = profile.analyze(&twin).unwrap();
            if a.free_text.replace("til", "till") != b.free_text
                || a.filters.len() != b.filters.len()
                || !a.filters.iter().zip(&b.filters).all(|(x, y)| {
                    same_span(text, x.span.range(), y.span.range())
                        && x.surface == text[x.span.range()]
                        && x.surface.replace("til", "till") == y.surface
                        && x.kind == y.kind
                })
            {
                misses.push((lang, "profile", text));
            }
        }
    }
    assert!(misses.is_empty(), "{misses:?}");
}

#[test]
fn profile_takes_in_the_whole_day_but_stops_at_the_clock() {
    let profile = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap());
    for (text, end) in [("til friday", "2026-07-18T00:00"), ("til 5pm", "1970-01-01T17:00")] {
        let plan = profile.analyze(text).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{text}: {:?}", plan.filters) };
        let FilterKind::Temporal(t) = &f.kind else { panic!("{text}") };
        assert_eq!(f.surface, text);
        assert_eq!(t.start_epoch_seconds, None);
        assert_eq!(t.end_epoch_seconds, Some(DateTime::parse(end).unwrap().local_seconds()));
        assert!(!t.end_inclusive);
        assert_eq!(plan.free_text, "");
    }
}

#[test]
fn one_pass_upper_bounds() {
    use QueryComparisonOp::{Lt, Lte};
    let day = Date::new(2026, 7, 14).unwrap();
    for lang in ["en", "es", "nl"] {
        let query =
            OnePassQueryAnalyzer::builder().with_default_language(lang).with_reference_date(day).build().unwrap();
        for (text, op, end) in [
            ("til the end of the day", Lt, "2026-07-15T00:00"),
            ("til the end of tomorrow", Lt, "2026-07-16T00:00"),
            ("til 1.5 days ago", Lte, "2026-07-12T12:00"),
            ("til lunch", Lt, "1970-01-01T11:00"),
            ("monday til 7pm", Lt, "2026-07-20T19:00"),
        ] {
            let plan = query.analyze(text).unwrap();
            let [f] = plan.filters.as_slice() else { panic!("{lang} {text}: {:?}", plan.filters) };
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{lang} {text}") };
            assert_eq!(f.surface, text, "{lang}");
            assert_eq!(f.comparison, op, "{lang} {text}");
            assert_eq!(t.start_epoch_seconds, None, "{lang} {text}");
            assert_eq!(t.end_epoch_seconds, Some(DateTime::parse(end).unwrap().local_seconds()), "{lang} {text}");
            assert_eq!(plan.free_text, "", "{lang} {text}");
        }
    }
}
