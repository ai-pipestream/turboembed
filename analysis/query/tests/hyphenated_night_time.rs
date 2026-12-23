//! Hyphenated `night-time` is one part of the day in the document
//! grammar (a NightTime mention, as `nighttime` is), so the query lane
//! reads it whole too: `tomorrow night-time` is one filter over the
//! whole query with the `nighttime` bounds and no `time` left free.
//! The spaced twin `night time` keeps the grammar's reading, `night`
//! with `time` as free text.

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

fn check(languages: &[&str], want: &[(&str, Vec<Row>, &str)]) {
    let mut failures = Vec::new();
    for (query, want_rows, free) in want {
        for language in languages {
            let got = rows(&analyzer(language), query);
            let want = (want_rows.clone(), free.to_string());
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn range(surface: &str, start: i64, end: i64) -> Row {
    (surface.to_owned(), QueryComparisonOp::Range, Some(start), Some(end))
}

/// The issue row and its hyphen spellings read whole with the
/// `nighttime` bounds, in every default profile.
#[test]
fn hyphenated_night_time_reads_whole_as_nighttime_does() {
    let (start, end) = (local("2026-07-15T00:00"), local("2026-07-15T08:00"));
    let whole = |q: &'static str| (q, vec![range(q, start, end)], "");
    check(
        &["en", "es", "nl"],
        &[
            whole("tomorrow night-time"),
            whole("tomorrow Night-Time"),
            whole("tomorrow NIGHT-TIME"),
            whole("tomorrow night- time"),
            whole("tomorrow night -time"),
            whole("tomorrow nighttime"),
        ],
    );
}

/// Bare `night-time` is the NightTime part of the day, as `nighttime`
/// is, not `night` with `time` left over.
#[test]
fn bare_night_time_reads_as_nighttime_does() {
    let whole = |q: &'static str| (q, vec![range(q, 0, 28_800)], "");
    check(&["en", "es"], &[whole("night-time"), whole("Night-Time"), whole("nighttime")]);
}

/// The spaced twin keeps the document grammar's reading: `night` is
/// the part of the day and `time` stays free text.
#[test]
fn spaced_night_time_keeps_the_grammar_reading() {
    check(
        &["en", "es"],
        &[
            (
                "tomorrow night time",
                vec![range("tomorrow night", local("2026-07-15T20:00"), local("2026-07-16T00:00"))],
                "time",
            ),
            ("night time", vec![range("night", 72_000, 86_400)], "time"),
        ],
    );
}

/// A dash that stands free between `night` and `time`, or opens the
/// next line, is punctuation and joins no `night-time`: the night keeps
/// its own reading and `time` stays free text, as on a spaced
/// `night time`.
#[test]
fn a_free_standing_dash_joins_no_night_time() {
    let night = |day: u32, phrase: &str| {
        let (start, end) = (format!("2026-07-{day}T20:00"), format!("2026-07-{}T00:00", day + 1));
        vec![range(phrase, local(&start), local(&end))]
    };
    check(
        &["en", "es", "nl"],
        &[
            ("last night - time flew", night(13, "last night"), "time flew"),
            ("tomorrow night - time", night(15, "tomorrow night"), "time"),
            ("tomorrow night  -  time", night(15, "tomorrow night"), "time"),
            ("tomorrow night -\ntime", night(15, "tomorrow night"), "time"),
            ("tomorrow night\n- time budget", night(15, "tomorrow night"), "time budget"),
            ("tomorrow night\n-time", night(15, "tomorrow night"), "time"),
            ("night - time", vec![range("night", 72_000, 86_400)], "time"),
        ],
    );
    let annotator = turbo_grammar::TimeAnnotator::english();
    let text = "photos last night - time flew";
    let result = annotator.find(text, turbo_analysis::ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
    let mentions: Vec<_> = result.spans.iter().map(|(i, s)| (&text[s.range()], result.get(i).timex)).collect();
    assert_eq!(mentions, [("last night", "2026-07-13TNI")], "{text}");
}

/// A free-standing dash before `time` splits nothing: a length moved
/// from a night keeps its moved reading whole, as on main, and `time`
/// stays free text. Only a hyphen that touches `night` or `time`
/// pulls `time` into the window as `night-time`.
#[test]
fn a_dash_after_the_night_splits_no_moved_length() {
    use QueryComparisonOp::{Gt, Gte};
    check(
        &["en", "es", "nl"],
        &[
            (
                "2 hours after tomorrow night - time",
                vec![range("2 hours after tomorrow night", local("2026-07-15T22:00"), local("2026-07-15T23:00"))],
                "time",
            ),
            (
                "2 hours before tomorrow night - time",
                vec![range("2 hours before tomorrow night", local("2026-07-15T18:00"), local("2026-07-15T19:00"))],
                "time",
            ),
            (
                "2 hours after last night - time flew",
                vec![range("2 hours after last night", local("2026-07-13T22:00"), local("2026-07-13T23:00"))],
                "time flew",
            ),
            (
                "less than 2 hours after tomorrow night - time",
                vec![range(
                    "less than 2 hours after tomorrow night",
                    local("2026-07-15T20:00"),
                    local("2026-07-15T22:00"),
                )],
                "time",
            ),
            (
                "more than 2 hours after tomorrow night - time",
                vec![("more than 2 hours after tomorrow night".to_owned(), Gt, Some(local("2026-07-15T22:00")), None)],
                "time",
            ),
            (
                "photos from 3 hours before last night - time stamps",
                vec![("from 3 hours before last night".to_owned(), Gte, Some(local("2026-07-13T17:00")), None)],
                "photos time stamps",
            ),
            // Control: another word after the dash already reads this way.
            (
                "2 hours after tomorrow night - party",
                vec![range("2 hours after tomorrow night", local("2026-07-15T22:00"), local("2026-07-15T23:00"))],
                "party",
            ),
        ],
    );
}

/// A hyphen that touches `night` joins the two words across a line
/// wrapped after it, as hyphenated text breaks.
#[test]
fn a_hyphen_at_the_line_end_still_joins() {
    let (start, end) = (local("2026-07-15T00:00"), local("2026-07-15T08:00"));
    let q = "tomorrow night-\ntime";
    check(&["en", "es", "nl"], &[(q, vec![range(q, start, end)], "")]);
}

/// A `time` that does not follow `night` is no part of a day: it builds
/// no filter and stays free text, and the joined parts of the day keep
/// their readings.
#[test]
fn time_after_other_words_and_joined_parts_are_unchanged() {
    check(
        &["en", "es"],
        &[
            ("time", Vec::new(), "time"),
            ("tomorrow time", vec![range("tomorrow", local("2026-07-15T00:00"), local("2026-07-16T00:00"))], "time"),
            ("daytime", vec![range("daytime", 28_800, 64_800)], ""),
            (
                "tomorrow daytime",
                vec![range("tomorrow daytime", local("2026-07-15T08:00"), local("2026-07-15T18:00"))],
                "",
            ),
            ("lunchtime", vec![range("lunchtime", 39_600, 46_800)], ""),
            ("dinnertime", vec![range("dinnertime", 57_600, 72_000)], ""),
        ],
    );
}

/// No two filters of these share a word.
#[test]
fn no_two_filters_share_a_word() {
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for query in ["tomorrow night-time", "tomorrow night -time", "night-time"] {
            let plan = analyzer.analyze(query).unwrap();
            for (i, a) in plan.filters.iter().enumerate() {
                for b in &plan.filters[i + 1..] {
                    let (a, b) = (a.span.range(), b.span.range());
                    assert!(a.end <= b.start || b.end <= a.start, "{language} {query:?}: {:?}", plan.filters);
                }
            }
        }
    }
}

#[test]
fn relative_nighttime_uses_the_calendar_day_in_both_query_apis() {
    let one = analyzer("en");
    let profile = turbo_query::QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap());
    for (relative, day) in [("last", "2026-07-13"), ("this", "2026-07-14"), ("next", "2026-07-15")] {
        let bounds = (Some(local(&format!("{day}T00:00"))), Some(local(&format!("{day}T08:00"))));
        for spelling in ["nighttime", "night-time"] {
            let phrase = format!("{relative} {spelling}");
            let query = format!("photos {phrase}");
            let plan = one.analyze(&query).unwrap();
            let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
            assert_eq!(&query[f.span.range()], phrase, "{query}");
            assert_eq!(f.surface, phrase, "{query}");
            assert_eq!(f.comparison, QueryComparisonOp::Range, "{query}");
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {:?}", f.payload) };
            assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), bounds, "{query}");
            assert_eq!(plan.free_text, "photos", "{query}");

            let analysis = profile.analyze(&query).unwrap();
            assert_eq!(analysis.filters.len(), 1, "{query}");
            let (f, t) = analysis.temporal_filters().next().unwrap();
            assert_eq!(&query[f.span.range()], phrase, "{query}");
            assert_eq!(f.surface, phrase, "{query}");
            assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), bounds, "{query}");
            assert_eq!(analysis.free_text, "photos", "{query}");
        }
    }
}

#[test]
fn the_document_grammar_keeps_the_relative_word_with_nighttime() {
    let annotator = turbo_grammar::TimeAnnotator::english();
    for (relative, day) in [("last", "2026-07-13"), ("this", "2026-07-14"), ("next", "2026-07-15")] {
        for spelling in ["nighttime", "night-time"] {
            let phrase = format!("{relative} {spelling}");
            let text = format!("photos {phrase}");
            let result = annotator.find(&text, turbo_analysis::ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
            let mentions: Vec<_> = result.spans.iter().map(|(i, s)| (&text[s.range()], result.get(i).timex)).collect();
            assert_eq!(mentions, [(phrase.as_str(), format!("{day}TNT").as_str())], "{text}");
        }
    }
}

#[test]
fn unicode_horizontal_space_before_hyphen_matches_grammar() {
    let qa = analyzer("en");
    let doc = turbo_grammar::TimeAnnotator::english();
    for space in ["\u{00a0}", "\u{2009}", "\u{202f}"] {
        let joined = format!("tomorrow night{space}-time");
        let (q_rows, free) = rows(&qa, &joined);
        let d = doc.find(&joined, turbo_analysis::ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        let dm: Vec<_> = d.spans.iter().map(|(i, sp)| (&joined[sp.range()], d.get(i).timex)).collect();
        assert_eq!(dm, [(joined.as_str(), "2026-07-15TNT")], "{joined:?}");
        assert_eq!(q_rows, [range(&joined, local("2026-07-15T20:00:00"), local("2026-07-16T04:00:00"))], "{joined:?}");
        assert_eq!(free, "", "{joined:?}");

        let split = format!("last night{space}- time");
        let (s_rows, s_free) = rows(&qa, &split);
        assert_eq!(
            s_rows,
            [range("last night", local("2026-07-13T20:00:00"), local("2026-07-14T00:00:00"))],
            "{split:?}"
        );
        assert_eq!(s_free, "- time", "{split:?}");
    }
    let broken = "tomorrow night\u{00a0}-\ntime";
    let (b_rows, b_free) = rows(&qa, broken);
    assert_eq!(b_rows, [range("tomorrow night", local("2026-07-15T20:00:00"), local("2026-07-16T00:00:00"))]);
    assert_eq!(b_free, "-\ntime");
}
