//! A length starting `now` runs from the reference instant and reports
//! the grain of the finest unit of its length, as `next 3 days` and
//! `3 hours from now` do. The instant itself carries no grain of its
//! own: its TIMEX3 start is the present reference.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeGrain, TimeKind};
use turbo_grammar::TimeAnnotator;

fn seconds(text: &str) -> Option<i64> {
    DateTime::parse(text).map(DateTime::local_seconds)
}

fn mention(annotator: &TimeAnnotator, text: &str) -> (TimeKind, TimeGrain, String, Option<i64>, Option<i64>) {
    let rows = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
    let mentions: Vec<_> = rows
        .spans
        .iter()
        .map(|(i, span)| {
            let row = rows.get(i);
            assert_eq!(&text[span.range()], text, "{text}");
            (row.kind, row.grain, row.timex.to_string(), row.start, row.end)
        })
        .collect();
    assert_eq!(mentions.len(), 1, "{text}: {mentions:?}");
    mentions.into_iter().next().unwrap()
}

#[test]
fn a_length_starting_now_reports_the_grain_of_its_finest_unit() {
    let english = TimeAnnotator::english();
    for (text, grain, timex, end) in [
        ("3 days starting now", TimeGrain::Day, "(PRESENT_REF,2026-07-17T00:00:00,P3D)", "2026-07-17T00:00"),
        ("2 weeks starting now", TimeGrain::Week, "(PRESENT_REF,2026-07-28T00:00:00,P2W)", "2026-07-28T00:00"),
        ("2 months starting now", TimeGrain::Month, "(PRESENT_REF,2026-09-14T00:00:00,P2M)", "2026-09-14T00:00"),
        ("2 hours starting now", TimeGrain::Hour, "(PRESENT_REF,2026-07-14T02:00:00,PT2H)", "2026-07-14T02:00"),
        ("30 minutes starting now", TimeGrain::Minute, "(PRESENT_REF,2026-07-14T00:30:00,PT30M)", "2026-07-14T00:30"),
        (
            "90 seconds starting now",
            TimeGrain::Second,
            "(PRESENT_REF,2026-07-14T00:01:30,PT90S)",
            "2026-07-14T00:01:30",
        ),
        (
            "1 hour and 30 minutes starting now",
            TimeGrain::Minute,
            "(PRESENT_REF,2026-07-14T01:30:00,PT1H30M)",
            "2026-07-14T01:30",
        ),
    ] {
        assert_eq!(
            mention(&english, text),
            (TimeKind::DateTimeRange, grain, timex.to_string(), seconds("2026-07-14T00:00"), seconds(end)),
            "{text}",
        );
    }
}

/// A comparison head binds a length starting `now` as it binds any span
/// (`less than` is the span, `more than` is on or after its end), a sign
/// stays on the length, a working-day length splits from `starting now`,
/// and a sub-second length builds no span from `now`.
#[test]
fn compared_lengths_from_now_take_the_head_and_sub_second_lengths_build_no_span() {
    let english = TimeAnnotator::english();
    let now = DateTime::parse("2026-07-14T00:00");
    for (text, kind) in [
        ("less than 2 hours starting now", TimeKind::DateTimeRange),
        ("more than 2 hours starting now", TimeKind::DateTimeRange),
        ("at most 2 hours and 30 minutes starting now", TimeKind::DateTimeRange),
        ("less than 3 days starting now", TimeKind::DateTimeRange),
    ] {
        let rows = english.find(text, ViewId::SOURCE, now);
        let got: Vec<_> = rows.spans.iter().map(|(i, s)| (rows.get(i).kind, &text[s.range()])).collect();
        assert_eq!(got, [(kind, text)], "{text}: {got:?}");
    }
    let text = "< 2 hours starting now";
    let rows = english.find(text, ViewId::SOURCE, now);
    let got: Vec<_> = rows.spans.iter().map(|(i, s)| (rows.get(i).kind, &text[s.range()])).collect();
    assert_eq!(got, [(TimeKind::Duration, "2 hours"), (TimeKind::DateTimeRange, "starting now")], "{text}: {got:?}");
    let text = "3 business days starting now";
    let rows = english.find(text, ViewId::SOURCE, now);
    let got: Vec<_> = rows.spans.iter().map(|(i, s)| (rows.get(i).kind, &text[s.range()])).collect();
    assert_eq!(
        got,
        [(TimeKind::Duration, "3 business days"), (TimeKind::DateTimeRange, "starting now")],
        "{text}: {got:?}",
    );
    for text in ["0.5 seconds starting now", "for 0.5 seconds from now", "1.5 seconds starting now"] {
        let rows = english.find(text, ViewId::SOURCE, now);
        let got: Vec<_> = rows.spans.iter().map(|(i, s)| (rows.get(i).kind, &text[s.range()])).collect();
        assert!(
            got.iter().all(|(kind, span)| !(*kind == TimeKind::DateTimeRange && span.contains("seconds"))),
            "{text}: {got:?}",
        );
    }
}
