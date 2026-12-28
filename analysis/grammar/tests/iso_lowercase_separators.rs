//! An ISO date-time may write its separator as `t` and its UTC mark as
//! `z`: `2026-07-14t09:30:00z` is the instant `2026-07-14T09:30:00Z` is,
//! over the same bytes, with the same TIMEX. Text that is no timestamp
//! with a `T` is none with a `t`.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, Relation, TimeKind};
use turbo_grammar::TimeAnnotator;

type Row = (u32, u32, TimeKind, Relation, Option<i64>, Option<i64>, String);

fn mentions(annotator: &TimeAnnotator, text: &str) -> Vec<Row> {
    let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T12:00"));
    times
        .spans
        .iter()
        .map(|(ix, span)| {
            let t = times.get(ix);
            (span.start, span.end, t.kind, t.modifier.relation, t.start, t.end, t.timex.to_owned())
        })
        .collect()
}

/// `upper` with the separator and the UTC mark of every timestamp in
/// lowercase, each alone and both together.
fn lowered(upper: &str) -> Vec<String> {
    let b = upper.as_bytes();
    let stamp_t =
        |i: usize| b[i] == b'T' && i > 0 && b[i - 1].is_ascii_digit() && b.get(i + 1).is_some_and(u8::is_ascii_digit);
    let stamp_z = |i: usize| b[i] == b'Z' && i > 0 && b[i - 1].is_ascii_digit();
    let with = |t: bool, z: bool| -> String {
        let bytes = (0..b.len()).map(|i| match b[i] {
            b'T' if t && stamp_t(i) => b't',
            b'Z' if z && stamp_z(i) => b'z',
            c => c,
        });
        String::from_utf8(bytes.collect()).unwrap()
    };
    let mut out = vec![with(true, true), with(true, false), with(false, true)];
    out.retain(|s| s != upper);
    out.dedup();
    out
}

const STAMPS: &[&str] = &[
    "2026-07-14T09:30:00Z",
    "2026-07-14T09:30Z",
    "2026-07-14T09:30",
    "2026-07-14T09:30:00",
    "2026-07-14T09:30:00.123Z",
    "2026-07-14T09:30:00,5Z",
    "2026-07-14T09:30.5Z",
    "2026-07-14T09:30:00+02:00",
    "2026-07-14T09:30:00-0500",
    "2026-07-14T00:00:00Z",
    "2026-07-14T23:59:59Z",
    "2024-02-29T12:00:00Z",
    "the job ran at 2026-07-14T09:30:00Z and stopped",
    "Reunión el 2026-07-14T09:30:00Z.",
    "(2026-07-14T09:30:00Z)",
    "after 2026-07-14T09:30:00Z",
    "before 2026-07-14T09:30:00Z",
    "since 2026-07-14T09:30Z",
    "until 2026-07-14T09:30:00Z",
    ">= 2026-07-14T09:30:00Z",
    "<= 2026-07-14T09:30Z",
    "3 hours before 2026-07-14T09:30:00Z",
    "3 hours after 2026-07-14T09:30:00Z",
    "2026-07-14T09:30:00Z to 2026-07-15T10:00:00Z",
    "2026-07-14T09:30:00Z,2026-07-15T10:00:00Z",
    "2026-07-14T09:30:00-03:30,18:45",
    "2026-07-14T09:30:00Z\n2026-07-15T10:00:00Z",
];

#[test]
fn a_lowercase_separator_and_utc_mark_read_as_the_uppercase_ones() {
    let english = TimeAnnotator::english();
    for upper in STAMPS {
        let expected = mentions(&english, upper);
        assert!(
            expected.iter().any(|row| matches!(row.2, TimeKind::DateTime | TimeKind::DateTimeRange)),
            "{upper}: {expected:?}"
        );
        let forms = lowered(upper);
        assert!(!forms.is_empty(), "{upper}");
        for lower in forms {
            assert_eq!(mentions(&english, &lower), expected, "{lower}");
        }
    }
}

#[test]
fn the_instant_and_its_bytes_are_exact() {
    let english = TimeAnnotator::english();
    let at = |s: &str| DateTime::parse(s).map(DateTime::local_seconds);
    let utc = "2026-07-14T09:30:00Z".to_owned();
    assert_eq!(
        mentions(&english, "2026-07-14t09:30:00z"),
        [(0, 20, TimeKind::DateTime, Relation::None, at("2026-07-14T09:30:00"), None, utc.clone())]
    );
    assert_eq!(
        mentions(&english, "logs after 2026-07-14t09:30:00z please"),
        [(5, 31, TimeKind::DateTimeRange, Relation::After, at("2026-07-14T09:30:00"), None, utc)]
    );
    assert_eq!(
        mentions(&english, "2026-07-14t09:30"),
        [(0, 16, TimeKind::DateTime, Relation::None, at("2026-07-14T09:30:00"), None, "2026-07-14T09:30".to_owned())]
    );
    assert_eq!(
        mentions(&english, "née 2026-07-14t09:30:00.250z"),
        [(
            5,
            29,
            TimeKind::DateTime,
            Relation::None,
            at("2026-07-14T09:30:00"),
            None,
            "2026-07-14T09:30:00.250Z".to_owned()
        )]
    );
}

#[test]
fn spanish_and_dutch_read_the_lowercase_forms_too() {
    for annotator in [TimeAnnotator::spanish(), TimeAnnotator::dutch()] {
        for upper in ["2026-07-14T09:30:00Z", "2026-07-14T09:30", "2026-07-14T09:30:00+02:00"] {
            let expected = mentions(&annotator, upper);
            assert_eq!(expected.len(), 1, "{upper}");
            for lower in lowered(upper) {
                assert_eq!(mentions(&annotator, &lower), expected, "{lower}");
            }
        }
    }
}

#[test]
fn text_that_is_no_timestamp_gains_no_reading() {
    let english = TimeAnnotator::english();
    // An impossible field, a glued word and an address read as their
    // uppercase forms do: no date-time.
    for upper in [
        "2026-02-30T09:30:00Z",
        "2026-07-14T25:30:00Z",
        "2026-07-14T09:61:00Z",
        "2026-07-14T9",
        "x2026-07-14T09:30:00Z",
        "https://x.test/2026-07-14T09:30:00Z",
    ] {
        let expected = mentions(&english, upper);
        assert!(expected.iter().all(|row| row.2 != TimeKind::DateTime), "{upper}: {expected:?}");
        for lower in lowered(upper) {
            assert_eq!(mentions(&english, &lower), expected, "{lower}");
        }
    }
    for text in ["2026-07-14tomorrow", "2026-07-14today", "the t1 results", "2026-07-14 t09:30"] {
        let found = mentions(&english, text);
        assert!(found.iter().all(|row| row.2 != TimeKind::DateTime), "{text}: {found:?}");
    }
}
