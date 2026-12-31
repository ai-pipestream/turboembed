//! A clock with no date may write its UTC mark as `z` and its leading
//! mark as `t`: `09:30:00z` is the time `09:30:00Z` is, over the same
//! bytes, with the same TIMEX. A word that ends in `z` or starts with
//! `t` is no clock.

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

/// `upper` with the leading mark and the UTC mark of every clock in
/// lowercase, each alone and both together.
fn lowered(upper: &str) -> Vec<String> {
    let b = upper.as_bytes();
    let clock_t = |i: usize| b[i] == b'T' && b.get(i + 1).is_some_and(u8::is_ascii_digit);
    let clock_z = |i: usize| b[i] == b'Z' && i > 0 && b[i - 1].is_ascii_digit();
    let with = |t: bool, z: bool| -> String {
        let bytes = (0..b.len()).map(|i| match b[i] {
            b'T' if t && clock_t(i) => b't',
            b'Z' if z && clock_z(i) => b'z',
            c => c,
        });
        String::from_utf8(bytes.collect()).unwrap()
    };
    let mut out = vec![with(true, true), with(true, false), with(false, true)];
    out.retain(|s| s != upper);
    out.dedup();
    out
}

const CLOCKS: &[&str] = &[
    "09:30:00Z",
    "09:30Z",
    "00:00Z",
    "23:59:59Z",
    "T09:30:00Z",
    "T09:30Z",
    "T09:30-0500",
    "T07:30+02:00",
    "at 09:30Z",
    "meet at 09:30Z tomorrow",
    "the 09:30Z train",
    "the job ran at 09:30:00Z and stopped",
    "(09:30Z)",
    "09:30Z.",
    "09:30Z, 10:30Z",
    "15:00Z,16:00Z",
    "15:00+02:00,16:00Z",
    "before 09:30Z",
    "after 09:30:00Z",
    ">=09:30Z",
    "<= 09:30Z",
    "from 09:30Z to 10:30Z",
    "09:30Z-10:30Z",
    "on july 4 at 09:30Z",
    "née 09:30Z",
    "09:30Z\n10:30Z",
];

#[test]
fn a_lowercase_utc_mark_and_leading_mark_read_as_the_uppercase_ones() {
    let english = TimeAnnotator::english();
    for upper in CLOCKS {
        let expected = mentions(&english, upper);
        assert!(
            expected.iter().any(|row| matches!(row.2, TimeKind::Time | TimeKind::TimeRange) && row.6.contains('T')),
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
fn the_clock_and_its_bytes_are_exact() {
    let english = TimeAnnotator::english();
    let clock = 9 * 3600 + 30 * 60;
    assert_eq!(
        mentions(&english, "09:30:00z"),
        [(0, 9, TimeKind::Time, Relation::None, Some(clock), None, "T09:30:00Z".to_owned())]
    );
    assert_eq!(
        mentions(&english, "at 09:30z"),
        [(3, 9, TimeKind::Time, Relation::None, Some(clock), None, "T09:30Z".to_owned())]
    );
    assert_eq!(
        mentions(&english, "t09:30:00z"),
        [(0, 10, TimeKind::Time, Relation::None, Some(clock), None, "T09:30:00Z".to_owned())]
    );
    assert_eq!(
        mentions(&english, "t09:30-0500"),
        [(0, 11, TimeKind::Time, Relation::None, Some(clock), None, "T09:30-05:00".to_owned())]
    );
    assert_eq!(
        mentions(&english, "née 09:30z, 10:30z"),
        [
            (5, 11, TimeKind::Time, Relation::None, Some(clock), None, "T09:30Z".to_owned()),
            (13, 19, TimeKind::Time, Relation::None, Some(clock + 3600), None, "T10:30Z".to_owned()),
        ]
    );
}

#[test]
fn spanish_and_dutch_read_the_lowercase_clock_too() {
    for annotator in [TimeAnnotator::spanish(), TimeAnnotator::dutch()] {
        for upper in ["09:30:00Z", "09:30Z", "T09:30:00Z", "T09:30+02:00"] {
            let expected = mentions(&annotator, upper);
            assert_eq!(expected.len(), 1, "{upper}");
            for lower in lowered(upper) {
                assert_eq!(mentions(&annotator, &lower), expected, "{lower}");
            }
        }
    }
}

#[test]
fn a_word_beside_the_clock_gains_no_mark() {
    let english = TimeAnnotator::english();
    // A glued word, a doubled mark and a mark after a space read as
    // their uppercase forms do: no zone, no leading mark.
    for upper in [
        "09:30Zebra",
        "09:30ZZ",
        "12:00 Z",
        "aT09:30Z",
        "x 5T09:30Z",
        "TT09:30Z",
        "25:30Z",
        "09:61Z",
        "9:30Z",
        "2026-07-14 09:30Z",
        "2026-07-14 T09:30Z",
        "https://x.test/09:30Z",
    ] {
        let expected = mentions(&english, upper);
        assert!(expected.iter().all(|row| !row.6.ends_with('Z')), "{upper}: {expected:?}");
        for lower in lowered(upper) {
            assert_eq!(mentions(&english, &lower), expected, "{lower}");
        }
    }
    for text in ["jazz 09:30", "quartz 12:00 zulu", "set09:30z", "at09:30z", "part09:30z", "t09:30", "the t1 results"] {
        let found = mentions(&english, text);
        assert!(found.iter().all(|row| !row.6.ends_with('Z')), "{text}: {found:?}");
    }
    assert_eq!(mentions(&english, "t09:30"), []);
}
