//! What the simple keep-new-lines run may document, through `Run::check`
//! on hand-written goldens that are written out and read back as a file
//! would be: a recorded throw only as the checked in fixture records it,
//! on a text with no plain token before its first CR or LF, and a one-unit
//! span only for a line break without a token after it in the same run of
//! blank space. No JVM output is the oracle.

use turbo_fuzz::differential::read_golden;
use turbo_fuzz::runs::Outcome;
use turbo_fuzz::{Resources, runs};

const RUN: &str = "simple+keep-new-lines";

fn run() -> Box<dyn runs::Run> {
    runs::open("tokenize", RUN, &Resources::new("unused-model-directory")).unwrap()
}

/// A golden of `text` whose tokens are the hand-written `spans`, on the
/// header of the run's crlf golden.
fn hand_golden(text: &str, spans: &[(u32, u32)]) -> turbo_goldens::Golden {
    let data = turbo_goldens::data_dir();
    let mut golden = read_golden(&data.join("tokenize").join(RUN).join("edge").join("crlf.golden")).unwrap();
    let input = &mut golden.header.input;
    input.utf8_len = text.len() as u32;
    input.utf16_len = text.encode_utf16().count() as u32;
    input.sha256 = turbo_goldens::sha256(text.as_bytes()).0;
    golden.header.error = None;
    golden.layers.retain(|l| l.id == "turbo:tokens");
    for (name, v) in [("start", spans.iter().map(|s| s.0).collect()), ("end", spans.iter().map(|s| s.1).collect())] {
        let layer = golden.layers.iter_mut().find(|l| l.id == "turbo:tokens").unwrap();
        let column = layer.columns.iter_mut().find(|c| c.name == name).unwrap();
        column.data = turbo_goldens::format::ColumnData::U32(v);
    }
    golden
}

/// The run's outcome on `golden`, written out and read back.
fn round_tripped(text: &str, golden: &turbo_goldens::Golden) -> Outcome {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let file = std::env::temp_dir().join(format!("turbo-fuzz-waivers-{}-{n}.golden", std::process::id()));
    std::fs::write(&file, golden.to_text().unwrap()).unwrap();
    let read = read_golden(&file).unwrap_or_else(|e| panic!("the golden does not read: {e}"));
    std::fs::remove_file(&file).unwrap();
    run().check(text, &read).outcome
}

#[test]
fn a_recorded_throw_is_documented_only_as_the_checked_in_fixture_records_it() {
    let (iae, msg) = ("java.lang.IllegalArgumentException", "start index must be zero or greater: -1");
    for (text, class, message, documented) in [
        ("\nab", iae, msg, true),
        ("  \t\n  \r\n ", iae, msg, true),
        ("\u{2028}\n", iae, msg, true),
        ("ab cd", iae, msg, false),
        ("a\nb", iae, msg, false),
        (" a\r\n", iae, msg, false),
        ("a\u{2028}b", iae, msg, false),
        ("\u{85}ab\u{2029}", iae, msg, false),
        ("\nab", "example.OtherIllegalArgumentException", msg, false),
        ("\nab", iae, "boom", false),
        ("\nab", "java.lang.NullPointerException", msg, false),
    ] {
        let mut golden = hand_golden(text, &[]);
        golden.header.error = Some(turbo_goldens::format::JvmError { class: class.into(), message: message.into() });
        golden.layers.clear();
        let out = round_tripped(text, &golden);
        assert_eq!(matches!(out, Outcome::Documented(_)), documented, "{text:?} {class} {message}: {out}");
    }
}

#[test]
fn a_one_unit_span_stands_only_for_a_line_break_in_its_own_run_of_blank_space() {
    // A line feed without a token, then a word, then a one-unit span on a
    // space: one of each overall, on opposite sides of "b".
    let text = "a\nb c";
    let out = round_tripped(text, &hand_golden(text, &[(0, 1), (2, 3), (3, 4), (4, 5)]));
    assert!(matches!(&out, Outcome::Divergence(w) if w.contains("[(3, 4)], more than the line breaks")), "{out}");
    // A one-unit span after the line feed it would stand for, in the same
    // run: the span cannot be the break's, which comes before it.
    let text = "a\n b";
    let out = round_tripped(text, &hand_golden(text, &[(0, 1), (2, 3), (3, 4)]));
    assert!(matches!(&out, Outcome::Divergence(w) if w.contains("[(2, 3)], more than the line breaks")), "{out}");
    // The same spans in one run of blank space are documented.
    let text = "a \nb";
    let out = round_tripped(text, &hand_golden(text, &[(0, 1), (1, 2), (3, 4)]));
    assert!(matches!(&out, Outcome::Documented(w) if w.contains("[(2, 3)]") && w.contains("[(1, 2)]")), "{out}");
    // One break without a token in each of two runs, a one-unit span in
    // the first run only twice over: the second is not paired.
    let text = "a  \nb\nc";
    let out = round_tripped(text, &hand_golden(text, &[(0, 1), (1, 2), (2, 3), (4, 5), (6, 7)]));
    assert!(matches!(&out, Outcome::Divergence(w) if w.contains("more than the line breaks")), "{out}");
}

#[test]
fn a_one_unit_span_stands_only_for_a_missing_cr_or_lf() {
    // U+2028 without a token is documented on its own. The golden holds
    // UTF-8 bytes; the notes name UTF-16 units.
    let text = "a \u{2028}\nb";
    let out = round_tripped(text, &hand_golden(text, &[(0, 1), (5, 6), (6, 7)]));
    assert!(matches!(&out, Outcome::Documented(w) if w.contains("[(2, 3)]")), "{out}");
    // It cannot stand for a one-unit span on the space before it.
    let out = round_tripped(text, &hand_golden(text, &[(0, 1), (1, 2), (5, 6), (6, 7)]));
    assert!(matches!(&out, Outcome::Divergence(w) if w.contains("[(1, 2)], more than the line breaks")), "{out}");
    // The same span with the LF missing instead is documented.
    let out = round_tripped(text, &hand_golden(text, &[(0, 1), (1, 2), (2, 5), (6, 7)]));
    assert!(matches!(&out, Outcome::Documented(w) if w.contains("[(3, 4)]") && w.contains("[(1, 2)]")), "{out}");
}

#[test]
fn each_missing_cr_or_lf_requires_its_own_earlier_span() {
    for text in ["a\nb", "a\rb"] {
        let out = round_tripped(text, &hand_golden(text, &[(0, 1), (2, 3)]));
        assert!(matches!(&out, Outcome::Divergence(w) if w.contains("without an earlier replacement")), "{out}");
    }

    for (text, spans) in [("a \nb", [(0, 1), (1, 2), (3, 4)]), ("a\u{2028}\nb", [(0, 1), (1, 4), (5, 6)])] {
        let out = round_tripped(text, &hand_golden(text, &spans));
        assert!(matches!(out, Outcome::Documented(_)), "{out}");
    }
    let text = "a\u{2028}\n\nb";
    let out = round_tripped(text, &hand_golden(text, &[(0, 1), (1, 4), (6, 7)]));
    assert!(matches!(&out, Outcome::Divergence(w) if w.contains("without an earlier replacement")), "{out}");

    let text = "a\u{2028}b";
    assert!(matches!(round_tripped(text, &hand_golden(text, &[(0, 1), (4, 5)])), Outcome::Documented(_)));
}
