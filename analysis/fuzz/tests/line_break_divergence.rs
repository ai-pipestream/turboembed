//! The keep-new-lines tokenizers keep every line break (LF, VT, FF, CR,
//! NEL, LS, PS); the checked in JVM goldens were made by an OpenNLP that
//! keeps only CR and LF. On the `edge/line-separators` input, which holds
//! the other breaks, the differential must report that intended
//! divergence as documented, not as a divergence to look into, for both
//! the whitespace and the simple tokenizer. A text whose only breaks
//! are CR and LF still compares exactly.

use turbo_fuzz::differential::read_golden;
use turbo_fuzz::runs::Outcome;
use turbo_fuzz::{Resources, runs};
use turbo_tokenize::{TokenizerOptions, simple_spans, whitespace_spans};

fn check(run_name: &str, id: &str) -> Outcome {
    let data = turbo_goldens::data_dir();
    let golden = read_golden(&data.join("tokenize").join(run_name).join("edge").join(format!("{id}.golden")))
        .unwrap_or_else(|e| panic!("{run_name}/{id}: {e}"));
    let text = golden.input_text(&data).unwrap_or_else(|e| panic!("{run_name}/{id}: {e}"));
    let run = runs::open("tokenize", run_name, &Resources::new("unused-model-directory"))
        .unwrap_or_else(|e| panic!("{run_name}: {e}"));
    run.check(&text, &golden).outcome
}

#[test]
fn all_seven_line_breaks_have_literal_spans() {
    let text = "a\rb\nc\u{b}d\u{c}e\u{85}f\u{2028}g\u{2029}h";
    let expected = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 8),
        (8, 9),
        (9, 11),
        (11, 12),
        (12, 15),
        (15, 16),
        (16, 19),
        (19, 20),
    ];
    for run in [simple_spans, whitespace_spans] {
        let mut spans = Vec::new();
        run(text, TokenizerOptions { keep_newlines: true }, &mut spans);
        let got: Vec<(u32, u32)> = spans.iter().map(|s| (s.start, s.end)).collect();
        assert_eq!(got, expected);
    }
}

#[test]
fn whitespace_keep_new_lines_reports_the_line_break_set_as_documented() {
    let out = check("whitespace+keep-new-lines", "line-separators");
    let Outcome::Documented(what) = &out else {
        panic!("whitespace+keep-new-lines on line-separators: {out}");
    };
    assert!(what.contains("only CR and LF"), "{what}");
}

#[test]
fn simple_keep_new_lines_reports_the_line_break_set_as_documented() {
    let out = check("simple+keep-new-lines", "line-separators");
    let Outcome::Documented(what) = &out else {
        panic!("simple+keep-new-lines on line-separators: {out}");
    };
    assert!(what.contains("has no token for the line breaks at"), "{what}");
}

#[test]
fn keep_new_lines_still_matches_on_cr_and_lf_only() {
    // Hand-written spans, not the JVM's: each word, and CR and LF each as
    // a token of its own.
    for run_name in ["whitespace+keep-new-lines", "simple+keep-new-lines"] {
        let run = runs::open("tokenize", run_name, &Resources::new("unused-model-directory")).unwrap();
        for (text, spans) in [("a\r\nb", &[(0, 1), (1, 2), (2, 3), (3, 4)][..]), ("a\rb", &[(0, 1), (1, 2), (2, 3)])] {
            let golden = hand_golden(run_name, text, spans);
            assert_eq!(run.check(text, &golden).outcome, Outcome::Match, "{run_name} {text:?}");
        }
    }
}

#[test]
fn no_checked_in_keep_new_lines_golden_is_a_divergence() {
    let data = turbo_goldens::data_dir();
    for run_name in ["whitespace+keep-new-lines", "simple+keep-new-lines"] {
        let dir = data.join("tokenize").join(run_name).join("edge");
        let mut ids: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|x| x == "golden"))
            .map(|p| p.file_stem().unwrap().to_string_lossy().into_owned())
            .collect();
        ids.sort();
        assert_eq!(ids.len(), 34, "{run_name}");
        for id in ids {
            let out = check(run_name, &id);
            assert!(!matches!(out, Outcome::Divergence(_)), "{run_name}/{id}: {out}");
        }
    }
}

/// The run and the golden of `id`, for tampering.
fn open(run_name: &str, id: &str) -> (Box<dyn runs::Run>, turbo_goldens::Golden, String) {
    let data = turbo_goldens::data_dir();
    let golden = read_golden(&data.join("tokenize").join(run_name).join("edge").join(format!("{id}.golden"))).unwrap();
    let text = golden.input_text(&data).unwrap();
    let run = runs::open("tokenize", run_name, &Resources::new("unused-model-directory")).unwrap();
    (run, golden, text)
}

#[test]
fn a_golden_of_another_text_is_not_documented_as_the_line_break_set() {
    for id in ["line-separators", "lone-cr"] {
        let (run, mut golden, text) = open("whitespace+keep-new-lines", id);
        golden.header.input.sha256[0] ^= 1;
        let out = run.check(&text, &golden).outcome;
        assert!(matches!(out, Outcome::Divergence(_)), "{id}: {out}");
    }
}

#[test]
fn a_golden_without_tokens_stays_a_divergence() {
    let (run, mut golden, text) = open("whitespace+keep-new-lines", "line-separators");
    golden.layers.retain(|l| l.id != "turbo:tokens");
    let out = run.check(&text, &golden).outcome;
    assert!(matches!(out, Outcome::Divergence(_)), "{out}");
}

#[test]
fn the_simple_note_on_cr_and_lf_only_does_not_name_the_break_set() {
    let data = turbo_goldens::data_dir();
    let dir = data.join("tokenize").join("simple+keep-new-lines").join("edge");
    let mut seen = 0;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|x| x != "golden") {
            continue;
        }
        let id = path.file_stem().unwrap().to_string_lossy().into_owned();
        let (run, golden, text) = open("simple+keep-new-lines", &id);
        if text.chars().any(|c| matches!(c, '\u{B}' | '\u{C}' | '\u{85}' | '\u{2028}' | '\u{2029}')) {
            continue;
        }
        if let Outcome::Documented(what) = run.check(&text, &golden).outcome {
            assert!(!what.contains("only CR and LF"), "{id}: {what}");
            seen += 1;
        }
    }
    assert!(seen > 0, "no CR/LF-only simple+keep-new-lines golden is documented");
}

#[test]
fn the_simple_run_refuses_a_golden_of_another_text_or_without_tokens() {
    for id in ["line-separators", "crlf", "leading-trailing", "whitespace-only"] {
        let (run, mut golden, text) = open("simple+keep-new-lines", id);
        golden.header.input.sha256[0] ^= 1;
        let out = run.check(&text, &golden).outcome;
        assert!(matches!(out, Outcome::Divergence(_)), "{id}: {out}");
    }
    let (run, mut golden, text) = open("simple+keep-new-lines", "line-separators");
    golden.layers.retain(|l| l.id != "turbo:tokens");
    let out = run.check(&text, &golden).outcome;
    assert!(matches!(out, Outcome::Divergence(_)), "{out}");
}

/// `golden` with a `turbo:utf16<turbo:tokens>` layer that holds its UTF-16
/// spans as they are.
fn add_sidecar(golden: &mut turbo_goldens::Golden, text: &str) {
    use turbo_goldens::format::{Column, ColumnData, GoldenAnchor, GoldenLayer};
    let spans = turbo_goldens::expect::jvm_token_spans(golden, text).unwrap();
    let col = |name: &str, v: Vec<u32>| Column { name: name.into(), data: ColumnData::U32(v) };
    golden.layers.push(GoldenLayer {
        id: "turbo:utf16<turbo:tokens>".into(),
        anchor: GoldenAnchor::Aligned("turbo:tokens".into()),
        columns: vec![
            col("start16", spans.iter().map(|s| s.utf16.0).collect()),
            col("end16", spans.iter().map(|s| s.utf16.1).collect()),
            col("cut", spans.iter().map(|s| u32::from(s.cut)).collect()),
        ],
    });
}

/// The u32 column `column` of layer `layer`, to tamper.
fn column<'g>(golden: &'g mut turbo_goldens::Golden, layer: &str, column: &str) -> &'g mut Vec<u32> {
    let l = golden.layers.iter_mut().find(|l| l.id == layer).unwrap();
    let c = l.columns.iter_mut().find(|c| c.name == column).unwrap();
    let turbo_goldens::format::ColumnData::U32(v) = &mut c.data else { panic!("{column} is not u32") };
    v
}

/// `golden` with a sidecar that keeps its UTF-16 spans, then its first
/// UTF-8 token end moved back one byte: the two units of that token disagree.
fn with_disagreeing_units(golden: &mut turbo_goldens::Golden, text: &str) {
    add_sidecar(golden, text);
    column(golden, "turbo:tokens", "end")[0] -= 1;
}

/// The outcome of `run_name` on golden `id` after `tamper`, the golden
/// written out and read back as a file would be.
fn tampered(run_name: &str, id: &str, tamper: impl FnOnce(&mut turbo_goldens::Golden, &str)) -> Outcome {
    let (run, golden, text) = open(run_name, id);
    round_tripped(run.as_ref(), golden, &text, tamper)
}

/// The outcome of `run` on `golden` after `tamper`, written out and read back.
fn round_tripped(
    run: &dyn runs::Run,
    mut golden: turbo_goldens::Golden,
    text: &str,
    tamper: impl FnOnce(&mut turbo_goldens::Golden, &str),
) -> Outcome {
    tamper(&mut golden, text);
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let file = std::env::temp_dir().join(format!("turbo-fuzz-{}-{n}.golden", std::process::id()));
    std::fs::write(&file, golden.to_text().unwrap()).unwrap();
    let golden = read_golden(&file).unwrap_or_else(|e| panic!("the tampered golden does not read: {e}"));
    std::fs::remove_file(&file).unwrap();
    run.check(text, &golden).outcome
}

#[test]
fn a_golden_whose_utf8_and_utf16_spans_disagree_is_not_documented() {
    for run_name in ["whitespace+keep-new-lines", "simple+keep-new-lines"] {
        let (run, golden, text) = open(run_name, "line-separators");
        assert!(matches!(run.check(&text, &golden).outcome, Outcome::Documented(_)), "{run_name}");
        let mut tampered = golden.clone();
        with_disagreeing_units(&mut tampered, &text);
        let out = run.check(&text, &tampered).outcome;
        assert!(matches!(out, Outcome::Divergence(_)), "{run_name}: {out}");
    }
}

#[test]
fn a_tokens_layer_of_another_shape_is_not_documented() {
    use turbo_goldens::format::GoldenAnchor;
    for (run_name, id) in [
        ("whitespace+keep-new-lines", "line-separators"),
        ("simple+keep-new-lines", "line-separators"),
        ("simple+keep-new-lines", "crlf"),
    ] {
        let (run, mut golden, text) = open(run_name, id);
        golden.layers.iter_mut().find(|l| l.id == "turbo:tokens").unwrap().anchor = GoldenAnchor::Document;
        let out = run.check(&text, &golden).outcome;
        assert!(matches!(out, Outcome::Divergence(_)), "{run_name}/{id}: {out}");
    }
}

#[test]
fn every_token_moved_to_the_first_character_is_not_documented() {
    // UTF-8 spans all moved to (0, 1), with the UTF-16 spans kept as a sidecar.
    for (run_name, id) in [("whitespace+keep-new-lines", "line-separators"), ("simple+keep-new-lines", "crlf")] {
        let (run, mut golden, text) = open(run_name, id);
        with_disagreeing_units(&mut golden, &text);
        let tokens = golden.layers.iter_mut().find(|l| l.id == "turbo:tokens").unwrap();
        for c in tokens.columns.iter_mut() {
            if let turbo_goldens::format::ColumnData::U32(v) = &mut c.data {
                let x = if c.name == "start" { 0 } else { 1 };
                v.iter_mut().for_each(|e| *e = x);
            }
        }
        let out = run.check(&text, &golden).outcome;
        assert!(matches!(out, Outcome::Divergence(_)), "{run_name}/{id}: {out}");
    }
}

const BOTH: [(&str, &str); 4] = [
    ("whitespace+keep-new-lines", "line-separators"),
    ("whitespace+keep-new-lines", "crlf"),
    ("simple+keep-new-lines", "line-separators"),
    ("simple+keep-new-lines", "crlf"),
];

#[test]
fn a_sidecar_as_the_golden_holds_it_keeps_the_outcome() {
    for (run_name, id) in BOTH {
        let (run, golden, text) = open(run_name, id);
        let before = run.check(&text, &golden).outcome;
        let after = tampered(run_name, id, add_sidecar);
        assert_eq!(
            std::mem::discriminant(&after),
            std::mem::discriminant(&before),
            "{run_name}/{id}: {before} then {after}"
        );
    }
}

#[test]
fn a_cut_flag_that_is_not_0_or_1_is_a_divergence() {
    for (run_name, id) in BOTH {
        let out = tampered(run_name, id, |g, t| {
            add_sidecar(g, t);
            column(g, "turbo:utf16<turbo:tokens>", "cut")[0] = 2;
        });
        assert!(matches!(out, Outcome::Divergence(_)), "{run_name}/{id}: {out}");
    }
}

#[test]
fn a_sidecar_of_another_shape_is_a_divergence() {
    use turbo_goldens::format::{Column, ColumnData, GoldenAnchor};
    for (run_name, id) in BOTH {
        // The reader refuses these from a file; an in-memory golden must
        // not get past the run either.
        let (run, mut g, t) = open(run_name, id);
        add_sidecar(&mut g, &t);
        g.layers.last_mut().unwrap().anchor = GoldenAnchor::Document;
        let out = run.check(&t, &g).outcome;
        assert!(matches!(out, Outcome::Divergence(_)), "{run_name}/{id} anchor: {out}");
        let (run, mut g, t) = open(run_name, id);
        add_sidecar(&mut g, &t);
        let n = g.layers.last().unwrap().len();
        let extra = Column { name: "extra".into(), data: ColumnData::U32(vec![0; n]) };
        g.layers.last_mut().unwrap().columns.push(extra);
        let out = run.check(&t, &g).outcome;
        assert!(matches!(out, Outcome::Divergence(_)), "{run_name}/{id} extra column: {out}");
    }
}

#[test]
fn a_sidecar_span_off_its_utf8_span_is_a_divergence_even_where_the_rest_matches() {
    for (run_name, id) in BOTH {
        let out = tampered(run_name, id, |g, t| {
            add_sidecar(g, t);
            column(g, "turbo:utf16<turbo:tokens>", "end16")[0] -= 1;
        });
        assert!(matches!(out, Outcome::Divergence(_)), "{run_name}/{id}: {out}");
    }
}

#[test]
fn a_cut_flag_on_a_span_widened_across_a_whole_character_is_a_divergence() {
    // "First" widened to "First\r" in UTF-8 and flagged as cut.
    for (run_name, id) in BOTH {
        let out = tampered(run_name, id, |g, t| {
            add_sidecar(g, t);
            column(g, "turbo:utf16<turbo:tokens>", "cut")[0] = 1;
            column(g, "turbo:tokens", "end")[0] += 1;
        });
        assert!(matches!(out, Outcome::Divergence(_)), "{run_name}/{id}: {out}");
    }
}

#[test]
fn a_word_moved_in_both_units_is_a_divergence() {
    // No sidecar: the UTF-16 spans follow the UTF-8 ones, and the moved word
    // is off the CR/LF-only model.
    for (run_name, id) in BOTH {
        let out = tampered(run_name, id, |g, _| column(g, "turbo:tokens", "end")[0] -= 1);
        assert!(matches!(out, Outcome::Divergence(_)), "{run_name}/{id}: {out}");
    }
}

#[test]
fn a_half_of_a_character_without_its_other_half_is_a_divergence() {
    // The simple run's emoji-single writes U+1F600 as two cut rows: drop the
    // second, so the first is a half row that is consistent on its own but
    // pairs with nothing.
    let out = tampered("simple+keep-new-lines", "emoji-single", |g, _| {
        for (layer, cols) in
            [("turbo:tokens", ["start", "end"].as_slice()), ("turbo:utf16<turbo:tokens>", &["start16", "end16", "cut"])]
        {
            for c in cols {
                column(g, layer, c).remove(2);
            }
        }
    });
    assert!(matches!(out, Outcome::Divergence(_)), "simple: {out}");
    // The whitespace run on hand-written spans of the same text, token 1
    // U+1F600 whole: a match, until token 1 is made its first half alone,
    // which would otherwise read as a skip.
    let run_name = "whitespace+keep-new-lines";
    let (run, _, text) = open(run_name, "emoji-single");
    let words = [(0, 5), (6, 10), (11, 13), (14, 22), (23, 27), (28, 34), (35, 38), (39, 42), (42, 43)];
    let golden = hand_golden(run_name, &text, &words);
    assert_eq!(run.check(&text, &golden).outcome, Outcome::Match);
    let out = round_tripped(run.as_ref(), golden, &text, |g, t| {
        add_sidecar(g, t);
        column(g, "turbo:utf16<turbo:tokens>", "end16")[1] -= 1;
        column(g, "turbo:utf16<turbo:tokens>", "cut")[1] = 1;
    });
    assert!(matches!(out, Outcome::Divergence(_)), "whitespace: {out}");
}

#[test]
fn a_separator_alone_is_documented_as_a_missing_break() {
    // No CR or LF: the only observed difference is that the fixture has
    // no token for U+2028, reported in UTF-16 units.
    let run_name = "simple+keep-new-lines";
    let run = runs::open("tokenize", run_name, &Resources::new("unused-model-directory")).unwrap();
    let text = "a\u{2028}b";
    let out = run.check(text, &hand_golden(run_name, text, &[(0, 1), (4, 5)])).outcome;
    let Outcome::Documented(what) = &out else { panic!("{out}") };
    assert!(what.contains("has no token for the line breaks at [(1, 2)], in UTF-16 units"), "{what}");
    assert!(!what.contains("one-unit") && !what.contains("simple_newlines_unicode"), "{what}");
    // A separator then a line feed, where the fixture's one-unit span
    // (1, 2) coincides with the port's span for the separator. Span sets
    // cannot tell which line break that span stands for, so two distinct
    // differences can look like one; the note names only what the spans
    // show, the missing span at (2, 3), and nothing it cannot see.
    let text = "a\u{2028}\nb";
    let out = run.check(text, &hand_golden(run_name, text, &[(0, 1), (1, 4), (5, 6)])).outcome;
    let Outcome::Documented(what) = &out else { panic!("{out}") };
    assert!(what.contains("has no token for the line breaks at [(2, 3)], in UTF-16 units"), "{what}");
    assert!(!what.contains("does not have") && !what.contains("one-unit"), "{what}");
    // A word the fixture drops is not waived, a line break nearby or not.
    let out = run.check(text, &hand_golden(run_name, text, &[(0, 1), (1, 4)])).outcome;
    assert!(matches!(out, Outcome::Divergence(_)), "{out}");
}

/// A golden of `text` whose tokens are the hand-written `spans`, on the
/// header of `run_name`'s crlf golden: no JVM output is the oracle.
fn hand_golden(run_name: &str, text: &str, spans: &[(u32, u32)]) -> turbo_goldens::Golden {
    let (_, mut golden, _) = open(run_name, "crlf");
    let input = &mut golden.header.input;
    input.utf8_len = text.len() as u32;
    input.utf16_len = text.encode_utf16().count() as u32;
    input.sha256 = turbo_goldens::sha256(text.as_bytes()).0;
    golden.header.error = None;
    golden.layers.retain(|l| l.id == "turbo:tokens");
    *column(&mut golden, "turbo:tokens", "start") = spans.iter().map(|s| s.0).collect();
    *column(&mut golden, "turbo:tokens", "end") = spans.iter().map(|s| s.1).collect();
    golden
}

#[test]
fn the_plain_runs_still_match_on_line_breaks() {
    // Without keepNewLines both tokenizers drop every line break: hand-written
    // spans of the two words, around CR LF and around LS.
    for run_name in ["whitespace", "simple"] {
        let run = runs::open("tokenize", run_name, &Resources::new("unused-model-directory")).unwrap();
        for (text, spans) in [("a\r\nb", [(0, 1), (3, 4)]), ("a\u{2028}b", [(0, 1), (4, 5)])] {
            let golden = hand_golden(run_name, text, &spans);
            assert_eq!(run.check(text, &golden).outcome, Outcome::Match, "{run_name} {text:?}");
        }
    }
}

#[test]
fn a_whitespace_golden_that_records_a_jvm_throw_stays_a_divergence() {
    let thrown = || {
        Some(turbo_goldens::format::JvmError {
            class: "java.lang.IllegalArgumentException".into(),
            message: "boom".into(),
        })
    };
    let (run, mut golden, text) = open("whitespace+keep-new-lines", "line-separators");
    golden.header.error = thrown();
    let out = run.check(&text, &golden).outcome;
    assert!(matches!(&out, Outcome::Divergence(w) if w.contains("threw")), "tokens kept: {out}");
    golden.layers.clear();
    let out = run.check(&text, &golden).outcome;
    assert!(matches!(&out, Outcome::Divergence(w) if w.contains("threw")), "no layers: {out}");
}

#[test]
fn a_simple_golden_that_records_a_throw_is_documented_only_for_a_line_break() {
    let thrown = |class: &str| turbo_goldens::format::JvmError { class: class.into(), message: "boom".into() };
    let run_name = "simple+keep-new-lines";
    let run = runs::open("tokenize", run_name, &Resources::new("unused-model-directory")).unwrap();
    for (text, class, documented) in [
        ("\nab", "java.lang.IllegalArgumentException", true),
        ("ab cd", "java.lang.IllegalArgumentException", false),
        ("\nab", "java.lang.NullPointerException", false),
    ] {
        let mut golden = hand_golden(run_name, text, &[]);
        golden.header.error = Some(thrown(class));
        let out = run.check(text, &golden).outcome;
        assert_eq!(matches!(out, Outcome::Documented(_)), documented, "{text:?} {class}: {out}");
    }
}

#[test]
fn a_golden_whose_utf16_length_is_not_the_texts_is_a_divergence() {
    // The differential reads the source itself, so the UTF-16 length the
    // golden declares is checked by the run, written out and read back.
    for (run_name, id) in [
        ("whitespace+keep-new-lines", "line-separators"),
        ("simple+keep-new-lines", "line-separators"),
        ("simple+keep-new-lines", "leading-trailing"),
        // Records the JVM's throw, so it takes the recorded-error path.
        ("simple+keep-new-lines", "whitespace-only"),
    ] {
        // One more and one fewer: a check for only one direction stays red.
        for delta in [-1i32, 1] {
            let out = tampered(run_name, id, |g, _| {
                g.header.input.utf16_len = g.header.input.utf16_len.saturating_add_signed(delta)
            });
            let what = format!("{run_name}/{id} by {delta}: {out}");
            assert!(matches!(&out, Outcome::Divergence(w) if w.contains("UTF-16 length")), "{what}");
        }
    }
}

#[test]
fn a_documented_match_on_many_tokens_stays_linear() {
    // The simple note's span differences must not be quadratic either:
    // 100,000 words each followed by a line separator the JVM gives no
    // token, checked against a hand-written golden of the words only.
    let n = 100_000;
    let text = "a\u{2028}".repeat(n);
    let spans: Vec<(u32, u32)> = (0..n as u32).map(|i| (4 * i, 4 * i + 1)).collect();
    let run_name = "simple+keep-new-lines";
    let run = runs::open("tokenize", run_name, &Resources::new("unused-model-directory")).unwrap();
    let golden = hand_golden(run_name, &text, &spans);
    let start = std::time::Instant::now();
    let out = run.check(&text, &golden).outcome;
    assert!(matches!(out, Outcome::Documented(_)), "{out}");
    let took = start.elapsed();
    assert!(took < std::time::Duration::from_secs(30), "{n} tokens took {took:?}");
}

#[test]
fn an_exact_match_on_many_tokens_stays_linear() {
    // 100,000 hand-written words: checking every span against both units
    // walked the text once per span before, minutes in a debug build; one
    // offset table per text takes well under the bound.
    let n = 100_000;
    let text = "a ".repeat(n);
    let spans: Vec<(u32, u32)> = (0..n as u32).map(|i| (2 * i, 2 * i + 1)).collect();
    let run_name = "whitespace+keep-new-lines";
    let run = runs::open("tokenize", run_name, &Resources::new("unused-model-directory")).unwrap();
    let golden = hand_golden(run_name, &text, &spans);
    let start = std::time::Instant::now();
    assert_eq!(run.check(&text, &golden).outcome, Outcome::Match);
    let took = start.elapsed();
    assert!(took < std::time::Duration::from_secs(30), "{n} tokens took {took:?}");
}
