use turbo_fuzz::Resources;
use turbo_fuzz::runs::{self, Outcome};
use turbo_goldens::format::{Column, ColumnData, GoldenAnchor, GoldenLayer};

#[test]
fn a_cut_token_golden_must_match_the_source_digest() {
    let path = turbo_goldens::data_dir().join("tokenize/simple/edge/emoji-single.golden");
    let mut golden = turbo_fuzz::differential::read_golden(&path).unwrap();
    let text = "\u{1f600}";
    golden.header.input.utf8_len = 4;
    golden.header.input.utf16_len = 2;
    golden.header.input.sha256 = turbo_goldens::sha256(text.as_bytes()).0;

    let column = |name: &str, values| Column { name: name.into(), data: ColumnData::U32(values) };
    golden.layers = vec![
        GoldenLayer {
            id: "turbo:tokens".into(),
            anchor: GoldenAnchor::Text,
            columns: vec![column("start", vec![0, 0]), column("end", vec![4, 4])],
        },
        GoldenLayer {
            id: "turbo:utf16<turbo:tokens>".into(),
            anchor: GoldenAnchor::Aligned("turbo:tokens".into()),
            columns: vec![column("start16", vec![0, 1]), column("end16", vec![1, 2]), column("cut", vec![1, 1])],
        },
    ];
    let run = runs::open("tokenize", "simple", &Resources::new("unused-model-directory")).unwrap();
    assert_eq!(run.check(text, &golden).outcome, Outcome::Match);

    golden.header.input.sha256[0] ^= 1;
    let outcome = run.check(text, &golden).outcome;
    assert!(matches!(&outcome, Outcome::Divergence(why) if why.contains("SHA-256")), "{outcome}");

    golden.header.input.sha256[0] ^= 1;
    golden.header.input.utf16_len = 99;
    let outcome = run.check(text, &golden).outcome;
    assert!(matches!(&outcome, Outcome::Divergence(_)), "{outcome}");

    golden.header.input.utf16_len = 2;
    let outcome = run.check("abcd", &golden).outcome;
    assert!(matches!(&outcome, Outcome::Divergence(_)), "{outcome}");
}

#[test]
fn a_cut_token_golden_must_match_the_source_digest_with_keep_new_lines() {
    let path = turbo_goldens::data_dir().join("tokenize/simple+keep-new-lines/edge/emoji-single.golden");
    let mut golden = turbo_fuzz::differential::read_golden(&path).unwrap();
    let text = golden.input_text(turbo_goldens::data_dir()).unwrap();
    let run = runs::open("tokenize", "simple+keep-new-lines", &Resources::new("unused-model-directory")).unwrap();
    assert_eq!(run.check(&text, &golden).outcome, Outcome::Match);

    golden.header.input.sha256[0] ^= 1;
    let outcome = run.check(&text, &golden).outcome;
    assert!(matches!(&outcome, Outcome::Divergence(_)), "{outcome}");

    golden.header.input.sha256[0] ^= 1;
    golden.header.input.utf16_len = 99;
    let outcome = run.check(&text, &golden).outcome;
    assert!(matches!(&outcome, Outcome::Divergence(_)), "{outcome}");

    golden.header.input.utf16_len = 2;
    let outcome = run.check("abcd", &golden).outcome;
    assert!(matches!(&outcome, Outcome::Divergence(_)), "{outcome}");
}
