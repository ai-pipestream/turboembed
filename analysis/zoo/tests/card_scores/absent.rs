//! Text that says something is absent, planned or only aimed at earns
//! nothing, in prose and in tables, and a caveat counts however it is
//! written.

use turbo_zoo::{HfCardOptions, SCORE_MAX, ScorePartId, render_hugging_face_card, upsert_score_section};

use super::forgery::bare;

/// The points `card` earns by part, after checking that writing its score
/// into it changes neither the points nor, the second time, a byte.
fn earned(card: &str) -> [u8; 5] {
    let art = bare();
    let show = art.card_quality_score_with_card(card);
    let (_, written) = upsert_score_section(&art, card);
    let again = art.card_quality_score_with_card(&written);
    assert_eq!(again.parts, show.parts, "the written card scores otherwise:\n{written}");
    assert_eq!(upsert_score_section(&art, &written).1, written, "not idempotent:\n{card}");
    ScorePartId::ALL.map(|id| show.get(id).earned)
}

/// The points for metrics, receipts, hardware and revision notes.
fn evidence(card: &str) -> [u8; 4] {
    let [metrics, _, receipts, hardware, revisions] = earned(card);
    [metrics, receipts, hardware, revisions]
}

const NOTHING: [u8; 4] = [0; 4];

#[test]
fn text_about_something_absent_scores_nothing() {
    for text in [
        "Target: under 5 ms on CPU (planned, not yet run).",
        "The gate.json file is not shipped; commit deadbeef12 removed it.",
        "p50 5 ms on CPU. This is not yet run.",
        "p50 5 ms on CPU, but we have not measured it.",
        "We will benchmark it on CUDA at 5 ms.",
        "CPU latency is estimated at 5 ms.",
        "Our goal on CPU is 5 ms.",
        "p50 5 ms on CPU (**un**measured)",
        "It should run in 5 ms on CPU.",
        "The p50 on CPU and on an RTX 4080 is in the paper.",
        "On CPU, read docs/setup.md for the 4 options.",
        "benchmarks/records/bge.json was removed.",
        "CoNLL-2003 span_f1 0.91 is withdrawn.",
        "CoNLL-2003 span_f1 0.91 is our goal.",
        "~~p50 5 ms on CPU~~",
        "There is no gate.json at commit deadbeef12.",
        "gate.json is no longer at commit deadbeef12.",
        "There is no evaluation receipt: gate.json at deadbeef12 is pending.",
        "commit deadbeef12 deleted gate.json",
        "CoNLL-2003 span_f1 0.91 is planned.",
        "CoNLL-2003 span_f1 0.91 has not been measured.",
        "CoNLL-2003 target span_f1 0.91",
        "- p50 5 ms on CPU, a number that is\n  not yet measured",
        "> p50 5 ms on CPU, a number that is\n> not yet measured",
        "p50 5 ms on CPU, a number\nthat is not yet measured",
        "## Planned hardware\n\np50 5 ms on CPU\n\n### CUDA\n\n1200 rows/s on CUDA",
        "## Roadmap\n\n- CoNLL-2003 span_f1 0.91\n- gate.json at commit deadbeef12",
    ] {
        assert_eq!(evidence(&format!("# My Model\n\n{text}\n")), NOTHING, "{text}");
    }
}

#[test]
fn a_revision_note_that_names_no_revision_is_none() {
    for note in [
        "- This release has no changes to record.",
        "- We never cut a new version of this model.",
        "- No new revision was made on 2026-05-01.",
        "- Version 2.1.0 is planned.",
        "- 2026-05-01: no changes.",
        "- None since 2026-05-01.",
        "- Retrained on more data.",
        "- 2026-05-01",
        "- TBD",
    ] {
        assert_eq!(evidence(&format!("# My Model\n\n## Revision Notes\n\n{note}\n")), NOTHING, "{note}");
    }
    for note in [
        "- 2026-05-01: retrained on more data.",
        "- Version 2.1.0 reads longer texts.",
        "- v2 reads longer texts.",
        "- Commit deadbeef12 pins the tokenizer.",
        "| Revision | Reason |\n| --- | --- |\n| v2.1.0 | reads longer texts |",
    ] {
        assert_eq!(evidence(&format!("# My Model\n\n## Revision Notes\n\n{note}\n")), [0, 0, 0, 10], "{note}");
    }
}

#[test]
fn text_beside_something_absent_still_scores() {
    for (text, want) in [
        ("p50 1.8 ms on CPU, not counting tokenization.", [0, 0, 20, 0]),
        ("1200 rows/s on CUDA with no loss of accuracy.", [0, 0, 20, 0]),
        ("CoNLL-2003 span_f1 0.91; not tested on other sets.", [25, 0, 0, 0]),
        ("p50 1.8 ms on CPU. It was not run on Metal.", [0, 0, 20, 0]),
        ("p50 1.8 ms on CPU; the target is 1 ms on CPU.", [0, 0, 20, 0]),
        ("The CPU target runs at 5 ms.", [0, 0, 20, 0]),
        ("gate.json is at commit deadbeef12; card.json is not shipped.", [0, 20, 0, 0]),
        ("benchmarks/records/bge.json holds the runs.", [0, 0, 20, 0]),
        ("CoNLL-2003 span_f1 0.91. It was not run on Metal.", [25, 0, 0, 0]),
        ("## Roadmap\n\np50 1 ms on CPU\n\n## Speed\n\np50 5 ms on CPU", [0, 0, 20, 0]),
        ("Measured on CPU over the whole test set,\nwith a p50 of 5 ms", [0, 0, 20, 0]),
    ] {
        assert_eq!(evidence(&format!("# My Model\n\n{text}\n")), want, "{text}");
    }
}

/// The first heading of a card is the model's name, whatever it says.
#[test]
fn a_title_sets_nothing_aside() {
    for title in ["Planned Economy Topics", "Hardware not included", "Roadmap"] {
        assert_eq!(evidence(&format!("# {title}\n\np50 5 ms on CPU\n")), [0, 0, 20, 0], "{title}");
    }
    assert_eq!(evidence("# M\n\n# Roadmap\n\np50 5 ms on CPU\n"), NOTHING);
}

#[test]
fn a_table_row_about_something_absent_scores_nothing() {
    let hardware = |row: &str| format!("# M\n\n## Speed\n\n| Device | p50 | Status |\n| --- | --- | --- |\n{row}\n");
    assert_eq!(evidence(&hardware("| CPU | 5 ms | run 2026-05-01 |")), [0, 0, 20, 0]);
    assert_eq!(evidence(&hardware("| CPU | 5 ms | |")), [0, 0, 20, 0]);
    for row in ["| CPU | 5 ms | planned |", "| CPU | 5 ms | not yet run |", "| CPU | TBD | |"] {
        assert_eq!(evidence(&hardware(row)), NOTHING, "{row}");
    }
    let columns = |head: &str| format!("# M\n\n| Device | {head} | p50 |\n| --- | --- | --- |\n| CPU | 5 ms | TBD |\n");
    assert_eq!(evidence(&columns("Mean")), [0, 0, 20, 0]);
    for head in ["Target p50", "Planned", "Estimated"] {
        assert_eq!(evidence(&columns(head)), NOTHING, "{head}");
    }

    let metrics =
        |row: &str| format!("# M\n\n| Dataset | Metric | Score | Status |\n| --- | --- | --- | --- |\n{row}\n");
    assert_eq!(evidence(&metrics("| CoNLL-2003 | span_f1 | 0.91 | |")), [25, 0, 0, 0]);
    assert_eq!(evidence(&metrics("| CoNLL-2003 | span_f1 | 0.91 | planned |")), NOTHING);

    let receipts = |row: &str| format!("# M\n\n| Receipt | Pinned at |\n| --- | --- |\n{row}\n");
    assert_eq!(evidence(&receipts("| gate.json | commit deadbeef12 |")), [0, 20, 0, 0]);
    assert_eq!(evidence(&receipts("| gate.json | commit deadbeef12 (not shipped) |")), NOTHING);
    assert_eq!(evidence(&receipts("| gate.json | removed in commit deadbeef12 |")), NOTHING);
}

/// The digest of another file pins no receipt.
#[test]
fn a_receipt_is_pinned_by_its_own_digest() {
    let points = |text: &str| evidence(&format!("# M\n\n{text}\n"))[1];
    let pinned = points("[gate](https://example.org/gate.json) (sha256 `deadbeef12`)");
    assert_eq!(pinned, 20);
    let linked = points("[gate](https://example.org/gate.json)");
    assert!(linked < pinned, "{linked}");
    for text in [
        "Receipt: https://example.org/gate.json and model.safetensors (sha256 deadbeef12)",
        "model.safetensors (sha256 deadbeef12), receipt https://example.org/gate.json",
        "Receipt: https://example.org/gate.json\n\nWeights: commit deadbeef12",
    ] {
        assert_eq!(points(text), linked, "{text}");
    }
}

/// Emphasis, comments, tags, links and character references change how a
/// caveat looks, not what it says.
#[test]
fn a_caveat_counts_however_it_is_written() {
    let data = "# My Model\n\n## Training Data\n\n- FineWeb-Edu under ODC-BY-1.0";
    let licence = |card: &str| earned(card)[1];
    assert_eq!(licence(&format!("{data}\n")), 25);
    for caveat in [
        "upstream card does not enumerate its corpora",
        "upstream card does **not** enumerate its corpora",
        "upstream card does *not* enumerate its corpora",
        "upstream card does <!-- x --> not <!-- x --> enumerate its corpora",
        "upstream card does <em>not</em> enumerate its corpora",
        "upstream card does&nbsp;not enumerate its corpora",
        "upstream card [does not](https://example.org) enumerate its corpora",
        "source is _unconfirmed_",
        "source is `unconfirmed`",
        "__source__ is unconfirmed",
        "the card states *no* source",
    ] {
        assert_eq!(licence(&format!("{data}; {caveat}.\n")), 18, "{caveat}");
    }
    for scalar in [
        r#""source is unconfirmed""#,
        r#""source\x20is unconfirmed""#,
        r#""source\u0020is unconfirmed""#,
        r#""source\U00000020is unconfirmed""#,
        r#""source\tis\_unconfirmed""#,
        r#""source is **unconfirmed**""#,
        "source is _unconfirmed_",
    ] {
        let card = format!("---\nlicense: mit\nnote: {scalar}\n---\n\n{data}\n");
        assert_eq!(licence(&card), 18, "{scalar}");
    }
}

/// A title that reads like the heading of a score section would be taken
/// away with it.
#[test]
fn a_card_keeps_a_title_that_names_a_score() {
    for title in ["## Card Quality Score", "Card Quality Score", "# Card Quality Score", "**Card Quality Score**"] {
        let base = turbo_zoo::Index::to_canonical_json(&[bare()]);
        let mut index: serde_json::Value = serde_json::from_str(&base).unwrap();
        index["artifacts"][0]["title"] = title.into();
        let index = turbo_zoo::Index::parse(index.to_string().as_bytes()).unwrap();
        let art = index.get("bare-model").unwrap();
        let (score, card) = render_hugging_face_card(art, &HfCardOptions::default());
        assert!(card.lines().any(|l| l.starts_with("# ") && l.contains("Card Quality Score")), "{card}");
        let (again, second) = upsert_score_section(art, &card);
        assert_eq!((again.total, &second), (score.total, &card), "{title}");
        assert!(score.max == SCORE_MAX && card.contains("bare-model"), "{card}");
    }
}
