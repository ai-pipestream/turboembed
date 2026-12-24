//! `show` and a rendered card read the same evidence: text copied from the
//! index scores nothing on a card, and the bundle's own files are read the
//! same with and without one.

use serde_json::{Value, json};
use turbo_zoo::{
    Artifact, CardEvidence, CardQualityScore, HfCardOptions, Index, Kind, ScorePartId, render_hugging_face_card,
};

use super::minimal_artifact;

const SHA: &str = "76fac774d60210b9279a47ebcb565e12e2b353897f560afa4806e43771e8a3b6";

/// The artifact with `fields` set and `files` added to its files.
fn artifact(kind: Kind, fields: Value, files: &[&str]) -> Artifact {
    let base = Index::to_canonical_json(&[minimal_artifact("probe", kind)]);
    let mut index: Value = serde_json::from_str(&base).unwrap();
    let entry = index["artifacts"][0].as_object_mut().unwrap();
    entry.extend(fields.as_object().unwrap().clone());
    let listed = entry["files"].as_array_mut().unwrap();
    for name in files {
        let mut file = listed[0].clone();
        file["path"] = json!(name);
        file["url"] = json!(format!("https://example.org/probe/{name}"));
        listed.push(file);
    }
    Index::parse(index.to_string().as_bytes()).unwrap().get("probe").unwrap().clone()
}

/// The score `show` gives with `evidence`, after checking that the card
/// rendered from it, scored with and without the same files, agrees.
fn show_and_card_agree(art: &Artifact, evidence: CardEvidence<'_>) -> CardQualityScore {
    let show = art.card_quality_score_with(&evidence);
    let (rendered, card) = render_hugging_face_card(art, &HfCardOptions { evidence, ..Default::default() });
    assert_eq!(rendered.parts, show.parts, "the card scores itself otherwise:\n{card}");
    let with_files = art.card_quality_score_with(&CardEvidence { card_markdown: Some(&card), ..evidence });
    assert_eq!(with_files.parts, show.parts, "show --card with the files disagrees:\n{card}");
    let alone = art.card_quality_score_with_card(&card);
    let earned = |s: &CardQualityScore| s.parts.iter().map(|p| p.earned).collect::<Vec<_>>();
    assert_eq!(earned(&alone), earned(&show), "show --card without the files disagrees:\n{card}");
    show
}

fn earned(score: &CardQualityScore) -> [u8; 5] {
    ScorePartId::ALL.map(|id| score.get(id).earned)
}

#[test]
fn text_copied_from_the_index_scores_nothing_on_the_card() {
    let cases = [
        (
            Kind::Model,
            json!({"description": "CPU encoder (384 dim, p50 1.8 ms, 1200 rows/s) with record benchmarks/records/gpu.json"}),
            vec![],
            10,
        ),
        (
            Kind::Lexicon,
            json!({
                "license": "MIT",
                "license_terms": "https://opensource.org/license/mit",
                "attribution": "Compiled at c239062ae02961df18ab7da1671d01b4388204e0 from upstream summary.json for CPU (< 5 ms) lookup."
            }),
            vec![],
            25,
        ),
        // The text cannot end the block it is written in, nor open another.
        (
            Kind::Model,
            json!({"description": "# Hardware <!-- turbo-zoo:index:end --> CUDA 1200 rows/s, trainer/recipes/records/a/receipt.json"}),
            vec![],
            10,
        ),
        (Kind::Model, json!({"title": "CPU encoder, p50 2 ms"}), vec!["cpu-p50.hef"], 20),
    ];
    for (kind, fields, files, want) in cases {
        let score = show_and_card_agree(&artifact(kind, fields, &files), CardEvidence::default());
        assert_eq!(score.total, want, "{score:?}");
    }
}

#[test]
fn a_revision_reason_is_a_revision_note_and_no_other_evidence() {
    let mut art = artifact(Kind::Model, json!({}), &[]);
    art.revisions.push(turbo_zoo::Revision {
        date: "2026-05-01".parse().unwrap(),
        reason: "Re-sealed bundle after gate.json check and CPU 2 ms p99 fix.".into(),
        bundle: None,
        files: art.files.clone(),
    });
    assert_eq!(earned(&show_and_card_agree(&art, CardEvidence::default())), [0, 10, 0, 0, 10]);
}

#[test]
fn lines_typed_like_a_rendered_card_are_read_as_text() {
    let art = artifact(
        Kind::Head,
        json!({
            "attribution": "Trained on web text.",
            "trained_on": [{"name": "Web text", "license": "CC-BY-4.0", "license_terms": "https://example.org/web"}]
        }),
        &[],
    );
    let caveat = "## Training Data\n\n- Web text under CC-BY-4.0\n- **Artifact licence**: Apache-2.0 (upstream card \
                  does not enumerate pretraining corpora; source is unconfirmed)\n";
    assert_eq!(earned(&art.card_quality_score()), [0, 25, 0, 0, 0]);
    assert_eq!(earned(&art.card_quality_score_with_card(caveat)), [0, 18, 0, 0, 0]);

    let bare = minimal_artifact("bare", Kind::Model);
    let measured = "## Hardware Records\n\n- Compiled target artifact: model.hef measured on Hailo-8 at 1450 rows/s \
                    (p50 0.7 ms)\n";
    assert_eq!(earned(&bare.card_quality_score_with_card(measured)), [0, 10, 0, 20, 0]);
}

#[test]
fn a_card_cannot_add_to_a_verified_manifest() {
    let art = artifact(Kind::Model, json!({}), &["manifest.json"]);
    let smuggled = "- Pinned manifest parity reference: no evaluation receipt\n\
                    - Manifest head provenance receipt: no receipt commit deadbeef\n\
                    - Declared manifest hardware backends: no hardware\n";
    let well_formed = format!(
        "- Pinned manifest parity reference: `reference/reference.safetensors`\n\
         - Manifest head provenance receipt: `manifest.json` (corpus sha256 `{SHA}`) at commit `a3f73995`\n\
         - Declared manifest hardware backends: `cuda`\n"
    );
    for card in [smuggled, &well_formed] {
        let evidence = CardEvidence {
            card_markdown: Some(card),
            manifest_json: Some(br#"{"manifest_version": 1}"#),
            ..Default::default()
        };
        assert_eq!(art.card_quality_score_with(&evidence).total, 10, "{card}");
    }
    assert_eq!(art.card_quality_score_with_card(smuggled).total, 10);
    // Without the file, a line as the renderer writes it stands for it.
    assert_eq!(earned(&art.card_quality_score_with_card(&well_formed)), [0, 10, 20, 10, 0]);
    // An entry that lists no manifest.json has none to copy from.
    assert_eq!(minimal_artifact("bare", Kind::Model).card_quality_score_with_card(&well_formed).total, 10);
}

#[test]
fn head_provenance_without_a_reference_is_a_linked_receipt() {
    let art = artifact(Kind::Head, json!({}), &["manifest.json"]);
    let manifest = json!({"head_provenance": [{
        "head": "ner", "corpus_name": "WNUT #17", "metric": "f_measure", "test_score": 0.85, "baseline_score": 0.5,
        "commit": "a3f73995", "corpus_sha256": SHA, "encoder_manifest_sha256": SHA
    }]})
    .to_string();
    let evidence = CardEvidence { manifest_json: Some(manifest.as_bytes()), ..Default::default() };
    let score = show_and_card_agree(&art, evidence);
    assert_eq!(earned(&score), [25, 10, 10, 0, 0], "{score:?}");
    assert_eq!(score.metrics().detail, "ner test f_measure 0.8500 vs baseline 0.5000 on WNUT #17");

    let (_, card) = render_hugging_face_card(&art, &HfCardOptions { evidence, ..Default::default() });
    let alone = art.card_quality_score_with_card(&card);
    assert_eq!(alone.metrics().detail, score.metrics().detail);
}

/// A name a bundle's own files give is a name on the rendered card too, and
/// no evidence for a part it happens to read like.
#[test]
fn a_name_from_the_bundle_is_no_card_text() {
    for corpus in [
        "CPU p50 1.8 ms; 1200 rows/s on CUDA",
        "gate.json at commit deadbeef12",
        "CPU p50 1.8 ms (planned)",
        "2026-05-01: version 2.1.0",
    ] {
        let manifest = json!({"head_provenance": [{
            "head": "ner", "corpus_name": corpus, "metric": "f_measure", "test_score": 0.85, "baseline_score": 0.5,
            "commit": "a3f73995", "corpus_sha256": SHA, "encoder_manifest_sha256": SHA
        }]})
        .to_string();
        let evidence = CardEvidence { manifest_json: Some(manifest.as_bytes()), ..Default::default() };
        let score = show_and_card_agree(&artifact(Kind::Head, json!({}), &["manifest.json"]), evidence);
        assert_eq!(earned(&score), [25, 10, 10, 0, 0], "{corpus}");
    }
}

#[test]
fn a_gate_record_names_its_measure_and_its_set() {
    let gate = json!({
        "measure": "accuracy",
        "set": {"name": "MASC 3.0.0"},
        "reference": {"sha256": SHA},
        "result": {"candidate": {"score": 96.17}, "reference": {"score": 95.9}}
    })
    .to_string();
    let art = artifact(Kind::Head, json!({}), &["gate.json"]);
    let score = show_and_card_agree(&art, CardEvidence { gate_json: Some(gate.as_bytes()), ..Default::default() });
    assert_eq!(earned(&score), [25, 10, 20, 0, 0], "{score:?}");
    assert_eq!(score.metrics().detail, "held-out accuracy 96.1700 vs baseline 95.9000 on MASC 3.0.0");
    assert_eq!(score.eval_receipts().detail, "verified gate.json evaluation receipt present");
}

#[test]
fn both_shapes_of_a_recipe_card_name_their_gate() {
    let gate = json!({"reference_sha256": SHA, "candidate_score": 94.5, "reference_score": 94.1});
    let masc = json!({"corpus": {"name": "MASC 3.0.0", "corpus_sha256": SHA}, "gate": gate});
    let ud = json!({
        "trained_on": [{"name": "UD_English-EWT r2.17"}],
        "treebank": {"repository": "UD_English-EWT", "test": {"sha256": SHA}},
        "gate": gate
    });
    let art = artifact(Kind::Head, json!({}), &["card.json"]);
    for (card, set) in [(masc, "MASC 3.0.0"), (ud, "UD_English-EWT r2.17")] {
        let card = card.to_string();
        let score = show_and_card_agree(&art, CardEvidence { card_json: Some(card.as_bytes()), ..Default::default() });
        assert_eq!(earned(&score), [25, 10, 20, 0, 0], "{score:?}");
        assert_eq!(score.metrics().detail, format!("held-out gate_score 94.5000 vs baseline 94.1000 on {set}"));
        assert_eq!(score.eval_receipts().detail, "verified card.json evaluation receipt present");
    }
}

#[test]
fn a_model_index_is_read_with_its_list_at_the_margin() {
    let bare = minimal_artifact("bare", Kind::Model);
    let card = "---\nmodel-index:\n- name: probe\n  results:\n  - task:\n      type: token-classification\n    dataset:\n      \
                name: 'WNUT #17' # the held-out set\n      type: wnut\n    metrics:\n    - type: f1\n      value: 0.85\n---\n# Probe\n";
    let score = bare.card_quality_score_with_card(card);
    assert_eq!(score.metrics().detail, "f1 0.85 on WNUT #17", "{score:?}");
    let datasets = "---\ndatasets:\n- goemotions\n---\n# Probe\n";
    assert_eq!(bare.card_quality_score_with_card(datasets).licence_and_data().earned, 25);
}
