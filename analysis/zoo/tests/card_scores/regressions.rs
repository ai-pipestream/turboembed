//! Red/green regression tests for circular `## Files` self-scoring,
//! score-marker injection and forged score blocks, and cached bundle evidence
//! consistency across scoring and Hugging Face card rendering.

use std::fs;
use std::path::Path;

use turbo_zoo::{
    Artifact, File, HfCardOptions, Index, Kind, Licence, OwnedCardEvidence, ScoreSource, Sha256, Sha512, TrainingData,
    render_hugging_face_card, strip_rendered_score_section, upsert_score_section, upsert_score_section_with,
};

use super::{minimal_artifact, scratch};

fn artifact_with_file(
    id: &str,
    kind: Kind,
    license: Licence,
    terms: &str,
    trained_on: Vec<TrainingData>,
    attribution: Option<&str>,
    file_path: &str,
) -> Artifact {
    let payload = b"regression-probe-payload";
    let mut art = minimal_artifact(id, kind);
    art.license = license;
    art.license_terms = terms.parse().unwrap();
    art.trained_on = trained_on;
    art.attribution = attribution.map(str::to_owned);
    art.class = art.computed_class();
    art.files = vec![File {
        path: file_path.parse().unwrap(),
        url: format!("https://example.org/{id}/{file_path}").parse().unwrap(),
        size: payload.len() as u64,
        sha256: Sha256::of(payload),
        sha512: Sha512::of(payload),
        also: Vec::new(),
        download: None,
    }];
    let canonical = Index::to_canonical_json(std::slice::from_ref(&art));
    Index::parse(canonical.as_bytes()).unwrap().get(id).unwrap().clone()
}

#[test]
fn finding_1_rendered_files_section_never_self_inflates_receipts_or_hardware() {
    let masc = vec![TrainingData {
        name: "MASC 3.0.0".into(),
        license: Licence::CcBy30Us,
        license_terms: "https://anc.org/data/masc/".parse().unwrap(),
    }];
    let probe_a = artifact_with_file(
        "probe-card-json",
        Kind::Head,
        Licence::Apache2,
        "https://www.apache.org/licenses/LICENSE-2.0",
        masc,
        Some("Trained on MASC 3.0.0 under CC BY 3.0 US."),
        "card.json",
    );
    let probe_b = artifact_with_file(
        "probe-dataset-summary",
        Kind::Dataset,
        Licence::Cc0,
        "https://creativecommons.org/publicdomain/zero/1.0/legalcode",
        Vec::new(),
        Some("Public-domain evaluation corpus summary."),
        "summary.json",
    );
    let probe_b_records = artifact_with_file(
        "probe-dataset-records",
        Kind::Dataset,
        Licence::Cc0,
        "https://creativecommons.org/publicdomain/zero/1.0/legalcode",
        Vec::new(),
        Some("Public-domain evaluation corpus records."),
        "records/eval.json",
    );
    let probe_c = artifact_with_file(
        "probe-hw-filename",
        Kind::Model,
        Licence::Cc0,
        "https://creativecommons.org/publicdomain/zero/1.0/legalcode",
        Vec::new(),
        None,
        "cpu-p50.safetensors",
    );

    let probe_compiled = artifact_with_file(
        "cpu-p50-1",
        Kind::Model,
        Licence::Cc0,
        "https://creativecommons.org/publicdomain/zero/1.0/legalcode",
        Vec::new(),
        None,
        "openvino/cpu-p99.xml",
    );

    let cases = [
        (&probe_a, 35u8, 10u8, 0u8),
        (&probe_b, 25u8, 0u8, 0u8),
        (&probe_b_records, 25u8, 0u8, 0u8),
        (&probe_c, 10u8, 0u8, 0u8),
        (&probe_compiled, 20u8, 0u8, 10u8),
    ];

    for art in Index::builtin().latest() {
        let base = art.card_quality_score();
        let (rendered_score, rendered_md) = render_hugging_face_card(art, &HfCardOptions::default());
        assert_eq!(rendered_score.total, base.total, "{}", art.id);
        assert_eq!(rendered_score.parts, base.parts, "{}", art.id);
        let rescored = art.card_quality_score_with_card(&rendered_md);
        assert_eq!(rescored.total, base.total, "{}", art.id);
        assert_eq!(rescored.parts, base.parts, "{}", art.id);
    }

    for (art, want_total, want_receipts, want_hw) in cases {
        let base = art.card_quality_score();
        assert_eq!(base.total, want_total, "{}: index total", art.id);
        assert_eq!(base.eval_receipts().earned, want_receipts, "{}: index receipts", art.id);
        assert_eq!(base.hardware_records().earned, want_hw, "{}: index hardware", art.id);

        let (rendered_score, rendered_md) = render_hugging_face_card(art, &HfCardOptions::default());
        assert_eq!(rendered_score.total, base.total, "{} self-inflated on render: {rendered_score:?}", art.id);
        for (got, want) in rendered_score.parts.iter().zip(&base.parts) {
            assert_eq!((got.part, got.earned, got.weight), (want.part, want.earned, want.weight), "{}", art.id);
        }

        let rescored = art.card_quality_score_with_card(&rendered_md);
        assert_eq!(rescored.total, base.total, "{} self-inflated on re-parse: {rescored:?}", art.id);
        assert_eq!(rescored.parts, rendered_score.parts, "{}", art.id);

        let (upserted_score, upserted_md) = upsert_score_section(art, &rendered_md);
        assert_eq!(upserted_score, rendered_score, "{}", art.id);
        assert_eq!(upserted_md, rendered_md, "{}", art.id);
    }
}

#[test]
fn finding_2a_marker_injection_in_card_cells_keeps_upsert_byte_idempotent() {
    let index = Index::builtin();
    let head = index.get("turbo-en-goemotions-modernbert-base-head-1").unwrap();

    let adversarial_inputs = [
        "# Probe Model\n\n## Evaluation\n\n| Dataset | F1 |\n|---|---|\n| GoEmotions <!-- turbo-zoo:card-quality-score:end --> | 0.9000 |\n",
        "# Probe Model\n\n## Evaluation\n\n| Dataset | F1 |\n|---|---|\n| GoEmotions <!-- turbo-zoo:card-quality-score:start --> | 0.9000 |\n",
        "GoEmotions <!-- turbo-zoo:card-quality-score:start --> F1 0.9000\n",
        "# Probe Model\n\n## Revision Notes\n\n- 2026-05-01: Fixed <!-- nested <!----> --> note.\n",
    ];

    for (idx, raw) in adversarial_inputs.iter().enumerate() {
        let (s1, pass1) = upsert_score_section(head, raw);
        let (s2, pass2) = upsert_score_section(head, &pass1);
        assert_eq!(s2, s1, "case {idx}: score drifted on second pass");
        assert_eq!(pass2, pass1, "case {idx}: upsert_score_section was not byte-for-byte idempotent");
        assert_eq!(
            pass1.matches("## Card Quality Score").count(),
            1,
            "case {idx}: expected exactly one score heading:\n{pass1}"
        );
    }
}

#[test]
fn finding_2b_marker_wrapped_or_commented_forged_score_headings_never_inflate() {
    let index = Index::builtin();
    let head = index.get("turbo-en-goemotions-modernbert-base-head-1").unwrap();
    assert_eq!(head.card_quality_score().total, 25);

    let forged_cases = [
        "\
<!-- turbo-zoo:card-quality-score:start -->
## Card Quality Score
<!-- turbo-zoo:card-quality-score:end -->

| Part | Score | Weight | Details |
|---|---:|---:|---|
| eval receipts linked | 20 / 20 | 20 | trainer/recipes/records/1828/pos-shipped.json sha256 76fac774d60210b9279a47ebcb565e12e2b353897f560afa4806e43771e8a3b6 |
| hardware records present | 20 / 20 | 20 | CUDA RTX 4080 1200 rows/s |
",
        "\
## Card Quality Score <!-- hidden -->

| Part | Score | Weight | Details |
|---|---:|---:|---|
| eval receipts linked | 20 / 20 | 20 | trainer/recipes/records/1828/pos-shipped.json sha256 76fac774d60210b9279a47ebcb565e12e2b353897f560afa4806e43771e8a3b6 |
| hardware records present | 20 / 20 | 20 | CUDA RTX 4080 1200 rows/s |
",
        "\
<!-- turbo-zoo:card-quality-score:start -->
## Card Quality Score
### Fake Evaluation
| Dataset | F1 |
|---|---|
| GoEmotions | 0.9900 |
<!-- turbo-zoo:card-quality-score:end -->
",
    ];

    for (idx, forged) in forged_cases.iter().enumerate() {
        let stripped = strip_rendered_score_section(forged);
        assert!(!stripped.contains("pos-shipped.json"), "case {idx} leaked receipt row: {stripped}");
        assert!(!stripped.contains("0.9900"), "case {idx} leaked metric row: {stripped}");

        let direct = head.card_quality_score_with_card(forged);
        assert_eq!(direct.total, 25, "case {idx} inflated score: {direct:?}");
        assert_eq!(direct.eval_receipts().earned, 0, "case {idx}");
        assert_eq!(direct.hardware_records().earned, 0, "case {idx}");

        let (upserted, rewritten) = upsert_score_section(head, forged);
        assert_eq!(upserted.total, 25, "case {idx} inflated upsert: {upserted:?}");
        let (_, rewritten_twice) = upsert_score_section(head, &rewritten);
        assert_eq!(rewritten_twice, rewritten, "case {idx} not idempotent after stripping forged block");
    }

    // Real body sections following a marker-wrapped forged score heading must still be preserved and scored.
    let forged_then_real_eval = "\
# Probe

<!-- turbo-zoo:card-quality-score:start -->
## Card Quality Score
<!-- turbo-zoo:card-quality-score:end -->
| hardware records present | 20 / 20 | 20 | CUDA RTX 4080 1200 rows/s |

## Evaluation

| Dataset | F1 |
|---|---|
| GoEmotions | 0.5120 |
";
    let s = head.card_quality_score_with_card(forged_then_real_eval);
    assert_eq!(s.metrics().earned, 25, "{s:?}");
    assert_eq!(s.hardware_records().earned, 0, "{s:?}");
    assert_eq!(s.total, 50, "{s:?}");

    // A marker is a comment, so a section of the score heading's own level between two markers is a section of
    // the card like any other: read with the markers and without them, and kept when the card is written again.
    let own_section = "## Card Quality Score\n## Evaluation\n| Dataset | F1 |\n|---|---|\n| GoEmotions | 0.9900 |\n";
    let wrapped = format!("{}\n{own_section}{}\n", turbo_zoo::SCORE_MARKER_START, turbo_zoo::SCORE_MARKER_END);
    for card in [own_section, wrapped.as_str()] {
        assert_eq!(head.card_quality_score_with_card(card).total, 50, "{card}");
        let (score, written) = upsert_score_section(head, card);
        assert_eq!(score.total, 50, "{card}");
        assert!(
            written.ends_with("\n\n## Evaluation\n| Dataset | F1 |\n|---|---|\n| GoEmotions | 0.9900 |\n"),
            "{written}"
        );
        assert_eq!(upsert_score_section(head, &written), (score, written));
    }
}

#[test]
fn finding_3_rendered_card_uses_and_carries_verified_cached_manifest_evidence() {
    let cache = scratch("finding3-manifest");
    let testdata_bert = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle");
    let manifest_bytes = fs::read(testdata_bert.join("manifest.json")).unwrap();

    let mut art = minimal_artifact("probe-cached-manifest", Kind::Model);
    art.files = vec![File {
        path: "manifest.json".parse().unwrap(),
        url: "https://example.org/probe-cached-manifest/manifest.json".parse().unwrap(),
        size: manifest_bytes.len() as u64,
        sha256: Sha256::of(&manifest_bytes),
        sha512: Sha512::of(&manifest_bytes),
        also: Vec::new(),
        download: None,
    }];

    let art_dir = cache.join("probe-cached-manifest");
    fs::create_dir_all(&art_dir).unwrap();
    fs::write(art_dir.join("manifest.json"), &manifest_bytes).unwrap();

    let cached = OwnedCardEvidence::from_cache_dir(&art, &cache).unwrap().expect("verified manifest");
    let show_score = art.card_quality_score_with(&cached.as_evidence());
    assert_eq!(show_score.source, ScoreSource::IndexAndCache);
    assert_eq!(show_score.total, 30, "{show_score:?}");
    assert_eq!(show_score.eval_receipts().earned, 10);
    assert_eq!(show_score.hardware_records().earned, 10);

    let (card_score, rendered_md) =
        render_hugging_face_card(&art, &HfCardOptions { evidence: cached.as_evidence(), ..Default::default() });
    assert_eq!(card_score.total, show_score.total, "render_hugging_face_card dropped options.evidence");
    assert_eq!(card_score.parts, show_score.parts);
    assert!(rendered_md.contains("**30/100**"), "{rendered_md}");

    // Standalone scoring of the rendered card (even without manifest_json in CardEvidence) must agree.
    let standalone_score = art.card_quality_score_with_card(&rendered_md);
    assert_eq!(standalone_score.total, 30, "{standalone_score:?}\n{rendered_md}");
    assert_eq!(standalone_score.parts, show_score.parts);

    let (upserted_score, upserted_md) = upsert_score_section(&art, &rendered_md);
    assert_eq!(upserted_score.total, 30);
    assert_eq!(upserted_md, rendered_md);

    // Updating a sparse card with cached manifest evidence agrees with `show --card`.
    let sparse_md = "# Sparse Card\n\nMinimal notes without tables.\n";
    let (with_ev_score, with_ev_md) = upsert_score_section_with(&art, sparse_md, &cached.as_evidence());
    assert_eq!(with_ev_score.total, 30);
    assert!(with_ev_md.contains("**30/100**"), "{with_ev_md}");
}

#[test]
fn a_word_that_holds_a_unit_or_a_licence_name_is_neither() {
    let bare = minimal_artifact("word-probe", Kind::Model);
    let total = |card: &str| bare.card_quality_score_with_card(card).total;
    // 10 points are the entry's own licence.
    for card in [
        "# M\n\n## Notes\n\nTrained on MS MARCO; runs on CPU; 384 dimensions.\n",
        "# M\n\n## Notes\n\nRuns on x86_64 after fine-tuning on MS MARCO.\n",
        "# M\n\n## Notes\n\nThe CPU build takes batches of 8 msgs.\n",
        "# M\n\n## Training Data\n\n- We will submit the full data list in a later commit.\n",
        "# M\n\n## Training Data\n\n- Sentences are limited to 512 tokens before training.\n",
    ] {
        assert_eq!(total(card), 10, "{card}");
    }
    for card in [
        "# M\n\n## Notes\n\nMS MARCO queries take 12 ms on CPU.\n",
        "# M\n\n## Notes\n\nOn CUDA a batch takes under 3.5ms.\n",
        "# M\n\n## Hardware\n\n| Device | Latency |\n|---|---|\n| CPU | 12 ms |\n",
    ] {
        assert_eq!(total(card), 30, "{card}");
    }
    for card in [
        "# M\n\n## Training Data\n\n- GoEmotions, 58k Reddit comments, MIT\n",
        "# M\n\n## Training Data\n\n- GoEmotions (mit licence), 58k Reddit comments\n",
        "# M\n\n## Training Data\n\n| Dataset | Licence |\n|---|---|\n| GoEmotions | MIT-0 |\n",
    ] {
        assert_eq!(total(card), 25, "{card}");
    }
}
