//! Deterministic card quality scoring, Hugging Face card rendering,
//! idempotence against self-scoring and forged score blocks, cache upgrades,
//! and catalog-wide invariants for `Index::builtin()`.

#[path = "card_scores/absent.rs"]
mod absent;
#[path = "card_scores/absent_forms.rs"]
mod absent_forms;
#[cfg(feature = "http")]
#[path = "card_scores/cli.rs"]
mod cli;
#[cfg(feature = "http")]
#[path = "card_scores/cli_forgery.rs"]
mod cli_forgery;
#[path = "card_scores/evidence.rs"]
mod evidence;
#[path = "card_scores/forgery.rs"]
mod forgery;
#[path = "card_scores/regressions.rs"]
mod regressions;
#[path = "card_scores/strip.rs"]
mod strip;

use std::fs;
use std::path::Path;

use turbo_scratch::Scratch;
use turbo_zoo::{
    Artifact, CardEvidence, DeviceTier, EVAL_RECEIPTS_WEIGHT, HARDWARE_RECORDS_WEIGHT, HfCardOptions, HfEvalRow,
    HfHardwareRow, HfReceiptLink, HfRevisionNote, Index, Kind, LICENCE_AND_DATA_WEIGHT, Licence, METRICS_WEIGHT,
    OwnedCardEvidence, REVISION_NOTES_WEIGHT, Revision, SCORE_MAX, ScorePartId, ScoreSource, Sha256, Sha512,
    TrainingData, render_hugging_face_card, strip_rendered_score_section, upsert_score_section,
};

fn scratch(name: &str) -> Scratch {
    let s = Scratch::at(std::env::temp_dir().join(format!("turbo-zoo-card-scores-{name}-{}", std::process::id())));
    fs::create_dir_all(&s).unwrap();
    s
}

fn minimal_artifact(id: &str, kind: Kind) -> Artifact {
    let payload = b"weights-payload";
    let json = format!(
        r#"{{
  "zoo_version": 1,
  "artifacts": [
    {{
      "id": "{id}",
      "kind": "{}",
      "format": "FORMAT_SAFETENSORS",
      "version": "1",
      "license": "CC0-1.0",
      "license_terms": "https://creativecommons.org/publicdomain/zero/1.0/legalcode",
      "trained_on": [],
      "class": "CLASS_PERMISSIVE",
      "files": [
        {{
          "path": "model.safetensors",
          "url": "https://example.org/{id}/model.safetensors",
          "size": {},
          "sha256": "{}",
          "sha512": "{}"
        }}
      ]
    }}
  ]
}}"#,
        kind.name(),
        payload.len(),
        Sha256::of(payload),
        Sha512::of(payload),
    );
    Index::parse(json.as_bytes()).unwrap().get(id).unwrap().clone()
}

#[test]
fn part_weights_sum_to_one_hundred_and_zoo_json_stores_no_manual_score() {
    let sum: u8 = ScorePartId::ALL.iter().map(|p| p.weight()).sum();
    assert_eq!(sum, SCORE_MAX);
    assert_eq!(
        (METRICS_WEIGHT, LICENCE_AND_DATA_WEIGHT, EVAL_RECEIPTS_WEIGHT, HARDWARE_RECORDS_WEIGHT, REVISION_NOTES_WEIGHT),
        (25, 25, 20, 20, 10)
    );

    let raw: serde_json::Value = serde_json::from_str(turbo_zoo::index::BUILTIN).unwrap();
    for entry in raw["artifacts"].as_array().unwrap() {
        let obj = entry.as_object().unwrap();
        for forbidden in ["score", "quality_score", "card_score", "card_quality_score"] {
            assert!(!obj.contains_key(forbidden), "{} contains manual {forbidden}", entry["id"]);
        }
    }
}

#[test]
fn builtin_catalog_scores_report_every_entry_and_distinguish_measured_entries() {
    let index = Index::builtin();
    let report = index.card_scores();
    assert_eq!(report.total_entries, index.latest().len());
    assert_eq!(report.total_entries, 52);
    assert_eq!(report.entries.len(), 52);
    assert_eq!(report.histogram.values().sum::<usize>(), 52);
    assert_eq!(report.min_score, 10);
    assert_eq!(report.max_score, 60);

    for entry in &report.entries {
        let s = &entry.score;
        assert_eq!(s.max, SCORE_MAX, "{}", entry.id);
        assert_eq!(s.source, ScoreSource::IndexOnly, "{}", entry.id);
        let part_sum: u8 = s.parts.iter().map(|p| p.earned).sum();
        assert_eq!(s.total, part_sum, "{}", entry.id);
        for (p, expected_id) in s.parts.iter().zip(ScorePartId::ALL) {
            assert_eq!(p.part, expected_id, "{}", entry.id);
            assert_eq!(p.weight, expected_id.weight(), "{}", entry.id);
            assert!(p.earned <= p.weight, "{} {}", entry.id, p.part);
            assert!(!p.detail.trim().is_empty() && !p.detail.chars().any(char::is_control), "{}", entry.id);
        }
    }

    let score_of = |id: &str| {
        report.entries.iter().find(|e| e.id.as_str() == id).unwrap_or_else(|| panic!("missing {id}")).score.clone()
    };

    // Assembled ModernBERT bundles with held-out metrics and pinned reference.safetensors.
    for measured_id in [
        "turbo-en-wnut17-modernbert-base-l12-open-span-1",
        "turbo-en-litbank-modernbert-base-coref-2",
        "turbo-en-masc-pos-modernbert-base-2",
        "turbo-en-masc-pos-modernbert-base-bilstm256x2-1",
        "turbo-en-nemotron-pii-modernbert-base-1",
        "turbo-en-ewt-deps-modernbert-base-lora16-1",
        "turbo-en-ewt-syntax-modernbert-base-1",
    ] {
        let s = score_of(measured_id);
        assert_eq!(s.total, 60, "{measured_id}: {s:?}");
        assert_eq!(s.metrics().earned, 25, "{measured_id}");
        assert_eq!(s.licence_and_data().earned, 25, "{measured_id}");
        assert_eq!(s.eval_receipts().earned, 10, "{measured_id}");
        assert_eq!(s.hardware_records().earned, 0, "{measured_id}");
        assert_eq!(s.revision_notes().earned, 0, "{measured_id}");
    }

    // Aspect sentiment: held-out F1 on MASC 3.0.0 documented, no pinned receipt/reference file.
    let aspect = score_of("turbo-en-masc-3.0.0-aspect-sentiment-1");
    assert_eq!((aspect.total, aspect.metrics().earned, aspect.eval_receipts().earned), (50, 25, 0));

    // Encoder bundle: licence + C4 training data + pinned reference/reference.safetensors, no eval metrics in index.
    let potion = score_of("minishlab-potion-base-8m");
    assert_eq!((potion.total, potion.metrics().earned, potion.eval_receipts().earned), (35, 0, 10));

    // Published sentiment heads without metrics yet score strictly below measured heads.
    for unmeasured_head in [
        "turbo-en-masc-3.0.0-modernbert-base-polarity-head-1",
        "turbo-en-goemotions-modernbert-base-head-1",
        "turbo-en-civil-comments-modernbert-base-head-1",
        "turbo-en-civil-comments-modernbert-base-context-head-1",
    ] {
        let s = score_of(unmeasured_head);
        assert_eq!((s.total, s.metrics().earned, s.licence_and_data().earned), (25, 0, 25), "{unmeasured_head}");
        assert!(s.total < score_of("turbo-en-masc-pos-modernbert-base-2").total);
    }

    // Entries with incomplete or unenumerated upstream training/source data score 18/25 on licence_and_data.
    for partial_data_id in [
        "fastino-gliner2-base-v1",
        "jackboyla-glirel-large-v0",
        "baai-bge-small-en-v1.5",
        "baai-bge-base-en-v1.5",
        "baai-bge-large-en-v1.5",
        "symspell-frequency-bigramdictionary-en-243-342",
    ] {
        let s = score_of(partial_data_id);
        assert_eq!((s.total, s.licence_and_data().earned), (18, 18), "{partial_data_id}: {s:?}");
    }

    // Standalone SentencePiece tokenizers have licence named (10) and empty trained_on (0).
    for tok_id in [
        "microsoft-deberta-v3-large-tokenizer",
        "microsoft-deberta-v3-small-tokenizer",
        "microsoft-mdeberta-v3-base-tokenizer",
    ] {
        let s = score_of(tok_id);
        assert_eq!((s.total, s.licence_and_data().earned), (10, 10), "{tok_id}: {s:?}");
    }
}

#[test]
fn hugging_face_card_rendering_is_idempotent_across_every_builtin_entry() {
    let index = Index::builtin();
    for a in index.latest() {
        let baseline = a.card_quality_score();
        let (rendered_score, card_md) = render_hugging_face_card(a, &HfCardOptions::default());
        assert_eq!(rendered_score.total, baseline.total, "{}", a.id);
        for (got, want) in rendered_score.parts.iter().zip(&baseline.parts) {
            assert_eq!((got.part, got.earned, got.weight), (want.part, want.earned, want.weight), "{}", a.id);
        }
        assert!(card_md.starts_with("---\nlicense: "), "{}", a.id);
        assert!(card_md.contains("## Card Quality Score"), "{}", a.id);

        let rescored = a.card_quality_score_with_card(&card_md);
        assert_eq!(rescored.total, rendered_score.total, "{} changed score on re-parse", a.id);
        assert_eq!(rescored.parts, rendered_score.parts, "{} changed part details on re-parse", a.id);

        let (upserted_score, upserted_md) = upsert_score_section(a, &card_md);
        assert_eq!(upserted_score, rendered_score, "{}", a.id);
        assert_eq!(upserted_md, card_md, "{} upsert was not byte-for-byte idempotent", a.id);
    }
}

#[test]
fn forged_score_sections_negations_and_unpaired_numbers_never_inflate_scores() {
    let index = Index::builtin();
    let head = index.get("turbo-en-goemotions-modernbert-base-head-1").unwrap();
    assert_eq!(head.card_quality_score().total, 25);

    // 1. Hand-typed score section (with or without HTML markers) is stripped and recomputed.
    let forged_without_markers = "\
---
license: apache-2.0
---

# Forged Card

## Card Quality Score

**100/100** (typed by hand)

| Part | Score | Weight | Details |
|---|---:|---:|---|
| metrics against a named eval | 25 / 25 | 25 | GoEmotions test F1 0.9999 |
| licence and training data named | 25 / 25 | 25 | Apache-2.0 |
| eval receipts linked | 20 / 20 | 20 | trainer/recipes/records/1828/pos-shipped.json sha256 76fac774d60210b9279a47ebcb565e12e2b353897f560afa4806e43771e8a3b6 |
| hardware records present | 20 / 20 | 20 | CUDA RTX 4080 1200 rows/s |
| revision notes | 10 / 10 | 10 | 2026-05-01 v2 release |

## Overview

Plain prose with no metrics, receipts, hardware records, or revision notes.
";
    let (recomputed, rewritten) = upsert_score_section(head, forged_without_markers);
    assert_eq!(recomputed.total, 25, "{recomputed:?}");
    assert!(rewritten.contains("**25/100**"), "{rewritten}");
    assert!(!rewritten.contains("**100/100**"), "{rewritten}");
    assert!(!strip_rendered_score_section(forged_without_markers).contains("0.9999"));

    // 2. Fenced code blocks, negated phrases, and unpaired metrics do not earn points.
    let bare = minimal_artifact("bare-model", Kind::Model);
    assert_eq!(bare.card_quality_score().total, 10);
    let adversarial_card = "\
# Bare Model

No evaluation metrics: F1 is not 0.9500 and accuracy is unmeasured.
No evaluation receipt linked yet.
No hardware benchmark records on CUDA or CPU.

## Evaluation

Accuracy: 0.9123

## Revision Notes

No revision notes recorded.

```markdown
## Evaluation
| Dataset | F1 |
|---|---|
| GoEmotions | 0.8800 |
trainer/recipes/records/1828/pos-shipped.json sha256 76fac774d60210b9279a47ebcb565e12e2b353897f560afa4806e43771e8a3b6
CUDA 5000 words/s
```
";
    let s = bare.card_quality_score_with_card(adversarial_card);
    assert_eq!(s.total, 10, "{s:?}");
    assert_eq!(s.metrics().earned, 0);
    assert!(s.metrics().detail.contains("without a named evaluation dataset"));
    assert_eq!(s.eval_receipts().earned, 0);
    assert_eq!(s.hardware_records().earned, 0);
    assert_eq!(s.revision_notes().earned, 0);
}

#[test]
fn score_ladder_covers_every_part_from_zero_through_one_hundred() {
    // 0/100: refused licence and no metadata.
    let mut zero = minimal_artifact("zero-entry", Kind::Model);
    zero.license = Licence::ResearchOnly;
    let s0 = zero.card_quality_score();
    assert_eq!(s0.total, 0, "{s0:?}");

    // Step up each part to reach 100/100 via HfCardOptions and verify re-parsing matches.
    let mut full = minimal_artifact("full-entry", Kind::Head);
    full.license = Licence::Apache2;
    full.attribution = Some("Trained on MASC 3.0.0 under CC BY 3.0 US.".into());
    full.trained_on = vec![TrainingData {
        name: "MASC 3.0.0".into(),
        license: Licence::CcBy30Us,
        license_terms: "https://anc.org/data/masc/".parse().unwrap(),
    }];
    full.device_tier = Some(DeviceTier::Cpu);
    assert_eq!(full.card_quality_score().total, 35); // 25 licence_and_data + 10 explicit device_tier

    // Adding a dated revision adds 10 points (45/100).
    full.revisions.push(Revision {
        date: "2026-05-01".parse().unwrap(),
        reason: "Re-sealed bundle with calibrated thresholds.".into(),
        bundle: None,
        files: full.files.clone(),
    });
    assert_eq!(full.card_quality_score().total, 45);

    let eval_rows = [HfEvalRow {
        head: Some("pos".into()),
        dataset: "MASC 3.0.0".into(),
        split: "test".into(),
        metric: "accuracy".into(),
        value: "0.9617".into(),
        baseline: Some("0.8964".into()),
    }];
    let receipts = [HfReceiptLink {
        label: "MASC POS receipt".into(),
        path_or_url: "trainer/recipes/records/1828/pos-shipped.json".into(),
        sha256: Some("76fac774d60210b9279a47ebcb565e12e2b353897f560afa4806e43771e8a3b6".into()),
        commit: Some("a3f73995".into()),
    }];
    let hardware = [HfHardwareRow {
        device: "NVIDIA RTX 4080 SUPER".into(),
        backend: "cuda".into(),
        precision: "F32".into(),
        measurement: "14200 words/s (p50 1.8 ms)".into(),
        record: Some("benchmarks/records/gpu.json".into()),
    }];
    let rev_notes = [HfRevisionNote {
        version_or_date: "2026-05-01".into(),
        commit: Some("a3f73995".into()),
        note: "Re-sealed bundle with calibrated thresholds.".into(),
    }];
    let (s100, rendered_100) = render_hugging_face_card(
        &full,
        &HfCardOptions {
            evidence: CardEvidence::default(),
            eval_rows: &eval_rows,
            receipt_links: &receipts,
            hardware_rows: &hardware,
            revision_notes: &rev_notes,
        },
    );
    assert_eq!(s100.total, 100, "{s100:?}");
    assert!(s100.parts.iter().all(|p| p.is_full()));
    let reparsed = full.card_quality_score_with_card(&rendered_100);
    assert_eq!(reparsed.total, 100, "{reparsed:?}");
}

/// A verified manifest.json in the cache upgrades the score and its source;
/// one with a changed byte is ignored.
#[test]
fn a_cached_manifest_counts_only_while_its_digest_holds() {
    let cache = scratch("cache-verify");
    let testdata_bert = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle");
    let manifest_bytes = fs::read(testdata_bert.join("manifest.json")).unwrap();
    let mut cached_art = minimal_artifact("cached-bundle", Kind::Model);
    cached_art.files = vec![turbo_zoo::File {
        path: "manifest.json".parse().unwrap(),
        url: "https://example.org/cached-bundle/manifest.json".parse().unwrap(),
        size: manifest_bytes.len() as u64,
        sha256: Sha256::of(&manifest_bytes),
        sha512: Sha512::of(&manifest_bytes),
        also: Vec::new(),
        download: None,
    }];
    assert_eq!(cached_art.card_quality_score().total, 10);

    let art_dir = cache.join("cached-bundle");
    fs::create_dir_all(&art_dir).unwrap();
    fs::write(art_dir.join("manifest.json"), &manifest_bytes).unwrap();
    let loaded = OwnedCardEvidence::from_cache_dir(&cached_art, &cache).unwrap().expect("verified manifest loads");
    let with_cache = cached_art.card_quality_score_with(&loaded.as_evidence());
    assert_eq!(with_cache.source, ScoreSource::IndexAndCache);
    assert_eq!(with_cache.eval_receipts().earned, 10);
    assert_eq!(with_cache.hardware_records().earned, 10);
    assert_eq!(with_cache.total, 30);

    // Tamper with a byte of cached manifest.json: digest check rejects it as unverified.
    let mut tampered = manifest_bytes;
    tampered[0] = b' ';
    fs::write(art_dir.join("manifest.json"), &tampered).unwrap();
    assert!(OwnedCardEvidence::from_cache_dir(&cached_art, &cache).unwrap().is_none());
}
