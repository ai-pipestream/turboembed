//! End-to-end CLI tests for `turbo-zoo show`, `turbo-zoo scores`, and
//! `turbo-zoo card`.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use turbo_zoo::{CatalogScoreReport, Index, Sha256, Sha512};

use super::scratch;

pub(super) fn zoo(home: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_turbo-zoo"))
        .args(args)
        .env("TURBO_ZOO_HOME", home)
        .env("USER", "alice")
        .output()
        .unwrap()
}

pub(super) fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}

/// A card that documents all five parts for the GoEmotions head.
const FULL_CARD: &str = "\
# GoEmotions ModernBERT Head

## Evaluation

| Dataset | Split | macro_f1 |
|---|---|---:|
| GoEmotions | test | 0.5120 |

## Evaluation Receipts

- Receipt: `trainer/recipes/records/goemotions/receipt.json` (sha256 `76fac774d60210b9279a47ebcb565e12e2b353897f560afa4806e43771e8a3b6`)

## Hardware Records

| Device | Throughput |
|---|---|
| CUDA RTX 4080 | 18500 words/s |

## Revision Notes

- **v1** (2026-10-15): Initial ModernBERT GoEmotions head release.
";

#[test]
fn show_prints_score_and_parts_and_upgrades_from_the_card_flag() {
    let home = scratch("cli-show");
    let out = zoo(&home, &["show", "turbo-en-masc-pos-modernbert-base-2"]);
    assert!(out.status.success(), "{out:?}");
    let shown = text(&out.stdout);
    assert!(shown.contains("quality score: 60/100 (source: index)\n"), "{shown}");
    assert!(shown.contains("  metrics: 25/25 (metrics against a named eval:"), "{shown}");
    assert!(shown.contains("  licence_and_data: 25/25 (licence and training data named:"), "{shown}");
    assert!(shown.contains("  eval_receipts: 10/20 (eval receipts linked:"), "{shown}");
    assert!(shown.contains("  hardware_records: 0/20 (hardware records present:"), "{shown}");
    assert!(shown.contains("  revision_notes: 0/10 (revision notes:"), "{shown}");

    // Passing --card upgrades an unmeasured head and marks source: index+card.
    let card_path = home.join("README.md");
    fs::write(&card_path, FULL_CARD).unwrap();

    let with_card =
        zoo(&home, &["show", "turbo-en-goemotions-modernbert-base-head-1", "--card", card_path.to_str().unwrap()]);
    assert!(with_card.status.success(), "{with_card:?}");
    let shown_card = text(&with_card.stdout);
    assert!(shown_card.contains("quality score: 100/100 (source: index+card)\n"), "{shown_card}");
}

#[test]
fn show_reads_a_verified_card_from_the_cache() {
    let home = scratch("cli-show-cache");
    let card_bytes = FULL_CARD.as_bytes();
    let idx_json = format!(
        r#"{{
  "zoo_version": 1,
  "artifacts": [
    {{
      "id": "cached-card-head",
      "kind": "KIND_HEAD",
      "component": "COMPONENT_DOCUMENT_CATEGORIZER",
      "language": "en",
      "format": "FORMAT_SAFETENSORS",
      "version": "1",
      "license": "Apache-2.0",
      "license_terms": "https://www.apache.org/licenses/LICENSE-2.0",
      "trained_on": [
        {{
          "name": "GoEmotions",
          "license": "CC-BY-4.0",
          "license_terms": "https://creativecommons.org/licenses/by/4.0/legalcode"
        }}
      ],
      "class": "CLASS_PERMISSIVE",
      "attribution": "Trained on GoEmotions under CC BY 4.0.",
      "files": [
        {{
          "path": "README.md",
          "url": "https://example.org/cached-card-head/README.md",
          "size": {},
          "sha256": "{}",
          "sha512": "{}"
        }}
      ]
    }}
  ]
}}"#,
        card_bytes.len(),
        Sha256::of(card_bytes),
        Sha512::of(card_bytes),
    );
    let idx_path = home.join("custom-zoo.json");
    fs::write(&idx_path, &idx_json).unwrap();

    let before_cache = zoo(&home, &["--index", idx_path.to_str().unwrap(), "show", "cached-card-head"]);
    assert!(before_cache.status.success());
    assert!(text(&before_cache.stdout).contains("quality score: 25/100 (source: index)\n"));

    let cache_dir = home.join("artifacts/cached-card-head");
    fs::create_dir_all(&cache_dir).unwrap();
    fs::write(cache_dir.join("README.md"), card_bytes).unwrap();

    let after_cache = zoo(&home, &["--index", idx_path.to_str().unwrap(), "show", "cached-card-head"]);
    assert!(after_cache.status.success());
    assert!(text(&after_cache.stdout).contains("quality score: 100/100 (source: index+cache)\n"));
}

#[test]
fn scores_and_card_subcommands_report_catalog_and_render_idempotent_cards() {
    let home = scratch("cli-scores");

    let table_out = zoo(&home, &["scores"]);
    assert!(table_out.status.success(), "{table_out:?}");
    let table_txt = text(&table_out.stdout);
    assert!(
        table_txt
            .starts_with("id\tscore\tmetrics\tlicence_and_data\teval_receipts\thardware_records\trevision_notes\n"),
        "{table_txt}"
    );
    assert!(table_txt.contains("turbo-en-masc-pos-modernbert-base-2\t60/100\t25/25\t25/25\t10/20\t0/20\t0/10\n"));
    let summary = format!("summary: {} entries, min 10/100, max 60/100,", Index::builtin().latest().len());
    assert!(table_txt.contains(&summary), "{table_txt}");

    let json_out = zoo(&home, &["scores", "--json"]);
    assert!(json_out.status.success(), "{json_out:?}");
    let parsed: CatalogScoreReport = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(parsed, Index::builtin().card_scores());

    // Render Hugging Face card via `turbo-zoo card <id>`, write to disk, and pass back via `--card`.
    let card_out = zoo(&home, &["card", "turbo-en-masc-pos-modernbert-base-2"]);
    assert!(card_out.status.success(), "{card_out:?}");
    let rendered = text(&card_out.stdout);
    assert!(rendered.contains("## Card Quality Score\n\n**60/100**"), "{rendered}");

    let saved = home.join("pos-README.md");
    fs::write(&saved, &rendered).unwrap();
    let again = zoo(&home, &["card", "turbo-en-masc-pos-modernbert-base-2", "--card", saved.to_str().unwrap()]);
    assert!(again.status.success(), "{again:?}");
    assert_eq!(text(&again.stdout), rendered);
}

#[test]
fn cli_refuses_malformed_show_scores_and_card_invocations() {
    let home = scratch("cli-refusals");
    let cases: &[(&[&str], &str)] = &[
        (&["show"], "usage: turbo-zoo"),
        (&["show", "a", "b"], "usage: turbo-zoo"),
        (&["show", "masc-3.0.0", "--unknown"], "unknown flag"),
        (&["show", "masc-3.0.0", "--card"], "--card needs a file path"),
        (&["show", "masc-3.0.0", "--card="], "--card needs a file path"),
        (&["show", "masc-3.0.0", "--card", "a.md", "--card", "b.md"], "--card is given twice"),
        (&["scores", "--unknown"], "unknown flag"),
        (&["card"], "usage: turbo-zoo"),
        (&["card", "masc-3.0.0", "--bogus"], "unknown flag"),
    ];
    for (args, expected) in cases {
        let out = zoo(&home, args);
        assert!(!out.status.success(), "{args:?} unexpectedly succeeded");
        assert!(out.stdout.is_empty(), "{args:?} printed stdout on error: {}", text(&out.stdout));
        let err = text(&out.stderr);
        assert!(err.contains(expected), "{args:?}: expected {expected:?} in {err:?}");
    }
}

#[test]
fn cli_finding_1_rendered_files_table_never_inflates_card_score() {
    let home = scratch("cli-finding-1");
    let payload = b"cli-probe";
    let sha256 = Sha256::of(payload);
    let sha512 = Sha512::of(payload);
    let idx_files_json = format!(
        r#"{{
  "zoo_version": 1,
  "artifacts": [
    {{
      "id": "probe-card-json",
      "kind": "KIND_HEAD",
      "component": "COMPONENT_POS",
      "language": "en",
      "format": "FORMAT_SAFETENSORS",
      "version": "1",
      "license": "Apache-2.0",
      "license_terms": "https://www.apache.org/licenses/LICENSE-2.0",
      "trained_on": [
        {{
          "name": "MASC 3.0.0",
          "license": "CC-BY-3.0-US",
          "license_terms": "https://anc.org/data/masc/"
        }}
      ],
      "class": "CLASS_PERMISSIVE",
      "attribution": "Trained on MASC 3.0.0 under CC BY 3.0 US.",
      "files": [
        {{
          "path": "card.json",
          "url": "https://example.org/probe-card-json/card.json",
          "size": {len},
          "sha256": "{sha256}",
          "sha512": "{sha512}"
        }}
      ]
    }},
    {{
      "id": "probe-dataset-summary",
      "kind": "KIND_DATASET",
      "format": "FORMAT_TEXT",
      "version": "1",
      "license": "CC0-1.0",
      "license_terms": "https://creativecommons.org/publicdomain/zero/1.0/legalcode",
      "trained_on": [],
      "class": "CLASS_PERMISSIVE",
      "attribution": "Public-domain corpus summary.",
      "files": [
        {{
          "path": "summary.json",
          "url": "https://example.org/probe-dataset-summary/summary.json",
          "size": {len},
          "sha256": "{sha256}",
          "sha512": "{sha512}"
        }}
      ]
    }},
    {{
      "id": "probe-hw-filename",
      "kind": "KIND_MODEL",
      "component": "COMPONENT_DENSE_ENCODER",
      "format": "FORMAT_SAFETENSORS",
      "version": "1",
      "license": "CC0-1.0",
      "license_terms": "https://creativecommons.org/publicdomain/zero/1.0/legalcode",
      "trained_on": [],
      "class": "CLASS_PERMISSIVE",
      "files": [
        {{
          "path": "cpu-p50.safetensors",
          "url": "https://example.org/probe-hw-filename/cpu-p50.safetensors",
          "size": {len},
          "sha256": "{sha256}",
          "sha512": "{sha512}"
        }}
      ]
    }}
  ]
}}"#,
        len = payload.len(),
    );
    let idx_files = home.join("files-zoo.json");
    fs::write(&idx_files, &idx_files_json).unwrap();

    for (id, want) in [("probe-card-json", 35u8), ("probe-dataset-summary", 25u8), ("probe-hw-filename", 10u8)] {
        let show_out = zoo(&home, &["--index", idx_files.to_str().unwrap(), "show", id]);
        assert!(show_out.status.success(), "{show_out:?}");
        assert!(text(&show_out.stdout).contains(&format!("quality score: {want}/100 (source: index)\n")));

        let card_out = zoo(&home, &["--index", idx_files.to_str().unwrap(), "card", id]);
        assert!(card_out.status.success(), "{card_out:?}");
        let card_md = text(&card_out.stdout);
        assert!(card_md.contains(&format!("**{want}/100**")), "{id} card self-inflated:\n{card_md}");
    }
}

#[test]
fn cli_finding_2_marker_injection_and_forged_score_headings() {
    let home = scratch("cli-finding-2");
    let cell_card = home.join("cell-marker.md");
    fs::write(
        &cell_card,
        "# Probe Model\n\n## Evaluation\n\n| Dataset | F1 |\n|---|---|\n| GoEmotions <!-- turbo-zoo:card-quality-score:end --> | 0.9000 |\n",
    )
    .unwrap();
    let pass1 = text(
        &zoo(&home, &["card", "turbo-en-goemotions-modernbert-base-head-1", "--card", cell_card.to_str().unwrap()])
            .stdout,
    );
    fs::write(&cell_card, &pass1).unwrap();
    let pass2 = text(
        &zoo(&home, &["card", "turbo-en-goemotions-modernbert-base-head-1", "--card", cell_card.to_str().unwrap()])
            .stdout,
    );
    assert_eq!(pass2, pass1, "CLI card --card was not byte-for-byte idempotent");

    let forged = home.join("forged.md");
    fs::write(
        &forged,
        "<!-- turbo-zoo:card-quality-score:start -->\n## Card Quality Score\n<!-- turbo-zoo:card-quality-score:end -->\n\n| Part | Score | Weight | Details |\n|---|---:|---:|---|\n| eval receipts linked | 20 / 20 | 20 | trainer/recipes/records/1828/pos-shipped.json sha256 76fac774d60210b9279a47ebcb565e12e2b353897f560afa4806e43771e8a3b6 |\n| hardware records present | 20 / 20 | 20 | CUDA RTX 4080 1200 rows/s |\n",
    )
    .unwrap();
    let forged_show = text(
        &zoo(&home, &["show", "turbo-en-goemotions-modernbert-base-head-1", "--card", forged.to_str().unwrap()]).stdout,
    );
    assert!(forged_show.contains("quality score: 25/100 (source: index+card)\n"), "{forged_show}");
}

#[test]
fn cli_finding_3_show_card_and_show_with_card_agree_on_cached_manifest() {
    let home = scratch("cli-finding-3");
    let manifest_bytes =
        fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle/manifest.json")).unwrap();
    let idx_manifest_json = format!(
        r#"{{
  "zoo_version": 1,
  "artifacts": [
    {{
      "id": "probe-cached-manifest",
      "kind": "KIND_MODEL",
      "component": "COMPONENT_DENSE_ENCODER",
      "format": "FORMAT_SAFETENSORS",
      "version": "1",
      "license": "CC0-1.0",
      "license_terms": "https://creativecommons.org/publicdomain/zero/1.0/legalcode",
      "trained_on": [],
      "class": "CLASS_PERMISSIVE",
      "files": [
        {{
          "path": "manifest.json",
          "url": "https://example.org/probe-cached-manifest/manifest.json",
          "size": {},
          "sha256": "{}",
          "sha512": "{}"
        }}
      ]
    }}
  ]
}}"#,
        manifest_bytes.len(),
        Sha256::of(&manifest_bytes),
        Sha512::of(&manifest_bytes),
    );
    let idx_manifest = home.join("manifest-zoo.json");
    fs::write(&idx_manifest, &idx_manifest_json).unwrap();
    let cache_dir = home.join("artifacts/probe-cached-manifest");
    fs::create_dir_all(&cache_dir).unwrap();
    fs::write(cache_dir.join("manifest.json"), &manifest_bytes).unwrap();

    let show_cached =
        text(&zoo(&home, &["--index", idx_manifest.to_str().unwrap(), "show", "probe-cached-manifest"]).stdout);
    assert!(show_cached.contains("quality score: 30/100 (source: index+cache)\n"), "{show_cached}");

    let rendered_manifest_card =
        text(&zoo(&home, &["--index", idx_manifest.to_str().unwrap(), "card", "probe-cached-manifest"]).stdout);
    assert!(rendered_manifest_card.contains("**30/100**"), "{rendered_manifest_card}");
    let rendered_path = home.join("rendered-manifest-card.md");
    fs::write(&rendered_path, &rendered_manifest_card).unwrap();

    let show_with_rendered = text(
        &zoo(
            &home,
            &[
                "--index",
                idx_manifest.to_str().unwrap(),
                "show",
                "probe-cached-manifest",
                "--card",
                rendered_path.to_str().unwrap(),
            ],
        )
        .stdout,
    );
    assert!(show_with_rendered.contains("quality score: 30/100 (source: index+card)\n"), "{show_with_rendered}");

    let empty_home = scratch("cli-empty-home");
    let show_uncached = text(
        &zoo(
            &empty_home,
            &[
                "--index",
                idx_manifest.to_str().unwrap(),
                "show",
                "probe-cached-manifest",
                "--card",
                rendered_path.to_str().unwrap(),
            ],
        )
        .stdout,
    );
    assert!(show_uncached.contains("quality score: 30/100 (source: index+card)\n"), "{show_uncached}");

    let card_uncached = text(
        &zoo(
            &empty_home,
            &[
                "--index",
                idx_manifest.to_str().unwrap(),
                "card",
                "probe-cached-manifest",
                "--card",
                rendered_path.to_str().unwrap(),
            ],
        )
        .stdout,
    );
    assert_eq!(card_uncached, rendered_manifest_card);
}
