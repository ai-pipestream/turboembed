//! End-to-end CLI tests for `turbo-zoo show`, `turbo-zoo scores`, and
//! `turbo-zoo card`.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use turbo_zoo::{CatalogScoreReport, Index, Sha256, Sha512};

use super::scratch;

fn zoo(home: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_turbo-zoo"))
        .args(args)
        .env("TURBO_ZOO_HOME", home)
        .env("USER", "alice")
        .output()
        .unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}

#[test]
fn show_prints_score_and_parts_and_upgrades_from_cache_or_card_flag() {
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
    fs::write(
        &card_path,
        "\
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
",
    )
    .unwrap();

    let with_card =
        zoo(&home, &["show", "turbo-en-goemotions-modernbert-base-head-1", "--card", card_path.to_str().unwrap()]);
    assert!(with_card.status.success(), "{with_card:?}");
    let shown_card = text(&with_card.stdout);
    assert!(shown_card.contains("quality score: 100/100 (source: index+card)\n"), "{shown_card}");

    // Seed verified README.md into cache for a custom index entry and verify source: index+cache.
    let card_bytes = fs::read(&card_path).unwrap();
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
        Sha256::of(&card_bytes),
        Sha512::of(&card_bytes),
    );
    let idx_path = home.join("custom-zoo.json");
    fs::write(&idx_path, &idx_json).unwrap();

    let before_cache = zoo(&home, &["--index", idx_path.to_str().unwrap(), "show", "cached-card-head"]);
    assert!(before_cache.status.success());
    assert!(text(&before_cache.stdout).contains("quality score: 25/100 (source: index)\n"));

    let cache_dir = home.join("artifacts/cached-card-head");
    fs::create_dir_all(&cache_dir).unwrap();
    fs::write(cache_dir.join("README.md"), &card_bytes).unwrap();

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
    assert!(table_txt.contains("summary: 52 entries, min 10/100, max 60/100,"), "{table_txt}");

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
