//! Assembled head bundles render complete Hugging Face model cards whose
//! computed card quality score is 100/100 and idempotent under re-parsing.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use turbo_scratch::Scratch;
use turbo_trainer_recipes::assemble::assemble_bundle;
use turbo_trainer_recipes::assemble_zoo::{ZooEntryOptions, zoo_artifact, zoo_hugging_face_card};
use turbo_trainer_recipes::receipt::Receipt;
use turbo_zoo::{Component, Kind, upsert_score_section};

fn tiny() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle")
}

fn scratch(name: &str) -> Scratch {
    Scratch::at(std::env::temp_dir().join(format!("turbo-assemble-card-{}-{name}", std::process::id())))
}

fn write_multiconer(dir: &Path) {
    let mut text = String::new();
    for i in 0..24 {
        let name = ["ann", "bob", "eve"][i % 3];
        text += &format!(
            "# id {i}\tdomain=en\nthey _ _ O\nmet _ _ O\n{name} _ _ B-OtherPER\nin _ _ O\noslo _ _ B-HumanSettlement\n\n"
        );
    }
    fs::create_dir_all(dir.join("EN-English")).unwrap();
    for f in ["en_train", "en_dev", "en_test"] {
        fs::write(dir.join(format!("EN-English/{f}.conll")), &text).unwrap();
    }
}

/// Trains a tiny name finder head into `run_dir`, with a receipt that says
/// its corpus is a recorded one.
fn train_run(enc: &Path, run_dir: &Path) {
    let data = scratch("corpus");
    write_multiconer(&data);
    let train_out = Command::new(env!("CARGO_BIN_EXE_turbo-train-head"))
        .args([
            "train",
            "--corpus",
            "multiconer2-en",
            "--dir",
            data.to_str().unwrap(),
            "--bundle",
            enc.to_str().unwrap(),
            "--out",
            run_dir.to_str().unwrap(),
            "--unrecorded-corpus",
            "--epochs",
            "3",
            "--batch",
            "8",
            "--lr",
            "0.02",
            "--commit",
            "a3f73995",
        ])
        .output()
        .unwrap();
    assert!(train_out.status.success(), "{}", String::from_utf8_lossy(&train_out.stderr));

    let mut receipt: Receipt = serde_json::from_slice(&fs::read(run_dir.join("receipt.json")).unwrap()).unwrap();
    receipt.corpus.recorded = true;
    fs::write(run_dir.join("receipt.json"), serde_json::to_vec_pretty(&receipt).unwrap()).unwrap();
}

/// `turbo-train-head assemble` of the run in `run_dir`, with `extra` flags.
fn assemble_cli(enc: &Path, run_dir: &Path, out: &Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_turbo-train-head"))
        .args(["assemble", "--bundle"])
        .arg(enc)
        .arg("--run")
        .arg(run_dir)
        .arg("--out")
        .arg(out)
        .args(extra)
        .output()
        .unwrap()
}

#[test]
fn assembled_bundle_renders_full_score_idempotent_hugging_face_card_and_cli_card_out() {
    let enc = tiny();
    let run_dir = scratch("run");
    train_run(&enc, &run_dir);

    let bundle_dir = scratch("assembled");
    let assembled = assemble_bundle(&enc, &[&run_dir], &bundle_dir).unwrap();
    let entry = zoo_artifact(
        &assembled,
        &ZooEntryOptions {
            id: "turbo-en-multiconer-tiny-1".into(),
            kind: Kind::Head,
            component: Some(Component::NameFinder),
            language: Some("en".into()),
            version: "1".into(),
            license_terms: "https://www.apache.org/licenses/LICENSE-2.0".into(),
            url_prefix: "https://models.turboembed.org/zoo".into(),
            origin: None,
        },
    )
    .unwrap();

    let (score, card_md) = zoo_hugging_face_card(&assembled, &entry);
    assert_eq!(score.total, 100, "{score:?}\n{card_md}");
    assert!(score.parts.iter().all(|p| p.is_full()), "{score:?}");

    let reparsed = entry.card_quality_score_with_card(&card_md);
    assert_eq!(reparsed.total, 100, "{reparsed:?}");
    let (upserted_score, upserted_md) = upsert_score_section(&entry, &card_md);
    assert_eq!(upserted_score.total, 100);
    assert_eq!(upserted_md, card_md);

    // CLI `--card-out` writes the same card and refuses `--card-out` without `--zoo-id`.
    let cli_bundle_dir = scratch("cli-assembled");
    let files_dir = scratch("cli-files");
    fs::create_dir_all(&files_dir).unwrap();
    let zoo_path = files_dir.join("entry.json");
    let card_path = files_dir.join("README.md");
    let cli_ok = assemble_cli(
        &enc,
        &run_dir,
        &cli_bundle_dir,
        &[
            "--zoo-id",
            "turbo-en-multiconer-tiny-1",
            "--component",
            "COMPONENT_NAME_FINDER",
            "--language",
            "en",
            "--license-terms",
            "https://www.apache.org/licenses/LICENSE-2.0",
            "--url-prefix",
            "https://models.turboembed.org/zoo",
            "--zoo-out",
            zoo_path.to_str().unwrap(),
            "--card-out",
            card_path.to_str().unwrap(),
        ],
    );
    assert!(cli_ok.status.success(), "{}", String::from_utf8_lossy(&cli_ok.stderr));
    let written_card = fs::read_to_string(&card_path).unwrap();
    assert_eq!(entry.card_quality_score_with_card(&written_card).total, 100);

    let bad_dir = scratch("cli-bad");
    let cli_bad = assemble_cli(&enc, &run_dir, &bad_dir, &["--card-out", card_path.to_str().unwrap()]);
    assert!(!cli_bad.status.success());
}
