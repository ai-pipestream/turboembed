//! Receipts written before #1804 count `best_epoch` from 0, as does the
//! checkpoint metadata beside them (#4461). `verify_run` and `assemble_bundle`
//! read such a run in today's count only when the head itself names the
//! receipt's epoch as an index from 0; every other mismatch stays refused.
//! Such a receipt may also name its `host`, which is dropped.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use turbo::bundle::{Bundle, sha256_hex};
use turbo_scratch::Scratch;
use turbo_trainer_recipes::assemble::{assemble_bundle, verify_run};
use turbo_trainer_recipes::corpus::FileRecord;
use turbo_trainer_recipes::receipt::Receipt;
use turbo_trainer_recipes::run::{CHECKPOINT_DEV, CHECKPOINT_EPOCH};
use turbo_trainer_recipes::safetensors;

fn tiny() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle")
}

fn scratch(name: &str) -> Scratch {
    Scratch::at(std::env::temp_dir().join(format!("turbo-assemble-legacy-4461-{}-{name}", std::process::id())))
}

/// One tiny NER run, trained once for every test here, with its corpus
/// marked recorded so the run is otherwise one `verify_run` accepts. A
/// `static` is never dropped, so the directory is kept until the process
/// ends and removed then.
fn base_run() -> &'static Path {
    static RUN: OnceLock<PathBuf> = OnceLock::new();
    RUN.get_or_init(|| {
        let data = scratch("data");
        fs::create_dir_all(data.join("EN-English")).unwrap();
        let mut text = String::new();
        for i in 0..32 {
            let (n, p) = (["ann", "bob", "eve", "max"][i % 4], ["paris", "rome", "oslo"][i % 3]);
            text += &format!("# id {i}\tdomain=en\nthey _ _ O\nmet _ _ O\n{n} _ _ B-OtherPER\nin _ _ O\n{p} _ _ B-HumanSettlement\n\n");
        }
        for f in ["en_train", "en_dev", "en_test"] {
            fs::write(data.join(format!("EN-English/{f}.conll")), &text).unwrap();
        }
        let run = scratch("base-run");
        let (d, b, r) = (data.to_str().unwrap(), tiny(), run.to_str().unwrap());
        let o = Command::new(env!("CARGO_BIN_EXE_turbo-train-head"))
            .args(["train", "--corpus", "multiconer2-en", "--dir", d, "--bundle", b.to_str().unwrap(), "--out", r])
            .args(["--unrecorded-corpus", "--epochs", "4", "--batch", "8", "--lr", "0.02", "--commit", "4461test"])
            .output()
            .unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let mut receipt = read(&run);
        receipt.corpus.recorded = true;
        fs::write(run.join("receipt.json"), serde_json::to_vec_pretty(&receipt).unwrap()).unwrap();
        run.until_exit()
    })
}

fn read(run: &Path) -> Receipt {
    serde_json::from_slice(&fs::read(run.join("receipt.json")).unwrap()).unwrap()
}

/// A copy of the base run whose receipt keeps `dev` (one score an epoch)
/// and `best_epoch`, and whose head carries the base head's tensors under
/// checkpoint metadata naming `epoch` and `score`.
fn run_with(name: &str, dev: &[f64], best_epoch: usize, epoch: usize, score: f64) -> Scratch {
    let base = base_run();
    let dir = scratch(name);
    fs::create_dir_all(&dir).unwrap();
    fs::copy(base.join("head.json"), dir.join("head.json")).unwrap();
    let bytes = fs::read(base.join("head.safetensors")).unwrap();
    let file = turbo::safetensors::File::parse("head.safetensors", &bytes).unwrap();
    let tensors: Vec<(String, Vec<u64>, Vec<f32>)> =
        file.iter().map(|(n, t)| (n.to_owned(), t.shape.clone(), t.f32s())).collect();
    let meta = [(CHECKPOINT_EPOCH, epoch.to_string()), (CHECKPOINT_DEV, score.to_string())];
    let head = safetensors::write_with(&tensors, &meta);
    fs::write(dir.join("head.safetensors"), &head).unwrap();
    let mut r = read(base);
    let t = r.training.as_mut().unwrap();
    let n = dev.len();
    (t.dev, t.best_epoch) = (dev.to_vec(), best_epoch);
    t.train_loss.resize(n, 1.0);
    t.epoch_seconds.resize(n, 1.0);
    let out = r.outputs.iter_mut().find(|o| o.path == "head.safetensors").unwrap();
    *out = FileRecord { path: "head.safetensors".into(), size: head.len() as u64, sha256: sha256_hex(&head) };
    fs::write(dir.join("receipt.json"), serde_json::to_vec_pretty(&r).unwrap()).unwrap();
    dir
}

const DEV: [f64; 4] = [0.5, 0.75, 0.875, 0.8125];

#[test]
fn a_receipt_and_head_that_count_from_zero_are_read_from_one() {
    // The receipt keeps index 2 (epoch 3), and the head names index 2.
    let legacy = run_with("legacy", &DEV, 2, 2, 0.875);
    let v = verify_run(&legacy).unwrap();
    assert_eq!(v.receipt.training.as_ref().unwrap().best_epoch, 3);
    let out = scratch("legacy-bundle");
    let assembled = assemble_bundle(&tiny(), &[&legacy], &out).unwrap();
    let opened = Bundle::open(&assembled.dir).unwrap();
    assert_eq!(opened.manifest.head_provenance[0].best_epoch, 3);
    assert_eq!(opened.manifest.head_provenance[0].dev_score, 0.875);

    // The first epoch kept: index 0, which no count from 1 can name.
    let first = run_with("legacy-first", &[0.875, 0.75, 0.5], 0, 0, 0.875);
    assert_eq!(verify_run(&first).unwrap().receipt.training.unwrap().best_epoch, 1);
}

#[test]
fn a_receipt_that_counts_from_one_is_left_as_it_is() {
    let base = base_run();
    let before = read(base).training.unwrap().best_epoch;
    assert_eq!(verify_run(base).unwrap().receipt.training.unwrap().best_epoch, before);
    // The head names epoch 2 and its score, which index 1 holds too, so the
    // receipt is read as it was written, from 1.
    let tied = run_with("tied", &[0.5, 0.875, 0.875, 0.8125], 2, 2, 0.875);
    assert_eq!(verify_run(&tied).unwrap().receipt.training.unwrap().best_epoch, 2);
}

#[test]
fn every_other_mismatch_between_receipt_and_head_stays_refused() {
    let refused = |name: &str, dev: &[f64], best: usize, epoch: usize, score: f64, want: &str| {
        let e = verify_run(&run_with(name, dev, best, epoch, score)).unwrap_err().0;
        assert!(e.contains(want), "{name}: {e}");
    };
    // The head names another epoch than the receipt.
    refused("other-epoch", &DEV, 2, 3, 0.875, "__metadata__.best_epoch is 3");
    // The head's score is not the receipt's at that index.
    refused("other-score", &DEV, 2, 2, 0.9, "__metadata__.dev is 0.9");
    // A later epoch scored higher, so training would not have kept index 2.
    refused("later-higher", &[0.5, 0.75, 0.875, 0.9375], 2, 2, 0.875, "__metadata__.dev is 0.875");
    // An index past the last epoch.
    refused("past-the-end", &DEV, 5, 5, 0.875, "invalid best_epoch");
}

/// A receipt written before #1804 also names the machine it ran on
/// (`host`, since retired). It is read without it, and the host never
/// reaches the bundle; any other field the receipt does not know, or a
/// `host` that is not a string, is still refused.
#[test]
fn a_receipt_that_names_its_host_is_read_without_it() {
    let set = |dir: &Path, key: &str, value: serde_json::Value| {
        let mut v: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("receipt.json")).unwrap()).unwrap();
        v[key] = value;
        fs::write(dir.join("receipt.json"), serde_json::to_vec_pretty(&v).unwrap()).unwrap();
    };
    let legacy = run_with("host", &DEV, 2, 2, 0.875);
    set(&legacy, "host", serde_json::json!("a-training-host"));
    assert_eq!(verify_run(&legacy).unwrap().receipt.training.unwrap().best_epoch, 3);
    let out = scratch("host-bundle");
    let assembled = assemble_bundle(&tiny(), &[&legacy], &out).unwrap();
    let manifest = fs::read_to_string(assembled.dir.join("manifest.json")).unwrap();
    assert!(!manifest.contains("a-training-host"), "the host reached the bundle");

    for (name, key, value) in
        [("hostname", "hostname", serde_json::json!("a-training-host")), ("host-number", "host", serde_json::json!(7))]
    {
        let other = run_with(name, &DEV, 2, 2, 0.875);
        set(&other, key, value);
        let e = verify_run(&other).unwrap_err().0;
        assert!(e.contains(&format!("unknown field `{key}`")), "{name}: {e}");
    }
}
