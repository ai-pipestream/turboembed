//! CLI tests for `turbo-zoo init`, `add`, `lock [--upgrade]`, and `sync`
//! (including `--lock`, `--from`, `--offline`, `--frozen`, `--accept-terms`,
//! `--shippable-only`, and tampered cached/upstream files).

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use turbo_zoo::{Acceptances, Licence, Requirement};

use super::{BundleFixture, HEAD_BYTES, LEX_BYTES, catalog_with_bundle_head_and_lexicon, file_json, scratch};

fn run_zoo(home: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_turbo-zoo"))
        .args(args)
        .env("TURBO_ZOO_HOME", home)
        .env("USER", "alice")
        .output()
        .unwrap()
}

fn stdout(out: &Output) -> String {
    String::from_utf8(out.stdout.clone()).unwrap()
}

fn stderr(out: &Output) -> String {
    String::from_utf8(out.stderr.clone()).unwrap()
}

fn write_upstream_tree(upstream: &Path, enc: &BundleFixture) {
    for (dir, rel, bytes) in [
        ("modernbert-base", "manifest.json", enc.manifest.as_slice()),
        ("modernbert-base", "tokenizer.json", enc.tokenizer.as_slice()),
        ("modernbert-base", "weights/model.safetensors", enc.weights.as_slice()),
        ("modernbert-base", "reference/reference.safetensors", enc.reference.as_slice()),
        ("polarity-head", "polarity.tpvh", HEAD_BYTES),
        ("en-lexicon", "words.txt", LEX_BYTES),
    ] {
        let dest = upstream.join(dir).join(rel);
        fs::create_dir_all(dest.parent().unwrap()).unwrap();
        fs::write(dest, bytes).unwrap();
    }
}

#[test]
fn cli_init_add_sync_from_lock_alone_and_tamper_detection() {
    let root = scratch("cli-e2e");
    let proj_dir = root.join("proj");
    let upstream = root.join("upstream");
    let home_1 = root.join("home-1");
    let home_2 = root.join("home-2");
    let home_3 = root.join("home-3");

    let enc = BundleFixture::make("answerdotai/ModernBERT-base", "1", "Apache-2.0", "cli");
    write_upstream_tree(&upstream, &enc);
    let index_path = root.join("zoo.json");
    fs::write(&index_path, catalog_with_bundle_head_and_lexicon(&enc)).unwrap();

    // 1. `turbo-zoo init` creates both files and refuses a second init.
    let out = run_zoo(&home_1, &["init", "--dir", proj_dir.to_str().unwrap()]);
    assert!(out.status.success(), "{out:?}");
    assert!(proj_dir.join("turbo-zoo.yaml").is_file());
    assert!(proj_dir.join("turbo-zoo.lock.json").is_file());

    let dup = run_zoo(&home_1, &["init", "--dir", proj_dir.to_str().unwrap()]);
    assert!(!dup.status.success(), "{dup:?}");
    assert!(stderr(&dup).contains("already exists"), "{}", stderr(&dup));

    // 2. `turbo-zoo add` resolves both requested artifacts + base encoder companion and populates home_1.
    let out = run_zoo(
        &home_1,
        &[
            "--index",
            index_path.to_str().unwrap(),
            "add",
            "polarity-head",
            "en-lexicon",
            "--dir",
            proj_dir.to_str().unwrap(),
            "--from",
            upstream.to_str().unwrap(),
        ],
    );
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(stdout(&out).contains("modernbert-base@1-no-revision"), "{}", stdout(&out));
    assert!(stdout(&out).contains("companion of polarity-head"), "{}", stdout(&out));
    assert!(stderr(&out).is_empty(), "{}", stderr(&out));
    assert_eq!(fs::read(home_1.join("artifacts/modernbert-base/tokenizer.json")).unwrap(), enc.tokenizer);

    // 3. Copy ONLY turbo-zoo.lock.json and pass an empty zoo.json to prove `sync` restores strictly from lock alone!
    let deploy_lock = root.join("deploy-only-lock.json");
    fs::copy(proj_dir.join("turbo-zoo.lock.json"), &deploy_lock).unwrap();
    let empty_index = root.join("empty-zoo.json");
    fs::write(&empty_index, "{\"zoo_version\": 1, \"artifacts\": []}\n").unwrap();

    let out = run_zoo(
        &home_2,
        &[
            "--index",
            empty_index.to_str().unwrap(),
            "sync",
            "--lock",
            deploy_lock.to_str().unwrap(),
            "--shippable-only",
            "--from",
            upstream.to_str().unwrap(),
        ],
    );
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(fs::read(home_2.join("artifacts/en-lexicon/words.txt")).unwrap(), LEX_BYTES);
    assert_eq!(fs::read(home_2.join("artifacts/polarity-head/polarity.tpvh")).unwrap(), HEAD_BYTES);
    assert_eq!(fs::read(home_2.join("artifacts/modernbert-base/weights/model.safetensors")).unwrap(), enc.weights);

    // Offline sync against populated home_2 succeeds.
    let out = run_zoo(&home_2, &["sync", "--lock", deploy_lock.to_str().unwrap(), "--offline"]);
    assert!(out.status.success(), "{}", stderr(&out));

    // 4a. Tamper with cached file in home_2 -> `sync` fails with SHA-256 mismatch.
    let cached_lex = home_2.join("artifacts/en-lexicon/words.txt");
    let mut bad = LEX_BYTES.to_vec();
    bad[0] ^= 0x20;
    fs::write(&cached_lex, &bad).unwrap();
    let out =
        run_zoo(&home_2, &["sync", "--lock", deploy_lock.to_str().unwrap(), "--from", upstream.to_str().unwrap()]);
    assert!(!out.status.success(), "{out:?}");
    assert!(stderr(&out).contains("SHA-256"), "{}", stderr(&out));

    // 4b. Tamper with upstream file -> `sync` into empty home_3 fails and leaves no corrupt file.
    let upstream_head = upstream.join("polarity-head/polarity.tpvh");
    let mut bad_head = HEAD_BYTES.to_vec();
    bad_head[2] ^= 0x55;
    fs::write(&upstream_head, &bad_head).unwrap();
    let out =
        run_zoo(&home_3, &["sync", "--lock", deploy_lock.to_str().unwrap(), "--from", upstream.to_str().unwrap()]);
    assert!(!out.status.success(), "{out:?}");
    assert!(stderr(&out).contains("SHA-256"), "{}", stderr(&out));
    assert!(!home_3.join("artifacts/polarity-head/polarity.tpvh").exists());
}

#[test]
fn cli_lock_upgrade_frozen_accept_terms_and_shippable_only() {
    let root = scratch("cli-upgrade");
    let home = root.join("home");
    let proj = root.join("proj");
    let upstream = root.join("upstream");

    let v0 = b"words-v0\n";
    let v1 = b"words-2026-06-01\n";
    fs::create_dir_all(upstream.join("words")).unwrap();
    fs::write(upstream.join("words/w.txt"), v0).unwrap();

    let f0 = file_json("w.txt", "https://example.org/w/0/w.txt", v0);
    let f1 = file_json("w.txt", "https://example.org/w/1/w.txt", v1);
    let index_v1 = root.join("v1.json");
    let index_v2 = root.join("v2.json");
    fs::write(
        &index_v1,
        format!(
            r#"{{"zoo_version": 1, "artifacts": [{{
  "id": "words", "kind": "KIND_LEXICON", "format": "FORMAT_TEXT", "version": "1",
  "license": "CC-BY-SA-4.0", "license_terms": "https://creativecommons.org/licenses/by-sa/4.0/legalcode",
  "trained_on": [], "class": "CLASS_SHARE_ALIKE", "attribution": "Words.", "files": [{f0}]
}}]}}"#
        ),
    )
    .unwrap();
    fs::write(
        &index_v2,
        format!(
            r#"{{"zoo_version": 1, "artifacts": [{{
  "id": "words", "kind": "KIND_LEXICON", "format": "FORMAT_TEXT", "version": "1",
  "license": "CC-BY-SA-4.0", "license_terms": "https://creativecommons.org/licenses/by-sa/4.0/legalcode",
  "trained_on": [], "class": "CLASS_SHARE_ALIKE", "attribution": "Words.", "files": [{f0}],
  "revisions": [{{"date": "2026-06-01", "reason": "Fix typo.", "files": [{f1}]}}]
}}]}}"#
        ),
    )
    .unwrap();

    assert!(run_zoo(&home, &["init", "--dir", proj.to_str().unwrap()]).status.success());

    // Without acceptance, `add` fails and leaves turbo-zoo.yaml empty.
    let denied = run_zoo(
        &home,
        &[
            "--index",
            index_v1.to_str().unwrap(),
            "add",
            "words@1",
            "--dir",
            proj.to_str().unwrap(),
            "--from",
            upstream.to_str().unwrap(),
        ],
    );
    assert!(!denied.status.success());
    assert!(stderr(&denied).contains("CC-BY-SA-4.0"), "{}", stderr(&denied));
    assert!(fs::read_to_string(proj.join("turbo-zoo.yaml")).unwrap().contains("artifacts: []"));

    // With `--accept-terms`, acceptance is recorded and `add` succeeds.
    let ok = run_zoo(
        &home,
        &[
            "--index",
            index_v1.to_str().unwrap(),
            "add",
            "words@1",
            "--accept-terms",
            "--dir",
            proj.to_str().unwrap(),
            "--from",
            upstream.to_str().unwrap(),
        ],
    );
    assert!(ok.status.success(), "{}", stderr(&ok));
    let acc = Acceptances::load(&home.join("acceptances.json")).unwrap();
    assert!(acc.has(&"alice".parse().unwrap(), &Requirement::of(Licence::CcBySa40).unwrap()));

    // `--shippable-only` refuses CLASS_SHARE_ALIKE locks for container baking.
    let ship =
        run_zoo(&home, &["sync", "--lock", proj.join("turbo-zoo.lock.json").to_str().unwrap(), "--shippable-only"]);
    assert!(!ship.status.success());
    assert!(stderr(&ship).contains("--shippable-only"), "{}", stderr(&ship));

    // Plain `lock` against index_v2 keeps original; `lock --upgrade` moves to 2026-06-01.
    let locked_before = fs::read_to_string(proj.join("turbo-zoo.lock.json")).unwrap();
    let plain_lock = run_zoo(&home, &["--index", index_v2.to_str().unwrap(), "lock", "--dir", proj.to_str().unwrap()]);
    assert!(plain_lock.status.success(), "{}", stderr(&plain_lock));
    assert_eq!(fs::read_to_string(proj.join("turbo-zoo.lock.json")).unwrap(), locked_before);

    let upgraded =
        run_zoo(&home, &["--index", index_v2.to_str().unwrap(), "lock", "--upgrade", "--dir", proj.to_str().unwrap()]);
    assert!(upgraded.status.success(), "{}", stderr(&upgraded));
    assert!(stdout(&upgraded).contains("words@1-revision-2026-06-01"), "{}", stdout(&upgraded));

    // Editing turbo-zoo.yaml to `-no-revision` without running `lock` makes `sync --frozen` fail.
    fs::write(proj.join("turbo-zoo.yaml"), "zoo_project_version: 1\nartifacts:\n  - words@1-no-revision\n").unwrap();
    let frozen_fail = run_zoo(&home, &["sync", "--dir", proj.to_str().unwrap(), "--frozen", "--offline"]);
    assert!(!frozen_fail.status.success());
    assert!(stderr(&frozen_fail).contains("out of sync"), "{}", stderr(&frozen_fail));
}

#[test]
fn add_and_lock_warn_once_per_unbundled_head_without_an_encoder() {
    let root = scratch("cli-missing-encoder");
    let home = root.join("home");
    let project = root.join("project");
    let dir = project.to_str().unwrap();
    assert!(run_zoo(&home, &["init", "--dir", dir]).status.success());
    let path = root.join("index.json");
    let index = path.to_str().unwrap();
    let enc = BundleFixture::make("answerdotai/ModernBERT-base", "1", "Apache-2.0", "cli");
    let mut catalog: serde_json::Value = serde_json::from_str(&catalog_with_bundle_head_and_lexicon(&enc)).unwrap();
    let entries = catalog["artifacts"].as_array_mut().unwrap();
    // A tokenizer is a model companion too, but cannot run the head.
    entries.remove(0);
    let mut tokenizer = entries[1].clone();
    tokenizer["id"] = "modernbert-base-tokenizer".into();
    tokenizer["kind"] = "KIND_MODEL".into();
    tokenizer["component"] = "COMPONENT_TOKENIZER".into();
    entries.push(tokenizer);
    let mut bundled = entries[0].clone();
    bundled["id"] = "bundled-head".into();
    bundled["files"][0]["path"] = "manifest.json".into();
    entries.push(bundled);
    let mut second = entries[0].clone();
    second["id"] = "other-head".into();
    second["trained_on"] = serde_json::json!([]);
    entries.push(second);
    fs::write(&path, serde_json::to_vec(&catalog).unwrap()).unwrap();

    for args in
        [&["add", "polarity-head", "other-head", "bundled-head", "--no-fetch"][..], &["lock"], &["lock", "--upgrade"]]
    {
        let out = run_zoo(&home, &[&["--index", index][..], args, &["--dir", dir]].concat());
        assert!(out.status.success(), "{args:?}: {}", stderr(&out));
        assert!(stdout(&out).contains("modernbert-base-tokenizer@1-no-revision"), "{}", stdout(&out));
        assert!(!stdout(&out).contains("warning"));
        assert_eq!(
            stderr(&out).lines().collect::<Vec<_>>(),
            [
                "warning: other-head: no base encoder in the index (trained_on: none)",
                "warning: polarity-head: no base encoder in the index (trained_on: MASC 3.0.0, answerdotai/ModernBERT-base)",
            ],
            "{args:?}"
        );
    }
}
