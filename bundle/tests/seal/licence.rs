use super::*;

/// The zoo's licence classes through the bundle tool (#944): every recipe
/// maps to one, a seal records it, and a class that needs acceptance is
/// fetched only once the caller accepts the licence.

#[test]
fn every_recipe_maps_to_a_licence_class() {
    let mut n = 0;
    for entry in fs::read_dir(root().join("bundle/recipes")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "json") {
            continue;
        }
        let r = Recipe::load(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        turbo_bundle::licence::manifest_class(&r.manifest).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        n += 1;
    }
    assert!(n > 10, "{n} recipes");
}

#[test]
fn a_seal_records_the_class_and_verify_checks_it() {
    let (bundle, out) = sealed("licence-class", |_| {});
    out.unwrap();
    let path = bundle.join("manifest.json");
    let mut m: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(m["model"]["license_class"], json!("CLASS_PERMISSIVE"));

    m["model"]["license_class"] = json!("CLASS_GPL");
    fs::write(&path, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    let e = seal::verify(&bundle).unwrap_err();
    assert!(e.contains("license_class"), "{e}");
    fs::remove_dir_all(bundle.parent().unwrap()).unwrap();
}

#[test]
fn a_seal_under_a_refused_licence_is_refused() {
    let (bundle, out) = sealed("licence-refused", |r| r.manifest["model"]["license"] = json!("CC-BY-ND-4.0"));
    let e = out.unwrap_err();
    assert!(e.contains("CC-BY-ND-4.0") && e.contains("refused"), "{e}");
    assert!(!bundle.join("manifest.json").exists());
    fs::remove_dir_all(bundle.parent().unwrap()).unwrap();
}

/// The upstream files are already there with pinned hashes, so the fetch
/// reads no network.
#[test]
fn a_non_commercial_model_is_fetched_only_once_accepted() {
    let d = scratch("licence-nc");
    let up = upstream(&d);
    let p = tiny_recipe(&d);
    let mut r: Value = serde_json::from_slice(&fs::read(&p).unwrap()).unwrap();
    for u in r["upstream"].as_array_mut().unwrap() {
        let bytes = fs::read(up.join(u["path"].as_str().unwrap())).unwrap();
        u["sha256"] = json!(turbo::bundle::sha256_hex(&bytes));
    }
    r["manifest"]["model"]["license"] = json!("CC-BY-NC-4.0");
    fs::write(&p, serde_json::to_vec_pretty(&r).unwrap()).unwrap();

    let e = turbo_bundle::fetch::fetch(&Recipe::load(&p).unwrap(), &up, false).unwrap_err();
    assert!(e.contains("CC-BY-NC-4.0") && e.contains("--accept-terms"), "{e}");
    assert!(!up.join(turbo_bundle::fetch::PROVENANCE).exists(), "refused before anything is written");

    turbo_bundle::fetch::fetch(&Recipe::load(&p).unwrap(), &up, true).unwrap();
    let got: Value = serde_json::from_slice(&fs::read(up.join(turbo_bundle::fetch::PROVENANCE)).unwrap()).unwrap();
    assert_eq!(got["license_class"], json!("CLASS_LOCAL_ONLY"));
    assert_eq!(got["terms_accepted"], json!(true));
    fs::remove_dir_all(&d).unwrap();
}

/// Every recipe under bundle/recipes, potion's directory included.
fn recipe_files() -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut dirs = vec![root().join("bundle/recipes")];
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                dirs.push(path);
            } else if path.extension().is_some_and(|e| e == "json") {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

/// A recipe and the zoo entry for the same commit of the same repository
/// agree (#1068): both name the same licence, every recipe fetched from
/// its source (no `upstream_written_by` script) pins the bytes the zoo
/// pins at each address both fetch, and a fetch through the recipe asks
/// for what the zoo asks, through the model's own licence or the
/// recipe's `notice`. Where the zoo asks for restricted-data terms,
/// `notice_terms` names the same address, so one acceptance, made with
/// either tool or on the page, covers both.
#[test]
fn a_recipe_asks_at_fetch_for_what_the_zoo_asks_for_the_same_commit() {
    use turbo_zoo::{Index, Licence, Policy};
    let index = Index::builtin();
    let mut checked = Vec::new();
    let mut sha_checked = Vec::new();
    for path in recipe_files() {
        let name = path.strip_prefix(root().join("bundle/recipes")).unwrap().display().to_string();
        let r = Recipe::load(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
        if let Some(script) = &r.upstream_written_by {
            assert!(root().join(script).is_file(), "{name}: upstream_written_by {script} does not exist");
        }
        let (repository, commit) = r.source().unwrap();
        let at = |repo: &str, commit: &str, file: &str| format!("{repo}/resolve/{commit}/{file}");
        let prefix = at(repository, commit, "");
        let Some(a) = index.list().iter().find(|a| a.files.iter().any(|f| f.url.as_str().starts_with(&prefix))) else {
            continue;
        };
        let (licence, class) = turbo_bundle::licence::of(&r.manifest).unwrap();
        assert_eq!(licence, a.license, "{name}: the zoo lists {} under another licence", a.id);
        let needs = a.licences_to_accept(Policy::default());
        assert!(
            needs.is_empty() || class.needs_acceptance(Policy::default()) || r.notice.is_some(),
            "{name}: the zoo asks for {needs:?} before {} is fetched, and this recipe fetches it with nothing to accept",
            a.id
        );
        for n in needs.iter().filter(|n| n.licence == Licence::RestrictedPublic) {
            assert_eq!(r.notice_terms.as_deref(), Some(n.text.as_str()), "{name}: notice_terms for {}", a.id);
        }
        // Every recipe fetched from its source (not written locally by a
        // reference script) must pin the exact bytes the zoo pins.
        if r.upstream_written_by.is_none() {
            for u in &r.upstream {
                let url =
                    at(u.repository.as_deref().unwrap_or(repository), u.commit.as_deref().unwrap_or(commit), &u.path);
                for f in index.list().iter().flat_map(|a| &a.files).filter(|f| f.url.as_str() == url) {
                    assert_eq!(u.sha256.as_deref(), Some(f.sha256.to_string().as_str()), "{name}: {url}");
                }
            }
            sha_checked.push(name.clone());
        }
        checked.push(name);
    }
    for want in
        ["bge-small-en-v1.5.json", "colbertv2.json", "ms-marco-minilm-l6-v2-rerank.json", "roberta-base-squad2.json"]
    {
        assert!(checked.iter().any(|c| c == want), "{want} has a zoo entry: {checked:?}");
        assert!(sha_checked.iter().any(|c| c == want), "{want} must have its SHA-256s checked: {sha_checked:?}");
    }
}

/// A catalogued model the zoo keeps local-only is refused by name with
/// nothing accepted, before anything is fetched or written, and passes
/// once the user accepted MS MARCO's terms through the zoo's acceptance
/// file (#1068).
#[test]
fn a_catalogued_local_only_model_is_fetched_only_once_its_terms_are_accepted() {
    use turbo_bundle::licence::{Consent, check_notice_with};
    let d = scratch("licence-catalogued");
    let up = d.join("upstream");
    for id in ["BAAI/bge-small-en-v1.5", "cross-encoder/ms-marco-MiniLM-L6-v2"] {
        let r = Recipe::load(Path::new(id)).unwrap();
        let e = turbo_bundle::fetch::fetch(&r, &up, false).unwrap_err();
        assert!(e.contains("https://microsoft.github.io/msmarco/") && e.contains("--accept-terms"), "{id}: {e}");
        assert!(!up.exists(), "{id}: refused before anything is written");

        let user: turbo_zoo::UserId = "alice".parse().unwrap();
        let path = d.join("acceptances.json");
        let consent = Consent { flag: false, store: Some((path.clone(), user.clone())) };
        assert!(check_notice_with(&r, &consent).is_err(), "{id}");
        let marco = turbo_zoo::Requirement {
            licence: turbo_zoo::Licence::RestrictedPublic,
            text: "https://microsoft.github.io/msmarco/".into(),
        };
        let mut acc = turbo_zoo::Acceptances::default();
        acc.accept_terms(&user, &marco, 0).unwrap();
        acc.save(&path).unwrap();
        check_notice_with(&r, &consent).unwrap_or_else(|e| panic!("{id}: {e}"));
        fs::remove_file(&path).unwrap();
    }
    fs::remove_dir_all(&d).unwrap();
}

/// Recipes whose upstream directory is written locally by a reference
/// script are refused by `fetch` and `make` before any network request
/// or filesystem write, naming the script and `turbo-bundle reference`.
#[test]
fn a_script_written_recipe_is_refused_by_fetch_and_make() {
    use std::process::Command;

    let d = scratch("script-written-fetch");
    let up = d.join("upstream");
    let bundle = d.join("bundle");
    let script = "bundle/reference/gliner_encoder.py";
    for file in ["gliner2-base-v1-encoder.json", "gliner-small-v2.1-encoder.json", "glirel-large-v0-encoder.json"] {
        let recipe_path = root().join("bundle/recipes").join(file);
        let r = Recipe::load(&recipe_path).unwrap_or_else(|e| panic!("{file}: {e}"));
        assert_eq!(r.upstream_written_by.as_deref(), Some(script), "{file}");

        let e = turbo_bundle::fetch::plan(&r).unwrap_err();
        assert!(e.contains(script) && e.contains("turbo-bundle reference"), "{file}: {e}");

        let e = turbo_bundle::fetch::fetch(&r, &up, true).unwrap_err();
        assert!(e.contains(script) && e.contains("turbo-bundle reference"), "{file}: {e}");
        assert!(!up.exists(), "{file}: refused before writing upstream");

        let out = Command::new(env!("CARGO_BIN_EXE_turbo-bundle"))
            .args(["fetch", "--accept-terms", recipe_path.to_str().unwrap(), up.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(!out.status.success(), "{file}: CLI fetch must fail");
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(stderr.contains(script) && stderr.contains("turbo-bundle reference"), "{file}: {stderr}");
        assert!(!up.exists(), "{file}: CLI fetch must not create upstream");

        let out = Command::new(env!("CARGO_BIN_EXE_turbo-bundle"))
            .args([
                "make",
                "--accept-terms",
                recipe_path.to_str().unwrap(),
                up.to_str().unwrap(),
                bundle.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(!out.status.success(), "{file}: CLI make must fail");
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(stderr.contains(script) && stderr.contains("turbo-bundle reference"), "{file}: {stderr}");
        assert!(!up.exists() && !bundle.exists(), "{file}: CLI make must not create directories");
    }
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn an_invalid_upstream_written_by_path_is_refused_at_recipe_load() {
    use std::process::Command;

    let d = scratch("invalid-script-path");
    let p = tiny_recipe(&d);
    let base: Value = serde_json::from_slice(&fs::read(&p).unwrap()).unwrap();
    for bad in ["", "/abs/script.py", "../escape.py", "a/../b.py"] {
        let mut r = base.clone();
        r["upstream_written_by"] = json!(bad);
        fs::write(&p, serde_json::to_vec_pretty(&r).unwrap()).unwrap();
        let e = Recipe::load(&p).unwrap_err();
        assert!(e.contains("relative path"), "{bad:?}: {e}");
    }
    // An absolute path is outside the repo. The CLI refuses it at load,
    // before a download or a directory.
    let mut r = base.clone();
    r["upstream_written_by"] = json!("/abs/script.py");
    fs::write(&p, serde_json::to_vec_pretty(&r).unwrap()).unwrap();
    let up = d.join("upstream");
    let out = Command::new(env!("CARGO_BIN_EXE_turbo-bundle"))
        .args(["fetch", "--accept-terms", p.to_str().unwrap(), up.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("relative path"), "{stderr}");
    assert!(!stderr.contains("SHA-256") && !stderr.contains("GET "), "{stderr}");
    assert!(!up.exists());
    fs::remove_dir_all(&d).unwrap();
}

/// Omitting the field leaves the recipe fetchable. A typo in the field
/// name is an unknown field, so load fails and nothing is fetched. A
/// different script, or a relative path that names no file in this repo,
/// is refused by fetch and make before a directory exists.
#[test]
fn a_missing_mistyped_or_other_script_marker_does_not_silently_fetch() {
    use std::process::Command;

    let d = scratch("script-marker-boundaries");
    let up = upstream(&d);
    let p = tiny_recipe(&d);
    let mut omitted: Value = serde_json::from_slice(&fs::read(&p).unwrap()).unwrap();
    assert!(omitted.get("upstream_written_by").is_none());
    for u in omitted["upstream"].as_array_mut().unwrap() {
        let bytes = fs::read(up.join(u["path"].as_str().unwrap())).unwrap();
        u["sha256"] = json!(turbo::bundle::sha256_hex(&bytes));
    }
    fs::write(&p, serde_json::to_vec_pretty(&omitted).unwrap()).unwrap();
    let loaded = Recipe::load(&p).unwrap();
    assert!(loaded.upstream_written_by.is_none());
    assert!(!turbo_bundle::fetch::plan(&loaded).unwrap().is_empty());
    turbo_bundle::fetch::fetch(&loaded, &up, true).unwrap();
    assert!(up.join(turbo_bundle::fetch::PROVENANCE).exists());

    let fresh = d.join("not-fetched");
    let mut typo = omitted.clone();
    typo.as_object_mut().unwrap().insert("upstream_writen_by".into(), json!("bundle/reference/gliner_encoder.py"));
    fs::write(&p, serde_json::to_vec_pretty(&typo).unwrap()).unwrap();
    let e = Recipe::load(&p).unwrap_err();
    assert!(e.contains("unknown field") && e.contains("upstream_writen_by"), "{e}");
    let out = Command::new(env!("CARGO_BIN_EXE_turbo-bundle"))
        .args(["fetch", "--accept-terms", p.to_str().unwrap(), fresh.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("unknown field") && stderr.contains("upstream_writen_by"), "{stderr}");
    assert!(!stderr.contains("SHA-256") && !stderr.contains("GET "), "{stderr}");
    assert!(!fresh.exists());

    let bundle = d.join("bundle");
    for script in ["bundle/reference/cut.py", "not/in/this/repo.py"] {
        let mut r = omitted.clone();
        r["upstream_written_by"] = json!(script);
        fs::write(&p, serde_json::to_vec_pretty(&r).unwrap()).unwrap();
        let loaded = Recipe::load(&p).unwrap_or_else(|e| panic!("{script}: {e}"));
        assert_eq!(loaded.upstream_written_by.as_deref(), Some(script), "{script}");
        let e = turbo_bundle::fetch::plan(&loaded).unwrap_err();
        assert!(e.contains(script) && e.contains("turbo-bundle reference"), "{script}: {e}");
        let e = turbo_bundle::fetch::fetch(&loaded, &fresh, true).unwrap_err();
        assert!(e.contains(script) && e.contains("turbo-bundle reference"), "{script}: {e}");
        assert!(!fresh.exists(), "{script}");

        let out = Command::new(env!("CARGO_BIN_EXE_turbo-bundle"))
            .args(["fetch", "--accept-terms", p.to_str().unwrap(), fresh.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(!out.status.success(), "{script}");
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(stderr.contains(script) && stderr.contains("turbo-bundle reference"), "{script}: {stderr}");
        assert!(!fresh.exists(), "{script}");

        let out = Command::new(env!("CARGO_BIN_EXE_turbo-bundle"))
            .args(["make", "--accept-terms", p.to_str().unwrap(), fresh.to_str().unwrap(), bundle.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(!out.status.success(), "{script}");
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(stderr.contains(script) && stderr.contains("turbo-bundle reference"), "{script}: {stderr}");
        assert!(!fresh.exists() && !bundle.exists(), "{script}");
    }
    fs::remove_dir_all(&d).unwrap();
}
