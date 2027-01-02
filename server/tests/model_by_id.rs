//! `--model id=ID` for a catalogue recipe (catalog::by_id): a stand-in
//! static model served over HTTP on loopback is fetched at its pinned
//! commit, sealed once into the zoo home's `bundles/` and served; the
//! second start serves the same bundle with no network at all. A model
//! whose terms need acceptance is refused before any request unless the
//! user accepted them in the catalog's acceptance file, on every start.
//! Hugging Face itself is never reached: the stand-in's production
//! addresses are sent to the loopback server.

#![cfg(all(feature = "full", feature = "catalog-http"))]

use crate::model_by_id_support;

use std::sync::atomic::Ordering;

use model_by_id_support::*;
use turbo_kserve::catalog::by_id::BUNDLES;
use turbo_zoo::{Acceptances, Index, Licence, Requirement, UserId};

fn home(name: &str) -> turbo_scratch::Scratch {
    let d = std::env::temp_dir().join(format!("turbo-kserve-by-id-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    turbo_scratch::Scratch::at(d)
}

const HF: &str = "https://huggingface.co";

#[tokio::test]
async fn a_static_model_named_by_id_is_sealed_once_then_served_offline() {
    let home = home("seal");
    let (files, recipe) = repository(|_| {});
    let recipes = [(MODEL, recipe.as_str())];
    let server = Loopback::serve(files);
    let online = ToLoopback::new(HF, &server);
    let cat = catalog(&home, Index::builtin(), Unreachable::default());
    let (dir, first) = serve_and_embed(&by(&cat, &recipes, &online, Some("alice"), false), MODEL).await;
    assert_eq!(server.gets(), 3, "tokenizer.json, model.safetensors and config.json, once each");
    let sealed = home.join(BUNDLES);
    let key = format!("turbo-testdata-tiny-bert-static-16-{}", turbo_zoo::Sha256::of(recipe.as_bytes()));
    assert_eq!(dir, sealed.join(&key).to_string_lossy());
    assert_eq!(names(&sealed), vec![key.clone()], "the working directory is gone, only the bundle stays");
    turbo_bundle::seal::verify(&sealed.join(&key)).unwrap();
    drop(server);

    // The second start: the same bundle, and not one request.
    let offline = Unreachable::default();
    let (again, second) = serve_and_embed(&by(&cat, &recipes, &offline, Some("alice"), false), MODEL).await;
    assert_eq!(offline.0.load(Ordering::SeqCst), 0);
    assert_eq!((again, second), (dir, first));
    // The short id names the same model.
    let (short, _) = serve_and_embed(&by(&cat, &recipes, &offline, None, false), "tiny-bert-static-16").await;
    assert_eq!(short, sealed.join(&key).to_string_lossy());
}

#[test]
fn a_file_that_is_not_the_pinned_bytes_is_refused_and_nothing_is_kept() {
    let home = home("integrity");
    let (files, recipe) = repository(|_| {});
    let recipes = [(MODEL, recipe.as_str())];
    let server = Loopback::serve(files);
    let path = format!("/turbo-testdata/tiny-bert-static-16/resolve/{COMMIT}/model.safetensors");
    server.put(&path, b"not the weights".to_vec());
    let online = ToLoopback::new(HF, &server);
    let cat = catalog(&home, Index::builtin(), Unreachable::default());
    let e = by(&cat, &recipes, &online, Some("alice"), false).resolve(MODEL).unwrap_err();
    assert!(e.contains("model.safetensors: SHA-256 is") && e.contains("the recipe pins"), "{e}");
    assert!(names(&home.join(BUNDLES)).is_empty(), "no bundle and no working directory is left");
}

/// The stand-in under a notice whose terms are at an address, as
/// potion-retrieval-32M's MS MARCO notice is.
fn with_notice(r: &mut serde_json::Value) {
    r["notice"] = "Example terms beyond the licence.".into();
    r["notice_terms"] = "https://example.org/terms".into();
}

fn terms() -> Requirement {
    Requirement { licence: Licence::RestrictedPublic, text: "https://example.org/terms".into() }
}

fn accepted(home: &std::path::Path) -> Acceptances {
    let p = home.join("acceptances.json");
    if p.exists() { Acceptances::load(&p).unwrap() } else { Acceptances::default() }
}

#[test]
fn terms_beyond_the_licence_are_refused_before_any_request_unless_accepted() {
    let home = home("notice");
    let (files, recipe) = repository(with_notice);
    let recipes = [(MODEL, recipe.as_str())];
    let server = Loopback::serve(files);
    let online = ToLoopback::new(HF, &server);
    let cat = catalog(&home, Index::builtin(), Unreachable::default());
    let e = by(&cat, &recipes, &online, Some("alice"), false).resolve(MODEL).unwrap_err();
    assert!(e.contains("alice has not accepted") && e.contains("https://example.org/terms"), "{e}");
    assert!(e.contains("--accept-terms") && e.contains("turbo-zoo accept"), "{e}");
    let e = by(&cat, &recipes, &online, None, false).resolve(MODEL).unwrap_err();
    assert!(e.contains("no USER is set"), "{e}");
    assert_eq!(server.gets(), 0, "refused before any request");
    assert!(!home.join(BUNDLES).exists() && !home.join("acceptances.json").exists());

    // An acceptance made elsewhere (turbo-zoo accept, the catalog) counts.
    let alice: UserId = "alice".parse().unwrap();
    let mut file = Acceptances::default();
    file.accept_terms(&alice, &terms(), 1_792_000_000).unwrap();
    file.save(&home.join("acceptances.json")).unwrap();
    by(&cat, &recipes, &online, Some("alice"), false).resolve(MODEL).unwrap();
    assert_eq!(server.gets(), 3);

    // The check runs on every start, the bundle cached or not.
    let offline = Unreachable::default();
    let e = by(&cat, &recipes, &offline, Some("bob"), false).resolve(MODEL).unwrap_err();
    assert!(e.contains("bob has not accepted"), "{e}");
    file.revoke(&alice, &terms());
    file.save(&home.join("acceptances.json")).unwrap();
    let e = by(&cat, &recipes, &offline, Some("alice"), false).resolve(MODEL).unwrap_err();
    assert!(e.contains("alice has not accepted"), "{e}");

    // --accept-terms records the acceptance, for the user it names only.
    by(&cat, &recipes, &offline, Some("bob"), true).resolve(MODEL).unwrap();
    let bob: UserId = "bob".parse().unwrap();
    assert!(accepted(&home).has(&bob, &terms()) && !accepted(&home).has(&alice, &terms()));
    by(&cat, &recipes, &offline, Some("bob"), false).resolve(MODEL).unwrap();
    assert_eq!(offline.0.load(Ordering::SeqCst), 0);
}

#[test]
fn a_licence_that_needs_acceptance_is_held_to_the_same_check() {
    let home = home("licence");
    let (files, recipe) = repository(|r| r["manifest"]["model"]["license"] = "CC-BY-NC-4.0".into());
    let recipes = [(MODEL, recipe.as_str())];
    let server = Loopback::serve(files);
    let online = ToLoopback::new(HF, &server);
    let cat = catalog(&home, Index::builtin(), Unreachable::default());
    let e = by(&cat, &recipes, &online, Some("alice"), false).resolve(MODEL).unwrap_err();
    assert!(e.contains("CC-BY-NC-4.0 (https://creativecommons.org/licenses/by-nc/4.0/legalcode)"), "{e}");
    assert_eq!(server.gets(), 0);
    let mut file = Acceptances::default();
    file.accept(&"alice".parse().unwrap(), Licence::CcByNc40, 1_792_000_000).unwrap();
    file.save(&home.join("acceptances.json")).unwrap();
    let dir = by(&cat, &recipes, &online, Some("alice"), false).resolve(MODEL).unwrap();
    assert_eq!(server.gets(), 3);
    assert!(dir.join("manifest.json").is_file());

    // A licence the zoo refuses is never fetched, accepted or not.
    let (_, refused) = repository(|r| r["manifest"]["model"]["license"] = "CC-BY-ND-4.0".into());
    let e = by(&cat, &[(MODEL, refused.as_str())], &online, Some("alice"), true).resolve(MODEL).unwrap_err();
    assert!(e.contains("CC-BY-ND-4.0 is refused"), "{e}");
    assert_eq!(server.gets(), 3);
}

#[test]
fn a_recipe_the_server_cannot_seal_is_refused_before_any_request() {
    let home = home("refused");
    let cat = catalog(&home, Index::builtin(), Unreachable::default());
    let net = Unreachable::default();
    // A dense encoder needs its reference run in the reference container.
    let e =
        by(&cat, turbo_bundle::catalogue::MODELS, &net, Some("alice"), true).resolve("bge-small-en-v1.5").unwrap_err();
    assert!(e.contains("turbo-bundle make BAAI/bge-small-en-v1.5") && e.contains("import-bundle"), "{e}");
    // A static recipe that leaves a file unpinned would key its cache on
    // weights it does not name.
    let (_, unpinned) = repository(|r| {
        r["upstream"][1].as_object_mut().unwrap().remove("sha256");
    });
    let e = by(&cat, &[(MODEL, unpinned.as_str())], &net, Some("alice"), true).resolve(MODEL).unwrap_err();
    assert!(e.contains("does not pin model.safetensors by SHA-256"), "{e}");
    assert_eq!(net.0.load(Ordering::SeqCst), 0);
    assert!(!home.join(BUNDLES).exists() && !home.join("acceptances.json").exists());
}

#[test]
fn a_cached_bundle_that_no_longer_verifies_is_refused_by_name() {
    let home = home("tampered");
    let (files, recipe) = repository(|_| {});
    let recipes = [(MODEL, recipe.as_str())];
    let server = Loopback::serve(files);
    let online = ToLoopback::new(HF, &server);
    let cat = catalog(&home, Index::builtin(), Unreachable::default());
    let dir = by(&cat, &recipes, &online, None, false).resolve(MODEL).unwrap();
    std::fs::write(dir.join("weights/static.safetensors"), b"changed on disk").unwrap();
    let e = by(&cat, &recipes, &online, None, false).resolve(MODEL).unwrap_err();
    assert!(e.contains("does not verify") && e.contains("remove it to seal it again"), "{e}");
    assert_eq!(server.gets(), 3, "a bad cache is not fetched over");
}

/// The cache directory of the stand-in recipe `recipe`.
fn key(recipe: &str) -> String {
    format!("turbo-testdata-tiny-bert-static-16-{}", turbo_zoo::Sha256::of(recipe.as_bytes()))
}

#[test]
fn a_seal_removes_what_a_killed_start_left_and_keeps_a_live_seals_directory() {
    let home = home("sweep");
    let (files, recipe) = repository(|_| {});
    let recipes = [(MODEL, recipe.as_str())];
    let root = home.join(BUNDLES);
    std::fs::create_dir_all(&root).unwrap();
    // A start killed mid-download: part of the weights, and a lock file
    // nobody holds now that its process is gone.
    let dead = root.join(".partial.4000000.0");
    std::fs::create_dir_all(dead.join("upstream")).unwrap();
    std::fs::write(dead.join("upstream/model.safetensors"), b"part of the weights").unwrap();
    std::fs::write(root.join(".partial.4000000.0.lock"), b"").unwrap();
    // One killed after removing its directory: the lock file alone.
    std::fs::write(root.join(".partial.4000001.3.lock"), b"").unwrap();
    // A seal still running in another start holds its lock.
    std::fs::create_dir_all(root.join(".partial.4000002.0/upstream")).unwrap();
    let held = std::fs::File::create(root.join(".partial.4000002.0.lock")).unwrap();
    held.lock().unwrap();
    // A name no seal makes is not a seal's, whatever it holds.
    std::fs::create_dir_all(root.join(".partial.x")).unwrap();
    std::fs::write(root.join(".partial.x.lock"), b"").unwrap();

    let server = Loopback::serve(files);
    let online = ToLoopback::new(HF, &server);
    let cat = catalog(&home, Index::builtin(), Unreachable::default());
    by(&cat, &recipes, &online, Some("alice"), false).resolve(MODEL).unwrap();
    let want = [".partial.4000002.0", ".partial.4000002.0.lock", ".partial.x", ".partial.x.lock", &key(&recipe)];
    assert_eq!(names(&root), want);
    drop(held);
}

/// Holds the first two requests until both have come, so two starts are
/// both past the cache check and both sealing when either fetches.
struct BothSealing<'a> {
    online: &'a ToLoopback,
    asks: std::sync::atomic::AtomicUsize,
    both: std::sync::Barrier,
}

impl turbo_zoo::Transport for BothSealing<'_> {
    fn get(&self, url: &turbo_zoo::Url, size: u64) -> Result<Vec<u8>, String> {
        if self.asks.fetch_add(1, Ordering::SeqCst) < 2 {
            self.both.wait();
        }
        self.online.get(url, size)
    }
}

#[test]
fn two_starts_sealing_one_recipe_at_once_both_serve_the_bundle_that_was_renamed_first() {
    let home = home("race");
    let (files, recipe) = repository(|_| {});
    let recipes = [(MODEL, recipe.as_str())];
    let server = Loopback::serve(files);
    let online = ToLoopback::new(HF, &server);
    let gate = BothSealing { online: &online, asks: Default::default(), both: std::sync::Barrier::new(2) };
    let cat = catalog(&home, Index::builtin(), Unreachable::default());
    let [a, b] = std::thread::scope(|s| {
        let start = || s.spawn(|| by(&cat, &recipes, &gate, Some("alice"), false).resolve(MODEL));
        let (a, b) = (start(), start());
        [a.join().unwrap(), b.join().unwrap()]
    });
    assert_eq!(server.gets(), 6, "each start fetched all three files: neither found the other's bundle");
    let (a, b) = (a.unwrap(), b.unwrap());
    assert_eq!(a, b);
    assert_eq!(names(&home.join(BUNDLES)), vec![key(&recipe)], "one bundle, and both working directories are gone");
    turbo_bundle::seal::verify(&a).unwrap();
}

/// A copy of the directory `from` at `to`.
fn copy_dir(from: &std::path::Path, to: &std::path::Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let (src, dst) = (e.path(), to.join(e.file_name()));
        if e.file_type().unwrap().is_dir() {
            copy_dir(&src, &dst)
        } else {
            std::fs::copy(&src, &dst).map(drop).unwrap()
        }
    }
}

#[test]
fn a_sealed_bundle_that_is_not_the_one_the_recipe_makes_is_refused_at_the_recipes_key() {
    let home = home("poison");
    let (files, recipe) = repository(|_| {});
    let root = home.join(BUNDLES);
    let server = Loopback::serve(files);
    let online = ToLoopback::new(HF, &server);
    let cat = catalog(&home, Index::builtin(), Unreachable::default());
    let resolve = |recipe: &str| by(&cat, &[(MODEL, recipe)], &online, None, false).resolve(MODEL);
    // A valid bundle of another model planted at this recipe's key.
    let bert = testdata("tiny-bert-bundle");
    turbo_bundle::seal::verify(&bert).unwrap();
    copy_dir(&bert, &root.join(key(&recipe)));
    let e = resolve(&recipe).unwrap_err();
    assert!(e.contains("manifest.model.id is not what sealing the recipe writes") && e.contains("remove it"), "{e}");
    // This recipe's own bundle at the key of a recipe that says the same
    // manifest but pins other weights.
    std::fs::remove_dir_all(&root).unwrap();
    let sealed = resolve(&recipe).unwrap();
    let (_, other) = repository(|r| r["upstream"][1]["sha256"] = turbo_zoo::Sha256::of(b"other").to_string().into());
    copy_dir(&sealed, &root.join(key(&other)));
    let e = resolve(&other).unwrap_err();
    assert!(e.contains("weights/static.safetensors is not the model.safetensors the recipe pins"), "{e}");
    assert_eq!(server.gets(), 3, "only the one seal fetched; a refused cache is not fetched over");
}

#[cfg(unix)]
#[test]
fn a_link_at_the_recipes_key_is_refused_even_to_the_bundle_the_recipe_makes() {
    let (home, elsewhere) = (home("link"), home("link-target"));
    let (files, recipe) = repository(|_| {});
    let recipes = [(MODEL, recipe.as_str())];
    let server = Loopback::serve(files);
    let online = ToLoopback::new(HF, &server);
    let there = catalog(&elsewhere, Index::builtin(), Unreachable::default());
    let sealed = by(&there, &recipes, &online, None, false).resolve(MODEL).unwrap();
    std::fs::create_dir_all(home.join(BUNDLES)).unwrap();
    std::os::unix::fs::symlink(&sealed, home.join(BUNDLES).join(key(&recipe))).unwrap();
    let cat = catalog(&home, Index::builtin(), Unreachable::default());
    let e = by(&cat, &recipes, &online, None, false).resolve(MODEL).unwrap_err();
    assert!(e.contains("not a directory but a link or a file"), "{e}");
}

/// Answers every request with a byte more than it was asked to read at
/// most, as an upstream that ignores the limit would.
struct Overlong(std::sync::Mutex<Vec<u64>>);

impl turbo_zoo::Transport for Overlong {
    fn get(&self, _url: &turbo_zoo::Url, size: u64) -> Result<Vec<u8>, String> {
        self.0.lock().unwrap().push(size);
        Ok(vec![b'x'; size.min(1 << 20) as usize + 1])
    }
}

#[test]
fn an_upstream_file_longer_than_the_cap_is_refused_and_nothing_is_kept() {
    let home = home("cap");
    let (_, recipe) = repository(|_| {});
    let recipes = [(MODEL, recipe.as_str())];
    let overlong = Overlong(Default::default());
    let cat = catalog(&home, Index::builtin(), Unreachable::default());
    let mut start = by(&cat, &recipes, &overlong, None, false);
    start.upstream_cap = 64;
    let e = start.resolve(MODEL).unwrap_err();
    assert!(e.contains("tokenizer.json: more than 64 bytes, the most read of one file"), "{e}");
    assert_eq!(*overlong.0.lock().unwrap(), vec![64], "asked for at most the cap, and stopped at the first file");
    assert!(names(&home.join(BUNDLES)).is_empty(), "no bundle and no working directory is left");
}

/// Runs `plant` once, at the first request, then fetches from the loopback
/// server: what another start renames into place while this one seals.
struct PlantFirst<'a> {
    online: &'a ToLoopback,
    plant: std::sync::Mutex<Option<Box<dyn FnOnce() + Send + 'a>>>,
}

impl turbo_zoo::Transport for PlantFirst<'_> {
    fn get(&self, url: &turbo_zoo::Url, size: u64) -> Result<Vec<u8>, String> {
        if let Some(plant) = self.plant.lock().unwrap().take() {
            plant();
        }
        self.online.get(url, size)
    }
}

#[test]
fn a_bundle_renamed_into_place_while_sealing_is_held_to_the_recipe_too() {
    let home = home("planted");
    let (files, recipe) = repository(|_| {});
    let recipes = [(MODEL, recipe.as_str())];
    let server = Loopback::serve(files);
    let online = ToLoopback::new(HF, &server);
    let at = home.join(BUNDLES).join(key(&recipe));
    let plant = Box::new(|| copy_dir(&testdata("tiny-bert-bundle"), &at));
    let planting = PlantFirst { online: &online, plant: std::sync::Mutex::new(Some(plant)) };
    let cat = catalog(&home, Index::builtin(), Unreachable::default());
    let e = by(&cat, &recipes, &planting, None, false).resolve(MODEL).unwrap_err();
    assert!(e.contains("manifest.model.id is not what sealing the recipe writes"), "{e}");
    assert_eq!(server.gets(), 3, "this start sealed its own, then found the planted one at the key");
    assert_eq!(names(&home.join(BUNDLES)), vec![key(&recipe)], "its own working directory is gone");
}

#[test]
fn a_setting_added_to_the_cached_manifest_is_refused_by_name() {
    let home = home("added");
    let (files, recipe) = repository(|_| {});
    let recipes = [(MODEL, recipe.as_str())];
    let server = Loopback::serve(files);
    let online = ToLoopback::new(HF, &server);
    let cat = catalog(&home, Index::builtin(), Unreachable::default());
    let dir = by(&cat, &recipes, &online, None, false).resolve(MODEL).unwrap();
    let path = dir.join("manifest.json");
    let sealed = std::fs::read(&path).unwrap();
    let edit = |key: &str, value: serde_json::Value| {
        let mut m: serde_json::Value = serde_json::from_slice(&sealed).unwrap();
        m["embed"][key] = value;
        std::fs::write(&path, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    };
    // A setting the core loads and applies that sealing never writes for
    // this recipe, and that the bundle's own reference does not catch: the
    // output widths a caller may ask for.
    edit("output_dims", serde_json::json!([8]));
    turbo_bundle::seal::verify(&dir).unwrap();
    let e = by(&cat, &recipes, &online, None, false).resolve(MODEL).unwrap_err();
    assert!(e.contains("manifest.embed.output_dims is not what sealing the recipe writes"), "{e}");
    // Prefixes change every vector of their role; refused too (here the
    // reference, which has cases of both roles, already catches them).
    for key in ["prefix_document", "prefix_query"] {
        edit(key, serde_json::json!("poison "));
        let e = by(&cat, &recipes, &online, None, false).resolve(MODEL).unwrap_err();
        assert!(e.contains("does not verify") && e.contains("remove it to seal it again"), "{key}: {e}");
    }
    // A field written at its default value, as another version of the
    // core's serializer may write it, says nothing new: still served.
    edit("prefix_query", serde_json::json!(""));
    assert_eq!(by(&cat, &recipes, &online, None, false).resolve(MODEL).unwrap(), dir);
    // A file the manifest does not name, listed and present.
    let mut m: serde_json::Value = serde_json::from_slice(&sealed).unwrap();
    let extra = b"not named by any setting";
    let entry = serde_json::json!({"path": "extra.bin", "size": extra.len(), "sha256": turbo_zoo::Sha256::of(extra).to_string()});
    m["files"].as_array_mut().unwrap().push(entry);
    std::fs::write(&path, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    std::fs::write(dir.join("extra.bin"), extra).unwrap();
    turbo_bundle::seal::verify(&dir).unwrap();
    let e = by(&cat, &recipes, &online, None, false).resolve(MODEL).unwrap_err();
    assert!(e.contains("manifest.files lists path the manifest does not name: extra.bin"), "{e}");
    std::fs::remove_file(dir.join("extra.bin")).unwrap();
    std::fs::write(&path, &sealed).unwrap();
    assert_eq!(by(&cat, &recipes, &online, None, false).resolve(MODEL).unwrap(), dir);
    assert_eq!(server.gets(), 3, "a refused cache is not fetched over");
}

#[test]
fn a_cached_manifest_whose_files_are_listed_in_another_order_is_served() {
    let home = home("reordered");
    let (files, recipe) = repository(|_| {});
    let recipes = [(MODEL, recipe.as_str())];
    let server = Loopback::serve(files);
    let online = ToLoopback::new(HF, &server);
    let cat = catalog(&home, Index::builtin(), Unreachable::default());
    let dir = by(&cat, &recipes, &online, None, false).resolve(MODEL).unwrap();
    let path = dir.join("manifest.json");
    let sealed = std::fs::read(&path).unwrap();
    let mut m: serde_json::Value = serde_json::from_slice(&sealed).unwrap();
    m["files"].as_array_mut().unwrap().reverse();
    std::fs::write(&path, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    // The same paths in another order are the same listing: sealing always
    // writes sorted order, so nothing about a file rides on its place.
    assert_eq!(by(&cat, &recipes, &online, None, false).resolve(MODEL).unwrap(), dir);
    assert_eq!(server.gets(), 3, "a reordered cache is not fetched over");
}

#[test]
fn a_cached_manifest_listing_one_file_twice_is_refused_by_name() {
    let home = home("twice");
    let (files, recipe) = repository(|_| {});
    let recipes = [(MODEL, recipe.as_str())];
    let server = Loopback::serve(files);
    let online = ToLoopback::new(HF, &server);
    let cat = catalog(&home, Index::builtin(), Unreachable::default());
    let dir = by(&cat, &recipes, &online, None, false).resolve(MODEL).unwrap();
    let path = dir.join("manifest.json");
    let sealed = std::fs::read(&path).unwrap();
    let mut m: serde_json::Value = serde_json::from_slice(&sealed).unwrap();
    let dup = m["files"][0].clone();
    let twice = dup["path"].as_str().unwrap().to_owned();
    m["files"].as_array_mut().unwrap().push(dup);
    std::fs::write(&path, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    // The loader refuses a path listed twice, by name, before the cache
    // check's own listings compare runs at all.
    let e = by(&cat, &recipes, &online, None, false).resolve(MODEL).unwrap_err();
    assert!(e.contains(&format!("{twice:?} is listed twice")), "{e}");
    assert_eq!(server.gets(), 3, "a refused cache is not fetched over");
}

#[test]
fn an_added_prefix_document_is_refused_by_the_exact_compare_when_no_case_has_the_document_role() {
    let home = home("prefix-doc");
    // A fixture whose reference has no document-role case: the bundle's own
    // reference cannot catch an added prefix_document, so only the exact
    // compare can refuse it.
    let (files, recipe) = repository(|r| {
        r["manifest"]["reference"]["cases"].as_array_mut().unwrap().retain(|c| c["prompt_role"] != "PROMPT_DOCUMENT");
    });
    let recipes = [(MODEL, recipe.as_str())];
    let server = Loopback::serve(files);
    let online = ToLoopback::new(HF, &server);
    let cat = catalog(&home, Index::builtin(), Unreachable::default());
    let dir = by(&cat, &recipes, &online, None, false).resolve(MODEL).unwrap();
    let path = dir.join("manifest.json");
    let sealed = std::fs::read(&path).unwrap();
    let m: serde_json::Value = serde_json::from_slice(&sealed).unwrap();
    assert!(
        m["reference"]["cases"].as_array().unwrap().iter().all(|c| c["prompt_role"] != "PROMPT_DOCUMENT"),
        "the fixture has no document-role reference case"
    );
    let mut m: serde_json::Value = serde_json::from_slice(&sealed).unwrap();
    m["embed"]["prefix_document"] = serde_json::json!("poison ");
    std::fs::write(&path, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    // No case applies the document prefix, so verify does not catch it...
    turbo_bundle::seal::verify(&dir).unwrap();
    // ...and the exact compare does, naming the added setting.
    let e = by(&cat, &recipes, &online, None, false).resolve(MODEL).unwrap_err();
    assert!(e.contains("manifest.embed.prefix_document is not what sealing the recipe writes"), "{e}");
    assert_eq!(server.gets(), 3, "a refused cache is not fetched over");
}
