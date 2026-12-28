//! Which model an id names (`find`) and where a sealed recipe is kept.

use std::path::{Path, PathBuf};

use turbo_zoo::import::{BundleImport, Described, add_revision_to, add_to};
use turbo_zoo::{Artifact, Format, Index, Kind, ModelType};

use super::{Found, find};

fn testdata(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata").join(name)
}

/// The zoo entry of a test bundle under `id`.
fn entry(bundle: &str, id: &str) -> Artifact {
    let described = Described {
        license_terms: "https://example.org/LICENSE".parse().unwrap(),
        trained_on: Vec::new(),
        attribution: Some("Example attribution.".into()),
        origin: None,
        component: None,
        language: None,
    };
    let spec =
        BundleImport { id: id.parse().unwrap(), base: format!("https://example.org/{id}").parse().unwrap(), described };
    turbo_zoo::import::bundle(&testdata(bundle), spec).unwrap()
}

/// The tiny static bundle (`turbo-testdata/tiny-bert-static-16`) as zoo
/// entries of the ids given, and the tiny BERT one (`turboembed/tiny-bert`).
fn zoo(static_ids: &[&str]) -> Index {
    let mut all: Vec<Artifact> = static_ids.iter().map(|id| entry("tiny-static-bundle", id)).collect();
    all.push(entry("tiny-bert-bundle", "tiny-bert"));
    Index::parse(Index::to_canonical_json(&all).as_bytes()).unwrap()
}

const RECIPES: &[(&str, &str)] = &[("example/potion-test", "{}"), ("other/tiny-bert-static-16", "{}")];

fn bundle_id(f: Result<Found<'_>, String>) -> String {
    match f {
        Ok(Found::Bundle(a)) => a.id.to_string(),
        other => panic!("{other:?} is not a zoo bundle"),
    }
}

#[test]
fn a_zoo_id_a_model_id_and_its_last_component_name_the_zoo_bundle() {
    let index = zoo(&["tiny-static"]);
    assert_eq!(bundle_id(find("tiny-static", &index, &[])), "tiny-static");
    assert_eq!(bundle_id(find("turbo-testdata/tiny-bert-static-16", &index, &[])), "tiny-static");
    assert_eq!(bundle_id(find("tiny-bert", &index, &[])), "tiny-bert");
    assert_eq!(bundle_id(find("turboembed/tiny-bert", &index, &[])), "tiny-bert");
}

#[test]
fn a_recipe_is_named_by_its_id_or_last_component_and_a_zoo_bundle_of_the_same_model_wins() {
    let index = zoo(&["tiny-static"]);
    for id in ["example/potion-test", "potion-test"] {
        match find(id, &index, RECIPES) {
            Ok(Found::Recipe(m, _)) => assert_eq!(m, "example/potion-test"),
            other => panic!("{id}: {other:?}"),
        }
    }
    // The zoo's sealed bundle of a model is served before its recipe.
    let recipes = [("turbo-testdata/tiny-bert-static-16", "{}")];
    assert_eq!(bundle_id(find("turbo-testdata/tiny-bert-static-16", &index, &recipes)), "tiny-static");
}

#[test]
fn an_ambiguous_id_is_refused_naming_every_candidate() {
    let index = zoo(&["tiny-static"]);
    // The zoo bundle's model and a recipe share the last component.
    let e = find("tiny-bert-static-16", &index, RECIPES).unwrap_err();
    assert!(e.contains("other/tiny-bert-static-16") && e.contains("turbo-testdata/tiny-bert-static-16"), "{e}");
    // The whole id still names one.
    assert_eq!(bundle_id(find("turbo-testdata/tiny-bert-static-16", &index, RECIPES)), "tiny-static");
    // Two zoo bundles of one model: each zoo id is named.
    let two = zoo(&["tiny-static-a", "tiny-static-b"]);
    let e = find("turbo-testdata/tiny-bert-static-16", &two, &[]).unwrap_err();
    assert!(e.contains("tiny-static-a") && e.contains("tiny-static-b") && e.contains("zoo id"), "{e}");
    assert_eq!(bundle_id(find("tiny-static-b", &two, &[])), "tiny-static-b");
}

#[test]
fn a_zoo_artifact_that_is_no_encoder_bundle_is_refused() {
    let builtin = Index::builtin();
    let e = find("baai-bge-small-en-v1.5", &builtin, &[]).unwrap_err();
    assert!(e.contains("KIND_MODEL FORMAT_SAFETENSORS") && e.contains("not an encoder bundle"), "{e}");
}

#[test]
fn a_bundle_of_heads_in_the_zoo_is_served_by_its_zoo_id() {
    // `turbo-train-head assemble` lists its bundles as analysis artifacts,
    // KIND_HEAD or KIND_MODEL in safetensors with the bundle's manifest
    // among their files (MASC POS, UD English EWT, #4457, #4461).
    let listed = |id: &str, kind: Kind| {
        let mut a = entry("tiny-bert-bundle", id);
        (a.model_type, a.kind, a.format, a.bundle) = (ModelType::AnalysisArtifact, kind, Format::Safetensors, None);
        a
    };
    let mut loose = listed("tiny-loose", Kind::Head);
    loose.files.retain(|f| f.path.as_str() != "manifest.json");
    let all =
        [listed("tiny-head", Kind::Head), listed("tiny-model", Kind::Model), listed("tiny-lexicon", Kind::Lexicon)];
    let index = Index::parse(Index::to_canonical_json(&[all.as_slice(), &[loose]].concat()).as_bytes()).unwrap();
    assert_eq!(bundle_id(find("tiny-head", &index, RECIPES)), "tiny-head");
    assert_eq!(bundle_id(find("tiny-model", &index, RECIPES)), "tiny-model");
    // Only its zoo id names it: the model id its manifest records names no
    // encoder bundle of the index.
    let e = find("turboembed/tiny-bert", &index, &[]).unwrap_err();
    assert!(e.contains("names no zoo encoder bundle"), "{e}");
    // A lexicon, or heads listed without the bundle's manifest, are refused.
    for (id, what) in [("tiny-lexicon", "KIND_LEXICON"), ("tiny-loose", "KIND_HEAD")] {
        let e = find(id, &index, RECIPES).unwrap_err();
        assert!(e.contains(what) && e.contains("not an encoder bundle"), "{e}");
    }
}

#[test]
fn a_zoo_artifact_of_the_id_does_not_hide_the_model_the_id_names() {
    // The built-in index's KIND_MODEL entry shares its id with a recipe's
    // last component: the recipe is served.
    let recipes = [("example/baai-bge-small-en-v1.5", "{}")];
    match find("baai-bge-small-en-v1.5", &Index::builtin(), &recipes) {
        Ok(Found::Recipe(m, _)) => assert_eq!(m, "example/baai-bge-small-en-v1.5"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn an_id_the_zoo_refuses_is_refused_naming_its_licence() {
    let mut nd = entry("tiny-static-bundle", "tiny-nd");
    nd.license = turbo_zoo::Licence::CcByNd40;
    nd.class = turbo_zoo::LicenceClass::Refused;
    let index = Index::parse(Index::to_canonical_json(&[nd]).as_bytes()).unwrap();
    assert!(index.list().is_empty(), "the zoo does not list it");
    let e = find("tiny-nd", &index, RECIPES).unwrap_err();
    assert!(e.contains("tiny-nd: refused") && e.contains("CC-BY-ND-4.0"), "{e}");
}

#[test]
fn an_id_that_names_nothing_is_not_repeated() {
    let hex = "9f3a6c1e0b7d42a8e5f19c3b6d0a7e2f4c8b1d5a9e3f6c20";
    for recipes in [RECIPES, &[]] {
        let e = find(hex, &zoo(&["tiny-static"]), recipes).unwrap_err();
        assert!(e.contains("48 bytes, not shown") && e.contains("turbo-bundle catalogue"), "{e}");
        for w in hex.as_bytes().windows(8) {
            assert!(!e.contains(std::str::from_utf8(w).unwrap()), "{e} repeats the id");
        }
        assert_eq!(e.contains("this build seals no catalogue recipe"), recipes.is_empty(), "{e}");
    }
    let secret_ref = "secretuser@db.internal.example";
    let e = find(secret_ref, &zoo(&["tiny-static"]), RECIPES).unwrap_err();
    assert!(e.contains("not shown") && !e.contains("secretuser") && !e.contains("internal"), "{e}");
}

#[test]
fn revision_references_resolve_latest_dated_and_original_bundles_in_find() {
    let empty = Index::to_canonical_json(&[]);
    let orig = entry("tiny-bert-bundle", "tiny");
    let rev1 = entry("tiny-bert-bundle", "tiny");
    let rev2 = entry("tiny-static-bundle", "tiny");
    let step0 = add_to(empty.as_bytes(), orig).unwrap();
    let step1 =
        add_revision_to(step0.as_bytes(), rev1, "2026-03-01".parse().unwrap(), "Re-seal tiny-bert metadata.").unwrap();
    let step2 =
        add_revision_to(step1.as_bytes(), rev2, "2026-04-15".parse().unwrap(), "Switch tiny to static table.").unwrap();
    let index = Index::parse(step2.as_bytes()).unwrap();

    let model_of = |r: &str| match find(r, &index, &[]) {
        Ok(Found::Bundle(a)) => (
            a.bundle.as_ref().unwrap().model.clone(),
            a.active_revision().map(|n| n.date.to_string()),
            a.cache_dir_name().into_owned(),
        ),
        other => panic!("{r}: {other:?}"),
    };

    for latest in ["tiny", "tiny@1", "tiny@1-revision-2026-04-15", "turbo-testdata/tiny-bert-static-16"] {
        assert_eq!(
            model_of(latest),
            ("turbo-testdata/tiny-bert-static-16".into(), Some("2026-04-15".into()), "tiny@revision-2026-04-15".into()),
            "{latest}"
        );
    }
    assert_eq!(
        model_of("tiny@1-revision-2026-03-01"),
        ("turboembed/tiny-bert".into(), Some("2026-03-01".into()), "tiny@revision-2026-03-01".into())
    );
    assert_eq!(model_of("tiny@1-no-revision"), ("turboembed/tiny-bert".into(), None, "tiny".into()));

    let not_found = find("tiny@1-revision-2099-01-01", &index, &[]).unwrap_err();
    assert!(not_found.contains("tiny@1-revision-2099-01-01"), "{not_found}");
    let wrong_ver = find("tiny@2", &index, &[]).unwrap_err();
    assert!(wrong_ver.contains("tiny@2"), "{wrong_ver}");
    let bad_date = find("tiny@1-revision-2026-02-29", &index, &[]).unwrap_err();
    assert!(bad_date.contains("not a YYYY-MM-DD calendar date"), "{bad_date}");
}

#[cfg(feature = "full")]
#[test]
fn the_catalogue_names_its_models_by_id_and_by_last_component() {
    let builtin = Index::builtin();
    for (id, want) in [
        ("bge-small-en-v1.5", "BAAI/bge-small-en-v1.5"),
        ("BAAI/bge-small-en-v1.5", "BAAI/bge-small-en-v1.5"),
        ("potion-code-16M", "minishlab/potion-code-16M"),
    ] {
        match find(id, &builtin, turbo_bundle::catalogue::MODELS) {
            Ok(Found::Recipe(m, json)) => {
                assert_eq!(m, want);
                assert_eq!(Some(json), turbo_bundle::catalogue::recipe(want));
            }
            other => panic!("{id}: {other:?}"),
        }
    }
}

/// potion-base-8M has a catalogue recipe and a published bundle in the
/// built-in index: every name of it serves the published bundle, which
/// needs no upstream fetch and no sealing.
#[cfg(feature = "full")]
#[test]
fn potion_base_8m_is_served_from_the_bundle_the_index_publishes() {
    let builtin = Index::builtin();
    assert!(turbo_bundle::catalogue::recipe("minishlab/potion-base-8M").is_some());
    for id in ["potion-base-8M", "minishlab/potion-base-8M", "minishlab-potion-base-8m"] {
        assert_eq!(bundle_id(find(id, &builtin, turbo_bundle::catalogue::MODELS)), "minishlab-potion-base-8m", "{id}");
    }
}

#[cfg(feature = "full")]
#[test]
fn a_sealed_recipe_is_kept_under_its_model_and_the_recipes_sha256() {
    let key = super::recipe::key("minishlab/potion-base-8M", "{\"a\": 1}");
    let sha = turbo_zoo::Sha256::of(b"{\"a\": 1}").to_string();
    assert_eq!(key, format!("minishlab-potion-base-8M-{sha}"));
    // Any change to the recipe text, a pinned weight digest among it, is
    // another directory.
    assert_ne!(key, super::recipe::key("minishlab/potion-base-8M", "{\"a\": 2}"));
}
