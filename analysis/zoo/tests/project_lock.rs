//! End-to-end project manifest (`turbo-zoo.yaml`) and lockfile
//! (`turbo-zoo.lock.json`) tests: `init`, `add` (including multi-file encoder
//! bundles and companion base encoders/tokenizers), `sync` into an empty cache
//! from the lockfile alone, tampered-file failures on both upstream and cached
//! files, `lock` vs `lock --upgrade`, licence enforcement, and
//! `--shippable-only` container image validation.

#[cfg(feature = "http")]
#[path = "project_lock/cli.rs"]
mod cli;
#[path = "project_lock/policy.rs"]
mod policy;

use std::collections::HashMap;
use std::fs;
use std::sync::Mutex;

use turbo_scratch::Scratch;
use turbo_zoo::project::{
    LockMode, Lockfile, Project, ProjectPaths, SyncOptions, add_to_project, init, resolve_lock, sync_lock,
};
use turbo_zoo::{Acceptances, Check, Index, Offline, Sha256, Sha512, Transport, Url, UserId, ZooError};

pub(crate) struct Memory {
    files: Mutex<HashMap<String, Vec<u8>>>,
}

impl Memory {
    pub(crate) fn of(entries: &[(&str, &[u8])]) -> Self {
        let map = entries.iter().map(|(u, b)| ((*u).to_owned(), b.to_vec())).collect();
        Memory { files: Mutex::new(map) }
    }

    fn set(&self, url: &str, bytes: Vec<u8>) {
        self.files.lock().unwrap().insert(url.to_owned(), bytes);
    }
}

impl Transport for Memory {
    fn get(&self, url: &Url, _size: u64) -> Result<Vec<u8>, String> {
        self.files.lock().unwrap().get(url.as_str()).cloned().ok_or_else(|| format!("{url}: 404"))
    }
}

pub(crate) fn scratch(name: &str) -> Scratch {
    let p = std::env::temp_dir().join(format!("turbo-zoo-project-lock-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    Scratch::at(p)
}

pub(crate) fn file_json(path: &str, url: &str, bytes: &[u8]) -> String {
    format!(
        r#"{{"path": "{path}", "url": "{url}", "size": {}, "sha256": "{}", "sha512": "{}"}}"#,
        bytes.len(),
        Sha256::of(bytes),
        Sha512::of(bytes),
    )
}

pub(crate) struct BundleFixture {
    pub manifest: Vec<u8>,
    pub tokenizer: Vec<u8>,
    pub weights: Vec<u8>,
    pub reference: Vec<u8>,
}

impl BundleFixture {
    pub(crate) fn make(model_id: &str, rev: &str, license: &str, tag: &str) -> Self {
        let tokenizer = format!(r#"{{"version":"1.0","tag":"{tag}-tok"}}"#).into_bytes();
        let weights = format!("safetensors-weights-{tag}\n").into_bytes();
        let reference = format!("safetensors-reference-{tag}\n").into_bytes();
        let manifest = format!(
            r#"{{
  "bundle_version": 1,
  "task": "TASK_EMBED",
  "model": {{
    "id": "{model_id}",
    "revision": "{rev}",
    "license": "{license}"
  }},
  "files": [
    {{"path": "tokenizer.json", "size": {}, "sha256": "{}"}},
    {{"path": "weights/model.safetensors", "size": {}, "sha256": "{}"}},
    {{"path": "reference/reference.safetensors", "size": {}, "sha256": "{}"}}
  ]
}}
"#,
            tokenizer.len(),
            Sha256::of(&tokenizer),
            weights.len(),
            Sha256::of(&weights),
            reference.len(),
            Sha256::of(&reference),
        )
        .into_bytes();
        BundleFixture { manifest, tokenizer, weights, reference }
    }

    pub(crate) fn files_json(&self, base_url: &str) -> String {
        [
            file_json("manifest.json", &format!("{base_url}/manifest.json"), &self.manifest),
            file_json("tokenizer.json", &format!("{base_url}/tokenizer.json"), &self.tokenizer),
            file_json("weights/model.safetensors", &format!("{base_url}/model.safetensors"), &self.weights),
            file_json("reference/reference.safetensors", &format!("{base_url}/reference.safetensors"), &self.reference),
        ]
        .join(",\n        ")
    }
}

pub(crate) const HEAD_BYTES: &[u8] = b"TPVH-head-weights-v1\n";
pub(crate) const LEX_BYTES: &[u8] = b"alpha\nbeta\ngamma\n";

pub(crate) fn catalog_with_bundle_head_and_lexicon(enc: &BundleFixture) -> String {
    let enc_files = enc.files_json("https://example.org/modernbert/1");
    let head_file = file_json("polarity.tpvh", "https://example.org/heads/1/polarity.tpvh", HEAD_BYTES);
    let lex_file = file_json("words.txt", "https://example.org/lex/1/words.txt", LEX_BYTES);
    format!(
        r#"{{
  "zoo_version": 1,
  "artifacts": [
    {{
      "id": "modernbert-base",
      "type": "TYPE_ENCODER_BUNDLE",
      "kind": "KIND_MODEL",
      "component": "COMPONENT_DENSE_ENCODER",
      "language": "en",
      "format": "FORMAT_BUNDLE",
      "version": "1",
      "license": "Apache-2.0",
      "license_terms": "https://example.org/modernbert/LICENSE",
      "trained_on": [],
      "class": "CLASS_PERMISSIVE",
      "attribution": "ModernBERT-base encoder bundle.",
      "bundle": {{
        "model": "answerdotai/ModernBERT-base",
        "revision": "1",
        "task": "TASK_EMBED"
      }},
      "files": [
        {enc_files}
      ]
    }},
    {{
      "id": "polarity-head",
      "kind": "KIND_HEAD",
      "component": "COMPONENT_DOCUMENT_CATEGORIZER",
      "language": "en",
      "format": "FORMAT_HEAD",
      "version": "1",
      "license": "Apache-2.0",
      "license_terms": "https://example.org/heads/LICENSE",
      "trained_on": [
        {{
          "name": "MASC 3.0.0",
          "license": "CC-BY-3.0-US",
          "license_terms": "https://anc.org/data/masc/"
        }},
        {{
          "name": "answerdotai/ModernBERT-base",
          "license": "Apache-2.0",
          "license_terms": "https://example.org/modernbert/LICENSE"
        }}
      ],
      "class": "CLASS_PERMISSIVE",
      "attribution": "Polarity head over ModernBERT-base.",
      "files": [{head_file}]
    }},
    {{
      "id": "en-lexicon",
      "kind": "KIND_LEXICON",
      "language": "en",
      "format": "FORMAT_TEXT",
      "version": "1",
      "license": "MIT",
      "license_terms": "https://example.org/lex/LICENSE",
      "trained_on": [],
      "class": "CLASS_PERMISSIVE",
      "attribution": "English word list.",
      "files": [{lex_file}]
    }}
  ]
}}"#
    )
}

#[test]
fn definition_of_done_init_add_two_artifacts_sync_empty_cache_and_fail_on_tampered_files() {
    let root = scratch("dod");
    let proj_dir = root.join("project");
    let cache_1 = root.join("cache-1");
    let cache_2 = root.join("cache-2");
    let user: UserId = "alice".parse().unwrap();

    let enc = BundleFixture::make("answerdotai/ModernBERT-base", "1", "Apache-2.0", "v1");
    let index = Index::parse(catalog_with_bundle_head_and_lexicon(&enc).as_bytes()).unwrap();
    let transport = Memory::of(&[
        ("https://example.org/modernbert/1/manifest.json", &enc.manifest),
        ("https://example.org/modernbert/1/tokenizer.json", &enc.tokenizer),
        ("https://example.org/modernbert/1/model.safetensors", &enc.weights),
        ("https://example.org/modernbert/1/reference.safetensors", &enc.reference),
        ("https://example.org/heads/1/polarity.tpvh", HEAD_BYTES),
        ("https://example.org/lex/1/words.txt", LEX_BYTES),
    ]);

    // 1. Initialize project: creates turbo-zoo.yaml and turbo-zoo.lock.json, refusing a second init.
    let paths = ProjectPaths::in_dir(&proj_dir);
    let (mut project, empty_lock) = init(&paths).unwrap();
    assert!(empty_lock.entries().is_empty());
    assert!(matches!(init(&paths), Err(ZooError::Project(_))));

    // 2. Add two artifacts (an unbundled head that requires its base encoder + tokenizer, and a lexicon).
    let refs = vec!["polarity-head".parse().unwrap(), "en-lexicon@1".parse().unwrap()];
    let lock = add_to_project(&mut project, Some(&empty_lock), &index, &refs).unwrap();
    sync_lock(&lock, &cache_1, &user, || Ok(Acceptances::default()), &transport, SyncOptions::default()).unwrap();
    project.save(&paths.project).unwrap();
    lock.save(&paths.lock).unwrap();

    let ids: Vec<&str> = lock.entries().iter().map(|e| e.id.as_str()).collect();
    assert_eq!(ids, ["en-lexicon", "modernbert-base", "polarity-head"]);
    let locked_enc = lock.get(&"modernbert-base".parse().unwrap()).unwrap();
    assert!(!locked_enc.requested);
    assert_eq!(locked_enc.dependency_of, ["polarity-head".parse().unwrap()]);
    assert_eq!(locked_enc.files.len(), 4);

    // 3. Sync into a brand-new empty cache from turbo-zoo.lock.json alone (no zoo.json, no turbo-zoo.yaml).
    let standalone_lock_bytes = fs::read(&paths.lock).unwrap();
    let standalone_lock = Lockfile::parse(&standalone_lock_bytes).unwrap();
    let synced =
        sync_lock(&standalone_lock, &cache_2, &user, || Ok(Acceptances::default()), &transport, SyncOptions::default())
            .unwrap();
    assert_eq!(synced.len(), 3);
    assert_eq!(fs::read(cache_2.join("en-lexicon/words.txt")).unwrap(), LEX_BYTES);
    assert_eq!(fs::read(cache_2.join("polarity-head/polarity.tpvh")).unwrap(), HEAD_BYTES);
    assert_eq!(fs::read(cache_2.join("modernbert-base/manifest.json")).unwrap(), enc.manifest);
    assert_eq!(fs::read(cache_2.join("modernbert-base/tokenizer.json")).unwrap(), enc.tokenizer);
    assert_eq!(fs::read(cache_2.join("modernbert-base/weights/model.safetensors")).unwrap(), enc.weights);
    assert_eq!(fs::read(cache_2.join("modernbert-base/reference/reference.safetensors")).unwrap(), enc.reference);

    // Offline sync against cache_2 passes with zero network calls.
    sync_lock(&standalone_lock, &cache_2, &user, || Ok(Acceptances::default()), &Offline, SyncOptions::default())
        .unwrap();

    // 4a. Tampered cached file (1 flipped byte in cache_2): sync refuses even when upstream is healthy.
    let cached_tok = cache_2.join("modernbert-base/tokenizer.json");
    let mut bad_tok = enc.tokenizer.clone();
    bad_tok[0] ^= 0x01;
    fs::write(&cached_tok, &bad_tok).unwrap();
    match sync_lock(
        &standalone_lock,
        &cache_2,
        &user,
        || Ok(Acceptances::default()),
        &transport,
        SyncOptions::default(),
    ) {
        Err(ZooError::Integrity { id, path, check: Check::Sha256, .. }) => {
            assert_eq!(id.as_str(), "modernbert-base");
            assert_eq!(path, "tokenizer.json");
        }
        other => panic!("expected cached SHA-256 integrity failure, got {other:?}"),
    }

    // 4b. Tampered upstream file (same size, flipped byte) into empty cache_3: fails and writes no corrupt file.
    let mut bad_weights = enc.weights.clone();
    bad_weights[3] ^= 0xff;
    transport.set("https://example.org/modernbert/1/model.safetensors", bad_weights);
    let cache_3 = root.join("cache-3");
    match sync_lock(
        &standalone_lock,
        &cache_3,
        &user,
        || Ok(Acceptances::default()),
        &transport,
        SyncOptions::default(),
    ) {
        Err(ZooError::Integrity { id, path, check: Check::Sha256, .. }) => {
            assert_eq!(id.as_str(), "modernbert-base");
            assert_eq!(path, "weights/model.safetensors");
        }
        other => panic!("expected upstream SHA-256 integrity failure, got {other:?}"),
    }
    assert!(!cache_3.join("modernbert-base/weights/model.safetensors").exists());

    // 4c. Tampered upstream file (appended byte, wrong size) into empty cache_4: fails with Check::Size.
    let mut oversized_lex = LEX_BYTES.to_vec();
    oversized_lex.push(b'!');
    transport.set("https://example.org/lex/1/words.txt", oversized_lex);
    let cache_4 = root.join("cache-4");
    match sync_lock(
        &standalone_lock,
        &cache_4,
        &user,
        || Ok(Acceptances::default()),
        &transport,
        SyncOptions::default(),
    ) {
        Err(ZooError::Integrity { id, path, check: Check::Size, .. }) => {
            assert_eq!(id.as_str(), "en-lexicon");
            assert_eq!(path, "words.txt");
        }
        other => panic!("expected upstream size integrity failure, got {other:?}"),
    }
    assert!(!cache_4.join("en-lexicon/words.txt").exists());
}

#[test]
fn lock_preserves_existing_revisions_and_upgrade_moves_unpinned_to_newest_revision() {
    let f_orig = file_json("f.bin", "https://example.org/orig/f.bin", b"orig");
    let f_may = file_json("f.bin", "https://example.org/may/f.bin", b"may-rev");
    let f_jun = file_json("f.bin", "https://example.org/jun/f.bin", b"jun-rev");

    let make_index = |with_june: bool| {
        let june_rev = if with_june {
            format!(r#", {{"date": "2026-06-01", "reason": "June correction.", "files": [{f_jun}]}}"#)
        } else {
            String::new()
        };
        let head_revs = if with_june {
            format!(r#", "revisions": [{{"date": "2026-06-01", "reason": "June head fix.", "files": [{f_jun}]}}]"#)
        } else {
            String::new()
        };
        let enc_revs = if with_june {
            format!(r#", "revisions": [{{"date": "2026-06-02", "reason": "June encoder fix.", "files": [{f_jun}]}}]"#)
        } else {
            String::new()
        };
        let json = format!(
            r#"{{
  "zoo_version": 1,
  "artifacts": [
    {{
      "id": "base-enc",
      "kind": "KIND_MODEL",
      "component": "COMPONENT_DENSE_ENCODER",
      "format": "FORMAT_SAFETENSORS",
      "version": "1",
      "license": "MIT",
      "license_terms": "https://example.org/LICENSE",
      "trained_on": [],
      "class": "CLASS_PERMISSIVE",
      "attribution": "Attr.",
      "files": [{f_orig}, {{"path": "tokenizer.json", "url": "https://example.org/tok.json", "size": 4, "sha256": "{}", "sha512": "{}"}}]{enc_revs}
    }},
    {{
      "id": "cls-head",
      "kind": "KIND_HEAD",
      "component": "COMPONENT_DOCUMENT_CATEGORIZER",
      "format": "FORMAT_HEAD",
      "version": "1",
      "license": "MIT",
      "license_terms": "https://example.org/LICENSE",
      "trained_on": [{{"name": "base-enc", "license": "MIT", "license_terms": "https://example.org/LICENSE"}}],
      "class": "CLASS_PERMISSIVE",
      "attribution": "Attr.",
      "files": [{f_orig}]{head_revs}
    }},
    {{
      "id": "unpinned-ver",
      "kind": "KIND_LEXICON",
      "format": "FORMAT_TEXT",
      "version": "1",
      "license": "MIT",
      "license_terms": "https://example.org/LICENSE",
      "trained_on": [],
      "class": "CLASS_PERMISSIVE",
      "attribution": "Attr.",
      "files": [{f_orig}],
      "revisions": [{{"date": "2026-05-01", "reason": "May fix.", "files": [{f_may}]}}{june_rev}]
    }},
    {{
      "id": "stay-no-rev",
      "kind": "KIND_LEXICON",
      "format": "FORMAT_TEXT",
      "version": "1",
      "license": "MIT",
      "license_terms": "https://example.org/LICENSE",
      "trained_on": [],
      "class": "CLASS_PERMISSIVE",
      "attribution": "Attr.",
      "files": [{f_orig}],
      "revisions": [{{"date": "2026-05-01", "reason": "May fix.", "files": [{f_may}]}}{june_rev}]
    }},
    {{
      "id": "stay-may",
      "kind": "KIND_LEXICON",
      "format": "FORMAT_TEXT",
      "version": "1",
      "license": "MIT",
      "license_terms": "https://example.org/LICENSE",
      "trained_on": [],
      "class": "CLASS_PERMISSIVE",
      "attribution": "Attr.",
      "files": [{f_orig}],
      "revisions": [{{"date": "2026-05-01", "reason": "May fix.", "files": [{f_may}]}}{june_rev}]
    }}
  ]
}}"#,
            Sha256::of(b"orig"),
            Sha512::of(b"orig"),
        );
        // Ensure revised base-enc also keeps tokenizer.json if needed; here it has f.bin in revision.
        Index::parse(json.as_bytes()).unwrap()
    };

    let index_v1 = make_index(false);
    let project = Project::from_refs(vec![
        "cls-head".parse().unwrap(),
        "unpinned-ver@1".parse().unwrap(),
        "stay-no-rev@1-no-revision".parse().unwrap(),
        "stay-may@1-revision-2026-05-01".parse().unwrap(),
    ])
    .unwrap();

    let lock_v1 = resolve_lock(&project, None, &index_v1, LockMode::Preserve).unwrap();
    assert_eq!(lock_v1.get(&"cls-head".parse().unwrap()).unwrap().revision, None);
    assert_eq!(lock_v1.get(&"base-enc".parse().unwrap()).unwrap().revision, None);
    assert_eq!(
        lock_v1.get(&"unpinned-ver".parse().unwrap()).unwrap().revision.as_ref().map(|r| r.date.as_str()),
        Some("2026-05-01")
    );
    assert_eq!(lock_v1.get(&"stay-no-rev".parse().unwrap()).unwrap().revision, None);
    assert_eq!(
        lock_v1.get(&"stay-may".parse().unwrap()).unwrap().revision.as_ref().map(|r| r.date.as_str()),
        Some("2026-05-01")
    );

    // Publish June revisions in index_v2.
    let index_v2 = make_index(true);

    // Plain `lock` preserves every already-locked revision!
    let preserved = resolve_lock(&project, Some(&lock_v1), &index_v2, LockMode::Preserve).unwrap();
    assert_eq!(preserved, lock_v1);

    // `lock --upgrade` upgrades `cls-head`, companion `base-enc`, and `unpinned-ver@1`,
    // while keeping `stay-no-rev@1-no-revision` and `stay-may@1-revision-2026-05-01` pinned!
    let upgraded = resolve_lock(&project, Some(&lock_v1), &index_v2, LockMode::Upgrade).unwrap();
    assert_eq!(
        upgraded.get(&"cls-head".parse().unwrap()).unwrap().revision.as_ref().map(|r| r.date.as_str()),
        Some("2026-06-01")
    );
    assert_eq!(
        upgraded.get(&"base-enc".parse().unwrap()).unwrap().revision.as_ref().map(|r| r.date.as_str()),
        Some("2026-06-02")
    );
    assert_eq!(
        upgraded.get(&"unpinned-ver".parse().unwrap()).unwrap().revision.as_ref().map(|r| r.date.as_str()),
        Some("2026-06-01")
    );
    assert_eq!(upgraded.get(&"stay-no-rev".parse().unwrap()).unwrap().revision, None);
    assert_eq!(
        upgraded.get(&"stay-may".parse().unwrap()).unwrap().revision.as_ref().map(|r| r.date.as_str()),
        Some("2026-05-01")
    );
}
