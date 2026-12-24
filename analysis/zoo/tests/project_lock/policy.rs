//! Licence acceptance, `--shippable-only`, project-drift, and lockfile
//! validation negative tests.

use std::fs;

use turbo_zoo::project::{LockMode, Lockfile, Project, SyncOptions, resolve_lock, sync_lock};
use turbo_zoo::{Acceptances, Index, Licence, Policy, Requirement, UserId, ZooError};

use super::{HEAD_BYTES, LEX_BYTES, Memory, file_json, scratch};

#[test]
fn sync_enforces_acceptances_shippable_only_and_project_consistency() {
    let root = scratch("policy");
    let user: UserId = "alice".parse().unwrap();
    let f_sa = file_json("sa.txt", "https://example.org/sa/sa.txt", LEX_BYTES);
    let f_lo = file_json("lo.txt", "https://example.org/lo/1/lo.txt", HEAD_BYTES);
    let json = format!(
        r#"{{
  "zoo_version": 1,
  "artifacts": [
    {{
      "id": "sa-words",
      "kind": "KIND_LEXICON",
      "format": "FORMAT_TEXT",
      "version": "1",
      "license": "CC-BY-SA-4.0",
      "license_terms": "https://creativecommons.org/licenses/by-sa/4.0/legalcode",
      "trained_on": [],
      "class": "CLASS_SHARE_ALIKE",
      "attribution": "Share-alike words.",
      "files": [{f_sa}]
    }},
    {{
      "id": "lo-data",
      "kind": "KIND_DATASET",
      "format": "FORMAT_TEXT",
      "version": "1",
      "license": "CC-BY-NC-4.0",
      "license_terms": "https://creativecommons.org/licenses/by-nc/4.0/legalcode",
      "trained_on": [],
      "class": "CLASS_LOCAL_ONLY",
      "attribution": "Non-commercial data.",
      "origin": "https://example.org/lo/",
      "files": [{f_lo}]
    }}
  ]
}}"#
    );
    let index = Index::parse(json.as_bytes()).unwrap();
    let transport =
        Memory::of(&[("https://example.org/sa/sa.txt", LEX_BYTES), ("https://example.org/lo/1/lo.txt", HEAD_BYTES)]);

    for id in ["sa-words", "lo-data"] {
        let project = Project::from_refs(vec![id.parse().unwrap()]).unwrap();
        let lock = resolve_lock(&project, None, &index, LockMode::Preserve).unwrap();

        // Container image `--shippable-only` refuses both CLASS_SHARE_ALIKE and CLASS_LOCAL_ONLY.
        let ship_err = sync_lock(
            &lock,
            &root.join("ship"),
            &user,
            || Ok(Acceptances::default()),
            &transport,
            SyncOptions { policy: Policy::default(), shippable_only: true },
        )
        .unwrap_err();
        assert!(matches!(ship_err, ZooError::Lock(ref m) if m.contains("--shippable-only")), "{ship_err:?}");

        // Normal sync refuses before licence acceptance.
        let acc_err =
            sync_lock(&lock, &root.join(id), &user, || Ok(Acceptances::default()), &transport, SyncOptions::default())
                .unwrap_err();
        assert!(matches!(acc_err, ZooError::NotAccepted { .. }), "{acc_err:?}");
    }

    // Once accepted, normal sync restores cleanly.
    let project = Project::from_refs(vec!["sa-words".parse().unwrap()]).unwrap();
    let lock = resolve_lock(&project, None, &index, LockMode::Preserve).unwrap();
    let mut acc = Acceptances::default();
    acc.accept_terms(&user, &Requirement::of(Licence::CcBySa40).unwrap(), 1).unwrap();
    sync_lock(&lock, &root.join("accepted"), &user, || Ok(acc.clone()), &transport, SyncOptions::default()).unwrap();
    assert_eq!(fs::read(root.join("accepted/sa-words/sa.txt")).unwrap(), LEX_BYTES);

    // Project drift checks catch added or removed entries in turbo-zoo.yaml.
    let drifted = Project::from_refs(vec!["sa-words".parse().unwrap(), "lo-data".parse().unwrap()]).unwrap();
    assert!(matches!(lock.check_matches_project(&drifted), Err(ZooError::Lock(_))));
    assert!(matches!(lock.check_matches_project(&Project::new()), Err(ZooError::Lock(_))));
}

#[test]
fn lockfile_parse_rejects_malformed_orphan_refused_and_unknown_field_inputs() {
    let f = file_json("w.txt", "https://example.org/w.txt", LEX_BYTES);
    let bad_version = r#"{"zoo_lock_version": 2, "artifacts": []}"#;
    assert!(Lockfile::parse(bad_version.as_bytes()).unwrap_err().to_string().contains("zoo_lock_version 2"));

    let unknown_field = r#"{"zoo_lock_version": 1, "extra": 1, "artifacts": []}"#;
    assert!(matches!(Lockfile::parse(unknown_field.as_bytes()), Err(ZooError::Lock(_))));

    let orphan_unrequested = format!(
        r#"{{"zoo_lock_version": 1, "artifacts": [{{
  "id": "orphan", "version": "1", "requested": false,
  "kind": "KIND_LEXICON", "format": "FORMAT_TEXT", "license": "MIT",
  "license_terms": "https://example.org/LICENSE", "trained_on": [],
  "class": "CLASS_PERMISSIVE", "attribution": "Attr.", "files": [{f}]
}}]}}"#
    );
    assert!(
        Lockfile::parse(orphan_unrequested.as_bytes())
            .unwrap_err()
            .to_string()
            .contains("neither requested nor a dependency")
    );

    let unrooted_cycle = format!(
        r#"{{"zoo_lock_version": 1, "artifacts": [
  {{"id": "a", "version": "1", "requested": false, "dependency_of": ["b"],
    "kind": "KIND_LEXICON", "format": "FORMAT_TEXT", "license": "MIT",
    "license_terms": "https://example.org/LICENSE", "trained_on": [],
    "class": "CLASS_PERMISSIVE", "attribution": "Attr.", "files": [{f}]}},
  {{"id": "b", "version": "1", "requested": false, "dependency_of": ["a"],
    "kind": "KIND_LEXICON", "format": "FORMAT_TEXT", "license": "MIT",
    "license_terms": "https://example.org/LICENSE", "trained_on": [],
    "class": "CLASS_PERMISSIVE", "attribution": "Attr.", "files": [{f}]}}
]}}"#
    );
    assert!(Lockfile::parse(unrooted_cycle.as_bytes()).unwrap_err().to_string().contains("dependency cycle"));

    let refused_lock = format!(
        r#"{{"zoo_lock_version": 1, "artifacts": [{{
  "id": "nd", "version": "1", "requested": true,
  "kind": "KIND_DATASET", "format": "FORMAT_TEXT", "license": "CC-BY-ND-4.0",
  "license_terms": "https://example.org/LICENSE", "trained_on": [],
  "class": "CLASS_REFUSED", "attribution": "Attr.", "files": [{f}]
}}]}}"#
    );
    assert!(matches!(Lockfile::parse(refused_lock.as_bytes()), Err(ZooError::Refused { .. })));
}
