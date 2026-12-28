//! Immutable artifacts with dated revisions, reference parsing and
//! resolution, cache isolation, and refusal of in-place published file
//! digest mutations.

#[path = "revisions/immutable.rs"]
mod immutable;

use std::collections::HashMap;
use std::fs;
use std::str::FromStr;

use turbo_scratch::Scratch;
use turbo_zoo::{
    Acceptances, ArtifactRef, CacheStatus, Index, Licence, Offline, Policy, RefSelector, RevisionDate, Sha256, Sha512,
    Transport, Url, UserId, Zoo, ZooError,
};

struct Memory(HashMap<String, Vec<u8>>);

impl Memory {
    fn of(entries: &[(&str, &[u8])]) -> Self {
        Memory(entries.iter().map(|(u, b)| ((*u).to_owned(), b.to_vec())).collect())
    }
}

impl Transport for Memory {
    fn get(&self, url: &Url, _size: u64) -> Result<Vec<u8>, String> {
        self.0.get(url.as_str()).cloned().ok_or_else(|| format!("{url}: 404"))
    }
}

fn scratch(name: &str) -> Scratch {
    Scratch::at(std::env::temp_dir().join(format!("turbo-zoo-revisions-{name}-{}", std::process::id())))
}

pub(crate) fn file_json(path: &str, url: &str, bytes: &[u8]) -> String {
    format!(
        r#"{{"path": "{path}", "url": "{url}", "size": {}, "sha256": "{}", "sha512": "{}"}}"#,
        bytes.len(),
        Sha256::of(bytes),
        Sha512::of(bytes),
    )
}

pub(crate) const V0_BYTES: &[u8] = b"original-lexicon-v0\n";
pub(crate) const V1_BYTES: &[u8] = b"revised-lexicon-2026-03-01\n";
pub(crate) const V2_BYTES: &[u8] = b"revised-lexicon-2026-04-15\n";
pub(crate) const UNREVISED_BYTES: &[u8] = b"unrevised-model-bytes\n";

pub(crate) fn multi_revision_index_json() -> String {
    let orig_file = file_json("words.txt", "https://example.org/lex/v0/words.txt", V0_BYTES);
    let rev1_file = file_json("words.txt", "https://example.org/lex/2026-03-01/words.txt", V1_BYTES);
    let rev2_file = file_json("words.txt", "https://example.org/lex/2026-04-15/words.txt", V2_BYTES);
    let plain_file = file_json("model.bin", "https://example.org/plain/model.bin", UNREVISED_BYTES);
    let refused_file = file_json("nd.txt", "https://example.org/nd/nd.txt", V0_BYTES);

    format!(
        r#"{{
  "zoo_version": 1,
  "artifacts": [
    {{
      "id": "en-words",
      "kind": "KIND_LEXICON",
      "language": "en",
      "format": "FORMAT_TEXT",
      "version": "1.0",
      "license": "MIT",
      "license_terms": "https://example.org/lex/LICENSE",
      "trained_on": [],
      "class": "CLASS_PERMISSIVE",
      "attribution": "English word list attribution.",
      "files": [{orig_file}],
      "revisions": [
        {{
          "date": "2026-03-01",
          "reason": "Remove duplicate header lines.",
          "files": [{rev1_file}]
        }},
        {{
          "date": "2026-04-15",
          "reason": "Fix UTF-8 normalization of contractions.",
          "files": [{rev2_file}]
        }}
      ]
    }},
    {{
      "id": "plain-pos",
      "kind": "KIND_MODEL",
      "component": "COMPONENT_POS",
      "language": "en",
      "format": "FORMAT_SAFETENSORS",
      "version": "3.0.0",
      "license": "Apache-2.0",
      "license_terms": "https://example.org/plain/LICENSE",
      "trained_on": [],
      "class": "CLASS_PERMISSIVE",
      "attribution": "Plain POS tagger attribution.",
      "files": [{plain_file}]
    }},
    {{
      "id": "refused-corpus",
      "kind": "KIND_DATASET",
      "language": "en",
      "format": "FORMAT_TEXT",
      "version": "1.0",
      "license": "CC-BY-ND-4.0",
      "license_terms": "https://example.org/nd/LICENSE",
      "trained_on": [],
      "class": "CLASS_REFUSED",
      "attribution": "No-derivatives dataset.",
      "files": [{refused_file}],
      "revisions": [
        {{
          "date": "2026-03-01",
          "reason": "Updated README metadata.",
          "files": [{refused_file}]
        }}
      ]
    }}
  ]
}}"#
    )
}

#[test]
fn revision_date_validates_calendar_bounds_and_leap_years() {
    for valid in ["0001-01-01", "2000-02-29", "2024-02-29", "2026-02-28", "2026-04-30", "2026-12-31"] {
        let parsed: RevisionDate = valid.parse().unwrap_or_else(|e| panic!("{valid}: {e}"));
        assert_eq!(parsed.as_str(), valid);
        assert_eq!(parsed.to_string(), valid);
    }
    let d1: RevisionDate = "2026-03-01".parse().unwrap();
    let d2: RevisionDate = "2026-04-15".parse().unwrap();
    assert!(d1 < d2);

    for invalid in [
        "",
        "2026-5-1",
        "2026/05/01",
        "0000-01-01",
        "2026-00-01",
        "2026-13-01",
        "2026-01-00",
        "2026-01-32",
        "2026-04-31",
        "2026-06-31",
        "2026-09-31",
        "2026-11-31",
        "2026-02-29",
        "2100-02-29",
        "1900-02-29",
        "2026-02-30",
        "abcd-ef-gh",
        "2026-05-01 ",
    ] {
        assert!(RevisionDate::from_str(invalid).is_err(), "{invalid:?} was accepted");
    }
}

#[test]
fn artifact_ref_parses_round_trips_and_rejects_malformed_forms() {
    let cases = [
        ("en-words", "en-words", RefSelector::Latest),
        ("en-words@1.0", "en-words", RefSelector::VersionLatest("1.0".into())),
        ("en-words@2026-10-10", "en-words", RefSelector::VersionLatest("2026-10-10".into())),
        ("en-words@sha256:abcd", "en-words", RefSelector::VersionLatest("sha256:abcd".into())),
        ("en-words@1.0-no-revision", "en-words", RefSelector::NoRevision("1.0".into())),
        ("en-words@2026-10-10-no-revision", "en-words", RefSelector::NoRevision("2026-10-10".into())),
        (
            "en-words@1.0-revision-2026-04-15",
            "en-words",
            RefSelector::Revision { version: "1.0".into(), date: "2026-04-15".parse().unwrap() },
        ),
        (
            "en-words@2026-10-10-revision-2026-12-23",
            "en-words",
            RefSelector::Revision { version: "2026-10-10".into(), date: "2026-12-23".parse().unwrap() },
        ),
    ];
    for (raw, want_id, want_sel) in cases {
        let parsed: ArtifactRef = raw.parse().unwrap_or_else(|e| panic!("{raw}: {e}"));
        assert_eq!(parsed.id.as_str(), want_id);
        assert_eq!(parsed.selector, want_sel);
        assert_eq!(parsed.to_string(), raw);
    }

    for malformed in [
        "",
        "@1.0",
        "en-words@",
        "en-words@1.0@2.0",
        "en-words@-no-revision",
        "en-words@-revision-2026-04-15",
        "en-words@1.0-revision-",
        "en-words@1.0-revision-bad",
        "en-words@1.0-revision-2026-02-29",
        "en-words@1.0-no-revision-no-revision",
        "en-words@1.0-revision-2026-03-01-no-revision",
        "en-words@ 1.0",
        "en-words@1.0 ",
        "en-words@1.0\n",
        "Upper-Id@1.0",
        "slash/id@1.0",
    ] {
        assert!(ArtifactRef::from_str(malformed).is_err(), "{malformed:?} was accepted");
    }
}

#[test]
fn index_schema_validates_revisions_and_round_trips_canonically() {
    let raw = multi_revision_index_json();
    let index = Index::parse(raw.as_bytes()).unwrap();
    let written_entries = Index::written(raw.as_bytes()).unwrap();
    let canonical = Index::to_canonical_json(&written_entries);
    assert_eq!(Index::parse(canonical.as_bytes()).unwrap(), index);

    // Listing only non-refused entries also round-trips canonically.
    let listed_json = Index::to_canonical_json(index.list());
    assert_eq!(Index::parse(listed_json.as_bytes()).unwrap().list(), index.list());

    let f = file_json("m.bin", "https://example.org/m/m.bin", V0_BYTES);
    let make_bad = |ver: &str, extra_head: &str, revs: &str| {
        format!(
            r#"{{"zoo_version": 1, "artifacts": [{{"id": "m", "kind": "KIND_MODEL", "format": "FORMAT_SAFETENSORS",
              "version": "{ver}", "license": "MIT", "license_terms": "https://example.org/LICENSE",
              "trained_on": [], "class": "CLASS_PERMISSIVE", "attribution": "Attr."{extra_head},
              "files": [{f}], "revisions": [{revs}]}}]}}"#
        )
    };

    for (bad_json, expected) in [
        (make_bad("1@2", "", ""), "version"),
        (make_bad("1-no-revision", "", ""), "version"),
        (make_bad("1-revision-2026-03-01", "", ""), "version"),
        (
            make_bad("1", "", &format!(r#"{{"date": "2026-02-29", "reason": "Fix.", "files": [{f}]}}"#)),
            "not a YYYY-MM-DD calendar date",
        ),
        (
            make_bad("1", "", &format!(r#"{{"date": "2026-03-01", "reason": "", "files": [{f}]}}"#)),
            "reason \"\" is empty",
        ),
        (make_bad("1", "", &format!(r#"{{"date": "2026-03-01", "reason": " padded ", "files": [{f}]}}"#)), "padded"),
        (make_bad("1", "", r#"{"date": "2026-03-01", "reason": "Fix.", "files": []}"#), "no files"),
        (
            make_bad(
                "1",
                "",
                &format!(
                    r#"{{"date": "2026-03-01", "reason": "First.", "files": [{f}]}},
                       {{"date": "2026-03-01", "reason": "Duplicate.", "files": [{f}]}}"#
                ),
            ),
            "listed twice",
        ),
        (
            make_bad(
                "1",
                "",
                &format!(
                    r#"{{"date": "2026-04-15", "reason": "Later.", "files": [{f}]}},
                       {{"date": "2026-03-01", "reason": "Earlier.", "files": [{f}]}}"#
                ),
            ),
            "ascending date order",
        ),
        (
            make_bad(
                "1",
                "",
                &format!(
                    r#"{{"date": "2026-03-01", "reason": "Fix.", "bundle": {{"model": "x", "revision": "1", "task": "TASK_EMBED"}}, "files": [{f}]}}"#
                ),
            ),
            "bundle is only for TYPE_ENCODER_BUNDLE",
        ),
    ] {
        let err = Index::parse(bad_json.as_bytes()).unwrap_err().to_string();
        assert!(err.contains(expected), "expected {expected:?} in {err:?}");
    }
}

#[test]
fn all_reference_forms_resolve_and_fetch_into_isolated_cache_directories() {
    let index = Index::parse(multi_revision_index_json().as_bytes()).unwrap();

    // 1. Bare <id> and <id>@<version> both resolve to the latest revision (2026-04-15).
    for latest_ref in ["en-words", "en-words@1.0", "en-words@1.0-revision-2026-04-15"] {
        let a = index.resolve(latest_ref).unwrap();
        assert_eq!(index.get(latest_ref).unwrap(), a);
        assert_eq!(a.files[0].sha256, Sha256::of(V2_BYTES), "{latest_ref}");
        assert_eq!(a.active_revision().map(|r| r.date.as_str()), Some("2026-04-15"));
        assert_eq!(a.cache_dir_name(), "en-words@revision-2026-04-15");
        assert_eq!(a.pinned_ref().to_string(), "en-words@1.0-revision-2026-04-15");
    }

    // 2. <id>@<version>-revision-<date> resolves to an earlier pinned revision.
    let r1 = index.resolve("en-words@1.0-revision-2026-03-01").unwrap();
    assert_eq!(r1.files[0].sha256, Sha256::of(V1_BYTES));
    assert_eq!(
        r1.active_revision().map(|r| (r.date.as_str(), r.reason.as_str())),
        Some(("2026-03-01", "Remove duplicate header lines."))
    );
    assert_eq!(r1.cache_dir_name(), "en-words@revision-2026-03-01");
    assert_eq!(r1.pinned_ref().to_string(), "en-words@1.0-revision-2026-03-01");

    // 3. <id>@<version>-no-revision resolves strictly to the original release.
    let orig = index.resolve("en-words@1.0-no-revision").unwrap();
    assert_eq!(orig.files[0].sha256, Sha256::of(V0_BYTES));
    assert!(orig.active_revision().is_none());
    assert_eq!(orig.cache_dir_name(), "en-words");
    assert_eq!(orig.pinned_ref().to_string(), "en-words@1.0-no-revision");

    // 4. Unrevised entry: <id>, <id>@<version>, and <id>@<version>-no-revision all resolve to original.
    for unrev_ref in ["plain-pos", "plain-pos@3.0.0", "plain-pos@3.0.0-no-revision"] {
        let p = index.resolve(unrev_ref).unwrap();
        assert_eq!(p.files[0].sha256, Sha256::of(UNREVISED_BYTES), "{unrev_ref}");
        assert!(p.active_revision().is_none());
        assert_eq!(p.cache_dir_name(), "plain-pos");
    }

    // 5. Missing versions or revision dates return NotFound; malformed @ syntax returns InvalidReference.
    for missing in [
        "en-words@2.0",
        "en-words@2.0-no-revision",
        "en-words@1.0-revision-2026-01-01",
        "plain-pos@3.0.0-revision-2026-03-01",
        "unknown@1.0",
    ] {
        assert!(matches!(index.get(missing), Err(ZooError::NotFound(_))), "{missing}");
    }
    assert!(matches!(index.get("en-words@1.0-revision-2026-02-29"), Err(ZooError::InvalidReference(_))));

    // 6. Refused entries return Refused under every reference form.
    for refused_ref in [
        "refused-corpus",
        "refused-corpus@1.0",
        "refused-corpus@1.0-no-revision",
        "refused-corpus@1.0-revision-2026-03-01",
        "refused-corpus@9.9",
    ] {
        match index.get(refused_ref) {
            Err(ZooError::Refused { id, licences }) => {
                assert_eq!(id.as_str(), "refused-corpus");
                assert_eq!(licences, [Licence::CcByNd40]);
            }
            other => panic!("{refused_ref}: {other:?}"),
        }
    }

    // 7. Fetching original and multiple revisions into the same cache directory keeps all three isolated.
    let cache = scratch("isolated-cache");
    let transport = Memory::of(&[
        ("https://example.org/lex/v0/words.txt", V0_BYTES),
        ("https://example.org/lex/2026-03-01/words.txt", V1_BYTES),
        ("https://example.org/lex/2026-04-15/words.txt", V2_BYTES),
    ]);
    let user: UserId = "alice".parse().unwrap();
    let acc = Acceptances::default();
    let zoo = Zoo::new(index.clone(), cache.to_path_buf(), Policy::default(), &transport);

    let f_orig = zoo.fetch("en-words@1.0-no-revision", &user, &acc).unwrap();
    let f_rev1 = zoo.fetch("en-words@1.0-revision-2026-03-01", &user, &acc).unwrap();
    let f_latest = zoo.fetch("en-words@1.0", &user, &acc).unwrap();

    assert_eq!(f_orig.dir, cache.join("en-words"));
    assert_eq!(f_rev1.dir, cache.join("en-words@revision-2026-03-01"));
    assert_eq!(f_latest.dir, cache.join("en-words@revision-2026-04-15"));
    assert_eq!(fs::read(f_orig.single().unwrap()).unwrap(), V0_BYTES);
    assert_eq!(fs::read(f_rev1.single().unwrap()).unwrap(), V1_BYTES);
    assert_eq!(fs::read(f_latest.single().unwrap()).unwrap(), V2_BYTES);

    // Offline Zoo verifies and serves all three simultaneously from cache.
    let offline = Zoo::new(index, cache.to_path_buf(), Policy::default(), &Offline);
    for (r, expected) in [
        ("en-words@1.0-no-revision", V0_BYTES),
        ("en-words@1.0-revision-2026-03-01", V1_BYTES),
        ("en-words@1.0-revision-2026-04-15", V2_BYTES),
        ("en-words@1.0", V2_BYTES),
        ("en-words", V2_BYTES),
    ] {
        assert_eq!(offline.cache_status(r).unwrap(), CacheStatus::Cached, "{r}");
        let got = offline.fetch(r, &user, &acc).unwrap();
        assert_eq!(fs::read(got.single().unwrap()).unwrap(), expected, "{r}");
    }
}
