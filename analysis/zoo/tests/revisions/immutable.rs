//! In-place published file digest refusal and revision import checks.

use std::path::PathBuf;

use turbo_zoo::import::{BundleImport, Described, add_revision_to, add_to, bundle};
use turbo_zoo::{Index, RevisionDate, Sha256, Sha512};

use super::{UNREVISED_BYTES, V0_BYTES, V1_BYTES, V2_BYTES, file_json, multi_revision_index_json};

fn testdata(name: &str) -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata").join(name)
}

#[test]
fn in_place_file_digest_and_metadata_changes_are_refused() {
    let baseline = multi_revision_index_json();
    let base_index = Index::parse(baseline.as_bytes()).unwrap();

    // Exact copy passes.
    Index::check_immutable_bytes(baseline.as_bytes(), baseline.as_bytes()).unwrap();
    base_index.check_immutable_update(&base_index).unwrap();

    // Adding an `also` mirror for identical bytes or appending a later revision (2026-05-01) passes.
    let with_mirror = baseline.replace(
        r#""url": "https://example.org/lex/v0/words.txt""#,
        r#""url": "https://example.org/lex/v0/words.txt", "also": ["https://mirror.example.org/lex/v0/words.txt"]"#,
    );
    Index::check_immutable_bytes(baseline.as_bytes(), with_mirror.as_bytes()).unwrap();

    let v3_file = file_json("words.txt", "https://example.org/lex/2026-05-01/words.txt", b"third-rev\n");
    let apr_block = format!(
        r#"{{
          "date": "2026-04-15",
          "reason": "Fix UTF-8 normalization of contractions.",
          "files": [{}]
        }}"#,
        file_json("words.txt", "https://example.org/lex/2026-04-15/words.txt", V2_BYTES)
    );
    let with_later_rev = baseline.replace(
        &apr_block,
        &format!(
            r#"{apr_block},
        {{
          "date": "2026-05-01",
          "reason": "Add missing hyphenated entries.",
          "files": [{v3_file}]
        }}"#
        ),
    );
    Index::check_immutable_bytes(baseline.as_bytes(), with_later_rev.as_bytes()).unwrap();

    // Mutating SHA-256, SHA-512, size, file path/set, version, or existing revisions in place is refused.
    let v0_sha256 = Sha256::of(V0_BYTES).to_string();
    let v0_sha512 = Sha512::of(V0_BYTES).to_string();
    let v1_sha256 = Sha256::of(V1_BYTES).to_string();
    let tampered_sha256 = Sha256::of(b"tampered").to_string();
    let tampered_sha512 = Sha512::of(b"tampered").to_string();

    let extra_file = file_json("extra.txt", "https://example.org/plain/extra.txt", b"extra");
    let plain_orig = file_json("model.bin", "https://example.org/plain/model.bin", UNREVISED_BYTES);

    let mutations: Vec<(String, &str)> = vec![
        (baseline.replacen(&v0_sha256, &tampered_sha256, 1), "en-words@1.0-no-revision/words.txt: published SHA-256"),
        (baseline.replacen(&v0_sha512, &tampered_sha512, 1), "en-words@1.0-no-revision/words.txt: published SHA-512"),
        (
            baseline.replacen(&format!("\"size\": {}", V0_BYTES.len()), "\"size\": 9999", 1),
            "en-words@1.0-no-revision/words.txt: published size",
        ),
        (
            baseline.replacen(&v1_sha256, &tampered_sha256, 1),
            "en-words@1.0-revision-2026-03-01/words.txt: published SHA-256",
        ),
        (
            baseline.replace("\"path\": \"model.bin\"", "\"path\": \"renamed.bin\""),
            "plain-pos@3.0.0-no-revision/model.bin: published file cannot be removed",
        ),
        (
            baseline.replace(&format!("[{plain_orig}]"), &format!("[{plain_orig}, {extra_file}]")),
            "plain-pos@3.0.0-no-revision/extra.txt: cannot add a file",
        ),
        (
            baseline.replace("\"version\": \"3.0.0\"", "\"version\": \"4.0.0\""),
            "plain-pos: published version \"3.0.0\" cannot be changed in place",
        ),
    ];

    for (mutated, expected) in &mutations {
        let err = Index::check_immutable_bytes(baseline.as_bytes(), mutated.as_bytes()).unwrap_err().to_string();
        assert!(err.contains(expected), "expected {expected:?} in {err:?}");
    }

    // Deleting an already-published revision (with_later_rev -> baseline drops 2026-05-01).
    let drop_err =
        Index::check_immutable_bytes(with_later_rev.as_bytes(), baseline.as_bytes()).unwrap_err().to_string();
    assert!(
        drop_err.contains("en-words@1.0-revision-2026-05-01: cannot remove an already-published revision"),
        "{drop_err}"
    );

    // Backdating a new revision (baseline with only 2026-04-15 -> candidate inserting 2026-03-01).
    let only_apr = baseline.replace(
        &format!(
            r#"{{
          "date": "2026-03-01",
          "reason": "Remove duplicate header lines.",
          "files": [{}]
        }},
        "#,
            file_json("words.txt", "https://example.org/lex/2026-03-01/words.txt", V1_BYTES)
        ),
        "",
    );
    let backdate_err = Index::check_immutable_bytes(only_apr.as_bytes(), baseline.as_bytes()).unwrap_err().to_string();
    assert!(
        backdate_err.contains("must carry a date after the latest published revision 2026-04-15"),
        "{backdate_err}"
    );
}

#[test]
fn bundle_revisions_and_import_helpers_preserve_original_and_enforce_immutability() {
    let spec = |id: &str| BundleImport {
        id: id.parse().unwrap(),
        base: "https://models.example.org/bundles/tiny/".parse().unwrap(),
        described: Described {
            license_terms: "https://models.example.org/bundles/tiny/LICENSE".parse().unwrap(),
            trained_on: Vec::new(),
            attribution: Some("Tiny bundle attribution.".into()),
            origin: None,
            component: None,
            language: Some("en".parse().unwrap()),
        },
    };
    let bert = bundle(&testdata("tiny-bert-bundle"), spec("tiny")).unwrap();
    let fixed = bundle(&testdata("tiny-static-bundle"), spec("tiny")).unwrap();

    let empty = Index::to_canonical_json(&[]);
    let first = add_to(empty.as_bytes(), bert).unwrap();

    // Overwriting published bundle digests in place via add_to is refused.
    let err = add_to(first.as_bytes(), fixed.clone()).unwrap_err().to_string();
    assert!(err.contains("tiny@1-no-revision") && err.contains("publish a revision"), "{err}");

    // Publishing as a revision via add_revision_to preserves tiny@1-no-revision and advances tiny / tiny@1.
    let date: RevisionDate = "2026-06-01".parse().unwrap();
    let revised = add_revision_to(first.as_bytes(), fixed, date, "Re-seal bundle with static table.").unwrap();
    let idx = Index::parse(revised.as_bytes()).unwrap();

    assert_eq!(idx.resolve("tiny").unwrap().bundle.as_ref().unwrap().model, "turbo-testdata/tiny-bert-static-16");
    assert_eq!(idx.resolve("tiny@1").unwrap().bundle.as_ref().unwrap().model, "turbo-testdata/tiny-bert-static-16");
    assert_eq!(
        idx.resolve("tiny@1-revision-2026-06-01").unwrap().bundle.as_ref().unwrap().model,
        "turbo-testdata/tiny-bert-static-16"
    );
    assert_eq!(idx.resolve("tiny@1-no-revision").unwrap().bundle.as_ref().unwrap().model, "turboembed/tiny-bert");
}
