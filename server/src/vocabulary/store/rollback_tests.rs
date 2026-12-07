use super::*;

fn assert_payload_rollback<T: std::fmt::Debug + PartialEq>(
    dir: &str,
    put: impl Fn(&Store, &[u8], String) -> Result<T, String>,
    read: impl Fn(&Store) -> Option<(T, Vec<u8>)>,
) {
    let root = turbo_scratch::Scratch::at(
        std::env::temp_dir().join(format!("turbo-payload-rollback-{}-{dir}", std::process::id())),
    );
    let store = Store::open(&root).unwrap();
    let bytes = b"artifact";
    let digest = turbo_maxent::sha256(bytes).to_hex();
    let metadata = root.join(dir).join("artifact.meta");
    fs::create_dir(&metadata).unwrap();

    let error = put(&store, bytes, digest.clone()).unwrap_err();
    assert!(error.contains("artifact.meta") && !error.contains("Removing"), "{error}");
    assert!(read(&store).is_none());
    assert!(metadata.is_dir());
    assert_eq!(fs::read_dir(root.join(dir)).unwrap().count(), 1, "{dir}");

    fs::remove_dir(metadata).unwrap();
    drop(store);
    let store = Store::open(&root).unwrap();
    assert!(read(&store).is_none());
    let descriptor = put(&store, bytes, digest).unwrap();
    drop(store);
    let reopened = Store::open(&root).unwrap();
    assert_eq!(read(&reopened), Some((descriptor, bytes.to_vec())));
    assert_eq!(fs::read_dir(root.join(dir)).unwrap().count(), 2, "{dir}");
}

#[test]
fn suggest_payload_rolls_back() {
    assert_payload_rollback(
        SUGGEST,
        |store, bytes, sha256| {
            let descriptor = SuggestLexiconArtifactDescriptor {
                artifact_id: "artifact".into(),
                byte_size: bytes.len() as u64,
                sha256,
                ..Default::default()
            };
            store.put_suggest(descriptor, bytes)
        },
        |store| store.read_suggest("artifact").unwrap(),
    );
}

#[test]
fn corpus_stats_payload_rolls_back() {
    assert_payload_rollback(
        CORPUS_STATS,
        |store, bytes, sha256| {
            let descriptor = CorpusStatisticsArtifactDescriptor {
                artifact_id: "artifact".into(),
                byte_size: bytes.len() as u64,
                sha256,
                ..Default::default()
            };
            store.put_corpus_stats(descriptor, bytes)
        },
        |store| {
            store.read_feedback("artifact").unwrap().map(|(frame, bytes)| {
                use crate::proto::vocabulary::vocabulary_artifact_chunk::Frame;
                let Frame::CorpusStatistics(descriptor) = frame else { panic!("expected corpus statistics") };
                (descriptor, bytes)
            })
        },
    );
}

#[test]
fn centroid_payload_rolls_back() {
    assert_payload_rollback(
        VORONOI,
        |store, bytes, sha256| {
            let descriptor = VoronoiCentroidArtifactDescriptor {
                artifact_id: "artifact".into(),
                byte_size: bytes.len() as u64,
                sha256,
                ..Default::default()
            };
            store.put_voronoi(descriptor, bytes)
        },
        |store| {
            store.read_feedback("artifact").unwrap().map(|(frame, bytes)| {
                use crate::proto::vocabulary::vocabulary_artifact_chunk::Frame;
                let Frame::VoronoiCentroids(descriptor) = frame else { panic!("expected centroids") };
                (descriptor, bytes)
            })
        },
    );
}

#[test]
fn dictionary_payload_rolls_back_on_image_failure() {
    assert_dictionary_rollback("image");
}

#[test]
fn dictionary_payload_rolls_back_on_metadata_failure() {
    assert_dictionary_rollback("meta");
}

fn assert_dictionary_rollback(extension: &str) {
    let root = turbo_scratch::Scratch::at(
        std::env::temp_dir().join(format!("turbo-dictionary-rollback-{}-{extension}", std::process::id())),
    );
    let store = Store::open(&root).unwrap();
    let dir = root.join(DICTIONARIES);
    let obstruction = dir.join(format!("artifact.{extension}"));
    fs::create_dir(&obstruction).unwrap();

    let bytes = b"dictionary";
    let image = b"compiled dictionary";
    let put = |store: &Store| {
        let descriptor = DictionaryArtifactDescriptor {
            artifact_id: "artifact".into(),
            byte_size: bytes.len() as u64,
            sha256: turbo_maxent::sha256(bytes).to_hex(),
            ..Default::default()
        };
        store.put_dictionary(Dictionary { descriptor, has_header_row: false }, bytes, Some(image))
    };
    let error = put(&store).unwrap_err();
    assert!(error.contains(&format!("artifact.{extension}")) && !error.contains("Removing"), "{error}");
    assert!(store.dictionaries().is_empty());
    assert!(obstruction.is_dir());
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1, "{extension}");

    fs::remove_dir(obstruction).unwrap();
    drop(store);
    let store = Store::open(&root).unwrap();
    assert!(store.dictionaries().is_empty());
    let expected = put(&store).unwrap();
    drop(store);

    let store = Store::open(&root).unwrap();
    let Some(Stored::Dictionary(descriptor, data)) = store.read("artifact").unwrap() else {
        panic!("expected stored dictionary");
    };
    assert_eq!(descriptor, expected);
    assert_eq!(data, bytes);
    assert_eq!(fs::read(dir.join("artifact.image")).unwrap(), image);
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 3);
}

#[test]
fn rollback_reports_a_failed_removal_and_ignores_a_missing_payload() {
    let root = turbo_scratch::Scratch::at(
        std::env::temp_dir().join(format!("turbo-payload-rollback-cleanup-{}", std::process::id())),
    );
    let store = Store::open(&root).unwrap();
    // Removing a directory as a file fails with a kind other than NotFound
    // on every platform, whatever the user's privileges.
    let blocked = root.join(SUGGEST).join("artifact.slex");
    fs::create_dir(&blocked).unwrap();
    let mut error = String::from("write failed");
    store.rollback_payload(SUGGEST, "artifact.slex", &mut error);
    let note = format!("write failed. Removing artifact payload failed: {}: ", blocked.display());
    assert!(error.starts_with(&note) && error.len() > note.len(), "{error}");
    assert!(blocked.is_dir());

    let mut error = String::from("write failed");
    store.rollback_payload(SUGGEST, "missing.slex", &mut error);
    assert_eq!(error, "write failed");
}
