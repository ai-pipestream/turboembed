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

    assert!(put(&store, bytes, digest.clone()).unwrap_err().contains("artifact.meta"));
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
