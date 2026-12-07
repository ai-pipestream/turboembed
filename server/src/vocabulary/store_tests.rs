use super::*;

#[test]
fn metadata_failure_removes_dictionary_payloads_and_allows_retry() {
    let dir = turbo_scratch::Scratch::at(
        std::env::temp_dir().join(format!("turbo-dictionary-write-error-{}", std::process::id())),
    );
    for image in [None, Some(b"compiled image".as_slice())] {
        let root = dir.join(if image.is_some() { "compiled" } else { "plain" });
        let store = Store::open(&root).unwrap();
        let bytes = b"word\n";
        let d = Dictionary {
            descriptor: DictionaryArtifactDescriptor {
                artifact_id: "dictionary".into(),
                sha256: turbo_maxent::sha256(bytes).to_hex(),
                byte_size: bytes.len() as u64,
                ..Default::default()
            },
            has_header_row: false,
        };
        let dictionaries = root.join(DICTIONARIES);
        let metadata = dictionaries.join("dictionary.meta");
        fs::create_dir(&metadata).unwrap();
        assert!(store.put_dictionary(d.clone(), bytes, image).unwrap_err().contains(".meta"));
        assert!(store.dictionaries().is_empty());
        assert!(store.read("dictionary").unwrap().is_none());
        assert_eq!(fs::read_dir(&dictionaries).unwrap().count(), 1);
        assert!(metadata.is_dir());

        fs::remove_dir(metadata).unwrap();
        assert_eq!(store.put_dictionary(d.clone(), bytes, image).unwrap(), d.descriptor);
        drop(store);
        let reopened = Store::open(&root).unwrap();
        assert_eq!(reopened.dictionaries(), vec![d.descriptor.clone()]);
        let Some(Stored::Dictionary(descriptor, data)) = reopened.read("dictionary").unwrap() else {
            panic!("retried dictionary must be readable");
        };
        assert_eq!((descriptor.descriptor, data.as_slice()), (d.descriptor, bytes.as_slice()));
        if let Some(expected) = image {
            assert_eq!(fs::read(dictionaries.join("dictionary.image")).unwrap(), expected);
        }
    }
}

#[test]
fn reopening_ignores_vocabulary_data_without_metadata() {
    let dir = turbo_scratch::Scratch::at(
        std::env::temp_dir().join(format!("turbo-vocabulary-reopen-{}", std::process::id())),
    );
    let vocabularies = dir.join(VOCABULARIES);
    fs::create_dir_all(&vocabularies).unwrap();
    let data = vocabularies.join("interrupted.tsv");
    let temp = vocabularies.join(".tmp-interrupted");
    fs::write(&data, b"word\t2\n").unwrap();
    fs::write(&temp, b"partial metadata").unwrap();

    let reopened = Store::open(&dir).unwrap();
    assert!(reopened.vocabularies().is_empty());
    assert!(reopened.read("interrupted").unwrap().is_none());
    assert_eq!(fs::read(data).unwrap(), b"word\t2\n");
    assert!(!temp.exists());
}

#[test]
fn temporary_file_is_removed_after_write_or_sync_error() {
    let dir = turbo_scratch::Scratch::at(
        std::env::temp_dir().join(format!("turbo-store-write-error-{}", std::process::id())),
    );
    let store = Store::open(&dir).unwrap();
    for (seq, failed_step) in ["write", "sync"].into_iter().enumerate() {
        let error = store.write_with(VOCABULARIES, "artifact.tsv", |file| {
            if failed_step == "sync" {
                file.write_all(b"complete payload").unwrap();
            } else {
                file.write_all(b"partial").unwrap();
            }
            Err(std::io::Error::other(failed_step))
        });
        let tmp = dir.join(VOCABULARIES).join(format!("{TMP}{}-{seq}", std::process::id()));
        assert_eq!(error, Err(io(&tmp, std::io::Error::other(failed_step))));
        assert_eq!(fs::read_dir(dir.join(VOCABULARIES)).unwrap().count(), 0);
    }
}

#[test]
fn failed_vocabulary_metadata_write_removes_tsv_and_allows_retry() {
    let dir =
        turbo_scratch::Scratch::at(std::env::temp_dir().join(format!("turbo-vocab-write-{}", std::process::id())));
    let store = Store::open(&dir).unwrap();
    let id = "test-vocabulary";
    let bytes = b"word\t2\n";
    let descriptor = VocabularyArtifactDescriptor {
        artifact_id: id.into(),
        byte_size: bytes.len() as u64,
        sha256: turbo_maxent::sha256(bytes).to_hex(),
        ..Default::default()
    };
    let vocabularies = dir.join(VOCABULARIES);
    let metadata = vocabularies.join(format!("{id}.meta"));
    fs::create_dir(&metadata).unwrap();

    assert!(store.put_vocabulary(descriptor.clone(), bytes).unwrap_err().contains(".meta"));
    assert!(store.vocabularies().is_empty());
    assert!(store.read(id).unwrap().is_none());
    assert_eq!(fs::read_dir(&vocabularies).unwrap().count(), 1, "only the metadata obstruction should remain");
    assert!(metadata.is_dir());

    fs::remove_dir(&metadata).unwrap();
    assert_eq!(store.put_vocabulary(descriptor.clone(), bytes).unwrap(), (descriptor.clone(), true));
    drop(store);
    let reopened = Store::open(&dir).unwrap();
    assert_eq!(reopened.vocabularies(), vec![descriptor.clone()]);
    let Some(Stored::Vocabulary(stored, data)) = reopened.read(id).unwrap() else {
        panic!("the retried vocabulary must be readable");
    };
    assert_eq!(stored, descriptor);
    assert_eq!(data, bytes);
}
