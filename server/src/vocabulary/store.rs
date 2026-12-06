//! The vocabulary store: a directory holding each artifact's bytes and a
//! small descriptor file beside them, `dictionaries/<id>.data` and
//! `<id>.meta` (with `<id>.image` for a compiled glossary), and
//! `vocabularies/<id>.tsv` and `<id>.meta`.
//!
//! Each file is synced under a temporary name before it is renamed into
//! place. An artifact becomes visible when its descriptor is installed.
//! Opening the store removes temporary files and indexes descriptors.
//! If the process stops before the descriptor rename, an installed
//! payload stays on disk but is absent from listings and reads.
//! The index lock serializes writers within the store.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::proto::vocabulary::{
    CorpusStatisticsArtifactDescriptor, DictionaryArtifactDescriptor, SuggestLexiconArtifactDescriptor,
    VocabularyArtifactDescriptor, VoronoiCentroidArtifactDescriptor,
};

use super::feedback::{corpus_stats_meta, read_corpus_stats, read_voronoi, voronoi_meta};

const DICTIONARIES: &str = "dictionaries";
const VOCABULARIES: &str = "vocabularies";
const SUGGEST: &str = "suggest";
const CORPUS_STATS: &str = "corpus_stats";
const VORONOI: &str = "centroids";
const TMP: &str = ".tmp-";

/// A stored dictionary: its descriptor and how its upload is read again.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Dictionary {
    pub(crate) descriptor: DictionaryArtifactDescriptor,
    pub(crate) has_header_row: bool,
}

#[derive(Default)]
struct Index {
    dictionaries: BTreeMap<String, Dictionary>,
    vocabularies: BTreeMap<String, VocabularyArtifactDescriptor>,
    suggest_lexicons: BTreeMap<String, SuggestLexiconArtifactDescriptor>,
    corpus_stats: BTreeMap<String, CorpusStatisticsArtifactDescriptor>,
    voronoi: BTreeMap<String, VoronoiCentroidArtifactDescriptor>,
}

pub(crate) struct Store {
    dir: PathBuf,
    index: Mutex<Index>,
    seq: AtomicU64,
}

/// One artifact's descriptor and bytes, as DownloadVocabulary sends them.
pub(crate) enum Stored {
    Dictionary(DictionaryArtifactDescriptor, Vec<u8>),
    Vocabulary(VocabularyArtifactDescriptor, Vec<u8>),
}

fn io(path: &Path, e: std::io::Error) -> String {
    format!("{}: {e}", path.display())
}

/// `key=value` lines. Values never hold a line break: names and
/// languages are refused with control characters before they get here.
pub(super) fn meta(fields: &[(&str, String)]) -> Vec<u8> {
    let mut out = String::new();
    for (k, v) in fields {
        out.push_str(k);
        out.push('=');
        out.push_str(v);
        out.push('\n');
    }
    out.into_bytes()
}

fn parse_meta(text: &str) -> BTreeMap<&str, &str> {
    text.lines().filter_map(|l| l.split_once('=')).collect()
}

pub(super) fn num(m: &BTreeMap<&str, &str>, k: &str) -> Result<u64, String> {
    m.get(k).and_then(|v| v.parse().ok()).ok_or_else(|| format!("no number {k}"))
}

pub(super) fn text(m: &BTreeMap<&str, &str>, k: &str) -> String {
    m.get(k).copied().unwrap_or_default().to_owned()
}

#[cfg(test)]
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
        assert_eq!((descriptor, data.as_slice()), (d.descriptor, bytes.as_slice()));
        if let Some(expected) = image {
            assert_eq!(fs::read(dictionaries.join("dictionary.image")).unwrap(), expected);
        }
    }
}

fn dictionary_meta(d: &Dictionary) -> Vec<u8> {
    let x = &d.descriptor;
    meta(&[
        ("artifact_id", x.artifact_id.clone()),
        ("format_id", x.format_id.clone()),
        ("language", x.language.clone()),
        ("name", x.name.clone()),
        ("entry_count", x.entry_count.to_string()),
        ("byte_size", x.byte_size.to_string()),
        ("sha256", x.sha256.clone()),
        ("has_header_row", u8::from(d.has_header_row).to_string()),
    ])
}

fn read_dictionary(text_: &str) -> Result<Dictionary, String> {
    let m = parse_meta(text_);
    let descriptor = DictionaryArtifactDescriptor {
        artifact_id: text(&m, "artifact_id"),
        format_id: text(&m, "format_id"),
        language: text(&m, "language"),
        name: text(&m, "name"),
        entry_count: num(&m, "entry_count")?,
        byte_size: num(&m, "byte_size")?,
        sha256: text(&m, "sha256"),
    };
    Ok(Dictionary { descriptor, has_header_row: num(&m, "has_header_row")? == 1 })
}

fn vocabulary_meta(v: &VocabularyArtifactDescriptor) -> Vec<u8> {
    meta(&[
        ("artifact_id", v.artifact_id.clone()),
        ("language", v.language.clone()),
        ("documents", v.documents.to_string()),
        ("tokens", v.tokens.to_string()),
        ("term_count", v.term_count.to_string()),
        ("ngram_count", v.ngram_count.to_string()),
        ("byte_size", v.byte_size.to_string()),
        ("sha256", v.sha256.clone()),
        ("seed_dictionary_artifact_id", v.seed_dictionary_artifact_id.clone()),
    ])
}

#[cfg(test)]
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

fn read_vocabulary(text_: &str) -> Result<VocabularyArtifactDescriptor, String> {
    let m = parse_meta(text_);
    Ok(VocabularyArtifactDescriptor {
        artifact_id: text(&m, "artifact_id"),
        language: text(&m, "language"),
        documents: num(&m, "documents")?,
        tokens: num(&m, "tokens")?,
        term_count: num(&m, "term_count")?,
        ngram_count: num(&m, "ngram_count")?,
        byte_size: num(&m, "byte_size")?,
        sha256: text(&m, "sha256"),
        seed_dictionary_artifact_id: text(&m, "seed_dictionary_artifact_id"),
    })
}

fn suggest_meta(s: &SuggestLexiconArtifactDescriptor) -> Vec<u8> {
    meta(&[
        ("artifact_id", s.artifact_id.clone()),
        ("language", s.language.clone()),
        ("entry_count", s.entry_count.to_string()),
        ("stem_count", s.stem_count.to_string()),
        ("byte_size", s.byte_size.to_string()),
        ("sha256", s.sha256.clone()),
    ])
}

fn read_suggest(text_: &str) -> Result<SuggestLexiconArtifactDescriptor, String> {
    let m = parse_meta(text_);
    Ok(SuggestLexiconArtifactDescriptor {
        artifact_id: text(&m, "artifact_id"),
        language: text(&m, "language"),
        entry_count: num(&m, "entry_count")?,
        stem_count: num(&m, "stem_count")?,
        byte_size: num(&m, "byte_size")?,
        sha256: text(&m, "sha256"),
    })
}

/// The descriptors in `dir`, temporary files removed. A descriptor that
/// does not parse, or whose id is not its file's name, is refused.
fn scan<T>(dir: &Path, parse: impl Fn(&str) -> Result<T, String>, id: impl Fn(&T) -> &str) -> Result<Vec<T>, String> {
    let mut out = Vec::new();
    for entry in fs::read_dir(dir).map_err(|e| io(dir, e))? {
        let path = entry.map_err(|e| io(dir, e))?.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        if name.starts_with(TMP) {
            fs::remove_file(&path).map_err(|e| io(&path, e))?;
            continue;
        }
        let Some(stem) = name.strip_suffix(".meta") else { continue };
        let body = fs::read_to_string(&path).map_err(|e| io(&path, e))?;
        let t = parse(&body).map_err(|e| format!("{}: {e}", path.display()))?;
        if id(&t) != stem {
            return Err(format!("{}: names artifact {}", path.display(), id(&t)));
        }
        out.push(t);
    }
    Ok(out)
}

#[cfg(test)]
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

impl Store {
    /// The store in `dir`, made when it does not exist.
    pub(crate) fn open(dir: &Path) -> Result<Store, String> {
        let mut index = Index::default();
        for sub in [DICTIONARIES, VOCABULARIES, SUGGEST, CORPUS_STATS, VORONOI] {
            let p = dir.join(sub);
            fs::create_dir_all(&p).map_err(|e| io(&p, e))?;
        }
        for d in scan(&dir.join(DICTIONARIES), read_dictionary, |d| &d.descriptor.artifact_id)? {
            index.dictionaries.insert(d.descriptor.artifact_id.clone(), d);
        }
        for v in scan(&dir.join(VOCABULARIES), read_vocabulary, |v| &v.artifact_id)? {
            index.vocabularies.insert(v.artifact_id.clone(), v);
        }
        for s in scan(&dir.join(SUGGEST), read_suggest, |s| &s.artifact_id)? {
            index.suggest_lexicons.insert(s.artifact_id.clone(), s);
        }
        for c in scan(&dir.join(CORPUS_STATS), read_corpus_stats, |c| &c.artifact_id)? {
            index.corpus_stats.insert(c.artifact_id.clone(), c);
        }
        for vc in scan(&dir.join(VORONOI), read_voronoi, |vc| &vc.artifact_id)? {
            index.voronoi.insert(vc.artifact_id.clone(), vc);
        }
        Ok(Store { dir: dir.to_owned(), index: Mutex::new(index), seq: AtomicU64::new(0) })
    }

    fn index(&self) -> std::sync::MutexGuard<'_, Index> {
        self.index.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub(crate) fn dictionaries(&self) -> Vec<DictionaryArtifactDescriptor> {
        self.index().dictionaries.values().map(|d| d.descriptor.clone()).collect()
    }

    pub(crate) fn vocabularies(&self) -> Vec<VocabularyArtifactDescriptor> {
        self.index().vocabularies.values().cloned().collect()
    }

    pub(crate) fn suggest_lexicons(&self) -> Vec<SuggestLexiconArtifactDescriptor> {
        self.index().suggest_lexicons.values().cloned().collect()
    }

    pub(crate) fn corpus_statistics(&self) -> Vec<CorpusStatisticsArtifactDescriptor> {
        self.index().corpus_stats.values().cloned().collect()
    }

    pub(crate) fn voronoi_centroids(&self) -> Vec<VoronoiCentroidArtifactDescriptor> {
        self.index().voronoi.values().cloned().collect()
    }

    pub(crate) fn dictionary(&self, id: &str) -> Option<Dictionary> {
        self.index().dictionaries.get(id).cloned()
    }

    pub(crate) fn vocabulary_descriptor(&self, id: &str) -> Option<VocabularyArtifactDescriptor> {
        self.index().vocabularies.get(id).cloned()
    }

    pub(crate) fn suggest_file(&self, id: &str) -> Option<(SuggestLexiconArtifactDescriptor, PathBuf)> {
        let desc = self.index().suggest_lexicons.get(id)?.clone();
        Some((desc, self.dir.join(SUGGEST).join(format!("{id}.slex"))))
    }

    /// Checks whether `id` is in the store's index and whether its stored
    /// descriptor has `sha256`.
    pub(crate) fn check_digest(&self, id: &str, sha256: &str) -> Option<bool> {
        let index = self.index();
        if let Some(d) = index.dictionaries.get(id) {
            Some(d.descriptor.sha256 == sha256)
        } else if let Some(v) = index.vocabularies.get(id) {
            Some(v.sha256 == sha256)
        } else if let Some(c) = index.corpus_stats.get(id) {
            Some(c.sha256 == sha256)
        } else if let Some(vc) = index.voronoi.get(id) {
            Some(vc.sha256 == sha256)
        } else {
            index.suggest_lexicons.get(id).map(|s| s.sha256 == sha256)
        }
    }

    /// Writes `bytes` to `dir/name` through a synced temporary file.
    fn write(&self, dir: &str, name: &str, bytes: &[u8]) -> Result<(), String> {
        self.write_with(dir, name, |file| file.write_all(bytes).and_then(|()| file.sync_all()))
    }

    fn write_with(
        &self,
        dir: &str,
        name: &str,
        write_and_sync: impl FnOnce(&mut fs::File) -> std::io::Result<()>,
    ) -> Result<(), String> {
        let n = self.seq.fetch_add(1, Ordering::Relaxed);
        let tmp = self.dir.join(dir).join(format!("{TMP}{}-{n}", std::process::id()));
        let dest = self.dir.join(dir).join(name);
        let mut f = fs::File::create(&tmp).map_err(|e| io(&tmp, e))?;
        let result = write_and_sync(&mut f);
        drop(f);
        if let Err(error) = result {
            let _ = fs::remove_file(&tmp);
            return Err(io(&tmp, error));
        }
        fs::rename(&tmp, &dest).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            io(&dest, e)
        })
    }

    /// Stores a dictionary, or answers with the one already stored under
    /// its id.
    pub(crate) fn put_dictionary(
        &self,
        d: Dictionary,
        bytes: &[u8],
        image: Option<&[u8]>,
    ) -> Result<DictionaryArtifactDescriptor, String> {
        let mut index = self.index();
        let id = d.descriptor.artifact_id.clone();
        if let Some(have) = index.dictionaries.get(&id) {
            return Ok(have.descriptor.clone());
        }
        let data_name = format!("{id}.data");
        let image_name = format!("{id}.image");
        self.write(DICTIONARIES, &data_name, bytes)?;
        let mut installed_image = false;
        let result = (|| {
            if let Some(image) = image {
                self.write(DICTIONARIES, &image_name, image)?;
                installed_image = true;
            }
            self.write(DICTIONARIES, &format!("{id}.meta"), &dictionary_meta(&d))
        })();
        if let Err(mut error) = result {
            for name in [installed_image.then_some(image_name), Some(data_name)].into_iter().flatten() {
                let path = self.dir.join(DICTIONARIES).join(name);
                if let Err(cleanup) = fs::remove_file(&path)
                    && cleanup.kind() != std::io::ErrorKind::NotFound
                {
                    error.push_str(&format!(". Removing dictionary payload failed: {}", io(&path, cleanup)));
                }
            }
            return Err(error);
        }
        let out = d.descriptor.clone();
        index.dictionaries.insert(id, d);
        Ok(out)
    }

    /// Stores a vocabulary, or answers with the one already stored under
    /// its id. The flag is whether this call stored it.
    pub(crate) fn put_vocabulary(
        &self,
        v: VocabularyArtifactDescriptor,
        bytes: &[u8],
    ) -> Result<(VocabularyArtifactDescriptor, bool), String> {
        let mut index = self.index();
        if let Some(have) = index.vocabularies.get(&v.artifact_id) {
            return Ok((have.clone(), false));
        }
        let data_name = format!("{}.tsv", v.artifact_id);
        self.write(VOCABULARIES, &data_name, bytes)?;
        if let Err(error) = self.write(VOCABULARIES, &format!("{}.meta", v.artifact_id), &vocabulary_meta(&v)) {
            let path = self.dir.join(VOCABULARIES).join(data_name);
            if let Err(cleanup) = fs::remove_file(&path)
                && cleanup.kind() != std::io::ErrorKind::NotFound
            {
                return Err(format!("{error}. Removing the vocabulary data also failed: {}", io(&path, cleanup)));
            }
            return Err(error);
        }
        index.vocabularies.insert(v.artifact_id.clone(), v.clone());
        Ok((v, true))
    }

    pub(crate) fn put_suggest(
        &self,
        s: SuggestLexiconArtifactDescriptor,
        bytes: &[u8],
    ) -> Result<SuggestLexiconArtifactDescriptor, String> {
        let mut index = self.index();
        if let Some(have) = index.suggest_lexicons.get(&s.artifact_id) {
            return Ok(have.clone());
        }
        self.write(SUGGEST, &format!("{}.slex", s.artifact_id), bytes)?;
        self.write(SUGGEST, &format!("{}.meta", s.artifact_id), &suggest_meta(&s))?;
        index.suggest_lexicons.insert(s.artifact_id.clone(), s.clone());
        Ok(s)
    }

    pub(crate) fn put_corpus_stats(
        &self,
        c: CorpusStatisticsArtifactDescriptor,
        bytes: &[u8],
    ) -> Result<CorpusStatisticsArtifactDescriptor, String> {
        let mut index = self.index();
        if let Some(have) = index.corpus_stats.get(&c.artifact_id) {
            return Ok(have.clone());
        }
        self.write(CORPUS_STATS, &format!("{}.cidf", c.artifact_id), bytes)?;
        self.write(CORPUS_STATS, &format!("{}.meta", c.artifact_id), &corpus_stats_meta(&c))?;
        index.corpus_stats.insert(c.artifact_id.clone(), c.clone());
        Ok(c)
    }

    pub(crate) fn put_voronoi(
        &self,
        v: VoronoiCentroidArtifactDescriptor,
        bytes: &[u8],
    ) -> Result<VoronoiCentroidArtifactDescriptor, String> {
        let mut index = self.index();
        if let Some(have) = index.voronoi.get(&v.artifact_id) {
            return Ok(have.clone());
        }
        self.write(VORONOI, &format!("{}.tcent", v.artifact_id), bytes)?;
        self.write(VORONOI, &format!("{}.meta", v.artifact_id), &voronoi_meta(&v))?;
        index.voronoi.insert(v.artifact_id.clone(), v.clone());
        Ok(v)
    }

    /// Removes an artifact, its descriptor first: false when there is none.
    pub(crate) fn delete(&self, id: &str) -> Result<bool, String> {
        let mut index = self.index();
        let (dir, files): (&str, &[&str]) = if index.dictionaries.contains_key(id) {
            (DICTIONARIES, &["meta", "data", "image"])
        } else if index.vocabularies.contains_key(id) {
            (VOCABULARIES, &["meta", "tsv"])
        } else if index.suggest_lexicons.contains_key(id) {
            (SUGGEST, &["meta", "slex"])
        } else if index.corpus_stats.contains_key(id) {
            (CORPUS_STATS, &["meta", "cidf"])
        } else if index.voronoi.contains_key(id) {
            (VORONOI, &["meta", "tcent"])
        } else {
            return Ok(false);
        };
        for ext in files {
            let p = self.dir.join(dir).join(format!("{id}.{ext}"));
            match fs::remove_file(&p) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(io(&p, e)),
                _ => {}
            }
        }
        index.dictionaries.remove(id);
        index.vocabularies.remove(id);
        index.suggest_lexicons.remove(id);
        index.corpus_stats.remove(id);
        index.voronoi.remove(id);
        Ok(true)
    }

    pub(crate) fn read_feedback(
        &self,
        id: &str,
    ) -> Result<Option<(crate::proto::vocabulary::vocabulary_artifact_chunk::Frame, Vec<u8>)>, String> {
        use crate::proto::vocabulary::vocabulary_artifact_chunk::Frame;
        let (path, size, sha, frame) = {
            let index = self.index();
            if let Some(c) = index.corpus_stats.get(id) {
                (
                    self.dir.join(CORPUS_STATS).join(format!("{id}.cidf")),
                    c.byte_size,
                    c.sha256.clone(),
                    Frame::CorpusStatistics(c.clone()),
                )
            } else if let Some(v) = index.voronoi.get(id) {
                (
                    self.dir.join(VORONOI).join(format!("{id}.tcent")),
                    v.byte_size,
                    v.sha256.clone(),
                    Frame::VoronoiCentroids(v.clone()),
                )
            } else {
                return Ok(None);
            }
        };
        let bytes = match fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(io(&path, e)),
        };
        if bytes.len() as u64 != size || turbo_maxent::sha256(&bytes).to_hex() != sha {
            return Err(format!("{}: the stored bytes do not match their descriptor", path.display()));
        }
        Ok(Some((frame, bytes)))
    }

    pub(crate) fn read_suggest(&self, id: &str) -> Result<Option<(SuggestLexiconArtifactDescriptor, Vec<u8>)>, String> {
        let Some((desc, path)) = self.suggest_file(id) else {
            return Ok(None);
        };
        let bytes = match fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(io(&path, e)),
        };
        if bytes.len() as u64 != desc.byte_size || turbo_maxent::sha256(&bytes).to_hex() != desc.sha256 {
            return Err(format!("{}: the stored bytes do not match their descriptor", path.display()));
        }
        Ok(Some((desc, bytes)))
    }

    /// An artifact's descriptor and bytes, checked against the descriptor's
    /// size and digest. An artifact deleted while it is read is not found.
    pub(crate) fn read(&self, id: &str) -> Result<Option<Stored>, String> {
        let (path, empty) = {
            let index = self.index();
            if let Some(d) = index.dictionaries.get(id) {
                let path = self.dir.join(DICTIONARIES).join(format!("{id}.data"));
                (path, Stored::Dictionary(d.descriptor.clone(), Vec::new()))
            } else if let Some(v) = index.vocabularies.get(id) {
                (self.dir.join(VOCABULARIES).join(format!("{id}.tsv")), Stored::Vocabulary(v.clone(), Vec::new()))
            } else {
                return Ok(None);
            }
        };
        let bytes = match fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(io(&path, e)),
        };
        let (size, sha) = match &empty {
            Stored::Dictionary(d, _) => (d.byte_size, &d.sha256),
            Stored::Vocabulary(v, _) => (v.byte_size, &v.sha256),
        };
        if bytes.len() as u64 != size || turbo_maxent::sha256(&bytes).to_hex() != *sha {
            return Err(format!("{}: the stored bytes do not match their descriptor", path.display()));
        }
        Ok(Some(match empty {
            Stored::Dictionary(d, _) => Stored::Dictionary(d, bytes),
            Stored::Vocabulary(v, _) => Stored::Vocabulary(v, bytes),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
