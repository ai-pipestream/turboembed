//! Models `turbo-bundle` can make by name: dense, static and sparse
//! embeddings and rerankers, each a recipe in bundle/recipes pinned to a
//! commit of its repository, with the SHA-256 of every file it fetches.
//! Nothing is fetched until a `fetch` or `make` names the model; no weights
//! are in this repository or its release archives. The other recipes are
//! made by path ([`BY_PATH`]). A recipe made by name has no directory, so
//! a file it reads beside it is carried here too ([`LOCAL`]).

/// Each model's id and its recipe.
pub const MODELS: &[(&str, &str)] = &[
    ("BAAI/bge-small-en-v1.5", include_str!("../recipes/bge-small-en-v1.5.json")),
    ("BAAI/bge-base-en-v1.5", include_str!("../recipes/bge-base-en-v1.5.json")),
    ("BAAI/bge-large-en-v1.5", include_str!("../recipes/bge-large-en-v1.5.json")),
    ("BAAI/bge-m3", include_str!("../recipes/bge-m3.json")),
    ("ibm-granite/granite-embedding-30m-english", include_str!("../recipes/granite-embedding-30m-english.json")),
    (
        "ibm-granite/granite-embedding-small-english-r2",
        include_str!("../recipes/granite-embedding-small-english-r2.json"),
    ),
    (
        "ibm-granite/granite-embedding-97m-multilingual-r2",
        include_str!("../recipes/granite-embedding-97m-multilingual-r2.json"),
    ),
    ("cross-encoder/ms-marco-MiniLM-L6-v2", include_str!("../recipes/ms-marco-minilm-l6-v2-rerank.json")),
    ("BAAI/bge-reranker-base", include_str!("../recipes/bge-reranker-base.json")),
    ("minishlab/potion-base-2M", include_str!("../recipes/potion/potion-base-2M.json")),
    ("minishlab/potion-base-4M", include_str!("../recipes/potion/potion-base-4M.json")),
    ("minishlab/potion-base-8M", include_str!("../recipes/potion/potion-base-8M.json")),
    ("minishlab/potion-base-32M", include_str!("../recipes/potion/potion-base-32M.json")),
    ("minishlab/potion-retrieval-32M", include_str!("../recipes/potion/potion-retrieval-32M.json")),
    ("minishlab/potion-science-32M", include_str!("../recipes/potion/potion-science-32M.json")),
    ("minishlab/potion-code-16M", include_str!("../recipes/potion/potion-code-16M.json")),
    ("minishlab/potion-code-16M-v2", include_str!("../recipes/potion/potion-code-16M-v2.json")),
    ("minishlab/potion-multilingual-128M", include_str!("../recipes/potion/potion-multilingual-128M.json")),
];

/// The files beside the recipes that a recipe made by name reads, each by
/// its name there: the calibration texts the BGE v1.5 encoders' NPU
/// embeddings graph is checked on. Staging checks each against the
/// recipe's pin, as it checks a file read from disk.
pub const LOCAL: &[(&str, &[u8])] =
    &[("all-minilm-l6-v2.calibration.jsonl", include_bytes!("../recipes/all-minilm-l6-v2.calibration.jsonl"))];

/// The recipes under bundle/recipes made only by their path, and why.
pub const BY_PATH: &[(&str, &str)] = &[
    ("all-minilm-l6-v2.json", "reads a calibration file beside the recipe"),
    ("all-minilm-l6-v2-npu-s256.json", "NPU fixed_seq=256 variant of all-minilm-l6-v2 (#1480)"),
    (
        "bge-small-en-v1.5-hailo.json",
        "a second build of BAAI/bge-small-en-v1.5 with the Hailo HEFs, which reads a calibration file beside the recipe",
    ),
    (
        "bge-small-en-v1.5-hailo-s256.json",
        "a build of BAAI/bge-small-en-v1.5 with a 256-token Hailo-10H HEF, which reads a calibration file beside the recipe",
    ),
    (
        "bge-base-en-v1.5-hailo.json",
        "a second build of BAAI/bge-base-en-v1.5 with the Hailo HEFs, which reads a calibration file beside the recipe",
    ),
    ("all-minilm-l6-v2-static.json", "reads a quality file beside the recipe"),
    ("bge-base-en-v1.5-static.json", "reads a quality file beside the recipe"),
    ("bge-m3-8192.json", "a second build of BAAI/bge-m3, whose id the catalogue gives bge-m3.json"),
    ("roberta-base-squad2.json", "trained on SQuAD 2.0 (CC BY-SA 4.0); the zoo fetches it after acceptance"),
    ("dslim-bert-base-ner.json", "trained on CoNLL-2003, whose text is not under an open licence"),
    (
        "dslim-bert-base-ner-hailo.json",
        "a second build of dslim/bert-base-NER with the Hailo-10H HEF; trained on CoNLL-2003, whose text is not under an \
         open licence",
    ),
    ("sat-1l-sm.json", "trained on UD treebanks of several licences, some share-alike"),
    ("sat-3l.json", "a sentence segmenter, not an embedding; the zoo fetches it as segment-any-text-sat-3l"),
    (
        "xlm-roberta-base.json",
        "a masked-LM encoder under the frozen-encoder UD heads (#1522, #1651), not an embedding model",
    ),
    ("nli-minilm2-l6-h768.json", "trained on SNLI and MultiNLI (CC BY-SA); the zoo fetches it after acceptance"),
    (
        "opensearch-neural-sparse-encoding-v1.json",
        "trained on MS MARCO (non-commercial research terms); local-only in the zoo",
    ),
    (
        "modernbert-base.json",
        "a rotary masked-LM encoder (#1461): a base for heads and a conformance target, not an embedding model",
    ),
    (
        "nomic-embed-text-v1.5.json",
        "fine-tuned on MS MARCO (non-commercial research terms) and Reddit pairs of unconfirmed terms; fetched after acceptance",
    ),
    ("colbertv2.json", "trained on MS MARCO (non-commercial research terms); local-only in the zoo"),
    (
        "gliner-small-v2.1-encoder.json",
        "GLiNER's encoder, whose upstream directory reference/gliner_encoder.py writes from the zoo's files",
    ),
    (
        "gliner2-base-v1-encoder.json",
        "GLiNER2's encoder, whose upstream directory reference/gliner_encoder.py writes from the zoo's files",
    ),
    (
        "glirel-large-v0-encoder.json",
        "GLiREL's encoder (CC BY-NC-SA 4.0), whose upstream directory reference/gliner_encoder.py writes from the zoo's files after acceptance",
    ),
];

/// The recipe of the model `id`, if the catalogue has it.
pub fn recipe(id: &str) -> Option<&'static str> {
    MODELS.iter().find(|(m, _)| *m == id).map(|(_, r)| *r)
}

/// The catalogue's copy of the file `path` beside the recipes, if it
/// carries one.
pub fn local(path: &str) -> Option<&'static [u8]> {
    LOCAL.iter().find(|(p, _)| *p == path).map(|(_, b)| *b)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::Path;

    use super::*;
    use crate::recipe::Recipe;

    /// Every `.json` file under `dir`, as a path relative to the recipes.
    fn recipe_files(dir: &Path, under: &str, out: &mut BTreeSet<String>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            let name = format!("{under}{}", p.file_name().unwrap().to_str().unwrap());
            if p.is_dir() {
                recipe_files(&p, &format!("{name}/"), out);
            } else if name.ends_with(".json") {
                out.insert(name);
            }
        }
    }

    #[test]
    fn every_recipe_is_made_by_name_or_listed_as_made_by_path() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("recipes");
        let mut files = BTreeSet::new();
        recipe_files(&dir, "", &mut files);
        let by_path: BTreeSet<String> = BY_PATH.iter().map(|(f, _)| f.to_string()).collect();
        let mut named = BTreeSet::new();
        let mut read = BTreeSet::new();
        for (id, json) in MODELS {
            let r = Recipe::load(Path::new(id)).unwrap_or_else(|e| panic!("{id}: {e}"));
            assert_eq!(r.str_at("/model/id").unwrap(), *id, "a catalogue id is its recipe's model id");
            // A recipe made by name has no directory: each file it lists
            // beside it is the catalogue's copy, which is the committed
            // file and has the SHA-256 the recipe pins.
            assert!(r.by_name, "{id}");
            for l in &r.local {
                let bytes = r.local_bytes(l).unwrap_or_else(|e| panic!("{id}: {e}"));
                assert_eq!(*bytes, *std::fs::read(dir.join(&l.path)).unwrap(), "{id}: {}", l.path);
                assert_eq!(turbo::bundle::sha256_hex(&bytes), l.sha256, "{id}: {}", l.path);
                read.insert(l.path.as_str().to_owned());
            }
            assert!(r.upstream_written_by.is_none(), "{id}: a catalogued recipe is fetched from its source");
            let file = files.iter().find(|f| std::fs::read_to_string(dir.join(f)).unwrap() == *json).unwrap();
            named.insert(file.clone());
        }
        // A by-path recipe sets the marker only when its upstream directory
        // is written by the encoder script, and only to that script.
        let script = "bundle/reference/gliner_encoder.py";
        let written =
            ["gliner-small-v2.1-encoder.json", "gliner2-base-v1-encoder.json", "glirel-large-v0-encoder.json"];
        let carried: BTreeSet<String> = LOCAL.iter().map(|(p, _)| p.to_string()).collect();
        assert_eq!(carried, read, "the catalogue carries the files recipes made by name read, and no other");
        for (file, _) in BY_PATH {
            let r = Recipe::load(&dir.join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
            assert!(!r.by_name, "{file}: a recipe made by path reads the files beside it");
            if written.contains(file) {
                assert_eq!(r.upstream_written_by.as_deref(), Some(script), "{file}");
            } else {
                assert!(r.upstream_written_by.is_none(), "{file}: a fetched recipe must not set upstream_written_by");
            }
        }
        assert!(named.is_disjoint(&by_path));
        let covered: BTreeSet<String> = named.union(&by_path).cloned().collect();
        assert_eq!(covered, files, "a recipe file is neither in MODELS nor in BY_PATH");
    }
}
