//! The catalogue preserves neural checkpoints, learned heads, datasets and their licences.

use std::collections::BTreeSet;

use turbo_zoo::{Http, Index, Licence, LicenceClass, Policy};

#[path = "builtin/checkpoints.rs"]
mod checkpoints;
#[path = "builtin/components.rs"]
mod components;
#[path = "builtin/coref_head.rs"]
mod coref_head;
#[path = "builtin/hugging_face.rs"]
mod hugging_face;
#[path = "builtin/pii_head.rs"]
mod pii_head;
#[path = "builtin/potion.rs"]
mod potion;

#[test]
fn the_builtin_index_parses_and_is_canonical() {
    let index = Index::builtin();
    assert_eq!(Index::to_canonical_json(index.list()), turbo_zoo::index::BUILTIN);
}

#[test]
fn nothing_in_the_builtin_index_is_refused() {
    let raw: serde_json::Value = serde_json::from_str(turbo_zoo::index::BUILTIN).unwrap();
    let listed = Index::builtin().list().len();
    assert_eq!(raw["artifacts"].as_array().unwrap().len(), listed);
    for a in Index::builtin().list() {
        assert_ne!(a.class, LicenceClass::Refused, "{}", a.id);
        let attr = a.attribution.as_deref().unwrap_or("");
        assert!(!attr.trim().is_empty() && !attr.chars().any(char::is_control), "{}", a.id);
    }
}

/// Default-tier sentiment, emotion, and incivility heads trained with
/// `turbo-trainer` on `answerdotai/ModernBERT-base` (#1732).
const MODERNBERT_SENTIMENT_HEADS: [&str; 4] = [
    "turbo-en-masc-3.0.0-modernbert-base-polarity-head-1",
    "turbo-en-goemotions-modernbert-base-head-1",
    "turbo-en-civil-comments-modernbert-base-head-1",
    "turbo-en-civil-comments-modernbert-base-context-head-1",
];

/// Legacy `all-MiniLM-L6-v2` and `bge-small-en-v1.5` sentiment heads (#924,
/// #926, #888), reclassified to `CLASS_LOCAL_ONLY` via MS MARCO in their
/// encoder training lineages (#1732).
const LEGACY_MSMARCO_SENTIMENT_HEADS: [&str; 7] = [
    "turbo-en-masc-3.0.0-aspect-sentiment-1",
    "turbo-en-goemotions-minilm-l6-v2-head-1",
    "turbo-en-goemotions-bge-small-en-v1.5-head-1",
    "turbo-en-civil-comments-minilm-l6-v2-head-1",
    "turbo-en-civil-comments-minilm-l6-v2-context-head-1",
    "turbo-en-civil-comments-bge-small-en-v1.5-head-1",
    "turbo-en-civil-comments-bge-small-en-v1.5-context-head-1",
];

const OPEN_SPAN_HEAD: &str = "turbo-en-wnut17-modernbert-base-l12-open-span-1";

/// The MASC 3.0.0 Penn POS head over ModernBERT-base (#1649), retrained
/// in #1828, assembled into one bundle with its encoder.
const MASC_POS: &str = "turbo-en-masc-pos-modernbert-base-2";

/// The opt-in MASC POS bundle with a two-layer BiLSTM (#1828), chosen by
/// id; the language lookup prefers `MASC_POS`.
const MASC_POS_BILSTM2: &str = "turbo-en-masc-pos-modernbert-base-bilstm256x2-1";

/// The antecedent-ranking coreference head `train-coref` trains on LitBank
/// over `answerdotai/ModernBERT-base` (#1813, retrained in #1828),
/// assembled with its encoder.
pub(crate) const COREF_HEAD: &str = "turbo-en-litbank-modernbert-base-coref-2";

/// The 55-label BIO PII head `fit-cache` trains on `nvidia/Nemotron-PII`
/// over `answerdotai/ModernBERT-base` (#1888), assembled with its encoder.
pub(crate) const PII_HEAD: &str = "turbo-en-nemotron-pii-modernbert-base-1";

/// The English syntax models trained on UD English EWT r2.18 (CC BY-SA
/// 4.0): the tuned LoRA parser of #1821 (#4457) and the frozen-encoder
/// tag, lemma and dependency heads of #1728 (#4461). Share-alike, so
/// fetched only after the user accepts that licence, and never bundled.
const EWT_SYNTAX: [&str; 2] = ["turbo-en-ewt-deps-modernbert-base-lora16-1", "turbo-en-ewt-syntax-modernbert-base-1"];

/// The Spanish and Catalan word splitters of #1705 (#1802): one token split
/// head each over `FacebookAI/xlm-roberta-base`, trained on the UD AnCora
/// r2.16 treebanks (CC BY 4.0), assembled with the encoder. Permissive.
const ANCORA_SPLIT: [&str; 2] =
    ["turbo-es-ancora-split-xlm-roberta-base-1", "turbo-ca-ancora-split-xlm-roberta-base-1"];

/// The static embedding model the manual teaches with, built as a bundle
/// from its recipe and published in this repository's releases (#4459).
/// MIT over English C4; the maintainer classed it permissive although it
/// is distilled from a local-only teacher (2026-12-18, docs/licences.md).
pub(crate) const STATIC_ENCODERS: [&str; 1] = ["minishlab-potion-base-8m"];

/// A permissive model this repository's recipes train.
fn trained_here_permissive(id: &str) -> bool {
    [OPEN_SPAN_HEAD, MASC_POS, MASC_POS_BILSTM2, COREF_HEAD, PII_HEAD].contains(&id)
        || MODERNBERT_SENTIMENT_HEADS.contains(&id)
        || ANCORA_SPLIT.contains(&id)
}

/// The published neural checkpoints the index lists (docs/licences.md,
/// "Neural annotator checkpoints"): permissive, so nothing to accept.
pub(crate) const CHECKPOINTS: [&str; 4] = [
    "microsoft-deberta-v3-large-tokenizer",
    "microsoft-deberta-v3-small-tokenizer",
    "microsoft-mdeberta-v3-base-tokenizer",
    "segment-any-text-sat-3l",
];

/// The Apache-2.0 checkpoints whose training data is unreleased or
/// LLM-labelled web text (Kristian, 2026-10-28): local-only, fetched from
/// their publisher after the user accepts the terms on its card.
pub(crate) const UNRELEASED_DATA_CHECKPOINTS: [(&str, &str); 4] = [
    (
        "fastino-gliner2-base-v1",
        "https://huggingface.co/fastino/gliner2-base-v1/blob/f9634218e53580c56edf0de97ca1a7d3f1c2354e/README.md",
    ),
    ("urchade-gliner-small-v2.1", "https://huggingface.co/datasets/urchade/pile-mistral-v0.1"),
    ("gliner-community-gliner-small-v2.5", "https://huggingface.co/datasets/urchade/pile-mistral-v0.1"),
    ("urchade-gliner-multi-v2.1", "https://huggingface.co/datasets/urchade/pile-mistral-v0.1"),
];

/// The share-alike neural checkpoints the index lists: fetched after the user
/// accepts their training data's CC BY-SA terms, and never bundled.
pub(crate) const SHARE_ALIKE_CHECKPOINTS: [&str; 2] =
    ["cross-encoder-nli-minilm2-l6-h768", "deepset-roberta-base-squad2"];

/// The local-only checkpoints the index lists: fetched only for a user
/// who has accepted their licence.
pub(crate) const LOCAL_CHECKPOINTS: [&str; 1] = ["jackboyla-glirel-large-v0"];

/// The frequency lexicons the spell checker loads (#935): MIT lists, so
/// permissive and nothing to accept. The README gives CC BY Ngram data
/// as the unigram list's source; the bigram list's is unconfirmed.
const LEXICONS: [&str; 2] =
    ["symspell-frequency-dictionary-en-82-765", "symspell-frequency-bigramdictionary-en-243-342"];

/// The spelling evaluation set the spell checker is measured on (#935):
/// SymSpell's MIT benchmark queries, so permissive and nothing to accept.
const EVAL_SETS: [&str; 1] = ["symspell-noisy-query-en-1000"];

/// The human misspelling set spell correction is also measured on (#935):
/// codespell's list, derived from English Wikipedia under CC BY-SA 3.0, so
/// fetched only after the user accepts that licence.
const SHARE_ALIKE_EVAL_SETS: [&str; 1] = ["codespell-dictionary-en"];

/// The retrieval checkpoints the SPLATE study lists (#913), the BGE v1.5
/// dense encoders and the MS MARCO reranker (#1068): permissive model
/// licences over MS MARCO, so local-only through their training data and
/// fetched only after accepting MS MARCO's terms.
pub(crate) const RETRIEVAL_CHECKPOINTS: [&str; 6] = [
    "opensearch-neural-sparse-encoding-v1",
    "colbert-ir-colbertv2.0",
    "baai-bge-small-en-v1.5",
    "baai-bge-base-en-v1.5",
    "baai-bge-large-en-v1.5",
    "cross-encoder-ms-marco-minilm-l6-v2",
];

/// The permissive training and evaluation datasets in the built-in index (#945, #890, #925):
/// CSC, MASC, the four settled CC BY 4.0 UD 2.16 treebanks, the Tatoeba export,
/// Civil Comments, GoEmotions (filtered split and raw annotations), and Toxic Spans.
const DATASETS: [&str; 12] = [
    "csc-conversational-sarcasm-2024",
    "masc-3.0.0",
    "ud-spanish-ancora-r2.16",
    "ud-catalan-ancora-r2.16",
    "ud-finnish-ftb-r2.16",
    "ud-italian-markit-r2.16",
    "tatoeba-2026-10-10",
    "civil-comments",
    "civil-comments-wilds",
    "goemotions",
    "goemotions-raw",
    "toxic-spans",
];

#[test]
fn the_builtin_catalogue_preserves_supported_artifacts() {
    let index = Index::builtin();
    let mut expected =
        BTreeSet::from([OPEN_SPAN_HEAD, MASC_POS, MASC_POS_BILSTM2, COREF_HEAD, PII_HEAD].map(str::to_owned));
    expected.extend(MODERNBERT_SENTIMENT_HEADS.map(str::to_owned));
    expected.extend(EWT_SYNTAX.map(str::to_owned));
    expected.extend(ANCORA_SPLIT.map(str::to_owned));
    expected.extend(LEGACY_MSMARCO_SENTIMENT_HEADS.map(str::to_owned));
    expected.extend(CHECKPOINTS.map(str::to_owned));
    expected.extend(SHARE_ALIKE_CHECKPOINTS.map(str::to_owned));
    expected.extend(LOCAL_CHECKPOINTS.map(str::to_owned));
    expected.extend(UNRELEASED_DATA_CHECKPOINTS.map(|(id, _)| id.to_owned()));
    expected.extend(LEXICONS.map(str::to_owned));
    expected.extend(EVAL_SETS.map(str::to_owned));
    expected.extend(SHARE_ALIKE_EVAL_SETS.map(str::to_owned));
    expected.extend(RETRIEVAL_CHECKPOINTS.map(str::to_owned));
    expected.extend(STATIC_ENCODERS.map(str::to_owned));
    expected.extend(DATASETS.map(str::to_owned));
    let listed: BTreeSet<String> = index.list().iter().map(|a| a.id.to_string()).collect();
    assert_eq!(listed, expected);
}

#[test]
fn the_remaining_artifacts_keep_their_licence_requirements() {
    let index = Index::builtin();
    for a in index.list() {
        let needs = a.licences_to_accept(Policy::default());
        if trained_here_permissive(a.id.as_str())
            || CHECKPOINTS.contains(&a.id.as_str())
            || STATIC_ENCODERS.contains(&a.id.as_str())
            || LEXICONS.contains(&a.id.as_str())
            || EVAL_SETS.contains(&a.id.as_str())
            || DATASETS.contains(&a.id.as_str())
        {
            assert!(needs.is_empty(), "{}", a.id);
        } else if a.id.as_str() == SHARE_ALIKE_CHECKPOINTS[0] {
            assert_eq!(
                needs,
                [
                    turbo_zoo::Requirement::of(Licence::CcBySa30).unwrap(),
                    turbo_zoo::Requirement::of(Licence::CcBySa40).unwrap(),
                ],
                "{}",
                a.id
            );
        } else if RETRIEVAL_CHECKPOINTS.contains(&a.id.as_str())
            || LEGACY_MSMARCO_SENTIMENT_HEADS.contains(&a.id.as_str())
        {
            assert_eq!(
                needs,
                [turbo_zoo::Requirement {
                    licence: Licence::RestrictedPublic,
                    text: "https://microsoft.github.io/msmarco/".into(),
                }],
                "{}",
                a.id
            );
        } else if let Some((_, terms)) = UNRELEASED_DATA_CHECKPOINTS.iter().find(|(id, _)| *id == a.id.as_str()) {
            assert_eq!(
                needs,
                [turbo_zoo::Requirement { licence: Licence::RestrictedPublic, text: (*terms).into() }],
                "{}",
                a.id
            );
        } else if LOCAL_CHECKPOINTS.contains(&a.id.as_str()) {
            assert_eq!(needs, [turbo_zoo::Requirement::of(Licence::CcByNcSa40).unwrap()], "{}", a.id);
        } else if SHARE_ALIKE_EVAL_SETS.contains(&a.id.as_str()) {
            assert_eq!(needs, [turbo_zoo::Requirement::of(Licence::CcBySa30).unwrap()], "{}", a.id);
        } else {
            assert_eq!(needs, [turbo_zoo::Requirement::of(Licence::CcBySa40).unwrap()], "{}", a.id);
        }
    }
}

/// Fetches every artifact of the built-in index from its address and
/// checks it: `cargo test -p turbo-zoo -- --ignored`. Needs the network.
#[test]
#[ignore]
#[cfg(feature = "http")]
fn every_builtin_artifact_fetches_and_verifies() {
    let cache =
        turbo_scratch::Scratch::at(std::env::temp_dir().join(format!("turbo-zoo-builtin-{}", std::process::id())));
    let user: turbo_zoo::UserId = "turbo-zoo-test".parse().unwrap();
    let mut acc = turbo_zoo::Acceptances::default();
    acc.accept(&user, Licence::CcBySa40, 0).unwrap();
    acc.accept(&user, Licence::CcBySa30, 0).unwrap();
    let index = Index::builtin();
    let ids: Vec<String> = index.list().iter().map(|a| a.id.to_string()).collect();
    let transport = Http::new();
    let zoo = turbo_zoo::Zoo::new(index, cache.to_path_buf(), Policy::default(), &transport);
    for id in &ids {
        let f = zoo.fetch(id, &user, &acc).unwrap();
        assert_eq!(f.files.len(), f.artifact.files.len(), "{id}");
        for (path, file) in f.files.iter().zip(&f.artifact.files) {
            let bytes = std::fs::read(path).unwrap();
            assert_eq!(turbo_zoo::Sha256::of(&bytes), file.sha256, "{id}");
            assert_eq!(turbo_zoo::Sha512::of(&bytes), file.sha512, "{id}");
        }
    }
    std::fs::remove_dir_all(&cache).unwrap();
}
