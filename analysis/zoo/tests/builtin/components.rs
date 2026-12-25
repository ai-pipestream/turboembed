//! The builtin index's lookups by language and component.

use turbo_zoo::{Component, Index, Kind, LicenceClass};

#[test]
fn the_neural_checkpoints_are_found_by_language_and_component() {
    let index = Index::builtin();
    let ids = |l: &str, c| index.find(l, c).map(|a| a.id.as_str().to_owned()).collect::<Vec<_>>();
    assert_eq!(ids("en", Component::ExtractiveQa), ["deepset-roberta-base-squad2"]);
    assert_eq!(ids("en", Component::SchemaExtractor), ["fastino-gliner2-base-v1"]);
    assert_eq!(ids("en", Component::RelationExtractor), ["jackboyla-glirel-large-v0"]);
    assert_eq!(
        ids("en", Component::EntityExtractor),
        [
            "turbo-en-wnut17-modernbert-base-l12-open-span-1",
            "urchade-gliner-small-v2.1",
            "gliner-community-gliner-small-v2.5"
        ]
    );
    assert_eq!(ids("mul", Component::EntityExtractor), ["urchade-gliner-multi-v2.1"]);
    assert_eq!(ids("en", Component::ZeroShotCategorizer), ["cross-encoder-nli-minilm2-l6-h768"]);
    assert_eq!(ids("en", Component::SparseEncoder), ["opensearch-neural-sparse-encoding-v1"]);
    assert_eq!(ids("en", Component::LateInteractionEncoder), ["colbert-ir-colbertv2.0"]);
    assert_eq!(ids("en", Component::Reranker), ["cross-encoder-ms-marco-minilm-l6-v2"]);
    // The permissive static model first: a lookup prefers the class with nothing to accept.
    assert_eq!(
        ids("en", Component::DenseEncoder),
        ["minishlab-potion-base-8m", "baai-bge-small-en-v1.5", "baai-bge-base-en-v1.5", "baai-bge-large-en-v1.5"]
    );
    assert_eq!(ids("en", Component::AspectSentiment), ["turbo-en-masc-3.0.0-aspect-sentiment-1"]);
    // The retrained head first, so the language lookup picks it; the
    // two-layer BiLSTM bundle is opt-in by id (#1828).
    assert_eq!(
        ids("en", Component::Pos),
        ["turbo-en-masc-pos-modernbert-base-2", "turbo-en-masc-pos-modernbert-base-bilstm256x2-1"]
    );
    assert_eq!(ids("en", Component::CoreferenceResolver), ["turbo-en-litbank-modernbert-base-coref-2"]);
    assert_eq!(ids("en", Component::PiiDetector), ["turbo-en-nemotron-pii-modernbert-base-1"]);
    for language in ["es", "ca", "fi", "it"] {
        assert!(ids(language, Component::DependencyParser).is_empty());
    }
    // The AnCora word splitters are the Spanish and Catalan tokenizers (#1802).
    assert_eq!(ids("es", Component::Tokenizer), ["turbo-es-ancora-split-xlm-roberta-base-1"]);
    assert_eq!(ids("ca", Component::Tokenizer), ["turbo-ca-ancora-split-xlm-roberta-base-1"]);
    assert!(ids("en", Component::Tokenizer).is_empty());
    // The English syntax models trained on UD English EWT (#4457, #4461).
    assert_eq!(ids("en", Component::DependencyParser), ["turbo-en-ewt-deps-modernbert-base-lora16-1"]);
    assert_eq!(ids("en", Component::Lemmatizer), ["turbo-en-ewt-syntax-modernbert-base-1"]);
    assert_eq!(
        ids("en", Component::DocumentCategorizer),
        [
            "turbo-en-masc-3.0.0-modernbert-base-polarity-head-1",
            "turbo-en-goemotions-modernbert-base-head-1",
            "turbo-en-civil-comments-modernbert-base-head-1",
            "turbo-en-civil-comments-modernbert-base-context-head-1",
            "turbo-en-goemotions-minilm-l6-v2-head-1",
            "turbo-en-goemotions-bge-small-en-v1.5-head-1",
            "turbo-en-civil-comments-minilm-l6-v2-head-1",
            "turbo-en-civil-comments-minilm-l6-v2-context-head-1",
            "turbo-en-civil-comments-bge-small-en-v1.5-head-1",
            "turbo-en-civil-comments-bge-small-en-v1.5-context-head-1",
        ]
    );
    // The tokenizers are fetched by id beside their models: no component,
    // so component lookup does not confuse a tokenizer asset with a model.
    assert!(index.list().iter().filter(|a| a.id.as_str().ends_with("-tokenizer")).all(|a| a.component.is_none()));
}

#[test]
fn retired_tasks_are_absent_and_neural_licence_filters_remain() {
    let index = Index::builtin();
    assert!(index.find("en", Component::SentenceDetector).next().is_none());
    assert!(index.find_within("en", Component::ExtractiveQa, LicenceClass::Permissive).is_empty());
    // Trained on SNLI and MultiNLI, both share-alike.
    assert!(index.find_within("en", Component::ZeroShotCategorizer, LicenceClass::Permissive).is_empty());
}

#[test]
fn every_listed_model_names_a_component_except_the_tokenizers() {
    let index = Index::builtin();
    let missing: Vec<&str> = index
        .list()
        .iter()
        .filter(|a| a.kind == Kind::Model && a.component.is_none() && !a.id.as_str().ends_with("-tokenizer"))
        .map(|a| a.id.as_str())
        .collect();
    assert!(missing.is_empty(), "models with no component: {missing:?}");
}

#[test]
fn the_retrieval_encoders_and_the_aspect_heads_keep_their_classes() {
    let index = Index::builtin();
    // MS MARCO keeps the retrieval encoders, dense ones included, local-only.
    // The one permissive dense encoder is the manual's static model (#4459).
    assert_eq!(
        index
            .find_within("en", Component::DenseEncoder, LicenceClass::Permissive)
            .iter()
            .map(|a| a.id.as_str())
            .collect::<Vec<_>>(),
        ["minishlab-potion-base-8m"]
    );
    assert!(index.find_within("en", Component::SparseEncoder, LicenceClass::Permissive).is_empty());
    assert!(index.find_within("en", Component::LateInteractionEncoder, LicenceClass::Permissive).is_empty());
    assert!(index.find_within("en", Component::Reranker, LicenceClass::Permissive).is_empty());
    assert_eq!(
        index
            .find_within("en", Component::Reranker, LicenceClass::LocalOnly)
            .iter()
            .map(|a| a.id.as_str())
            .collect::<Vec<_>>(),
        ["cross-encoder-ms-marco-minilm-l6-v2"]
    );
    let aspect = index.find_within("en", Component::AspectSentiment, LicenceClass::Permissive);
    assert_eq!(aspect.iter().map(|a| a.id.as_str()).collect::<Vec<_>>(), ["turbo-en-masc-3.0.0-aspect-sentiment-1"]);
    // LitBank is CC BY 4.0 over public-domain text, so the coreference head ships in the default tier.
    assert_eq!(
        index
            .find_within("en", Component::CoreferenceResolver, LicenceClass::Permissive)
            .iter()
            .map(|a| a.id.as_str())
            .collect::<Vec<_>>(),
        ["turbo-en-litbank-modernbert-base-coref-2"]
    );
    assert_eq!(
        index
            .find_within("en", Component::PiiDetector, LicenceClass::Permissive)
            .iter()
            .map(|a| a.id.as_str())
            .collect::<Vec<_>>(),
        ["turbo-en-nemotron-pii-modernbert-base-1"]
    );
    // UD AnCora is CC BY 4.0, so the word splitters need nothing accepted (#1802).
    for (language, id) in
        [("es", "turbo-es-ancora-split-xlm-roberta-base-1"), ("ca", "turbo-ca-ancora-split-xlm-roberta-base-1")]
    {
        let found = index.find_within(language, Component::Tokenizer, LicenceClass::Permissive);
        assert_eq!(found.iter().map(|a| a.id.as_str()).collect::<Vec<_>>(), [id]);
        assert_eq!(found[0].kind, Kind::Head);
    }
    let doccat = index.find_within("en", Component::DocumentCategorizer, LicenceClass::Permissive);
    assert_eq!(
        doccat.iter().map(|a| a.id.as_str()).collect::<Vec<_>>(),
        [
            "turbo-en-masc-3.0.0-modernbert-base-polarity-head-1",
            "turbo-en-goemotions-modernbert-base-head-1",
            "turbo-en-civil-comments-modernbert-base-head-1",
            "turbo-en-civil-comments-modernbert-base-context-head-1",
            "turbo-en-goemotions-minilm-l6-v2-head-1",
            "turbo-en-goemotions-bge-small-en-v1.5-head-1",
            "turbo-en-civil-comments-minilm-l6-v2-head-1",
            "turbo-en-civil-comments-minilm-l6-v2-context-head-1",
            "turbo-en-civil-comments-bge-small-en-v1.5-head-1",
            "turbo-en-civil-comments-bge-small-en-v1.5-context-head-1",
        ]
    );
}

#[test]
fn the_component_constants_round_trip() {
    for c in Component::ALL {
        assert_eq!(c.name().parse::<Component>(), Ok(*c));
    }
    // The dense encoders are COMPONENT_DENSE_ENCODER, beside the sparse and late-interaction ones.
    assert!("COMPONENT_EMBEDDER".parse::<Component>().is_err());
    assert_eq!("COMPONENT_DENSE_ENCODER".parse::<Component>(), Ok(Component::DenseEncoder));
    assert_eq!("COMPONENT_RERANKER".parse::<Component>(), Ok(Component::Reranker));
}
