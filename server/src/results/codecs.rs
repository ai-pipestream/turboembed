//! The layer codecs a document graph is imported and exported with. A
//! layer whose codec is not registered is refused by name, never dropped
//! silently; the light build registers the layers of the crates it links
//! (docs/kserve-lite.md).

use std::sync::OnceLock;

use turbo_analysis::export::Codecs;

/// Returns the cached workspace [`Codecs`] registry containing all
/// first-party analysis layers.
pub fn codecs() -> &'static Codecs {
    static CODECS: OnceLock<Codecs> = OnceLock::new();
    CODECS.get_or_init(|| {
        let mut c = turbo_analysis_layers::export::codecs();
        #[cfg(feature = "full")]
        turbo_abbrev::export::register_codecs(&mut c);
        turbo_chunker::export::register_codecs(&mut c);
        turbo_coref::register_codecs(&mut c);
        turbo_encoding_layers::export::register_codecs(&mut c);
        #[cfg(feature = "full")]
        turbo_entity_linker::register_codecs(&mut c);
        turbo_geo::export::register_codecs(&mut c);
        #[cfg(feature = "full")]
        turbo_gliner::register_codecs(&mut c);
        turbo_glossary_layers::export::register_codecs(&mut c);
        #[cfg(feature = "full")]
        turbo_group::export::register_codecs(&mut c);
        #[cfg(feature = "full")]
        turbo_keywords::register_codecs(&mut c);
        turbo_normalize_layers::export::register_codecs(&mut c);
        #[cfg(feature = "full")]
        turbo_relation::export::register_codecs(&mut c);
        #[cfg(feature = "full")]
        turbo_schema_extract::export::register_codecs(&mut c);
        turbo_stopword_layers::export::register_codecs(&mut c);
        turbo_tokenize_layers::export::register_codecs(&mut c);
        // The query steps' layers (#3523): the question, the answers and
        // the chunks reranked.
        turbo_analysis_embed::export::register_codecs(&mut c);
        c.register::<turbo_analysis_embed::Reranked<turbo_analysis_layers::Chunks>>();
        c
    })
}
