//! Bounded line-oriented source key/value fields.
use turbo_analysis::{Annotator, Error, Fnv1a, Refs, View};
use turbo_analysis_layers::KeyValuePairs;

#[derive(Clone, Copy, Debug)]
pub struct KeyValueAnnotator {
    pub max_key_tokens: u16,
}

impl Default for KeyValueAnnotator {
    fn default() -> Self {
        Self { max_key_tokens: 6 }
    }
}

impl Annotator for KeyValueAnnotator {
    const ID: &'static str = "turbo-structure:key-values";
    type Reads = (View,);
    type Writes = (KeyValuePairs,);
    fn annotate(&self, (view,): Refs<'_, Self>) -> Result<(KeyValuePairs,), Error> {
        turbo_markdown_parser::detect_key_values(view.text(), view.id(), self.max_key_tokens)
            .map(|pairs| (pairs,))
            .map_err(|detail| Error::Annotator { annotator: Self::ID, detail })
    }
    fn config_hash(&self) -> u64 {
        Fnv1a::with_seed(0x6b76_0000_0000_0001).fold_u64(u64::from(self.max_key_tokens)).finish()
    }
}
