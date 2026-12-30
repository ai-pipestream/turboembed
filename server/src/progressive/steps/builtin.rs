//! Built-in structure, sentence, tokenizer, and gazetteer step registration
//! for `compile_pipeline_with`.

use std::marker::PhantomData;
use std::sync::OnceLock;

use turbo_analysis::analyzer::Builder;
use turbo_analysis::{Bound, Document};
use turbo_analysis_layers::Tables;
use turbo_geo::{BundledGazetteer, NameAnnotator, NameFinder, NamePolicy};
use turbo_sentdetect::{NewlineDetector, RuleSentenceDetector};
use turbo_structure::{StructureAnnotator, Syntax};
use turbo_tokenize::uax29::UntypedWordTokenizer;

use super::super::normalize::{
    NormalizedNameStep, NormalizedSourceStep, NormalizedStructureProjectStep, NormalizedTokensStep,
};
use super::norm::NormState;
use super::table_sentences::TableRowSentencesStep;
use super::{bad, heads, is_structure_blocks_step};
use crate::api::Failure;

fn is_structure_project_step(name: &str) -> bool {
    matches!(name, "turbo-structure:project" | "structure_project")
}

fn bundled_name_finder() -> NameFinder<'static> {
    static IMAGE: OnceLock<Vec<u8>> = OnceLock::new();
    let bytes = IMAGE.get_or_init(|| BundledGazetteer::get().name_image().expect("bundled gazetteer name image"));
    NameFinder::from_bytes(bytes).expect("valid bundled name image")
}

/// Whether `name` is a built-in step that reads the cased view: rule and
/// newline sentences and place names are matched as written.
pub(super) fn reads_cased_view(name: &str) -> bool {
    matches!(
        name,
        "turbo-sentdetect:rules"
            | "turbo:sentences"
            | "turbo-sentdetect:newline"
            | "newline_sentences"
            | "turbo-geo:names"
            | "turbo:entities"
    )
}

pub(super) struct BuiltinTextCx<'a> {
    pub(super) initial_doc: &'a Document,
    pub(super) norm: &'a NormState,
    pub(super) step_names: &'a [&'a str],
    pub(super) learned_sentences: bool,
    /// The `Entities` instance place names write (see `rule_entities::Plan::geo_instance`).
    pub(super) geo_instance: &'static str,
}

pub(super) fn add_builtin_text_step(builder: Builder, name: &str, cx: &BuiltinTextCx<'_>) -> Result<Builder, Failure> {
    let norms = cx.norm;
    let out = match name {
        "turbo-structure:blocks" | "turbo-structure:structure" | "turbo:structure" => {
            let ann = StructureAnnotator::new(Syntax::Markdown);
            if cx.step_names.iter().copied().any(is_structure_project_step) && norms.total_norms > 0 {
                builder.step(Bound::new(ann).write(0, "source"))
            } else if let Some(nv) = norms.active_norm_view {
                builder.step(NormalizedSourceStep { annotator: ann, norm_view: nv, _marker: PhantomData })
            } else {
                builder.add(ann)
            }
        }
        "turbo-structure:project" | "structure_project" => {
            if norms.norm_chain.is_empty() {
                return Err(bad("turbo-structure:project requires a preceding normalizer step"));
            }
            let has_structure_blocks = cx.step_names.iter().copied().any(is_structure_blocks_step);
            let (src_name, dst_name) = if has_structure_blocks { ("source", "") } else { ("", "normalized") };
            builder.step(NormalizedStructureProjectStep {
                norm_chain: norms.norm_chain.clone(),
                source_name: src_name,
                target_name: dst_name,
            })
        }
        "turbo-sentdetect:rules" | "turbo:sentences" => {
            let ann = RuleSentenceDetector::new("en");
            let seeded_rows = cx.initial_doc.get::<Tables>().is_some_and(|t| !t.rows.is_empty());
            if let Some(nv) = norms.cased_norm_view
                && seeded_rows
            {
                builder.step(TableRowSentencesStep { detector: ann, norm_view: nv })
            } else if let Some(nv) = norms.cased_norm_view {
                builder.step(NormalizedSourceStep { annotator: ann, norm_view: nv, _marker: PhantomData })
            } else {
                builder.add(ann)
            }
        }
        "turbo-sentdetect:newline" | "newline_sentences" => {
            let ann = NewlineDetector;
            if let Some(nv) = norms.cased_norm_view {
                builder.step(NormalizedSourceStep { annotator: ann, norm_view: nv, _marker: PhantomData })
            } else {
                builder.add(ann)
            }
        }
        "turbo-tokenize:gliner-words" => {
            let ann = turbo_tokenize::gliner::GlinerWordTokenizer;
            if cx.learned_sentences {
                builder.step(Bound::new(ann).read(1, heads::UNREAD_SENTENCES))
            } else {
                builder.add(ann)
            }
        }
        "turbo-tokenize:uax29-untyped" | "turbo:tokens" => {
            let ann = UntypedWordTokenizer::default();
            if cx.learned_sentences {
                builder.step(Bound::new(ann).read(1, heads::UNREAD_SENTENCES))
            } else if let Some(nv) = norms.active_norm_view {
                builder.step(NormalizedTokensStep { annotator: ann, norm_view: nv })
            } else {
                builder.add(ann)
            }
        }
        "turbo-geo:names" | "turbo:entities" => {
            // Place names are matched as written, like rule sentences.
            // Beside GLiNER, the country step or rule-entity consensus
            // merging, they are the `places` instance. The table's names are also words, first
            // names and letters, which a document is full of. A name that is
            // written like one and doubtful is reported with a low score, and
            // so is the organisation or person around a place; each step
            // that takes an entity for sure leaves them out.
            let instance = cx.geo_instance;
            let ann = NameAnnotator::new(bundled_name_finder()).with_policy(NamePolicy::Prose).with_both_readings();
            if let Some(nv) = norms.cased_norm_view {
                builder.step(NormalizedNameStep { annotator: ann, norm_view: nv, instance })
            } else {
                builder.step(Bound::new(ann).write(0, instance))
            }
        }
        unknown => return Err(bad(format!("unknown pipeline step '{unknown}'"))),
    };
    Ok(out)
}
