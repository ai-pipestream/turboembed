//! Normalizer chain state and built-in structure, sentence, tokenizer, and
//! gazetteer step registration for `compile_pipeline_with`.

use std::marker::PhantomData;
use std::sync::OnceLock;

use turbo_analysis::analyzer::Builder;
use turbo_analysis::{Bound, Document};
use turbo_analysis_layers::{Entities, Tables};
use turbo_geo::{BundledGazetteer, NameAnnotator, NameFinder};
use turbo_normalize::{CaseFold, Chain, Invisible, UnicodeForm, Whitespace};
use turbo_sentdetect::{LineBreaks, NewlineDetector, RuleSentenceDetector};
use turbo_structure::{StructureAnnotator, Syntax};
use turbo_tokenize::uax29::UntypedWordTokenizer;

use super::super::normalize::{
    NormalizedNameStep, NormalizedSourceStep, NormalizedStructureProjectStep, NormalizedTokensStep,
};
use super::{PLACES, bad, block5, heads, is_normalizer_step, is_structure_blocks_step};
use crate::api::Failure;

const NORM_VIEWS: &[&str] = &["norm_1", "norm_2", "norm_3", "norm_4", "norm_5", "norm_6", "norm_7", "normalized"];
const CASED_VIEWS: &[&str] = &["cased_1", "cased_2", "cased_3", "cased_4", "cased_5", "cased_6", "cased"];

fn is_case_fold_step(name: &str) -> bool {
    matches!(name, "turbo:normalize:case-fold" | "case_fold")
}

fn is_structure_project_step(name: &str) -> bool {
    matches!(name, "turbo-structure:project" | "structure_project")
}

fn bundled_name_finder() -> NameFinder<'static> {
    static IMAGE: OnceLock<Vec<u8>> = OnceLock::new();
    let bytes = IMAGE.get_or_init(|| BundledGazetteer::get().name_image().expect("bundled gazetteer name image"));
    NameFinder::from_bytes(bytes).expect("valid bundled name image")
}

pub(super) struct NormTracker {
    total_norms: usize,
    post_fold_norms: usize,
    has_cased_reader: bool,
    pub(super) has_structure_project: bool,
    pub(super) has_structure_blocks: bool,
    norm_index: usize,
    cased_index: usize,
    pub(super) norm_chain: Vec<&'static str>,
    pub(super) active_norm_view: Option<&'static str>,
    pub(super) cased_norm_view: Option<&'static str>,
    folded: bool,
}

impl NormTracker {
    pub(super) fn new(step_names: &[&str]) -> Result<Self, Failure> {
        let total_norms = step_names.iter().copied().filter(|&s| is_normalizer_step(s)).count();
        if total_norms > NORM_VIEWS.len() {
            return Err(bad(format!("pipeline exceeds maximum chained normalizer steps ({})", NORM_VIEWS.len())));
        }
        let has_cased_reader = step_names.iter().any(|&s| {
            matches!(
                s,
                "turbo-sentdetect:rules"
                    | "turbo:sentences"
                    | "turbo-sentdetect:newline"
                    | "newline_sentences"
                    | "turbo-geo:names"
                    | "turbo:entities"
            )
        });
        let post_fold_norms = step_names
            .iter()
            .copied()
            .filter(|&s| is_normalizer_step(s))
            .skip_while(|&s| !is_case_fold_step(s))
            .filter(|&s| !is_case_fold_step(s))
            .count();
        Ok(Self {
            total_norms,
            post_fold_norms,
            has_cased_reader,
            has_structure_project: step_names.iter().copied().any(is_structure_project_step),
            has_structure_blocks: step_names.iter().copied().any(is_structure_blocks_step),
            norm_index: 0,
            cased_index: 0,
            norm_chain: Vec::new(),
            active_norm_view: None,
            cased_norm_view: None,
            folded: false,
        })
    }

    pub(super) fn add_normalizer(&mut self, builder: Builder, name: &str) -> Builder {
        let read_v = if self.norm_index == 0 { "" } else { NORM_VIEWS[self.norm_index - 1] };
        let write_v = if self.norm_index + 1 == self.total_norms { "normalized" } else { NORM_VIEWS[self.norm_index] };
        self.norm_index += 1;
        self.norm_chain.push(write_v);
        self.active_norm_view = Some(write_v);
        let cased = if is_case_fold_step(name) {
            self.folded = true;
            None
        } else if !self.folded {
            self.cased_norm_view = Some(write_v);
            None
        } else if !self.has_cased_reader {
            None
        } else {
            let cased_read_v = self.cased_norm_view.unwrap_or("");
            let cased_write_v =
                if self.cased_index + 1 == self.post_fold_norms { "cased" } else { CASED_VIEWS[self.cased_index] };
            self.cased_index += 1;
            self.cased_norm_view = Some(cased_write_v);
            Some((cased_read_v, cased_write_v))
        };
        match name {
            "turbo:normalize" | "turbo:normalize:chain" | "normalize" => block5::add_norm(
                builder,
                Chain::new().then(Invisible).then(UnicodeForm::nfkc()).then(Whitespace::keep_line_breaks()),
                read_v,
                write_v,
                cased,
            ),
            "turbo:normalize:unicode-form" | "turbo:normalize:nfkc" | "unicode_normalize" => {
                block5::add_norm(builder, UnicodeForm::nfkc(), read_v, write_v, cased)
            }
            "turbo:normalize:nfc" => block5::add_norm(builder, UnicodeForm::nfc(), read_v, write_v, cased),
            "turbo:normalize:case-fold" | "case_fold" => {
                block5::add_norm(builder, CaseFold::full(), read_v, write_v, cased)
            }
            "turbo:normalize:whitespace" | "whitespace" => {
                block5::add_norm(builder, Whitespace::keep_paragraphs(), read_v, write_v, cased)
            }
            "turbo:normalize:invisible" | "turbo:normalize:clean-text" | "clean_text" => {
                block5::add_norm(builder, Invisible, read_v, write_v, cased)
            }
            _ => unreachable!(),
        }
    }
}

pub(super) struct BuiltinTextCx<'a> {
    pub(super) initial_doc: &'a Document,
    pub(super) norms: &'a NormTracker,
    pub(super) learned_sentences: bool,
    pub(super) has_gliner: bool,
}

pub(super) fn add_builtin_text_step(builder: Builder, name: &str, cx: &BuiltinTextCx<'_>) -> Result<Builder, Failure> {
    let norms = cx.norms;
    let out = match name {
        "turbo-structure:blocks" | "turbo-structure:structure" | "turbo:structure" => {
            let ann = StructureAnnotator::new(Syntax::Markdown);
            if norms.has_structure_project && norms.total_norms > 0 {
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
            let (src_name, dst_name) = if norms.has_structure_blocks { ("source", "") } else { ("", "normalized") };
            builder.step(NormalizedStructureProjectStep {
                norm_chain: norms.norm_chain.clone(),
                source_name: src_name,
                target_name: dst_name,
            })
        }
        "turbo-sentdetect:rules" | "turbo:sentences" => {
            let mut ann = RuleSentenceDetector::new("en");
            if norms.cased_norm_view.is_some() && cx.initial_doc.get::<Tables>().is_some_and(|t| !t.rows.is_empty()) {
                ann.splitter = ann.splitter.with_line_breaks(LineBreaks::Sentence);
            }
            if let Some(nv) = norms.cased_norm_view {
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
            let instance = if cx.has_gliner { PLACES } else { turbo_analysis::Key::<Entities>::DEFAULT.name };
            let ann = NameAnnotator::new(bundled_name_finder());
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
