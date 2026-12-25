//! Validation of [`ConceptTagAnnotation`] on [`TypedDocumentResult`].

use turbo_analysis::Span;
use turbo_analysis_layers::{ConceptCandidatePath, ConceptInputSource};

use super::{LayerCtx, bad, check_prob};
use crate::api::Failure;
use crate::proto::result::ConceptTagAnnotation;

pub(super) fn record(ctx: &LayerCtx<'_>, i: usize, spans: &[Span], ct: &ConceptTagAnnotation) -> Result<(), Failure> {
    let lid = ctx.lid;
    if spans.is_empty() {
        return Err(bad(format!("{lid}[{i}] concept_tag requires at least one span fragment")));
    }
    turbo_analysis::iri::check_scheme_id(&ct.scheme_id)
        .map_err(|e| bad(format!("{lid}[{i}] concept_tag.scheme_id: {e}")))?;
    turbo_analysis::iri::check_absolute_iri(&ct.concept_iri)
        .map_err(|e| bad(format!("{lid}[{i}] concept_tag.concept_iri: {e}")))?;
    if ct.pref_label.trim().is_empty() {
        return Err(bad(format!("{lid}[{i}] concept_tag.pref_label must not be empty or blank")));
    }
    turbo_analysis::iri::check_scheme_id(&ct.provider_id)
        .map_err(|e| bad(format!("{lid}[{i}] concept_tag.provider_id: {e}")))?;
    check_prob("score", lid, i, ct.score)?;
    if ConceptCandidatePath::from_name(&ct.candidate_path).is_none() {
        return Err(bad(format!(
            "{lid}[{i}] concept_tag.candidate_path {:?} must be 'alias', 'dense', or 'both'",
            ct.candidate_path
        )));
    }
    if ConceptInputSource::from_name(&ct.input_source).is_none() {
        return Err(bad(format!(
            "{lid}[{i}] concept_tag.input_source {:?} must be 'entity', 'keyword', or 'noun_chunk'",
            ct.input_source
        )));
    }
    Ok(())
}
