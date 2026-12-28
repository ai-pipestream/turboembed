//! Projection of [`Concepts`] (`turbo:concepts`) into [`TypedLayer`].

use std::any::TypeId;

use turbo_analysis::KeyId;
use turbo_analysis_layers::Concepts;

use super::{ProjectionCx, build_layer};
use crate::proto::result::typed_annotation::Value;
use crate::proto::result::{ConceptTagAnnotation, TypedAnnotation, TypedLayer};
use crate::results::wire_names;

pub(crate) fn project_concepts_layer(cx: &mut ProjectionCx<'_>, key: KeyId) -> Option<TypedLayer> {
    if key.ty != TypeId::of::<Concepts>() {
        return None;
    }
    Some(build_layer::<Concepts>(cx, key, |cx, l, mref| {
        let mref = mref.map(ToOwned::to_owned);
        l.iter()
            .map(|(ix, row)| TypedAnnotation {
                spans: cx.project_spans(&l.spans, ix),
                probability: Some(row.score),
                model_ref: mref.clone(),
                value: Some(Value::ConceptTag(ConceptTagAnnotation {
                    scheme_id: row.scheme_id.to_owned(),
                    concept_iri: row.concept_iri.to_owned(),
                    pref_label: row.pref_label.to_owned(),
                    score: row.score,
                    provider_id: row.provider_id.to_owned(),
                    candidate_path: wire_names::concept_candidate_path(row.candidate_path).to_owned(),
                    input_source: wire_names::concept_input_source(row.input_source).to_owned(),
                })),
            })
            .collect()
    }))
}
