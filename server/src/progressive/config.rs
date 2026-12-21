use turbo_analysis::TagConcept;
use turbo_gliner::{Decode, ExtractionSchema};
use turbo_relation::{RelationLabel, ZeroShotRelationConfig};

use crate::api::{Failure, TURBO_E_INVALID_ARGUMENT};
use crate::proto::result::{OpenRelationSchema, OpenSpanSchema};

const OPEN_SPAN_FIELD: u32 = 14;
const RELATIONS_FIELD: u32 = 15;

pub(super) fn open_span(schema: Option<&OpenSpanSchema>) -> Result<Option<ExtractionSchema>, Failure> {
    schema
        .map(|schema| {
            let threshold = schema.threshold.unwrap_or(0.5);
            let mode = if schema.nested { Decode::Nested } else { Decode::Flat };
            let built = if !schema.label_specs.is_empty() {
                if !schema.labels.is_empty() || !schema.prompts.is_empty() {
                    return Err(Failure::new(
                        TURBO_E_INVALID_ARGUMENT,
                        OPEN_SPAN_FIELD,
                        "open_span: set either labels (with optional prompts) or label_specs, not both",
                    ));
                }
                let mut labels = Vec::with_capacity(schema.label_specs.len());
                let mut prompts = Vec::with_capacity(schema.label_specs.len());
                let mut concepts = Vec::with_capacity(schema.label_specs.len());
                for (i, spec) in schema.label_specs.iter().enumerate() {
                    if let Some(iri) = &spec.iri {
                        turbo_analysis::iri::check_absolute_iri(iri).map_err(|error| {
                            Failure::new(
                                TURBO_E_INVALID_ARGUMENT,
                                OPEN_SPAN_FIELD,
                                format!("open_span.label_specs[{i}].iri: {error}"),
                            )
                        })?;
                    }
                    if let Some(scheme) = &spec.scheme {
                        turbo_analysis::iri::check_scheme_id(scheme).map_err(|error| {
                            Failure::new(
                                TURBO_E_INVALID_ARGUMENT,
                                OPEN_SPAN_FIELD,
                                format!("open_span.label_specs[{i}].scheme: {error}"),
                            )
                        })?;
                    }
                    labels.push(spec.name.clone());
                    prompts.push(spec.prompt.clone().unwrap_or_else(|| spec.name.clone()));
                    concepts.push(TagConcept::new(spec.iri.as_deref(), spec.scheme.as_deref()));
                }
                ExtractionSchema::with_concepts(labels, prompts, concepts, threshold, mode)
            } else {
                ExtractionSchema::with_prompts(
                    schema.labels.clone(),
                    if schema.prompts.is_empty() { schema.labels.clone() } else { schema.prompts.clone() },
                    threshold,
                    mode,
                )
            };
            built
                .and_then(|s| {
                    s.with_token_windows(schema.token_windows)
                        .with_english_mention_verification(schema.verify_english_mentions)
                })
                .map_err(|error| Failure::new(TURBO_E_INVALID_ARGUMENT, OPEN_SPAN_FIELD, format!("open_span: {error}")))
        })
        .transpose()
}

pub(super) fn relations(schema: Option<&OpenRelationSchema>) -> Result<Option<ZeroShotRelationConfig>, Failure> {
    schema
        .map(|schema| {
            let mut labels = Vec::with_capacity(schema.labels.len());
            for (i, label) in schema.labels.iter().enumerate() {
                if let Some(iri) = &label.iri {
                    turbo_analysis::iri::check_absolute_iri(iri).map_err(|error| {
                        Failure::new(
                            TURBO_E_INVALID_ARGUMENT,
                            RELATIONS_FIELD,
                            format!("relations.labels[{i}].iri: {error}"),
                        )
                    })?;
                }
                if let Some(scheme) = &label.scheme {
                    turbo_analysis::iri::check_scheme_id(scheme).map_err(|error| {
                        Failure::new(
                            TURBO_E_INVALID_ARGUMENT,
                            RELATIONS_FIELD,
                            format!("relations.labels[{i}].scheme: {error}"),
                        )
                    })?;
                }
                labels.push(RelationLabel {
                    name: label.name.clone(),
                    threshold: label.threshold.map(f64::from),
                    symmetric: label.symmetric,
                    domain: (!label.domain.is_empty()).then(|| label.domain.clone()),
                    range: (!label.range.is_empty()).then(|| label.range.clone()),
                    iri: label.iri.clone(),
                    scheme: label.scheme.clone(),
                });
            }
            Ok(ZeroShotRelationConfig {
                threshold: schema.threshold.unwrap_or(0.5).into(),
                within_sentence: schema.within_sentence,
                ..ZeroShotRelationConfig::new(labels)
            })
        })
        .transpose()
}
