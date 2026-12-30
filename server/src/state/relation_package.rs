//! A served relation package: either GLiNER2 (`added_tokens.json` +
//! `encoder/deberta.json`) or GLiREL (`glirel.json`), unified behind one
//! zero-overhead enum implementing [`RelationScorer`] and exposing package
//! identity, limits, session status and placement.

use std::sync::Arc;

use turbo_analysis::ModelRef;
use turbo_analysis_embed::SessionPlacement;
use turbo_analysis_embed::encoder::SessionRunStatus;
use turbo_relation::{Gliner2Relations, GlirelRelations, Mention, RelationError, RelationScorer};

#[derive(Clone)]
pub(crate) enum RelationPackage {
    Gliner2(Arc<Gliner2Relations>),
    Glirel(Arc<GlirelRelations>),
}

impl RelationPackage {
    pub(crate) fn model(&self) -> &ModelRef {
        match self {
            Self::Gliner2(m) => m.model(),
            Self::Glirel(m) => m.model(),
        }
    }

    pub(crate) fn context_limit(&self) -> usize {
        match self {
            Self::Gliner2(m) => m.context_limit(),
            Self::Glirel(m) => m.context_limit(),
        }
    }

    pub(crate) fn model_max_seq(&self) -> usize {
        match self {
            Self::Gliner2(m) => m.model_max_seq(),
            Self::Glirel(m) => m.model_max_seq(),
        }
    }

    pub(crate) fn max_words(&self) -> u32 {
        match self {
            Self::Gliner2(_) => 0,
            Self::Glirel(m) => m.max_words() as u32,
        }
    }

    pub(crate) fn session_placement(&self) -> Option<&SessionPlacement> {
        match self {
            Self::Gliner2(m) => m.session_placement(),
            Self::Glirel(m) => m.session_placement(),
        }
    }

    pub(crate) fn recurrent_device(&self) -> turbo::device::Device {
        match self {
            Self::Gliner2(m) => m.recurrent_device(),
            Self::Glirel(m) => m.recurrent_device(),
        }
    }

    pub(crate) fn heads_device(&self) -> turbo::device::Device {
        match self {
            Self::Gliner2(m) => m.heads_device(),
            Self::Glirel(m) => m.heads_device(),
        }
    }

    pub(crate) fn encoder_session_statuses(&self) -> Vec<SessionRunStatus> {
        match self {
            Self::Gliner2(m) => m.encoder_session_statuses(),
            Self::Glirel(m) => m.encoder_session_statuses(),
        }
    }

    /// The package's warming pass (`Gliner2Relations::warm`,
    /// `GlirelRelations::warm`).
    pub(crate) fn warm(&self) -> Result<(), turbo::status::Error> {
        match self {
            Self::Gliner2(m) => m.warm(),
            Self::Glirel(m) => m.warm(),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_encoder_run_for_test(&self, execute: impl FnOnce()) {
        match self {
            Self::Gliner2(m) => m.with_encoder_run_for_test(execute),
            Self::Glirel(m) => m.with_encoder_run_for_test(execute),
        }
    }

    #[cfg(test)]
    pub(crate) fn fail_encoder_for_test(&self, code: Option<i32>) {
        match self {
            Self::Gliner2(m) => m.fail_encoder_for_test(code),
            Self::Glirel(m) => m.fail_encoder_for_test(code),
        }
    }
}

impl RelationScorer for RelationPackage {
    fn execution(&self) -> Option<turbo_analysis::Execution> {
        match self {
            Self::Gliner2(m) => (**m).execution().cloned(),
            Self::Glirel(m) => (**m).execution().cloned(),
        }
    }

    fn model_ref(&self) -> Option<ModelRef> {
        Some(self.model().clone())
    }

    fn max_labels(&self) -> usize {
        match self {
            Self::Gliner2(m) => m.max_labels(),
            Self::Glirel(m) => m.max_labels(),
        }
    }

    fn confirm_sentence_scores(&self) -> bool {
        match self {
            Self::Gliner2(m) => m.confirm_sentence_scores(),
            Self::Glirel(m) => m.confirm_sentence_scores(),
        }
    }

    fn max_mentions(&self) -> usize {
        match self {
            Self::Gliner2(m) => m.max_mentions(),
            Self::Glirel(m) => m.max_mentions(),
        }
    }

    fn score(
        &self,
        text: &str,
        mentions: &[Mention<'_>],
        pairs: &[(u32, u32)],
        labels: &[&str],
        out: &mut Vec<f32>,
    ) -> Result<(), RelationError> {
        match self {
            Self::Gliner2(m) => m.score(text, mentions, pairs, labels, out),
            Self::Glirel(m) => m.score(text, mentions, pairs, labels, out),
        }
    }
}
