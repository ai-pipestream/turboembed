//! Chained normalizer view state and step wiring for
//! `AnalyzeDocumentProgressive`.

use turbo_analysis::Bound;
use turbo_analysis::analyzer::Builder;
use turbo_normalize::{CaseFold, Chain, Invisible, NormalizeStep, Normalizer, UnicodeForm, Whitespace};

use super::super::normalize::CasedNormalizeStep;
use super::bad;
use crate::api::Failure;

const NORM_VIEWS: &[&str] = &["norm_1", "norm_2", "norm_3", "norm_4", "norm_5", "norm_6", "norm_7", "normalized"];
const CASED_VIEWS: &[&str] = &["cased_1", "cased_2", "cased_3", "cased_4", "cased_5", "cased_6", "cased"];

fn is_case_fold_step(name: &str) -> bool {
    matches!(name, "turbo:normalize:case-fold" | "case_fold")
}

pub(in crate::progressive) fn is_normalizer_step(name: &str) -> bool {
    matches!(
        name,
        "turbo:normalize"
            | "turbo:normalize:chain"
            | "normalize"
            | "turbo:normalize:unicode-form"
            | "turbo:normalize:nfkc"
            | "unicode_normalize"
            | "turbo:normalize:nfc"
            | "turbo:normalize:case-fold"
            | "case_fold"
            | "turbo:normalize:whitespace"
            | "whitespace"
            | "turbo:normalize:invisible"
            | "turbo:normalize:clean-text"
            | "clean_text"
    )
}

fn add_norm<N: Normalizer>(
    builder: Builder,
    n: N,
    read_view: &'static str,
    write_view: &'static str,
    cased: Option<(&'static str, &'static str)>,
) -> Builder {
    match cased {
        None => builder.step(Bound::new(NormalizeStep::new(n)).read(0, read_view).write(0, write_view)),
        Some((cased_read, cased_write)) => builder.step(
            Bound::new(CasedNormalizeStep { normalizer: n })
                .read(0, read_view)
                .read(1, cased_read)
                .write(0, write_view)
                .write(1, cased_write),
        ),
    }
}

/// Tracks folded and cased child views as chained normalizer steps are added.
pub(super) struct NormState {
    pub(super) total_norms: usize,
    post_fold_norms: usize,
    has_cased_reader: bool,
    norm_index: usize,
    cased_index: usize,
    pub(super) norm_chain: Vec<&'static str>,
    pub(super) active_norm_view: Option<&'static str>,
    /// Rule sentences, place names, and deterministic rule extractors read the
    /// cased view: the normalizer chain with fold steps left out (`None` is
    /// `ViewId::SOURCE`).
    pub(super) cased_norm_view: Option<&'static str>,
    folded: bool,
}

impl NormState {
    pub(super) fn new(step_names: &[&str], has_cased_reader: bool) -> Result<Self, Failure> {
        let total_norms = step_names.iter().copied().filter(|&s| is_normalizer_step(s)).count();
        if total_norms > NORM_VIEWS.len() {
            return Err(bad(format!("pipeline exceeds maximum chained normalizer steps ({})", NORM_VIEWS.len())));
        }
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
            norm_index: 0,
            cased_index: 0,
            norm_chain: Vec::new(),
            active_norm_view: None,
            cased_norm_view: None,
            folded: false,
        })
    }

    pub(super) fn add_step(&mut self, builder: Builder, name: &str) -> Result<Builder, Builder> {
        if !is_normalizer_step(name) {
            return Err(builder);
        }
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
        let next = match name {
            "turbo:normalize" | "turbo:normalize:chain" | "normalize" => add_norm(
                builder,
                Chain::new().then(Invisible).then(UnicodeForm::nfkc()).then(Whitespace::keep_line_breaks()),
                read_v,
                write_v,
                cased,
            ),
            "turbo:normalize:unicode-form" | "turbo:normalize:nfkc" | "unicode_normalize" => {
                add_norm(builder, UnicodeForm::nfkc(), read_v, write_v, cased)
            }
            "turbo:normalize:nfc" => add_norm(builder, UnicodeForm::nfc(), read_v, write_v, cased),
            "turbo:normalize:case-fold" | "case_fold" => add_norm(builder, CaseFold::full(), read_v, write_v, cased),
            "turbo:normalize:whitespace" | "whitespace" => {
                add_norm(builder, Whitespace::keep_paragraphs(), read_v, write_v, cased)
            }
            "turbo:normalize:invisible" | "turbo:normalize:clean-text" | "clean_text" => {
                add_norm(builder, Invisible, read_v, write_v, cased)
            }
            _ => unreachable!(),
        };
        Ok(next)
    }
}
