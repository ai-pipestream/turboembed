//! Validation of a search projection's quality summary: the single
//! summary of #2345 and the per-view summaries of #2416.
//!
//! The per-view rules are the disclosure contract, checked on the message
//! alone. Each view is one `provenance.views` lists, labelled original
//! exactly when it is the source, with that view's own text digest. Each
//! measurement carries what its state allows and nothing else, so a zero
//! is never a stand-in for a figure that is withheld, failed or absent.
//! A measurement that gives anything was made only from views whose text
//! leaves with the answer; when the source is withheld it carries no
//! digest, and nothing of a withheld measurement but its name leaves.

use std::collections::HashSet;

use turbo_analysis::Layer;
use turbo_analysis_layers::TextQuality;
use turbo_normalize_layers::{Artifacts, Noise};

use super::validate::check_unit_interval;
use super::{Failure, bad};
use crate::proto::result::{
    LayerProvenance, SearchAssessmentState, SearchQualityKind, SearchQualityMeasurement, SearchQualitySummary,
    SearchQualityViewRole, SearchReplayProvenance, SearchViewQuality,
};
use crate::results::typed::{check_metrics, check_provenance_digests};

const KINDS: [SearchQualityKind; 3] =
    [SearchQualityKind::Noise, SearchQualityKind::Artifacts, SearchQualityKind::TextQuality];

fn layer_id(kind: SearchQualityKind) -> &'static str {
    match kind {
        SearchQualityKind::Noise => Noise::ID,
        SearchQualityKind::Artifacts => Artifacts::ID,
        SearchQualityKind::TextQuality | SearchQualityKind::Unspecified => TextQuality::ID,
    }
}

/// What the message under validation says of its views and models.
struct Shown<'a> {
    prov: &'a SearchReplayProvenance,
    /// Whether the source text, and every digest chained to it, is withheld.
    withheld: bool,
    models: HashSet<&'a str>,
}

/// Validates `q`, the quality summary of a projection on `target_view`
/// whose replay provenance is `prov`; `withheld` says whether that
/// provenance withholds the source.
pub(super) fn check(
    q: &SearchQualitySummary,
    prov: &SearchReplayProvenance,
    withheld: bool,
    target_view: u32,
) -> Result<(), Failure> {
    for (what, raw) in [
        ("quality.noise_state", q.noise_state),
        ("quality.artifacts_state", q.artifacts_state),
        ("quality.text_quality_state", q.text_quality_state),
    ] {
        let state = SearchAssessmentState::try_from(raw)
            .map_err(|_| bad(format!("{what} {raw} is not a SearchAssessmentState")))?;
        if state == SearchAssessmentState::Withheld {
            return Err(bad(format!("{what} is WITHHELD, which only a quality.views measurement may be")));
        }
    }
    check_unit_interval("quality.worst_noise_score", q.worst_noise_score)?;
    if q.union_noise_chars < 0 {
        return Err(bad(format!("quality.union_noise_chars {} must be >= 0", q.union_noise_chars)));
    }
    if q.artifact_count < 0 {
        return Err(bad(format!("quality.artifact_count {} must be >= 0", q.artifact_count)));
    }
    // A message made before #2416 lists no view.
    if q.views.is_empty() {
        return Ok(());
    }
    let shown = Shown { prov, withheld, models: prov.models.iter().map(|m| m.model_ref.as_str()).collect() };
    let mut instances = HashSet::new();
    let mut prev = None;
    for (i, v) in q.views.iter().enumerate() {
        if prev.is_some_and(|p| p >= v.view_id) {
            return Err(bad(format!("quality.views[{i}] view_id {} is not after the view before it", v.view_id)));
        }
        prev = Some(v.view_id);
        check_view(&format!("quality.views[{i}]"), v, &shown, &mut instances)?;
    }
    for (name, id) in [("source view (view_id 0)", 0), ("target view", target_view)] {
        if !q.views.iter().any(|v| v.view_id == id) {
            return Err(bad(format!("quality.views does not list the {name}")));
        }
    }
    Ok(())
}

fn check_view<'a>(
    what: &str,
    v: &'a SearchViewQuality,
    shown: &Shown<'_>,
    instances: &mut HashSet<(i32, &'a str)>,
) -> Result<(), Failure> {
    let Some(listed) = shown.prov.views.iter().find(|p| p.view_id == v.view_id) else {
        return Err(bad(format!("{what} names view {}, which provenance.views does not list", v.view_id)));
    };
    if listed.name != v.view_name {
        return Err(bad(format!("{what}.view_name {:?} is not the listed view's {:?}", v.view_name, listed.name)));
    }
    let role = if v.view_id == 0 { SearchQualityViewRole::Original } else { SearchQualityViewRole::Rewritten };
    if v.role != role as i32 {
        return Err(bad(format!("{what}.role {} is not {} for view {}", v.role, role.as_str_name(), v.view_id)));
    }
    // The digest of a text leaves only with the text: the listed view's
    // own, or none.
    if v.text_sha256 != listed.text_sha256 {
        return Err(bad(format!("{what}.text_sha256 is not the listed view's text_sha256")));
    }
    let mut prev: Option<(i32, &str)> = None;
    for (j, m) in v.measurements.iter().enumerate() {
        let what = format!("{what}.measurements[{j}]");
        check_measurement(&what, m, v.view_id, shown)?;
        let at = (m.kind, m.provenance.as_ref().map_or("", |p| p.instance.as_str()));
        if prev.is_some_and(|p| p >= at) {
            return Err(bad(format!("{what} is not after the one before it by kind then instance")));
        }
        prev = Some(at);
        if m.provenance.is_some() && !instances.insert(at) {
            return Err(bad(format!("{what} lists a layer instance a measurement before it lists")));
        }
    }
    for kind in KINDS {
        let of_kind = || v.measurements.iter().filter(|m| m.kind == kind as i32);
        let unassessed = of_kind().any(|m| m.state == SearchAssessmentState::Unassessed as i32);
        match of_kind().count() {
            0 => return Err(bad(format!("{what} says nothing of {}", kind.as_str_name()))),
            n if n > 1 && unassessed => {
                return Err(bad(format!("{what} is both UNASSESSED and measured for {}", kind.as_str_name())));
            }
            _ => {}
        }
    }
    Ok(())
}

/// Which of the figures `m` carries, as (noise, artifacts, metrics).
fn figures(m: &SearchQualityMeasurement) -> (bool, bool, bool) {
    (m.worst_noise_score.is_some() || m.union_noise_chars.is_some(), m.artifact_count.is_some(), m.metrics.is_some())
}

fn check_measurement(what: &str, m: &SearchQualityMeasurement, view_id: u32, shown: &Shown<'_>) -> Result<(), Failure> {
    let kind = SearchQualityKind::try_from(m.kind)
        .ok()
        .filter(|k| *k != SearchQualityKind::Unspecified)
        .ok_or_else(|| bad(format!("{what}.kind {} is not a quality kind", m.kind)))?;
    let state = SearchAssessmentState::try_from(m.state)
        .map_err(|_| bad(format!("{what}.state {} is not a SearchAssessmentState", m.state)))?;
    use SearchAssessmentState as S;
    let given = matches!(state, S::Assessed | S::Failed);
    // What the state does not allow is refused, so nothing rides along
    // with a withheld or absent measurement.
    if state != S::Assessed && figures(m) != (false, false, false) {
        return Err(bad(format!("{what} is {} and carries a figure", state.as_str_name())));
    }
    if m.error.is_some() != (state == S::Failed) {
        return Err(bad(format!("{what} is {}: only a FAILED measurement carries an error", state.as_str_name())));
    }
    if !given && !m.lineage_views.is_empty() {
        return Err(bad(format!("{what} is {} and carries lineage_views", state.as_str_name())));
    }
    let Some(p) = m.provenance.as_ref() else {
        if state == S::Unassessed {
            return Ok(());
        }
        return Err(bad(format!("{what} is {} and names no layer instance", state.as_str_name())));
    };
    if state == S::Unassessed {
        return Err(bad(format!("{what} is UNASSESSED and names a layer instance")));
    }
    if p.layer != layer_id(kind) {
        return Err(bad(format!("{what} is {} and names layer {:?}", kind.as_str_name(), p.layer)));
    }
    if state == S::Withheld {
        if !shown.withheld {
            return Err(bad(format!("{what} is WITHHELD and the source text is shown")));
        }
        let bare = LayerProvenance { layer: p.layer.clone(), instance: p.instance.clone(), ..Default::default() };
        if *p != bare {
            return Err(bad(format!("{what} is WITHHELD and carries more than its layer and instance")));
        }
        return Ok(());
    }
    if !p.model_ref.is_empty() && !shown.models.contains(p.model_ref.as_str()) {
        return Err(bad(format!("{what} references unknown model_ref {:?}", p.model_ref)));
    }
    check_provenance_digests(&format!("{what}.provenance"), p, shown.withheld)?;
    check_lineage(what, &m.lineage_views, view_id, shown)?;
    if state == S::Assessed {
        check_figures(what, m, kind)?;
    }
    Ok(())
}

/// A measurement that gives anything was made on its own view, and only
/// from views whose text leaves with the answer.
fn check_lineage(what: &str, lineage: &[u32], view_id: u32, shown: &Shown<'_>) -> Result<(), Failure> {
    if !lineage.is_sorted_by(|a, b| a < b) {
        return Err(bad(format!("{what}.lineage_views is not strictly ascending")));
    }
    if !lineage.contains(&view_id) {
        return Err(bad(format!("{what}.lineage_views does not name its own view {view_id}")));
    }
    for id in lineage {
        match shown.prov.views.iter().find(|p| p.view_id == *id) {
            None => return Err(bad(format!("{what}.lineage_views names view {id}, which provenance.views does not"))),
            Some(p) if p.text_sha256.is_empty() => {
                return Err(bad(format!("{what} was made from view {id}, whose text is withheld")));
            }
            Some(_) => {}
        }
    }
    Ok(())
}

/// An assessed measurement carries the figures of its kind, all of them
/// and no other's.
fn check_figures(what: &str, m: &SearchQualityMeasurement, kind: SearchQualityKind) -> Result<(), Failure> {
    let want = (
        kind == SearchQualityKind::Noise,
        kind == SearchQualityKind::Artifacts,
        kind == SearchQualityKind::TextQuality,
    );
    if figures(m) != want {
        return Err(bad(format!(
            "{what} is ASSESSED and does not carry exactly the figures of {}",
            kind.as_str_name()
        )));
    }
    match kind {
        SearchQualityKind::Noise => {
            let (Some(score), Some(chars)) = (m.worst_noise_score, m.union_noise_chars) else {
                return Err(bad(format!("{what} is ASSESSED noise without both of its figures")));
            };
            check_unit_interval(&format!("{what}.worst_noise_score"), score)?;
            if chars < 0 {
                return Err(bad(format!("{what}.union_noise_chars {chars} must be >= 0")));
            }
        }
        SearchQualityKind::Artifacts => {
            if m.artifact_count.is_some_and(|n| n < 0) {
                return Err(bad(format!("{what}.artifact_count must be >= 0")));
            }
        }
        SearchQualityKind::TextQuality | SearchQualityKind::Unspecified => {
            if let Some(metrics) = &m.metrics {
                check_metrics(metrics)?;
            }
        }
    }
    Ok(())
}
