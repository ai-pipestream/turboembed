//! Operator-defined analysis profiles in the `--config` file (`profiles`,
//! issue #3523): named, versioned step lists that
//! `AnalyzeDocumentProgressive` serves by name beside the built-in
//! profiles. The file is read here; the steps are checked against the
//! loaded models when the server loads them (`progressive::configured`).

use crate::edge::json::{Bad, Read, Reader};

/// One step of a configured profile: its step id, as an explicit
/// `AnalyzePipelineRequest.steps` entry names it, and what the operator
/// fixes for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileStep {
    pub step: String,
    /// The served model the step runs on. `turbo:zero-shot-relations`
    /// takes it as the request's `relation_model`, `turbo:rerank` as
    /// `query.rerank_model`, `turbo:extractive-qa` as `query.qa_model`,
    /// every other step as the request's `model`, so the steps of one
    /// profile that read `model` all name the same one.
    pub model: Option<String>,
    /// The `--pii-policy` id `turbo-pii:redact` redacts with; required by
    /// that step and refused on any other.
    pub policy: Option<String>,
}

/// One configured profile: its name and version as a request and
/// `Capabilities` give them, its ordered steps, and the bundle
/// capabilities it needs loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileConfig {
    pub name: String,
    pub version: String,
    pub steps: Vec<ProfileStep>,
    pub required_bundles: Vec<String>,
}

/// Which request field a step's `model` stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelSlot {
    /// `AnalyzePipelineRequest.model`.
    Model,
    /// `AnalyzePipelineRequest.relation_model`.
    Relation,
    /// `AnalyzePipelineRequest.query.rerank_model`.
    Rerank,
    /// `AnalyzePipelineRequest.query.qa_model`.
    Qa,
}

impl ModelSlot {
    /// The slot a step's model fills.
    pub fn of(step: &str) -> ModelSlot {
        match &*turbo_analysis::ids::canonical_layer_name(step) {
            "turbo:zero-shot-relations" => ModelSlot::Relation,
            "turbo:rerank" => ModelSlot::Rerank,
            "turbo:extractive-qa" => ModelSlot::Qa,
            _ => ModelSlot::Model,
        }
    }

    /// The request field the slot stands for.
    pub fn field(self) -> &'static str {
        match self {
            ModelSlot::Model => "model",
            ModelSlot::Relation => "relation_model",
            ModelSlot::Rerank => "query.rerank_model",
            ModelSlot::Qa => "query.qa_model",
        }
    }
}

impl ProfileConfig {
    /// The model the profile fixes for `slot`, when a step names one.
    pub fn model(&self, slot: ModelSlot) -> Option<&str> {
        self.steps.iter().filter(|s| ModelSlot::of(&s.step) == slot).find_map(|s| s.model.as_deref())
    }

    /// The `--pii-policy` id the profile's redact step names.
    pub fn policy(&self) -> Option<&str> {
        self.steps.iter().find_map(|s| s.policy.as_deref())
    }
}

/// The names the built-in profiles and the legacy step-list aliases
/// answer to: a configured profile cannot take one.
fn reserved(name: &str) -> bool {
    crate::progressive::find_profile(name).is_some() || matches!(name, "default" | "standard" | "minimal" | "chunking")
}

/// The capabilities `required_bundles` may list: the ones the built-in
/// profiles list, the tasks of the query steps, and a bundle head's
/// `head.*` requirement.
fn known_requirement(r: &str) -> bool {
    matches!(r, "TASK_EMBED" | "embed.sparse" | crate::progressive::heads::ANY_HEAD)
        || crate::progressive::is_query_requirement(r)
        || crate::progressive::heads::HeadStep::of_requirement(r).is_some()
}

/// Reads the `profiles` array and checks it, each refusal naming the
/// entry and field.
pub(super) fn read(r: &mut Reader<'_>) -> Read<Vec<ProfileConfig>> {
    let mut out: Vec<ProfileConfig> = Vec::new();
    r.array(|r| {
        let at = out.len();
        out.push(read_profile(r).map_err(|Bad(m)| Bad(format!("profiles[{at}]: {m}")))?);
        Ok(())
    })?;
    check_list(&out).map_err(Bad)?;
    Ok(out)
}

/// What the file reader checks beyond the JSON: names, steps, settings
/// and requirements, each refusal naming the entry and field. A reload
/// passes its profiles through here before the steps are checked
/// against the loaded models.
pub fn check_list(profiles: &[ProfileConfig]) -> Result<(), String> {
    for (at, p) in profiles.iter().enumerate() {
        let here = |m: String| format!("profiles[{at}]{m}");
        for (what, v) in [("name", &p.name), ("version", &p.version)] {
            if v.is_empty() || v.chars().any(|c| c.is_whitespace() || c.is_control()) {
                return Err(here(format!(".{what}: must be non-empty, with no white space or control characters")));
            }
        }
        if reserved(&p.name) {
            return Err(here(format!(".name: `{}` is a built-in profile name", p.name)));
        }
        if profiles[..at].iter().any(|q| q.name == p.name) {
            return Err(here(format!(".name: duplicate profile `{}`", p.name)));
        }
        if p.steps.is_empty() {
            return Err(here(".steps: list at least one step".into()));
        }
        for (i, s) in p.steps.iter().enumerate() {
            check_step(s).map_err(|m| here(format!(".steps[{i}]{m}")))?;
        }
        check_models(p).map_err(here)?;
        for (i, r) in p.required_bundles.iter().enumerate() {
            if !known_requirement(r) {
                return Err(here(format!(
                    ".required_bundles[{i}]: unknown capability `{r}` (expected TASK_EMBED, TASK_RERANK, TASK_EXTRACTIVE_QA, embed.sparse, head.any or a head.* requirement)"
                )));
            }
            if p.required_bundles[..i].contains(r) {
                return Err(here(format!(".required_bundles[{i}]: `{r}` is listed twice")));
            }
        }
    }
    Ok(())
}

/// A step's id and settings, the refusal naming the field.
fn check_step(s: &ProfileStep) -> Result<(), String> {
    if s.step.trim().is_empty() {
        return Err(": the step id must not be empty".into());
    }
    if s.step.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(": the step id must not contain white space or control characters".into());
    }
    for (what, v) in [("model", &s.model), ("policy", &s.policy)] {
        if v.as_deref().is_some_and(|v| v.is_empty() || v.chars().any(|c| c.is_whitespace() || c.is_control())) {
            return Err(format!(".{what}: must be non-empty, with no white space or control characters"));
        }
    }
    match (&s.policy, crate::progressive::takes_policy(&s.step)) {
        (None, true) => Err(format!(".policy: `{}` needs a --pii-policy id", s.step)),
        (Some(_), false) => Err(format!(".policy: `policy` is for turbo-pii:redact, not `{}`", s.step)),
        _ => Ok(()),
    }
}

fn read_profile(r: &mut Reader<'_>) -> Read<ProfileConfig> {
    let (mut name, mut version, mut steps, mut required) = (None, None, None, Vec::new());
    r.object(|r, key| match key {
        "name" => {
            name = Some(r.string()?);
            Ok(())
        }
        "version" => {
            version = Some(r.string()?);
            Ok(())
        }
        "steps" => {
            let mut list: Vec<ProfileStep> = Vec::new();
            r.array(|r| {
                let at = list.len();
                list.push(read_step(r).map_err(|Bad(m)| Bad(format!("steps[{at}]: {m}")))?);
                Ok(())
            })?;
            steps = Some(list);
            Ok(())
        }
        "required_bundles" => r.array(|r| {
            required.push(r.string()?);
            Ok(())
        }),
        other => Err(Bad(format!("unknown profile key `{other}` (expected name, version, steps or required_bundles)"))),
    })?;
    Ok(ProfileConfig {
        name: name.ok_or_else(|| Bad("`name` is required".into()))?,
        version: version.ok_or_else(|| Bad("`version` is required".into()))?,
        steps: steps.ok_or_else(|| Bad("`steps` is required".into()))?,
        required_bundles: required,
    })
}

/// One step: its id as a string, or an object with `step` and the
/// settings the operator fixes for it.
fn read_step(r: &mut Reader<'_>) -> Read<ProfileStep> {
    if r.peek() == Some(b'"') {
        Ok(ProfileStep { step: r.string()?, model: None, policy: None })
    } else {
        let (mut step, mut model, mut policy) = (None, None, None);
        r.object(|r, key| match key {
            "step" => {
                step = Some(r.string()?);
                Ok(())
            }
            "model" => {
                model = Some(r.string()?);
                Ok(())
            }
            "policy" => {
                policy = Some(r.string()?);
                Ok(())
            }
            other => Err(Bad(format!("unknown step key `{other}` (expected step, model or policy)"))),
        })?;
        Ok(ProfileStep { step: step.ok_or_else(|| Bad("`step` is required".into()))?, model, policy })
    }
}

/// The steps that fill one request field must not name two models.
fn check_models(p: &ProfileConfig) -> Result<(), String> {
    for slot in [ModelSlot::Model, ModelSlot::Relation, ModelSlot::Rerank, ModelSlot::Qa] {
        let mut first: Option<&str> = None;
        for (at, s) in p.steps.iter().enumerate() {
            let Some(m) = s.model.as_deref().filter(|_| ModelSlot::of(&s.step) == slot) else { continue };
            match first {
                Some(f) if f != m => {
                    return Err(format!(
                        ".steps[{at}].model: `{m}` differs from `{f}`; the steps that read the request's `{}` run on one model",
                        slot.field()
                    ));
                }
                _ => first = Some(m),
            }
        }
    }
    let mut policy: Option<&str> = None;
    for (at, s) in p.steps.iter().enumerate() {
        let Some(pol) = s.policy.as_deref() else { continue };
        match policy {
            Some(f) if f != pol => {
                return Err(format!(
                    ".steps[{at}].policy: `{pol}` differs from `{f}`; the redact steps run on one --pii-policy"
                ));
            }
            _ => policy = Some(pol),
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "profiles_tests.rs"]
mod tests;
