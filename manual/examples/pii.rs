//! The run block `pii` as a program: a text through the steps of
//! `AnalyzeDocumentProgressive` that find its PII and score it. With a
//! mask a third step replaces what was found, and a second request scores
//! the text that comes back. It prints each piece with the points of its
//! kind, or the new text and both scores.

use turbo_client::proto::result::pii_kind_ref::Kind;
use turbo_client::proto::result::pii_redaction_selection::Policy;
use turbo_client::proto::result::pii_rewrite_strategy::Strategy;
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{
    AnalyzePipelineRequest, OffsetMode, PiiConfidenceTier, PiiDefaultStrategy, PiiFormatStrategy, PiiKindId,
    PiiKindRef, PiiKindRule, PiiLastNStrategy, PiiMaskStrategy, PiiOutputOptions, PiiRedactionSelection,
    PiiRewriteStrategy, PiiRiskAnnotation, PiiRuleState, PiiStrategyEntry, RedactionPolicy, TypedDocumentResult,
    TypedResultOptions, pii_default_strategy,
};
use turbo_manual_examples::lines::{columns, text_of};
use turbo_manual_examples::pii::{FIND, Found, analyzed, found, layer, name};
use turbo_manual_examples::{Answer, Settings, finish};

/// The block's settings, as `manual/blocks.md` lists them.
pub const SETTINGS: [&str; 2] = ["mask", "text+"];

/// What the PII can be replaced with.
pub const MASKS: [&str; 4] = ["off", "stars", "last-four", "placeholders"];

/// The kinds that are looked for only when a policy has a rule for them:
/// most texts have dates and cities, and few of them are PII.
const ONLY_ON_REQUEST: [PiiKindId; 5] =
    [PiiKindId::Date, PiiKindId::Currency, PiiKindId::State, PiiKindId::County, PiiKindId::City];

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let text = text_of(settings)?;
    let policy = policy(settings.one("mask").unwrap_or(MASKS[0]))?;
    let (server, masked) = (settings.server(), policy.is_some());
    let answer = analyzed(&server, request(&text, policy)).await?;
    if !masked {
        return Ok(printed(&text, &found(&answer)?, risk(&answer)?));
    }
    let new = if answer.raw_text.is_empty() { &text } else { &answer.raw_text };
    let again = analyzed(&server, request(new, None)).await?;
    Ok(format!("{new}\n\nscore before: {}\nscore after: {}\n", score(risk(&answer)?), score(risk(&again)?)))
}

/// Finds the PII of `text` and scores it, and with a policy replaces it too.
pub fn request(text: &str, policy: Option<RedactionPolicy>) -> AnalyzePipelineRequest {
    let mut steps = vec![FIND.to_owned(), "turbo-pii:risk".to_owned()];
    // The rewritten text is a view of its own, made from the text as it was sent.
    let view = u32::from(policy.is_some());
    if policy.is_some() {
        steps.push("turbo-pii:redact".to_owned());
    }
    AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text: text.into(),
        steps,
        typed_result: Some(TypedResultOptions { view, offsets: OffsetMode::Utf8 as i32, ..Default::default() }),
        pii_output: policy.is_some().then(|| PiiOutputOptions { rewritten_text: true, ..Default::default() }),
        pii_redaction: policy
            .map(|policy| PiiRedactionSelection { policy: Some(Policy::Inline(policy)), ..Default::default() }),
        ..Default::default()
    }
}

/// What to put in the place of each kind of PII, by the block's `mask`.
pub fn policy(mask: &str) -> Result<Option<RedactionPolicy>, String> {
    let rule = |kind: PiiKindId, strategy: Strategy| PiiKindRule {
        rule_id: format!("{kind:?}"),
        kind: Some(PiiKindRef { kind: Some(Kind::Builtin(kind as i32)) }),
        state: PiiRuleState::Enabled as i32,
        strategies: vec![PiiStrategyEntry {
            strategy: Some(PiiRewriteStrategy { strategy: Some(strategy) }),
            ..Default::default()
        }],
        ..Default::default()
    };
    let kind_rules = match mask {
        "off" => return Ok(None),
        "stars" => vec![],
        "last-four" => {
            let last = PiiLastNStrategy { count: 4, keep_format: true, ..Default::default() };
            vec![rule(PiiKindId::Card, Strategy::LastN(last))]
        }
        "placeholders" => {
            // %t is the kind, and %v a number that is the same wherever the same value stands.
            let template = PiiFormatStrategy { template: "[%t-%v]".into() };
            let kinds = (1..).map_while(|id| PiiKindId::try_from(id).ok());
            let kinds = kinds.filter(|kind| !ONLY_ON_REQUEST.contains(kind));
            kinds.map(|kind| rule(kind, Strategy::Format(template.clone()))).collect()
        }
        other => return Err(format!("--mask is {other}, and it must be one of {}", MASKS.join(", "))),
    };
    // A kind with no rule of its own gets stars, and keeps its spaces and signs.
    let stars = PiiMaskStrategy { keep_format: true, ..Default::default() };
    let default_strategy = Some(PiiDefaultStrategy { strategy: Some(pii_default_strategy::Strategy::Mask(stars)) });
    Ok(Some(RedactionPolicy { id: "lesson".into(), kind_rules, default_strategy, ..Default::default() }))
}

/// The score of an answer.
pub fn risk(answer: &TypedDocumentResult) -> Result<&PiiRiskAnnotation, String> {
    match layer(answer, "turbo:pii-risk")?.first().and_then(|a| a.value.as_ref()) {
        Some(Value::PiiRisk(risk)) => Ok(risk),
        _ => Err("the answer has no score".into()),
    }
}

/// `27.61, critical`
fn score(risk: &PiiRiskAnnotation) -> String {
    let level = risk.level().as_str_name().trim_start_matches("PII_RISK_LEVEL_").to_lowercase();
    format!("{}, {level}", points(risk.score))
}

fn points(points: f32) -> String {
    if points == 0.0 { "0".into() } else { format!("{points:.2}") }
}

/// The printout without a mask: a line for each kind, then the score.
pub fn printed(text: &str, found: &[Found], risk: &PiiRiskAnnotation) -> String {
    let mut kinds: Vec<&str> = Vec::new();
    for Found { kind, .. } in found {
        if !kinds.contains(&kind.as_str()) {
            kinds.push(kind);
        }
    }
    let mut rows = vec![["kind", "found", "known by", "points"].map(str::to_owned).to_vec()];
    for kind in kinds {
        let its: Vec<&Found> = found.iter().filter(|f| f.kind == kind).collect();
        let values: Vec<&str> = its.iter().map(|f| &text[f.place.clone()]).collect();
        let mut by: Vec<String> = its.iter().map(|f| known_by(f.known_by, kind)).collect();
        by.dedup();
        let adds = risk.kinds.iter().find(|k| name(k.kind.as_ref()) == kind).map_or(0.0, |k| k.contribution);
        rows.push(vec![kind.to_owned(), values.join(", "), by.join(", "), points(adds)]);
    }
    let table = if found.is_empty() { "nothing found\n".to_owned() } else { columns(&rows) };
    format!("{table}\nscore {}\n", score(risk))
}

fn known_by(tier: PiiConfidenceTier, kind: &str) -> String {
    let check = match kind {
        "es-dni" | "es-nie" | "it-codice-fiscale" => "check letter",
        "es-cif" | "vin" | "fi-henkilotunnus" => "check character",
        "iban" | "fr-nir" | "no-fodselsnummer" | "br-cpf" | "br-cnpj" => "check digits",
        "btc-address" | "eth-address" => "checksum",
        _ => "check digit",
    };
    match tier {
        PiiConfidenceTier::Format => "format only".into(),
        PiiConfidenceTier::Labelled => "label".into(),
        PiiConfidenceTier::Checksum => check.into(),
        PiiConfidenceTier::LabelledChecksum => format!("label and {check}"),
        PiiConfidenceTier::Unspecified => "not said".into(),
    }
}
