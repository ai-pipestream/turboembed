//! #2812: a person's name the PII head reads inside a city an allow rule
//! suppressed is served as a `turbo:pii-candidates` row allowed under the
//! enclosing scope, and the full typed answer validates; a scope past the
//! known ones is still refused.

use turbo_analysis::{Document, Key, Provenance, Span, ViewId};
use turbo_analysis_layers::{AllowRule, AllowScope, Pii, PiiCandidates, PiiDisposition};
use turbo_kserve::api::TURBO_E_INVALID_ARGUMENT;
use turbo_kserve::offsets::OffsetMode;
use turbo_kserve::proto::result::pii_allow_rule_ref::Rule;
use turbo_kserve::proto::result::pii_disposition::Disposition;
use turbo_kserve::proto::result::typed_annotation::Value;
use turbo_kserve::proto::result::{PiiAllowRuleRef, PiiAllowScope, PiiAllowedByRule};
use turbo_kserve::results::disclosure::Disclosure;
use turbo_kserve::results::typed::{document_to_typed_with, validate_typed_document};
use turbo_pii::nemotron::{ModelCandidate, ModelProvenance, ModelResolution, resolve_model_with_rules};
use turbo_pii::{AllowList, Pack, PiiDetector, nemotron_custom_kinds};

const TEXT: &str = "S\u{e3}o Paulo is where she grew up";

/// The layers the PII tagger writes for [`TEXT`] under the Places pack,
/// the caller allow list `Sao Paulo` and a head `first-name` on `Paulo`.
fn layers() -> (Pii, PiiCandidates) {
    let rules = PiiDetector::pack(Pack::Places);
    let allow = AllowList::from_terms(["Sao Paulo"]).unwrap();
    let kinds = nemotron_custom_kinds();
    let provenance = ModelProvenance {
        detector_id: "turbo-tagger:pii",
        detector_version: "0.1.0",
        model_id: "turbo-en-nemotron-pii-modernbert-base-1",
        model_version: "1",
        calibrated: true,
    };
    let opts = ModelResolution {
        rules: Some(&rules),
        model_kinds: &kinds,
        provenance,
        min_score: Some(0.5),
        extra_allow: Some(&allow),
    };
    let at = TEXT.find("Paulo").unwrap() as u32;
    let model =
        [ModelCandidate { span: Span::new(at, at + 5), kind: kinds.find("first-name").unwrap(), probability: 0.97 }];
    resolve_model_with_rules(TEXT, ViewId::SOURCE, &opts, &model).unwrap()
}

#[test]
fn a_name_inside_an_allowed_city_is_served_under_the_enclosing_scope() {
    let (pii, candidates) = layers();
    assert_eq!(pii.mentions().count(), 0);
    let enclosing = PiiDisposition::AllowedByRule { scope: AllowScope::Enclosing, rule: AllowRule::Term(0) };
    assert_eq!(candidates.disposition.iter().filter(|&&d| d == enclosing).count(), 1);
    let mut doc = Document::new(TEXT);
    doc.add(&Key::<Pii>::DEFAULT, pii, Provenance::by("turbo-tagger-pii")).unwrap();
    doc.add(&Key::<PiiCandidates>::DEFAULT, candidates, Provenance::by("turbo-tagger-pii")).unwrap();

    let wire = document_to_typed_with("enclosing", &doc, ViewId::SOURCE, OffsetMode::Utf8, &Disclosure::FULL).unwrap();
    validate_typed_document(&wire).unwrap();
    let layer = wire.layers.iter().find(|l| l.id == "turbo:pii-candidates").unwrap();
    let allowed: Vec<(i32, Option<Rule>)> = layer
        .annotations
        .iter()
        .filter_map(|a| match &a.value {
            Some(Value::PiiCandidate(c)) => match c.disposition.as_ref().and_then(|d| d.disposition.as_ref()) {
                Some(Disposition::AllowedByRule(a)) => Some((a.scope, a.rule.as_ref().and_then(|r| r.rule))),
                _ => None,
            },
            _ => None,
        })
        .collect();
    let (global, enclosing) = (PiiAllowScope::Global as i32, PiiAllowScope::Enclosing as i32);
    assert_eq!(allowed, [(global, Some(Rule::Term(0))), (enclosing, Some(Rule::Term(0)))]);

    // A scope past the known ones is still refused.
    let mut bad = wire.clone();
    let layer = bad.layers.iter_mut().find(|l| l.id == "turbo:pii-candidates").unwrap();
    for a in &mut layer.annotations {
        if let Some(Value::PiiCandidate(c)) = &mut a.value
            && let Some(Disposition::AllowedByRule(_)) = c.disposition.as_ref().and_then(|d| d.disposition.as_ref())
        {
            let rule = Some(PiiAllowRuleRef { rule: Some(Rule::Term(0)) });
            c.disposition.as_mut().unwrap().disposition =
                Some(Disposition::AllowedByRule(PiiAllowedByRule { scope: enclosing + 1, rule }));
        }
    }
    let err = validate_typed_document(&bad).unwrap_err();
    assert_eq!(err.code, TURBO_E_INVALID_ARGUMENT);
    assert!(err.message.contains("allow scope is not known"), "{}", err.message);
}
