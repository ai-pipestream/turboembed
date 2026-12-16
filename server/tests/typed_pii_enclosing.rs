//! #2812: a person's name the PII head reads inside a city an allow rule
//! suppressed is served as a `turbo:pii-candidates` row allowed under the
//! enclosing scope, and the full typed answer validates; a scope past the
//! known ones is still refused.

#![cfg(feature = "full")]

use turbo_analysis::{Document, Key, Layer, Provenance, Span, View, ViewBuilder, ViewId};
use turbo_analysis_layers::{
    AllowRule, AllowScope, CustomKinds, Pii, PiiCandidate, PiiCandidates, PiiDetectors, PiiDisposition, PiiEvidence,
    PiiKind,
};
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
    let enclosing = PiiDisposition::AllowedByRule { scope: AllowScope::Enclosing, rule: AllowRule::Owner(0) };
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
    assert_eq!(allowed, [(global, Some(Rule::Term(0))), (enclosing, Some(Rule::Owner(0)))]);

    // An unknown scope, an enclosing row without an earlier owner, and an
    // owner outside the enclosing scope are each refused.
    let edits: [(i32, Rule, &str); 4] = [
        (enclosing + 1, Rule::Term(0), "allow scope is not known"),
        (enclosing, Rule::Term(0), "names no earlier owner row"),
        (enclosing, Rule::Owner(1), "names no earlier owner row"),
        (global, Rule::Owner(0), "outside the enclosing scope"),
    ];
    for (scope, rule, refusal) in edits {
        let mut bad = wire.clone();
        let layer = bad.layers.iter_mut().find(|l| l.id == "turbo:pii-candidates").unwrap();
        let Some(Value::PiiCandidate(c)) = &mut layer.annotations[1].value else { panic!("a candidate") };
        let rule = Some(PiiAllowRuleRef { rule: Some(rule) });
        c.disposition.as_mut().unwrap().disposition =
            Some(Disposition::AllowedByRule(PiiAllowedByRule { scope, rule }));
        let err = validate_typed_document(&bad).unwrap_err();
        assert_eq!(err.code, TURBO_E_INVALID_ARGUMENT);
        assert!(err.message.contains(refusal), "{refusal}: {}", err.message);
    }
}

/// Two allowed rows whose ends differ on a derived
/// view project to one source end (the ligature `\u{fb01}` is `fi` on the
/// view). The owner is a row index, so the projected answer still names
/// the county row whose rule hid the name, not the city row tied with it.
#[test]
fn the_owner_row_survives_a_projection_that_ties_two_allowed_ends() {
    let mut doc = Document::new("X\u{fb01} Lane");
    let source = doc.get::<View>().unwrap().clone();
    let mut b = ViewBuilder::new(source.text());
    b.keep(1);
    b.replace(4, "fi");
    let (text, alignment) = b.finish();
    assert_eq!(text, "Xfi Lane");
    let key = Key::<View>::named("folded");
    doc.add(&key, View::derived(&source, text, alignment), Provenance::by("test:view")).unwrap();
    let view = doc.get_key(&key).unwrap().id();

    let mut kinds = CustomKinds::new();
    let first_name = kinds.add("first-name").unwrap();
    // Every candidate was suppressed, so the mentions layer is empty.
    doc.add(&Key::<Pii>::DEFAULT, Pii::with_custom_kinds(view, kinds.clone()), Provenance::by("test:pii")).unwrap();
    let mut rows = PiiCandidates::with_tables(view, kinds, PiiDetectors::new());
    let detector = rows.detectors.add("test:det", "1").unwrap();
    let allowed = |scope, rule| PiiDisposition::AllowedByRule { scope, rule };
    for (span, kind, disposition) in [
        (Span::new(0, 3), PiiKind::County, allowed(AllowScope::Kind, AllowRule::Term(1))),
        (Span::new(0, 2), PiiKind::City, allowed(AllowScope::Global, AllowRule::Term(0))),
        (Span::new(1, 3), first_name, allowed(AllowScope::Enclosing, AllowRule::Owner(0))),
    ] {
        let evidence = [PiiEvidence::Shape];
        rows.push(PiiCandidate { span, kind, detector, evidence: &evidence, score: None, disposition });
    }
    rows.check().unwrap();
    doc.add(&Key::<PiiCandidates>::DEFAULT, rows, Provenance::by("test:pii")).unwrap();

    let wire = document_to_typed_with("tie", &doc, ViewId::SOURCE, OffsetMode::Utf8, &Disclosure::FULL).unwrap();
    validate_typed_document(&wire).unwrap();
    let layer = wire.layers.iter().find(|l| l.id == "turbo:pii-candidates").unwrap();
    // The two allowed rows tie on the source.
    let ends = |i: usize| layer.annotations[i].spans.iter().map(|f| (f.start, f.end)).collect::<Vec<_>>();
    assert_eq!(ends(0), [(0, 4)]);
    assert_eq!(ends(1), ends(0));
    let rule_of = |i: usize| match &layer.annotations[i].value {
        Some(Value::PiiCandidate(c)) => match c.disposition.as_ref().and_then(|d| d.disposition.as_ref()) {
            Some(Disposition::AllowedByRule(a)) => (a.scope, a.rule.as_ref().and_then(|r| r.rule)),
            other => panic!("{other:?}"),
        },
        other => panic!("{other:?}"),
    };
    assert_eq!(rule_of(2), (PiiAllowScope::Enclosing as i32, Some(Rule::Owner(0))));
    assert_eq!(rule_of(0), (PiiAllowScope::Kind as i32, Some(Rule::Term(1))));
}
