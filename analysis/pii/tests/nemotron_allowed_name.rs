//! #2812: a person's name the PII head reads strictly inside a span an
//! allow rule suppressed (`Paulo` in an allowed `São Paulo`) is part of
//! that allowed name, so the same rule suppresses it instead of letting it
//! become the mention. A name crossing the allowed span, one inside a span
//! nothing allowed, and every nested candidate when nested mentions are
//! kept, stay as they were.

use turbo_analysis::{Layer, Span, ViewId};
use turbo_analysis_layers::{AllowRule, AllowScope, CustomKinds, PiiDisposition, PiiKind, RejectReason};
use turbo_pii::nemotron::{ModelCandidate, ModelProvenance, ModelResolution, resolve_model_with_rules};
use turbo_pii::{AllowList, Pack, PiiDetector, nemotron_custom_kinds};

const PROVENANCE: ModelProvenance<'static> = ModelProvenance {
    detector_id: "turbo-tagger:pii",
    detector_version: "0.1.0",
    model_id: "turbo-en-nemotron-pii-modernbert-base-1",
    model_version: "1",
    calibrated: true,
};

const TEXT: &str = "S\u{e3}o Paulo is where she grew up";

const GLOBAL_TERM: PiiDisposition =
    PiiDisposition::AllowedByRule { scope: AllowScope::Global, rule: AllowRule::Term(0) };

/// A person's name the allowed row around it suppressed: candidate row
/// `owner` of the same layer.
const fn enclosing(owner: u32) -> PiiDisposition {
    PiiDisposition::AllowedByRule { scope: AllowScope::Enclosing, rule: AllowRule::Owner(owner) }
}

fn span_of(text: &str, needle: &str) -> Span {
    let s = text.find(needle).unwrap();
    Span::new(s as u32, (s + needle.len()) as u32)
}

type Rows = (Vec<(String, String)>, Vec<(String, String, PiiDisposition)>);

/// The mentions of `text` under `rules`, `allow` and the head candidates
/// `model` (covered text, kind name, probability), as (covered, kind
/// name), and the candidates' (covered, kind name, disposition).
fn resolve(rules: Option<&PiiDetector>, allow: Option<&AllowList>, text: &str, model: &[(&str, &str, f32)]) -> Rows {
    let kinds: CustomKinds = nemotron_custom_kinds();
    let opts = ModelResolution {
        rules,
        model_kinds: &kinds,
        provenance: PROVENANCE,
        min_score: Some(0.5),
        extra_allow: allow,
    };
    let model: Vec<ModelCandidate> = model
        .iter()
        .map(|&(name, kind, probability)| ModelCandidate {
            span: span_of(text, name),
            kind: PiiKind::parse(kind).or_else(|| kinds.find(kind)).unwrap(),
            probability,
        })
        .collect();
    let (pii, candidates) = resolve_model_with_rules(text, ViewId::SOURCE, &opts, &model).unwrap();
    pii.check().unwrap();
    candidates.check().unwrap();
    candidates.check_against(&pii).unwrap();
    let mentions =
        pii.mentions().map(|m| (text[m.span.range()].to_owned(), pii.kind_name(m.kind).unwrap().to_owned())).collect();
    let rows = candidates
        .candidates()
        .map(|c| (text[c.span.range()].to_owned(), candidates.kind_name(c.kind).unwrap().to_owned(), c.disposition))
        .collect();
    (mentions, rows)
}

fn row(covered: &str, kind: &str, disposition: PiiDisposition) -> (String, String, PiiDisposition) {
    (covered.to_owned(), kind.to_owned(), disposition)
}

#[test]
fn an_allowed_places_city_suppresses_the_first_name_inside_it() {
    let rules = PiiDetector::pack(Pack::Places);
    let allow = AllowList::from_terms(["Sao Paulo"]).unwrap();
    let paulo = [("Paulo", "first-name", 0.97)];

    // Nothing allowed: the city stands and the name is nested in it.
    let (mentions, rows) = resolve(Some(&rules), None, TEXT, &paulo);
    assert_eq!(mentions, [("S\u{e3}o Paulo".to_owned(), "city".to_owned())]);
    assert!(matches!(rows[1].2, PiiDisposition::NestedIn { .. }), "{rows:?}");

    // The canonical spelling allowed: the city and the name inside it go,
    // both under the one rule that allowed the city.
    let (mentions, rows) = resolve(Some(&rules), Some(&allow), TEXT, &paulo);
    assert_eq!(mentions, []);
    assert_eq!(rows, [row("S\u{e3}o Paulo", "city", GLOBAL_TERM), row("Paulo", "first-name", enclosing(0))]);
}

#[test]
fn a_kind_scoped_city_rule_suppresses_the_nested_name_as_enclosing() {
    let rules = PiiDetector::pack(Pack::Places).allow_kind_term(PiiKind::City, "Sao Paulo").unwrap();
    let (mentions, rows) = resolve(Some(&rules), None, TEXT, &[("Paulo", "first-name", 0.99)]);
    let kind_term = PiiDisposition::AllowedByRule { scope: AllowScope::Kind, rule: AllowRule::Term(0) };
    assert_eq!(mentions, []);
    assert_eq!(rows, [row("S\u{e3}o Paulo", "city", kind_term), row("Paulo", "first-name", enclosing(0))]);
}

#[test]
fn an_allowed_head_city_suppresses_both_person_kinds_inside_it() {
    let text = "Mount Pleasant Smith is on the map";
    let allow = AllowList::from_terms(["Mount Pleasant Smith"]).unwrap();
    let model = [
        ("Mount Pleasant Smith", "city", 0.9),
        ("Mount", "first-name", 0.8),
        ("Pleasant", "first-name", 0.8),
        ("Smith", "last-name", 0.8),
    ];
    let (mentions, rows) = resolve(None, Some(&allow), text, &model);
    assert_eq!(mentions, []);
    assert_eq!(
        rows,
        [
            row("Mount Pleasant Smith", "city", GLOBAL_TERM),
            row("Mount", "first-name", enclosing(0)),
            row("Pleasant", "first-name", enclosing(0)),
            row("Smith", "last-name", enclosing(0)),
        ]
    );
}

#[test]
fn a_shorter_allowed_span_inside_keeps_the_outer_reach_and_rule() {
    let text = "Mount Pleasant Smith is on the map";
    // The county ends before `Smith` and must not shrink the reach of the
    // city around both; the suffix county ends with the city and must not
    // take over its rule.
    let allow = AllowList::from_terms(["Mount Pleasant Smith", "Mount Pleasant", "Pleasant Smith"]).unwrap();
    let model = [
        ("Mount Pleasant Smith", "city", 0.9),
        ("Mount Pleasant", "county", 0.9),
        ("Pleasant Smith", "county", 0.9),
        ("Smith", "last-name", 0.8),
    ];
    let (mentions, rows) = resolve(None, Some(&allow), text, &model);
    let term = |i| PiiDisposition::AllowedByRule { scope: AllowScope::Global, rule: AllowRule::Term(i) };
    assert_eq!(mentions, []);
    assert_eq!(
        rows,
        [
            row("Mount Pleasant Smith", "city", term(0)),
            row("Mount Pleasant", "county", term(1)),
            row("Pleasant Smith", "county", term(2)),
            row("Smith", "last-name", enclosing(0)),
        ]
    );
}

/// Overlapping allowed city and county spans under kind-scoped rules.
/// Each enclosing candidate names its owner row, the earlier allowed row
/// reaching furthest, whose rule it uses.
#[test]
fn an_enclosing_rule_resolves_through_the_furthest_allowed_row() {
    let text = "Avery Hill Park Lane is quiet";
    let rules = PiiDetector::new(vec![])
        .allow_kind_term(PiiKind::City, "Avery Hill")
        .unwrap()
        .allow_kind_terms(PiiKind::County, ["Elm", "Hill Park Lane"])
        .unwrap();
    let model = [
        ("Avery Hill", "city", 0.9),
        ("Avery", "first-name", 0.8),
        ("Hill Park Lane", "county", 0.9),
        ("Park", "last-name", 0.8),
    ];
    let (mentions, rows) = resolve(Some(&rules), None, text, &model);
    let kind_term = |i| PiiDisposition::AllowedByRule { scope: AllowScope::Kind, rule: AllowRule::Term(i) };
    assert_eq!(mentions, []);
    assert_eq!(
        rows,
        [
            row("Avery Hill", "city", kind_term(0)),
            row("Avery", "first-name", enclosing(0)),
            row("Hill Park Lane", "county", kind_term(1)),
            row("Park", "last-name", enclosing(2)),
        ]
    );
    // Each owner is an earlier allowed row around the name, and holds the
    // rule: the city's term for `Avery`, the county's for `Park`.
    let spans: Vec<Span> = rows.iter().map(|(covered, _, _)| span_of(text, covered)).collect();
    for (i, owner) in [(1, 0), (3, 2)] {
        assert!(spans[owner].start <= spans[i].start && spans[i].end <= spans[owner].end);
    }
}

#[test]
fn a_name_on_the_same_span_as_an_allowed_city_is_decided_on_its_own() {
    let text = "Paulo is lovely in spring";
    let rules = PiiDetector::new(vec![]).allow_kind_term(PiiKind::City, "Paulo").unwrap();
    let model = [("Paulo", "city", 0.9), ("Paulo", "first-name", 0.8)];
    let (mentions, rows) = resolve(Some(&rules), None, text, &model);
    let kind_term = PiiDisposition::AllowedByRule { scope: AllowScope::Kind, rule: AllowRule::Term(0) };
    assert_eq!(mentions, [("Paulo".to_owned(), "first-name".to_owned())]);
    assert_eq!(rows[0], row("Paulo", "city", kind_term));
    assert!(matches!(rows[1].2, PiiDisposition::Kept { .. }), "{rows:?}");
}

#[test]
fn other_kinds_inside_and_names_crossing_an_allowed_span_stay() {
    let text = "Port Louis 4111 and Louis Smith wrote";
    let allow = AllowList::from_terms(["Port Louis 4111 and Louis"]).unwrap();
    let model = [("Port Louis 4111 and Louis", "city", 0.9), ("4111", "pin", 0.9), ("Louis Smith", "first-name", 0.9)];
    let (mentions, rows) = resolve(None, Some(&allow), text, &model);
    assert_eq!(mentions, [("4111".to_owned(), "pin".to_owned()), ("Louis Smith".to_owned(), "first-name".to_owned())]);
    assert_eq!(rows[0], row("Port Louis 4111 and Louis", "city", GLOBAL_TERM));
}

/// With nested mentions kept, no name is suppressed for lying inside an
/// allowed span. A head name inside a rule's own mention is still turned
/// down by rule precedence before the allow lists are read, as it is
/// without an allow list.
#[test]
fn kept_nesting_leaves_a_name_inside_a_rule_city_to_rule_precedence() {
    let rules = PiiDetector::pack(Pack::Places).keeping_nested();
    let allow = AllowList::from_terms(["Sao Paulo"]).unwrap();
    let paulo = [("Paulo", "first-name", 0.97)];
    let precedence = PiiDisposition::RejectedByRule { reason: RejectReason::RulePrecedence };
    for allow in [None, Some(&allow)] {
        let (_, rows) = resolve(Some(&rules), allow, TEXT, &paulo);
        assert_eq!(rows[1], row("Paulo", "first-name", precedence), "{allow:?}");
    }
}

#[test]
fn kept_nesting_keeps_the_name_inside_an_allowed_city() {
    let rules = PiiDetector::new(vec![]).keeping_nested();
    let allow = AllowList::from_terms(["S\u{e3}o Paulo"]).unwrap();
    let model = [("S\u{e3}o Paulo", "city", 0.9), ("Paulo", "first-name", 0.97)];
    let (mentions, rows) = resolve(Some(&rules), Some(&allow), TEXT, &model);
    assert_eq!(mentions, [("Paulo".to_owned(), "first-name".to_owned())]);
    assert_eq!(rows[0], row("S\u{e3}o Paulo", "city", GLOBAL_TERM));
}

#[test]
fn an_allow_list_changes_the_detector_config_hash_from_before_2812() {
    use turbo_analysis::Annotator;
    // The hashes of these configurations before #2812: a layer cached under
    // the old resolution must not be reused.
    let global = PiiDetector::pack(Pack::Places).allow_term("Sao Paulo").unwrap();
    let kind = PiiDetector::pack(Pack::Places).allow_kind_term(PiiKind::City, "Sao Paulo").unwrap();
    assert_ne!(global.config_hash(), 0xdb6e1f67fee92ab3);
    assert_ne!(kind.config_hash(), 0xfebef8f738e9a20c);
    // Without an allow list nothing resolves differently, so the hash stays.
    assert_eq!(PiiDetector::pack(Pack::Places).config_hash(), 0x7ee764fb451e3568);
}

/// The head's name inside a street that the second pass of the rules finds is
/// part of that street, as it is inside one of the first.
#[test]
fn a_name_in_a_street_of_either_pass_is_nested_in_it() {
    let rules = PiiDetector::pack(Pack::AllStructured);
    for (text, name) in [("Karl Johans gate 22", "Karl"), ("12 Marston Street, Oxford", "Marston")] {
        let (mentions, rows) = resolve(Some(&rules), None, text, &[(name, "last-name", 0.9)]);
        assert!(mentions.iter().all(|(_, kind)| kind != "last-name"), "{text}: {mentions:?}");
        assert!(mentions.iter().any(|(_, kind)| kind == "street-address"), "{text}: {mentions:?}");
        let nested = |d: &PiiDisposition| matches!(d, PiiDisposition::NestedIn { .. });
        assert!(rows.iter().any(|(covered, _, d)| covered == name && nested(d)), "{text}: {rows:?}");
    }
}
