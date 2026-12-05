//! #2312: a bare city name inside a person span of the PII head (#1888)
//! is the person's (`Paris won the race`). A city before a state or after
//! a city label stays, as does one inside a span of another kind, under
//! the score threshold, or found by another rule as well.

use turbo_analysis::{Ix, Layer, Span, ViewId};
use turbo_analysis_layers::{CustomKinds, PiiDisposition, PiiEvidence, PiiKind, RejectReason};
use turbo_pii::nemotron::{ModelCandidate, ModelProvenance, ModelResolution, resolve_model_with_rules};
use turbo_pii::{AllowList, Pack, PiiDetector, PiiSink, Scanner, nemotron_custom_kinds};

const PROVENANCE: ModelProvenance<'static> = ModelProvenance {
    detector_id: "turbo-tagger:pii",
    detector_version: "0.1.0",
    model_id: "turbo-en-nemotron-pii-modernbert-base-1",
    model_version: "1",
    calibrated: true,
};

fn span_of(text: &str, needle: &str) -> Span {
    let s = text.find(needle).unwrap();
    Span::new(s as u32, (s + needle.len()) as u32)
}

/// The mentions of `text` under the Places pack and one model candidate
/// of `kind` over `name` at `probability`, as (covered, kind name), and
/// the candidates' (covered, kind name, disposition).
#[allow(clippy::type_complexity)]
fn resolve(
    rules: &PiiDetector,
    text: &str,
    name: &str,
    kind: &str,
    probability: f32,
) -> (Vec<(String, String)>, Vec<(String, String, PiiDisposition)>) {
    resolve_with_allow(rules, text, name, kind, probability, None)
}

#[allow(clippy::type_complexity)]
fn resolve_with_allow(
    rules: &PiiDetector,
    text: &str,
    name: &str,
    kind: &str,
    probability: f32,
    extra_allow: Option<&AllowList>,
) -> (Vec<(String, String)>, Vec<(String, String, PiiDisposition)>) {
    let kinds: CustomKinds = nemotron_custom_kinds();
    let kind = kinds.resolve(kind).unwrap();
    let opts = ModelResolution {
        rules: Some(rules),
        model_kinds: &kinds,
        provenance: PROVENANCE,
        min_score: Some(0.5),
        extra_allow,
    };
    let model = [ModelCandidate { span: span_of(text, name), kind, probability }];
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

fn owned(rows: &[(&str, &str)]) -> Vec<(String, String)> {
    rows.iter().map(|&(a, b)| (a.to_owned(), b.to_owned())).collect()
}

#[test]
fn the_rules_alone_read_a_bare_subject_as_the_city() {
    let rules = PiiDetector::pack(Pack::Places);
    let text = "Paris won the race on Saturday.";
    let found: Vec<PiiKind> = rules.layer(text, ViewId::SOURCE).mentions().map(|m| m.kind).collect();
    assert_eq!(found, [PiiKind::City]);
}

#[test]
fn a_bare_city_inside_a_person_span_is_the_person() {
    let rules = PiiDetector::pack(Pack::Places);
    for (text, name, kind) in [
        ("Paris won the race on Saturday.", "Paris", "first-name"),
        ("After lunch we saw Madison at the desk.", "Madison", "first-name"),
        ("They called Salem twice before noon.", "Salem", "last-name"),
    ] {
        let (mentions, rows) = resolve(&rules, text, name, kind, 0.9);
        assert_eq!(mentions, owned(&[(name, kind)]), "{text:?}");
        // Only the person is a mention, but the city still has an audit row.
        assert_eq!(rows.len(), 2, "{text:?}: {rows:?}");
        let city = rows.iter().find(|r| r.1 == "city").unwrap();
        assert_eq!(city.2, PiiDisposition::RejectedByRule { reason: RejectReason::RulePrecedence });
        let person = rows.iter().find(|r| r.1 == kind).unwrap();
        assert!(matches!(person.2, PiiDisposition::Kept { .. }), "{text:?}: {rows:?}");
    }
}

#[test]
fn a_city_before_a_state_or_after_a_label_stays_a_city() {
    let rules = PiiDetector::pack(Pack::Places);
    for text in [
        "Columbus, Ohio won the bid for the fair.",
        "City: Columbus",
        "Place of birth:   Columbus",
        "She works for the city of Columbus now.",
    ] {
        let (mentions, rows) = resolve(&rules, text, "Columbus", "first-name", 0.9);
        assert!(mentions.contains(&("Columbus".to_owned(), "city".to_owned())), "{text:?}: {mentions:?}");
        assert!(!mentions.iter().any(|(_, k)| k == "first-name"), "{text:?}: {mentions:?}");
        let person = rows.iter().find(|r| r.1 == "first-name").unwrap();
        assert_eq!(person.2, PiiDisposition::RejectedByRule { reason: RejectReason::RulePrecedence }, "{text:?}");
    }
}

#[test]
fn a_span_under_the_threshold_or_of_another_kind_leaves_the_city() {
    let rules = PiiDetector::pack(Pack::Places);
    let text = "Paris won the race on Saturday.";
    let (mentions, _) = resolve(&rules, text, "Paris", "first-name", 0.3);
    assert_eq!(mentions, owned(&[("Paris", "city")]));
    let (mentions, _) = resolve(&rules, text, "Paris", "company-name", 0.9);
    assert_eq!(mentions, owned(&[("Paris", "city")]));
}

/// A caller's scanner that reads every `Paris` as a city.
fn every_paris(text: &str, sink: &mut PiiSink<'_>) {
    for (at, _) in text.match_indices("Paris") {
        sink.add_text(Span::new(at as u32, (at + 5) as u32), PiiKind::City, &[PiiEvidence::Shape]);
    }
}

#[test]
fn a_city_another_rule_finds_on_the_same_span_stays() {
    let mut scanners = Pack::Places.scanners();
    scanners.push(Scanner::custom_fn("VenueExtractor", PiiKind::City, every_paris));
    let rules = PiiDetector::new(scanners);
    let text = "Paris won the race on Saturday.";
    let (mentions, _) = resolve(&rules, text, "Paris", "first-name", 0.9);
    assert_eq!(mentions, owned(&[("Paris", "city")]));
}

#[test]
fn without_the_city_scanner_nothing_changes() {
    let rules = PiiDetector::pack(Pack::AllStructured);
    let text = "Paris won the race on Saturday.";
    let (mentions, rows) = resolve(&rules, text, "Paris", "first-name", 0.9);
    assert_eq!(mentions, owned(&[("Paris", "first-name")]));
    assert_eq!(rows.len(), 1);
}

#[test]
fn only_a_person_span_around_the_whole_name_overrules_the_city() {
    let rules = PiiDetector::pack(Pack::Places);
    let text = "We heard that Salt Lake City won the vote.";
    let found: Vec<PiiKind> = rules.layer(text, ViewId::SOURCE).mentions().map(|m| m.kind).collect();
    assert_eq!(found, [PiiKind::City], "the rules alone read the bare name");
    // A span on part of the name, or one that starts on one side of it and
    // ends inside it, leaves the city standing.
    for part in ["Salt", "Lake", "that Salt", "City won"] {
        let (mentions, _) = resolve(&rules, text, part, "first-name", 0.9);
        assert!(mentions.contains(&("Salt Lake City".to_owned(), "city".to_owned())), "{part:?}: {mentions:?}");
    }
    // A span around the whole name, exactly or wider, overrules it.
    for whole in ["Salt Lake City", "that Salt Lake City won"] {
        let (mentions, _) = resolve(&rules, text, whole, "first-name", 0.9);
        assert_eq!(mentions, owned(&[(whole, "first-name")]), "{whole:?}");
    }
}

/// Two person spans side by side that together cover a bare city
/// (`Salt` as a first name, `Lake City` as a last name) do not overrule
/// it: each span must hold the whole name on its own, so the city stands
/// and both person candidates nest in it.
#[test]
fn adjacent_person_spans_that_together_cover_a_city_leave_it() {
    let rules = PiiDetector::pack(Pack::Places);
    let text = "We heard that Salt Lake City won the vote.";
    let kinds = nemotron_custom_kinds();
    let (first, last) = (kinds.find("first-name").unwrap(), kinds.find("last-name").unwrap());
    let opts = ModelResolution {
        rules: Some(&rules),
        model_kinds: &kinds,
        provenance: PROVENANCE,
        min_score: Some(0.5),
        extra_allow: None,
    };
    let model = [
        ModelCandidate { span: span_of(text, "Salt"), kind: first, probability: 0.9 },
        ModelCandidate { span: span_of(text, "Lake City"), kind: last, probability: 0.9 },
    ];
    let (pii, candidates) = resolve_model_with_rules(text, ViewId::SOURCE, &opts, &model).unwrap();
    candidates.check_against(&pii).unwrap();
    let mentions: Vec<(&str, &str)> =
        pii.mentions().map(|m| (&text[m.span.range()], pii.kind_name(m.kind).unwrap())).collect();
    assert_eq!(mentions, [("Salt Lake City", "city")]);
    let nested = candidates.candidates().filter(|c| matches!(c.disposition, PiiDisposition::NestedIn { .. })).count();
    assert_eq!(nested, 2, "both person candidates nest in the city");
}

#[test]
fn an_opening_residence_clause_keeps_the_same_span_city() {
    let rules = PiiDetector::pack(Pack::Places);
    for (text, name, kind) in
        [("Boston where he lived", "Boston", "last-name"), ("Paris is where she grew up", "Paris", "first-name")]
    {
        let (mentions, rows) = resolve(&rules, text, name, kind, 0.9);
        assert_eq!(mentions, owned(&[(name, "city")]), "{text:?}");
        assert_eq!(rows.len(), 2, "{text:?}: {rows:?}");
        assert!(rows.contains(&(
            name.to_owned(),
            kind.to_owned(),
            PiiDisposition::RejectedByRule { reason: RejectReason::RulePrecedence }
        )));
        assert!(
            rows.iter().any(|(covered, kind, d)| covered == name
                && kind == "city"
                && matches!(d, PiiDisposition::Kept { .. }))
        );
    }
}

#[test]
fn residence_synonyms_only_keep_the_city_in_a_complete_opening_clause() {
    let places = PiiDetector::pack(Pack::Places);
    let kinds = nemotron_custom_kinds();
    let person = kinds.resolve("first-name").unwrap();
    let city = PiiKind::City;
    let model_only = ModelResolution {
        rules: None,
        model_kinds: &kinds,
        provenance: PROVENANCE,
        min_score: Some(0.5),
        extra_allow: None,
    };
    let combined = ModelResolution { rules: Some(&places), ..model_only };

    for (text, name, winner, loser) in [
        ("Paris was where she grew up.", "Paris", city, person),
        ("Boston is where they lived.", "Boston", city, person),
        ("Madison is where we reside.", "Madison", city, person),
        ("Paris was on stage that night.", "Paris", person, city),
        ("Boston is where they won the race.", "Boston", person, city),
        ("We left early. Madison is where we reside.", "Madison", person, city),
    ] {
        let span = span_of(text, name);
        let model = [ModelCandidate { span, kind: person, probability: 0.9 }];
        assert!(rules_admit(&places, text, name), "{text:?}: Places must admit the city");
        let (alone, _) = resolve_model_with_rules(text, ViewId::SOURCE, &model_only, &model).unwrap();
        assert_eq!(alone.mentions().map(|m| (m.span, m.kind)).collect::<Vec<_>>(), [(span, person)], "{text:?}");

        let (pii, audit) = resolve_model_with_rules(text, ViewId::SOURCE, &combined, &model).unwrap();
        audit.check_against(&pii).unwrap();
        assert_eq!(pii.mentions().map(|m| (m.span, m.kind)).collect::<Vec<_>>(), [(span, winner)], "{text:?}");
        let rows: Vec<_> = audit.candidates().map(|c| (c.span, c.kind, c.disposition)).collect();
        assert_eq!(rows.len(), 2, "{text:?}: {rows:?}");
        assert!(rows.contains(&(span, winner, PiiDisposition::Kept { mention: Ix::new(0) })), "{text:?}: {rows:?}");
        assert!(
            rows.contains(&(span, loser, PiiDisposition::RejectedByRule { reason: RejectReason::RulePrecedence })),
            "{text:?}: {rows:?}"
        );
    }
}

#[test]
fn the_residence_exception_cannot_crowd_out_a_person_with_an_allowed_city() {
    let rules = PiiDetector::pack(Pack::Places);
    let text = "São Paulo is where she grew up";
    let name = "São Paulo";
    // The rule has canonical "Sao Paulo"; the model person retains the accents.
    let rule_only = rules.layer(text, ViewId::SOURCE);
    let city = rule_only.mentions().find(|m| m.kind == PiiKind::City).unwrap();
    assert_eq!(city.span, span_of(text, name));
    assert_eq!(city.normalized, "Sao Paulo");
    let (mentions, _) = resolve(&rules, text, name, "first-name", 0.9);
    assert_eq!(mentions, owned(&[(name, "city")]));
    let allow = AllowList::from_terms(["Sao Paulo"]).unwrap();
    let (mentions, rows) = resolve_with_allow(&rules, text, name, "first-name", 0.9, Some(&allow));
    assert_eq!(mentions, owned(&[(name, "first-name")]));
    assert!(
        rows.iter().any(|(covered, kind, d)| covered == name
            && kind == "first-name"
            && matches!(d, PiiDisposition::Kept { .. }))
    );
}

#[test]
fn neither_a_wider_name_nor_a_nonlocative_where_clause_loses_to_the_city() {
    let rules = PiiDetector::pack(Pack::Places);
    for (text, name) in [
        ("Paris is where she grew up", "Paris is"),
        ("They asked Paris where she grew up", "Paris"),
        ("Paris, where she grew up", "Paris"),
        ("Paris where she grew tomatoes", "Paris"),
        ("Paris where she lived-in", "Paris"),
        ("Paris where she livedé", "Paris"),
    ] {
        let (mentions, _) = resolve(&rules, text, name, "first-name", 0.9);
        assert_eq!(mentions, owned(&[(name, "first-name")]), "{text:?}");
    }
}

#[test]
fn a_residence_clause_after_other_text_does_not_keep_the_city() {
    // The rules alone admit each city here, so only the opening guard of
    // the residence exception lets the exact-span person win.
    let rules = PiiDetector::pack(Pack::Places);
    for text in [
        "They saw Paris where she grew up",
        "We left early. Paris where she grew up had changed",
        "\"Paris where she grew up",
    ] {
        let rule_only = rules.layer(text, ViewId::SOURCE);
        let cities: Vec<Span> = rule_only.mentions().filter(|m| m.kind == PiiKind::City).map(|m| m.span).collect();
        assert_eq!(cities, [span_of(text, "Paris")], "{text:?}: the rules admit the city");
        let (mentions, _) = resolve(&rules, text, "Paris", "first-name", 0.9);
        assert_eq!(mentions, owned(&[("Paris", "first-name")]), "{text:?}");
    }
}

#[test]
fn a_detector_allowlist_lifts_the_residence_exception() {
    let text = "São Paulo is where she grew up";
    let name = "São Paulo";
    let allow = || AllowList::from_terms(["Sao Paulo"]).unwrap();
    for rules in [
        PiiDetector::pack(Pack::Places).with_allow_list(allow()),
        PiiDetector::pack(Pack::Places).with_kind_allow_list(PiiKind::City, allow()).unwrap(),
    ] {
        assert!(rules.layer(text, ViewId::SOURCE).mentions().all(|m| m.kind != PiiKind::City));
        let (mentions, _) = resolve(&rules, text, name, "first-name", 0.9);
        assert_eq!(mentions, owned(&[(name, "first-name")]));
    }
}

/// Whether the rules alone admit a city over `name` in `text`, so that a
/// test of the residence exception is not passed by a missing rule hit.
fn rules_admit(rules: &PiiDetector, text: &str, name: &str) -> bool {
    rules.layer(text, ViewId::SOURCE).mentions().any(|m| m.kind == PiiKind::City && m.span == span_of(text, name))
}

#[test]
fn a_residence_clause_is_read_case_blind_across_blank_space() {
    // The opening clause accepts ASCII case variants, leading blank
    // lines, and tabs between words.
    let rules = PiiDetector::pack(Pack::Places);
    for (text, name) in [
        ("Paris is WHERE I grew UP", "Paris"),
        ("Paris is WHERE she lived", "Paris"),
        ("Paris is where she Grew Up", "Paris"),
        ("Boston where I lived", "Boston"),
        (" \t\r\nBoston where he lived", "Boston"),
        ("Boston\twhere\the\tlived", "Boston"),
    ] {
        assert!(rules_admit(&rules, text, name), "{text:?}: the rules admit the city");
        let (mentions, rows) = resolve(&rules, text, name, "first-name", 0.9);
        assert_eq!(mentions, owned(&[(name, "city")]), "{text:?}");
        assert!(
            rows.contains(&(
                name.to_owned(),
                "first-name".to_owned(),
                PiiDisposition::RejectedByRule { reason: RejectReason::RulePrecedence }
            )),
            "{text:?}: {rows:?}"
        );
    }
}

#[test]
fn only_where_a_personal_pronoun_and_a_whole_verb_make_a_residence_clause() {
    // The clause requires `where`, a supported personal pronoun, and a
    // whole residence verb. An apostrophe continues the word.
    let rules = PiiDetector::pack(Pack::Places);
    for text in [
        "Paris when she lived there",
        "Paris is why she grew up fast",
        "Paris where it lived",
        "Paris where nobody lived",
        "Paris where she lived's",
        "Paris where she lived\u{2019}s",
    ] {
        assert!(rules_admit(&rules, text, "Paris"), "{text:?}: the rules admit the city");
        let (mentions, _) = resolve(&rules, text, "Paris", "first-name", 0.9);
        assert_eq!(mentions, owned(&[("Paris", "first-name")]), "{text:?}");
    }
}

#[test]
fn a_caller_allowlist_of_the_surface_spelling_lifts_the_residence_exception() {
    // The caller allowlist matches the surface text as well as the
    // rule's canonical spelling.
    let rules = PiiDetector::pack(Pack::Places);
    let text = "São Paulo is where she grew up";
    let name = "São Paulo";
    let allow = AllowList::from_terms(["São Paulo"]).unwrap();
    assert!(!allow.matches("Sao Paulo", "Sao Paulo"), "only the surface spelling is allowed");
    let (mentions, rows) = resolve_with_allow(&rules, text, name, "first-name", 0.9, Some(&allow));
    // The allowlist covers the person's span too, so nothing is reported,
    // and the person is allowed rather than losing to the city.
    assert_eq!(mentions, owned(&[]));
    // As on any exact person span over a bare city (#2312), the person
    // wins and the allowlist then acts on the winner.
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert!(rows.contains(&(
        name.to_owned(),
        "city".to_owned(),
        PiiDisposition::RejectedByRule { reason: RejectReason::RulePrecedence }
    )));
    assert!(
        rows.iter().any(|(covered, kind, d)| covered == name
            && kind == "first-name"
            && matches!(d, PiiDisposition::AllowedByRule { .. })),
        "{rows:?}"
    );
}
