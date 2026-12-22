//! Public reader boundary tests for stable concept identity and typed refusals.
use turbo_entity_linker::{SchemeError, SchemeFormat, SchemeReadOptions, read_scheme};

const SKOS: &str = "http://www.w3.org/2004/02/skos/core#";
const RDF: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";
const OPTIONS_ID: &str = "fixture";

fn options() -> SchemeReadOptions {
    SchemeReadOptions::new().with_scheme_id(OPTIONS_ID)
}

#[test]
fn rdf_readers_resolve_the_same_reference_in_subject_and_relation() {
    let cases = [
        ("https://example.org", "Mars", "https://example.org/Mars"),
        ("https://example.org/vocab/scheme", "../Mars", "https://example.org/Mars"),
        ("https://example.org/a/b", "//other.example/./Mars", "https://other.example/Mars"),
        ("https://example.org/a/b?old#f", "?rev=1", "https://example.org/a/b?rev=1"),
        ("https://example.org/a/b?old#f", "#地", "https://example.org/a/b?old#地"),
        ("https://example.org/a/b?old#f", "", "https://example.org/a/b?old"),
        ("https://example.org/a/b", "/x//.././Mars", "https://example.org/x/Mars"),
        ("https://example.org/a/b", "%2e%2e/火星", "https://example.org/a/%2e%2e/火星"),
    ];
    for (base, reference, expect) in cases {
        let ttl = format!(
            "@base <{base}> . @prefix s: <{SKOS}> . <{reference}> a s:Concept ; s:prefLabel \"Mars\" . <urn:p> a s:Concept ; s:prefLabel \"Planet\" ; s:related <{reference}> ."
        );
        let xml = format!(
            r#"<rdf:RDF xmlns:rdf="{RDF}" xmlns:s="{SKOS}" xml:base="{base}"><s:Concept rdf:about="{reference}"><s:prefLabel>Mars</s:prefLabel></s:Concept><s:Concept rdf:about="urn:p"><s:prefLabel>Planet</s:prefLabel><s:related rdf:resource="{reference}"/></s:Concept></rdf:RDF>"#
        );
        for (format, doc) in [(SchemeFormat::Turtle, ttl), (SchemeFormat::RdfXml, xml)] {
            let scheme = read_scheme(doc.as_bytes(), format, &options()).unwrap();
            let planet = scheme.concept_by_iri("urn:p").unwrap();
            assert_eq!(planet.related, [expect], "{format}: {base}, {reference}");
            assert_eq!(scheme.concept_by_iri(expect).unwrap().related, ["urn:p"]);
        }
    }
}

#[test]
fn constructed_concept_without_a_preferred_label_displays_its_iri() {
    let ttl = format!("@prefix s: <{SKOS}> . <urn:p> a s:Concept ; s:prefLabel \"Planet\" .");
    let scheme = read_scheme(ttl.as_bytes(), SchemeFormat::Turtle, &options()).unwrap();
    let mut concept = scheme.concepts()[0].clone();
    concept.pref_labels.clear();
    assert_eq!(concept.canonical_label(), "urn:p");
}

fn expect_parse_error(input: &str, format: SchemeFormat, message: &str) -> usize {
    match read_scheme(input.as_bytes(), format, &options()) {
        Err(SchemeError::ParseError { format: actual, line, detail }) => {
            assert_eq!(actual, format);
            assert!(detail.contains(message), "{detail}");
            line
        }
        result => panic!("expected {format} parse error, got {result:?}"),
    }
}

#[test]
fn turtle_and_yaml_reject_over_limit_structures_as_parse_errors() {
    let opening = "(".repeat(65);
    let closing = ")".repeat(65);
    let ttl = format!("<urn:p> <urn:q> {opening}<urn:r>{closing} .");
    assert_eq!(expect_parse_error(&ttl, SchemeFormat::Turtle, "nesting"), 1);
    let yaml = (0..66).map(|d| format!("{}node:\n", " ".repeat(d))).collect::<String>();
    assert!(expect_parse_error(&yaml, SchemeFormat::OssieYaml, "nesting") > 1);
}

#[test]
fn yaml_rejects_unsupported_references_without_rejecting_quoted_labels() {
    for (line, expected_line) in [
        ("  - name: &label Planet\n    iri: urn:p", 3),
        ("  - name: *label\n    iri: urn:p", 3),
        ("  - name: Planet\n    <<: *defaults\n    iri: urn:p", 4),
        ("  - name: Planet\n    iri: urn:p\n    aliases: [world, *other]", 5),
    ] {
        assert_eq!(
            expect_parse_error(&format!("name: Demo\nontology:\n{line}\n"), SchemeFormat::OssieYaml, "unsupported"),
            expected_line
        );
    }
    let yaml = "name: Demo\nontology:\n  - name: '&label Planet'\n    iri: urn:p\n    aliases: ['*literal']\n";
    let scheme = read_scheme(yaml.as_bytes(), SchemeFormat::OssieYaml, &options()).unwrap();
    assert_eq!(scheme.concepts()[0].canonical_label(), "&label Planet");
    assert_eq!(scheme.concepts()[0].alt_labels[0].text, "*literal");
}

#[test]
fn turtle_accepts_collections_at_limit_and_bounds_blank_properties() {
    let prefix = format!("@prefix s: <{SKOS}> . <urn:p> a s:Concept ; s:prefLabel \"Planet\" . ");
    let list = |open: &str, close: &str, n: usize| {
        format!("{prefix}<urn:p> <urn:q> {}<urn:r>{} .", open.repeat(n), close.repeat(n))
    };
    for (open, close) in [("(", ")"), ("[ <urn:q> ", " ]")] {
        let accepted = list(open, close, 64);
        let scheme = read_scheme(accepted.as_bytes(), SchemeFormat::Turtle, &options()).unwrap();
        assert_eq!(scheme.concepts()[0].iri, "urn:p");
        let refused = list(open, close, 65);
        assert_eq!(expect_parse_error(&refused, SchemeFormat::Turtle, "nesting"), 1);
    }
}

#[test]
fn yaml_nesting_counts_structure_not_indent_width() {
    let yaml = format!("name: Scheme\nontology:\n{}- name: Planet\n{}  iri: urn:p\n", " ".repeat(96), " ".repeat(96));
    let scheme = read_scheme(yaml.as_bytes(), SchemeFormat::OssieYaml, &options()).unwrap();
    assert_eq!(scheme.concepts()[0].iri, "urn:p");
}

#[test]
fn turtle_validates_numeric_and_language_token_grammars() {
    let doc = |label: &str, number: &str| {
        format!("@prefix s: <{SKOS}> . <urn:p> a s:Concept ; s:prefLabel \"Mars\"@{label} ; <urn:mass> {number} .")
    };
    for bad in ["1e", "+1.2.3", "123text"] {
        expect_parse_error(&doc("en", bad), SchemeFormat::Turtle, "numeric");
    }
    for bad in ["2en", "en--US", "-"] {
        expect_parse_error(&doc(bad, "1"), SchemeFormat::Turtle, "language");
    }
    for valid in ["1", "-2", "+0.1", ".25", "2.e3", "1e-02"] {
        assert!(read_scheme(doc("es-419", valid).as_bytes(), SchemeFormat::Turtle, &options()).is_ok(), "{valid}");
    }
}
