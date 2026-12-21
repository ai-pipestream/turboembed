//! Unit and integration tests for SKOS (Turtle and RDF/XML), OWL class
//! (Turtle and RDF/XML), and Apache Ossie YAML concept scheme readers and
//! strict validation refusals by name.

mod common;

use std::sync::Arc;

use common::TempDir;
use turbo_analysis::{Annotator, ModelRef};
use turbo_entity_linker::{
    ConceptProviderOptions, EntityLinker, KbProvider, OntologyProvider, SchemeError, SchemeFormat, SchemeReadOptions,
    read_scheme, read_scheme_path,
};
use turbo_vector_index::{IndexBuilder, Metric, Normalization, Space};

#[test]
fn skos_turtle_reads_labels_definitions_languages_and_symmetrizes_relations() {
    let ttl = r#"
@base <https://vocab.example.org/energy/> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

<scheme> a skos:ConceptScheme ;
    skos:prefLabel "Energy Scheme"@en .

<#Storage> a skos:Concept ;
    skos:inScheme <scheme> ;
    skos:prefLabel "Energy storage"@en , "Stockage d'\u00E9nergie"@fr ;
    skos:altLabel "Power storage"^^xsd:string ;
    skos:definition """Systems storing energy
for later dispatch."""@en .

<#Battery> a skos:Concept ;
    skos:inScheme <scheme> ;
    skos:prefLabel "Batterie"@fr , "Battery storage"@en-US ;
    skos:altLabel "BESS"@en , "Accumulateur"@fr ;
    skos:hiddenLabel "Li-ion bank"@en ;
    skos:definition "Electrochemical storage rack."@en ;
    skos:broader <#Storage> ;
    skos:related <#Inverter> .

<#Inverter> a skos:Concept ;
    skos:inScheme <scheme> ;
    skos:prefLabel "Power inverter"@en , "Onduleur"@fr ;
    skos:definition "DC to AC converter."@en .
"#;

    let opts = SchemeReadOptions::new().with_languages(["en"]);
    let scheme = read_scheme(ttl.as_bytes(), SchemeFormat::Turtle, &opts).expect("valid SKOS Turtle");
    assert_eq!(scheme.scheme_id(), "https://vocab.example.org/energy/scheme");
    assert_eq!(scheme.len(), 3);

    let storage = scheme.concept_by_iri("https://vocab.example.org/energy/#Storage").unwrap();
    assert_eq!(storage.canonical_label(), "Energy storage");
    assert_eq!(storage.pref_labels.len(), 1);
    assert!(storage.alt_labels.is_empty(), "untagged literal is excluded when 'en' is requested");
    assert_eq!(storage.narrower, ["https://vocab.example.org/energy/#Battery"]);

    let battery = scheme.concept_by_iri("https://vocab.example.org/energy/#Battery").unwrap();
    assert_eq!(battery.canonical_label(), "Battery storage");
    assert_eq!(battery.alt_labels[0].text, "BESS");
    assert_eq!(battery.hidden_labels[0].text, "Li-ion bank");
    assert_eq!(
        battery.related_iris(),
        ["https://vocab.example.org/energy/#Inverter", "https://vocab.example.org/energy/#Storage"]
    );
    assert!(battery.embedding_text().contains("Battery storage (BESS): Electrochemical storage rack."));

    let inv = scheme.concept_by_iri("https://vocab.example.org/energy/#Inverter").unwrap();
    assert_eq!(inv.related, ["https://vocab.example.org/energy/#Battery"]);

    // Language priority order puts 'fr' ahead of 'en' when requested first
    let fr_first = SchemeReadOptions::new().with_languages(["fr", "en"]);
    let fr_scheme = read_scheme(ttl.as_bytes(), SchemeFormat::Turtle, &fr_first).unwrap();
    let fr_storage = fr_scheme.concept_by_iri("https://vocab.example.org/energy/#Storage").unwrap();
    assert_eq!(fr_storage.canonical_label(), "Stockage d'énergie");
}

#[test]
fn skos_and_owl_rdfxml_handle_entities_xml_base_lang_inheritance_and_restrictions() {
    let rdfxml = r##"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE rdf:RDF [
    <!ENTITY med "https://vocab.example.org/med#">
    <!ENTITY owl "http://www.w3.org/2002/07/owl#">
]>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
         xmlns:owl="http://www.w3.org/2002/07/owl#"
         xmlns:skos="http://www.w3.org/2004/02/skos/core#"
         xml:base="https://vocab.example.org/med"
         xml:lang="en">
  <owl:Ontology rdf:about="https://vocab.example.org/med"/>

  <owl:Class rdf:ID="CardiovascularDisorder">
    <rdfs:label>Cardiovascular disorder</rdfs:label>
    <rdfs:comment>Disorder affecting heart or blood vessels.</rdfs:comment>
  </owl:Class>

  <owl:Class rdf:about="&med;Hypertension">
    <rdfs:label>Hypertension</rdfs:label>
    <skos:altLabel>High blood pressure</skos:altLabel>
    <skos:definition>Persistently elevated arterial blood pressure.</skos:definition>
    <rdfs:comment>Fallback comment ignored when skos:definition is present.</rdfs:comment>
    <rdfs:subClassOf rdf:resource="#CardiovascularDisorder"/>
    <rdfs:subClassOf>
      <owl:Restriction>
        <owl:onProperty rdf:resource="&med;locatedIn"/>
        <owl:someValuesFrom rdf:resource="&med;Artery"/>
      </owl:Restriction>
    </rdfs:subClassOf>
  </owl:Class>

  <rdf:Description rdf:about="&med;Arrhythmia">
    <rdf:type rdf:resource="&owl;Class"/>
    <rdfs:label xml:lang="en-GB">Cardiac arrhythmia</rdfs:label>
    <rdfs:label xml:lang="de">Herzrhythmusstörung</rdfs:label>
    <rdfs:comment>Irregular electrical conduction of the heart.</rdfs:comment>
    <rdfs:subClassOf rdf:resource="&med;CardiovascularDisorder"/>
  </rdf:Description>
</rdf:RDF>
"##;

    let tmp = TempDir::new("rdfxml");
    let path = tmp.write("med.owl", rdfxml.as_bytes());
    let scheme = read_scheme_path(&path, &SchemeReadOptions::new().with_languages(["en"])).expect("valid OWL RDF/XML");
    assert_eq!(scheme.scheme_id(), "https://vocab.example.org/med");
    assert_eq!(scheme.len(), 3);

    let parent = scheme.concept_by_iri("https://vocab.example.org/med#CardiovascularDisorder").unwrap();
    assert_eq!(parent.definitions[0].text, "Disorder affecting heart or blood vessels.");
    assert_eq!(parent.narrower.len(), 2);

    let hyp = scheme.concept_by_iri("https://vocab.example.org/med#Hypertension").unwrap();
    assert_eq!(hyp.canonical_label(), "Hypertension");
    assert_eq!(hyp.alt_labels[0].text, "High blood pressure");
    assert_eq!(hyp.definitions.len(), 1);
    assert_eq!(hyp.definitions[0].text, "Persistently elevated arterial blood pressure.");
    assert_eq!(hyp.broader, ["https://vocab.example.org/med#CardiovascularDisorder"]);

    let arr = scheme.concept_by_iri("https://vocab.example.org/med#Arrhythmia").unwrap();
    assert_eq!(arr.pref_labels.len(), 1);
    assert_eq!(arr.canonical_label(), "Cardiac arrhythmia");
}

#[test]
fn owl_turtle_handles_blank_node_restrictions_and_collections() {
    let owl_ttl = r#"
PREFIX owl: <http://www.w3.org/2002/07/owl#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX ex: <https://vocab.example.org/compute#>

ex:Ontology a owl:Ontology .

ex:Processor a owl:Class, rdfs:Class ;
    rdfs:label "Processor"@en ;
    rdfs:comment "Instruction execution unit."@en .

ex:GraphicsProcessor a owl:Class ;
    rdfs:label "Graphics processing unit"@en ;
    skos:altLabel "GPU"@en ;
    skos:definition "Parallel SIMT accelerator for matrix and graphics workloads."@en ;
    rdfs:subClassOf ex:Processor ,
        [ a owl:Restriction ; owl:onProperty ex:hasCore ; owl:minCardinality 1 ] ,
        [ a owl:Class ; owl:unionOf ( ex:DiscreteDevice ex:IntegratedDevice ) ] .
"#;

    let scheme = read_scheme(owl_ttl.as_bytes(), SchemeFormat::Turtle, &SchemeReadOptions::new()).unwrap();
    assert_eq!(scheme.scheme_id(), "https://vocab.example.org/compute#Ontology");
    assert_eq!(scheme.len(), 2);
    let gpu = scheme.concept_by_iri("https://vocab.example.org/compute#GraphicsProcessor").unwrap();
    assert_eq!(gpu.broader, ["https://vocab.example.org/compute#Processor"]);
    assert_eq!(gpu.alt_labels[0].text, "GPU");
}

#[test]
fn apache_ossie_yaml_reads_prefixes_block_descriptions_and_relationships() {
    let yaml = r#"---
version: "0.3.0"
name: CommerceTelemetryOntology
iri: https://vocab.example.org/commerce
language: en
prefixes:
  foaf: http://xmlns.com/foaf/0.1/
  sosa: http://www.w3.org/ns/sosa/
  com: https://vocab.example.org/commerce#
ontology:
  - concept: Party
    type: EntityType
    iri: foaf:Agent
    description: Legal person or organization participating in transactions.

  - concept: Customer
    type: EntityType
    IRI: https://vocab.example.org/commerce#Customer # fragment IRI preserved!
    aliases: [Client, Account holder]
    extends: [Party]
    description: >
      Individual or enterprise customer
      purchasing metered services.
    relationships:
      - name: monitored_by
        roles:
          - concept: SmartMeter

  - name: SmartMeter
    type: EntityType
    iri: sosa:Sensor
    synonyms:
      - Utility meter
    description: |
       Solid-state revenue meter recording interval consumption.
...
"#;

    let tmp = TempDir::new("ossie");
    let path = tmp.write("commerce.ontology.yaml", yaml.as_bytes());
    let scheme = read_scheme_path(&path, &SchemeReadOptions::new().with_languages(["en"])).expect("valid Ossie YAML");
    assert_eq!(scheme.scheme_id(), "https://vocab.example.org/commerce");
    assert_eq!(scheme.len(), 3);

    let cust = scheme.concept_by_iri("https://vocab.example.org/commerce#Customer").unwrap();
    assert_eq!(cust.canonical_label(), "Customer");
    assert_eq!(cust.alt_labels.len(), 2);
    assert_eq!(cust.definitions[0].text, "Individual or enterprise customer purchasing metered services.");
    assert_eq!(cust.broader, ["http://xmlns.com/foaf/0.1/Agent"]);
    assert_eq!(cust.related, ["http://www.w3.org/ns/sosa/Sensor"]);

    let meter = scheme.concept_by_iri("http://www.w3.org/ns/sosa/Sensor").unwrap();
    assert_eq!(meter.related, ["https://vocab.example.org/commerce#Customer"]);
}

#[test]
fn refuses_duplicate_iris_missing_labels_and_unmatched_languages_by_name() {
    // 1. Duplicate concept IRIs in Turtle, RDF/XML, and Ossie YAML
    let dup_ttl = r#"
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix ex: <https://vocab.example.org/dup#> .
ex:Scheme a skos:ConceptScheme .
ex:DuplicateTerm a skos:Concept ; skos:prefLabel "First"@en .
ex:OtherTerm a skos:Concept ; skos:prefLabel "Other"@en .
ex:DuplicateTerm a skos:Concept ; skos:prefLabel "Second"@en .
"#;
    let err = read_scheme(dup_ttl.as_bytes(), SchemeFormat::Turtle, &SchemeReadOptions::new()).unwrap_err();
    assert_eq!(err, SchemeError::DuplicateConceptIri { iri: "https://vocab.example.org/dup#DuplicateTerm".into() });
    assert!(err.to_string().contains("https://vocab.example.org/dup#DuplicateTerm"));

    let dup_xml = r#"<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
                              xmlns:owl="http://www.w3.org/2002/07/owl#"
                              xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">
      <owl:Ontology rdf:about="https://vocab.example.org/owl"/>
      <owl:Class rdf:about="https://vocab.example.org/owl#DupClass"><rdfs:label>A</rdfs:label></owl:Class>
      <owl:Class rdf:about="https://vocab.example.org/owl#DupClass"><rdfs:label>B</rdfs:label></owl:Class>
    </rdf:RDF>"#;
    let err = read_scheme(dup_xml.as_bytes(), SchemeFormat::RdfXml, &SchemeReadOptions::new()).unwrap_err();
    assert_eq!(err, SchemeError::DuplicateConceptIri { iri: "https://vocab.example.org/owl#DupClass".into() });

    let dup_yaml = "name: s\nontology:\n  - name: A\n    iri: https://vocab.example.org/y#Same\n  - name: B\n    iri: https://vocab.example.org/y#Same\n";
    let err = read_scheme(dup_yaml.as_bytes(), SchemeFormat::OssieYaml, &SchemeReadOptions::new()).unwrap_err();
    assert_eq!(err, SchemeError::DuplicateConceptIri { iri: "https://vocab.example.org/y#Same".into() });

    // 2. Concept with no label (missing or whitespace-only) in SKOS, OWL, and Ossie YAML
    let no_label_ttl = r#"
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix ex: <https://vocab.example.org/nl#> .
ex:Scheme a skos:ConceptScheme .
ex:UnlabeledConcept a skos:Concept ;
    skos:prefLabel "   "@en ;
    skos:altLabel "OnlyAlt"@en ;
    skos:definition "Has definition but no prefLabel."@en .
"#;
    let err = read_scheme(no_label_ttl.as_bytes(), SchemeFormat::Turtle, &SchemeReadOptions::new()).unwrap_err();
    assert_eq!(err, SchemeError::MissingLabel { iri: "https://vocab.example.org/nl#UnlabeledConcept".into() });
    assert!(err.to_string().contains("https://vocab.example.org/nl#UnlabeledConcept"));

    let no_label_yaml = "name: s\nontology:\n  - name: \"   \"\n    iri: https://vocab.example.org/nl#BlankOssie\n";
    let err = read_scheme(no_label_yaml.as_bytes(), SchemeFormat::OssieYaml, &SchemeReadOptions::new()).unwrap_err();
    assert_eq!(err, SchemeError::MissingLabel { iri: "https://vocab.example.org/nl#BlankOssie".into() });

    // 3. Concept with no label in any requested language
    let wrong_lang_ttl = r#"
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix ex: <https://vocab.example.org/lang#> .
ex:Scheme a skos:ConceptScheme .
ex:OkConcept a skos:Concept ; skos:prefLabel "Transformer"@en .
ex:GermanOnly a skos:Concept ;
    skos:prefLabel "Umspannwerk"@de , "Poste électrique"@fr .
"#;
    let err = read_scheme(
        wrong_lang_ttl.as_bytes(),
        SchemeFormat::Turtle,
        &SchemeReadOptions::new().with_languages(["en", "es"]),
    )
    .unwrap_err();
    assert_eq!(
        err,
        SchemeError::NoLabelInRequestedLanguages {
            iri: "https://vocab.example.org/lang#GermanOnly".into(),
            requested: vec!["en".into(), "es".into()],
            available: vec!["de".into(), "fr".into()],
        }
    );
    let msg = err.to_string();
    assert!(msg.contains("https://vocab.example.org/lang#GermanOnly") && msg.contains("en, es"), "{msg}");

    // Untagged label refused when explicit language filter is requested
    let untagged_yaml =
        "name: s\nontology:\n  - name: Widget\n    iri: https://vocab.example.org/lang#UntaggedWidget\n";
    let err = read_scheme(
        untagged_yaml.as_bytes(),
        SchemeFormat::OssieYaml,
        &SchemeReadOptions::new().with_languages(["en"]),
    )
    .unwrap_err();
    assert_eq!(
        err,
        SchemeError::NoLabelInRequestedLanguages {
            iri: "https://vocab.example.org/lang#UntaggedWidget".into(),
            requested: vec!["en".into()],
            available: vec!["<untagged>".into()],
        }
    );
}

#[test]
fn validates_scheme_ids_iris_provider_options_and_index_alignment() {
    let no_scheme = "@prefix skos: <http://www.w3.org/2004/02/skos/core#> .\n<https://e.org/c> a skos:Concept ; skos:prefLabel \"C\" .";
    assert_eq!(
        read_scheme(no_scheme.as_bytes(), SchemeFormat::Turtle, &SchemeReadOptions::new()).unwrap_err(),
        SchemeError::BlankSchemeId
    );

    let empty_scheme =
        "@prefix skos: <http://www.w3.org/2004/02/skos/core#> .\n<https://e.org/s> a skos:ConceptScheme .";
    assert_eq!(
        read_scheme(empty_scheme.as_bytes(), SchemeFormat::Turtle, &SchemeReadOptions::new()).unwrap_err(),
        SchemeError::EmptyScheme { scheme_id: "https://e.org/s".into() }
    );

    assert_eq!(
        read_scheme(
            no_scheme.as_bytes(),
            SchemeFormat::Turtle,
            &SchemeReadOptions::new().with_scheme_id("s").with_languages([" "])
        )
        .unwrap_err(),
        SchemeError::BlankLanguageTag
    );

    let bad_iri = "name: s\nontology:\n  - name: Bad\n    iri: not_an_absolute_iri\n";
    assert!(matches!(
        read_scheme(bad_iri.as_bytes(), SchemeFormat::OssieYaml, &SchemeReadOptions::new()).unwrap_err(),
        SchemeError::InvalidIri { iri, .. } if iri == "not_an_absolute_iri"
    ));

    let valid_scheme = read_scheme(
        no_scheme.as_bytes(),
        SchemeFormat::Turtle,
        &SchemeReadOptions::new().with_scheme_id("https://e.org/s"),
    )
    .unwrap();
    let bad_opts = ConceptProviderOptions { min_dense_similarity: 1.5, ..Default::default() };
    assert!(bad_opts.validate().is_err());

    let model = ModelRef { id: "m".into(), revision: "1".into(), sha256: "00".into() };
    let space = Space::new(model, 2, Normalization::Unit);
    let mut b = IndexBuilder::new(space, Metric::Cosine).unwrap();
    b.push(&[1.0, 0.0], 7u32).unwrap();
    let mismatched_meta = Arc::new(b.build());
    assert!(matches!(
        OntologyProvider::from_vector_index(valid_scheme, mismatched_meta, ConceptProviderOptions::default()),
        Err(SchemeError::IndexError { .. })
    ));
}

#[test]
fn sniff_and_ossie_yaml_handle_leading_multibyte_utf8_without_panicking() {
    assert_eq!(SchemeFormat::sniff("नाम: Pump".as_bytes()), SchemeFormat::OssieYaml);
    assert_eq!(SchemeFormat::sniff("éééa: 1".as_bytes()), SchemeFormat::OssieYaml);
    assert_eq!(SchemeFormat::sniff("नाम".as_bytes()), SchemeFormat::Turtle);
    assert_eq!(SchemeFormat::sniff("ééé".as_bytes()), SchemeFormat::Turtle);
    assert_eq!(SchemeFormat::sniff("<नाम/>".as_bytes()), SchemeFormat::RdfXml);

    let yaml = "नाम: पम्प मेटाडेटा\nname: https://vocab.example.org/hi-scheme\nontology:\n  - नाम_कुंजी: अतिरिक्त\n    name: पम्प प्रणाली\n    iri: https://vocab.example.org/hi#Pump\n    aliases: [केन्द्रापसारक पम्प, éééa]\n    description: उच्च दबाव द्रव पम्प।\n";
    let tmp = TempDir::new("utf8-sniff");
    let path = tmp.write("pump.scheme", yaml.as_bytes());
    let scheme = read_scheme_path(&path, &SchemeReadOptions::new()).expect("UTF-8 Ossie YAML sniffed and parsed");
    assert_eq!(scheme.scheme_id(), "https://vocab.example.org/hi-scheme");
    let pump = scheme.concept_by_iri("https://vocab.example.org/hi#Pump").unwrap();
    assert_eq!(pump.canonical_label(), "पम्प प्रणाली");
    assert_eq!(pump.alt_labels.len(), 2);
}

#[test]
fn turtle_parse_errors_truncate_multibyte_utf8_tokens_safely() {
    for bad in [
        "aéééééééééééé .",
        "नामनामनामनामनामनामनामनाम .",
        "🚀🚀🚀🚀🚀🚀🚀🚀 .",
        "@prefix skos: <http://www.w3.org/2004/02/skos/core#> .\n<https://e.org/s> a skos:ConceptScheme .\n<https://e.org/c> a skos:Concept ; skos:prefLabel \"\\u0ééa\" .",
        "@prefix skos: <http://www.w3.org/2004/02/skos/core#> .\n<https://e.org/s> a skos:ConceptScheme .\n<https://e.org/c> a skos:Concept ; skos:prefLabel \"\\u+041\" .",
    ] {
        let err = read_scheme(bad.as_bytes(), SchemeFormat::Turtle, &SchemeReadOptions::new()).unwrap_err();
        assert!(matches!(err, SchemeError::ParseError { format: SchemeFormat::Turtle, .. }), "{bad} -> {err:?}");
    }
}

#[test]
fn turtle_triple_quoted_literals_preserve_trailing_embedded_quotes() {
    let ttl = r#"
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix ex: <https://vocab.example.org/quotes#> .

ex:Scheme a skos:ConceptScheme .

ex:QuotedConcept a skos:Concept ;
    skos:prefLabel '''single 'quote''''@en ;
    skos:altLabel '''two ''quotes'''''@en ;
    skos:hiddenLabel """two ""double quotes"""""@en ;
    skos:definition """definition ending with "quote""""@en .
"#;

    let scheme =
        read_scheme(ttl.as_bytes(), SchemeFormat::Turtle, &SchemeReadOptions::new()).expect("valid long quotes");
    let c = scheme.concept_by_iri("https://vocab.example.org/quotes#QuotedConcept").unwrap();
    assert_eq!(c.canonical_label(), "single 'quote'");
    assert_eq!(c.alt_labels[0].text, "two ''quotes''");
    assert_eq!(c.hidden_labels[0].text, "two \"\"double quotes\"\"");
    assert_eq!(c.definitions[0].text, "definition ending with \"quote\"");

    let illegal_six_quotes = "@prefix skos: <http://www.w3.org/2004/02/skos/core#> .\n\
                              <https://e.org/s> a skos:ConceptScheme .\n\
                              <https://e.org/c> a skos:Concept ; skos:prefLabel \"\"\"abc\"\"\"\"\"\" .";
    assert!(matches!(
        read_scheme(illegal_six_quotes.as_bytes(), SchemeFormat::Turtle, &SchemeReadOptions::new()),
        Err(SchemeError::ParseError { format: SchemeFormat::Turtle, .. })
    ));
}

#[test]
fn ontology_provider_fingerprint_distinguishes_model_identity_and_normalization() {
    let ttl = "@prefix skos: <http://www.w3.org/2004/02/skos/core#> .\n\
               <https://e.org/s> a skos:ConceptScheme .\n\
               <https://e.org/c> a skos:Concept ; skos:prefLabel \"Valve\"@en .";
    let scheme = read_scheme(ttl.as_bytes(), SchemeFormat::Turtle, &SchemeReadOptions::new()).unwrap();

    let build_provider = |id: &str, revision: &str, sha256: &str, norm: Normalization| {
        let model = ModelRef { id: id.into(), revision: revision.into(), sha256: sha256.into() };
        let space = Space::new(model, 2, norm);
        let mut builder = IndexBuilder::new(space, Metric::Cosine).unwrap();
        builder.push(&[1.0, 0.0], 0u32).unwrap();
        OntologyProvider::from_vector_index(
            scheme.clone(),
            Arc::new(builder.build()),
            ConceptProviderOptions::default(),
        )
        .unwrap()
    };

    let variants = [
        build_provider("enc-a", "r1", "sha-111", Normalization::Unit),
        build_provider("enc-b", "r1", "sha-111", Normalization::Unit),
        build_provider("enc-a", "r2", "sha-111", Normalization::Unit),
        build_provider("enc-a", "r1", "sha-222", Normalization::Unit),
        build_provider("enc-a", "r1", "sha-111", Normalization::None),
    ];

    for i in 0..variants.len() {
        for j in (i + 1)..variants.len() {
            assert_ne!(variants[i].fingerprint(), variants[j].fingerprint(), "pair ({i}, {j}) collided");
            let h_i = EntityLinker::new().add_provider(variants[i].clone()).config_hash();
            let h_j = EntityLinker::new().add_provider(variants[j].clone()).config_hash();
            assert_ne!(h_i, h_j, "EntityLinker::config_hash collided for pair ({i}, {j})");
        }
    }
}
