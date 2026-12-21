//! Device execution, CPU/CUDA parity, single-pass batched load, multi-format
//! equivalence, and zero-device-copy linking tests for `OntologyProvider`,
//! `ConceptEncoder`, and `EntityVectors`.

mod common;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

static RUN_SERIAL: Mutex<()> = Mutex::new(());

use common::{TempDir, doc_with_names};
use turbo::manifest::PromptRole;
use turbo_analysis::{Analyzer, Document, Execution, Ix, IxRange, Key, Span, Spans, TagSet, View, ViewId};
use turbo_analysis_embed::{
    Device, EncoderOptions, EntityVectors, Precision, SubwordAnnotator, VectorAnnotator, VectorOptions, forwarded_rows,
};
use turbo_analysis_layers::{Entities, Sentences, Tokens, Vectors};
use turbo_entity_linker::{
    ConceptEncoder, ConceptProviderOptions, EntityLinker, KbProvider, LinkedEntities, OntologyProvider, SchemeError,
    SchemeReadOptions,
};

fn tiny_bert_bundle() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle")
}

fn tiny_nomic_bundle() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-nomic-bundle")
}

fn required_backend() -> Option<&'static str> {
    let set = |v: &str| std::env::var(v).is_ok_and(|s| !s.is_empty() && s != "0");
    [
        ("TURBO_TEST_REQUIRE_CUDA", "cuda"),
        ("TURBO_TEST_REQUIRE_LEVELZERO", "levelzero"),
        ("TURBO_TEST_REQUIRE_METAL", "metal"),
    ]
    .into_iter()
    .find(|(v, _)| set(v))
    .map(|(_, b)| b)
}

fn device_and_cpu_options() -> (EncoderOptions, EncoderOptions) {
    let device = match std::env::var("TURBO_TEST_DEVICE").as_deref() {
        Err(_) | Ok("cpu") => Device::Cpu,
        Ok(d) => match d.parse::<u32>() {
            Ok(idx) => Device::Index(idx),
            Err(_) => Device::Backend(d.to_owned()),
        },
    };
    let precision = match std::env::var("TURBO_TEST_PRECISION").as_deref() {
        Err(_) | Ok("model") => Precision::Model,
        Ok("fastest") => Precision::Fastest,
        Ok("exact") => Precision::Exact,
        Ok(p) => panic!("TURBO_TEST_PRECISION={p}: expected model, fastest or exact"),
    };
    if let Some(req) = required_backend() {
        assert!(!matches!(device, Device::Cpu), "{req} is required but TURBO_TEST_DEVICE names no accelerator");
    }
    let cpu = EncoderOptions { device: Device::Cpu, precision, ..EncoderOptions::default() };
    (EncoderOptions { device, ..cpu.clone() }, cpu)
}

fn check_execution_bound(exec: &Execution) -> f32 {
    if let Some(req) = required_backend() {
        assert_eq!(exec.backend, req, "session must run on required backend {req}");
    }
    if exec.precision.contains("f16") { 1e-2 } else { 1e-4 }
}

const SIXTEEN_CONCEPT_TTL: &str = r#"
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix sosa: <http://www.w3.org/ns/sosa/> .
@prefix oeo: <https://purl.org/open-energy/skos#> .

oeo:Scheme a skos:ConceptScheme ; skos:prefLabel "Grid Telemetry Scheme"@en .

oeo:SolarSystem a skos:Concept ; skos:prefLabel "Solar power system"@en ;
    skos:definition "Photovoltaic solar electricity generation plant."@en .
oeo:PvCell a skos:Concept ; skos:prefLabel "Photovoltaic cell"@en ; skos:altLabel "Solar cell"@en ;
    skos:broader oeo:SolarSystem ; skos:definition "Semiconductor diode converting sunlight into direct current."@en .
oeo:PvModule a skos:Concept ; skos:prefLabel "Photovoltaic module"@en ; skos:altLabel "Solar panel"@en ;
    skos:broader oeo:SolarSystem ; skos:related oeo:PvCell ;
    skos:definition "Framed assembly of solar cells generating electric power."@en .
oeo:Inverter a skos:Concept ; skos:prefLabel "Solar inverter"@en ; skos:hiddenLabel "PV-INV"@en ;
    skos:broader oeo:SolarSystem ; skos:definition "Power converter turning DC solar output into AC grid power."@en .
oeo:BatteryStorage a skos:Concept ; skos:prefLabel "Battery energy storage"@en ; skos:altLabel "BESS"@en ;
    skos:definition "Stationary rechargeable lithium battery bank for grid balancing."@en .
oeo:Bms a skos:Concept ; skos:prefLabel "Battery management system"@en ; skos:altLabel "BMS"@en ;
    skos:broader oeo:BatteryStorage ; skos:definition "Electronic controller monitoring battery cell voltage and temperature."@en .
oeo:WindTurbine a skos:Concept ; skos:prefLabel "Wind turbine"@en ; skos:altLabel "WTG"@en ;
    skos:definition "Rotary aerodynamic generator extracting kinetic energy from wind."@en .
oeo:Grid a skos:Concept ; skos:prefLabel "Electrical grid"@en ; skos:altLabel "Power grid"@en ;
    skos:definition "High voltage power transmission and distribution network."@en .
oeo:Transformer a skos:Concept ; skos:prefLabel "Power transformer"@en ;
    skos:broader oeo:Grid ; skos:definition "Electromagnetic voltage transformation apparatus in substations."@en .
oeo:Breaker a skos:Concept ; skos:prefLabel "Circuit breaker"@en ;
    skos:broader oeo:Grid ; skos:definition "Protective fault current interrupter in high voltage switchgear."@en .
sosa:Sensor a skos:Concept ; skos:prefLabel "Sensor"@en ; skos:altLabel "Transducer"@en ;
    skos:definition "Instrument measuring physical properties to produce observations."@en .
sosa:Observation a skos:Concept ; skos:prefLabel "Observation"@en ;
    skos:related sosa:Sensor ; skos:definition "Measured value of an observable property at an instant."@en .
sosa:Actuator a skos:Concept ; skos:prefLabel "Actuator"@en ;
    skos:definition "Motorized mechanism modifying physical plant state."@en .
sosa:Platform a skos:Concept ; skos:prefLabel "Sensor platform"@en ;
    skos:related sosa:Sensor ; skos:definition "Weather mast or structure hosting mounted sensors."@en .
oeo:Scada a skos:Concept ; skos:prefLabel "SCADA system"@en ; skos:altLabel "SCADA"@en ;
    skos:related sosa:Sensor ; skos:definition "Supervisory control and real time telemetry acquisition software."@en .
oeo:Tls a skos:Concept ; skos:prefLabel "Transport Layer Security"@en ; skos:altLabel "TLS"@en ;
    skos:definition "Cryptographic transport handshake encrypting telemetry streams."@en .
"#;

#[test]
fn batched_device_load_matches_cpu_across_batch_sizes() {
    let _guard = RUN_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (dev_opts, cpu_opts) = device_and_cpu_options();
    let tmp = TempDir::new("device-load");
    let ttl_path = tmp.write("grid.ttl", SIXTEEN_CONCEPT_TTL.as_bytes());
    let read_opts = SchemeReadOptions::new().with_languages(["en"]);
    let prov_opts = ConceptProviderOptions::default();

    // tiny-bert-bundle (max_batch = 64, L2 normalized): all 16 concepts run in 1 batched pass
    let mut cpu_enc = ConceptEncoder::open(&tiny_bert_bundle(), &cpu_opts).unwrap();
    let cpu_provider = OntologyProvider::load_path(&ttl_path, &read_opts, &mut cpu_enc, prov_opts.clone()).unwrap();

    let mut dev_enc = ConceptEncoder::open(&tiny_bert_bundle(), &dev_opts).unwrap();
    let bound = check_execution_bound(dev_enc.execution());
    let dev_provider = OntologyProvider::load_path(&ttl_path, &read_opts, &mut dev_enc, prov_opts.clone()).unwrap();
    assert_eq!(dev_enc.batches_forwarded(), 1, "16 concepts fit in 1 batched pass at max_batch=64");
    assert_eq!(dev_enc.rows_forwarded(), 16, "all 16 concepts must be embedded once at load");

    assert_eq!(dev_provider.vector_index().len(), 16);
    for row in 0..16u32 {
        let cv = cpu_provider.vector_index().row(row);
        let dv = dev_provider.vector_index().row(row);
        for (a, b) in cv.iter().zip(dv) {
            assert!((a - b).abs() <= bound, "concept row {row} diff {} exceeds {bound}", (a - b).abs());
        }
    }

    // tiny-nomic-bundle (max_batch = 8, Normalization::None): 16 concepts chunk cleanly into 2 batches
    let mut nomic_enc = ConceptEncoder::open(&tiny_nomic_bundle(), &dev_opts).unwrap();
    assert_eq!(nomic_enc.max_batch(), 8);
    let nomic_provider = OntologyProvider::load_path(&ttl_path, &read_opts, &mut nomic_enc, prov_opts).unwrap();
    assert_eq!(nomic_enc.batches_forwarded(), 2, "16 concepts run in 2 full batches at max_batch=8");
    assert_eq!(nomic_enc.rows_forwarded(), 16);
    assert_eq!(nomic_provider.vector_index().len(), 16);
}

fn build_entity_linking_pipeline(enc_opts: &EncoderOptions, provider: OntologyProvider) -> Analyzer {
    let vec_ann = Arc::new(
        VectorAnnotator::open(
            &tiny_bert_bundle(),
            &VectorOptions { encoder: enc_opts.clone(), prompt: PromptRole::Document, ..Default::default() },
        )
        .unwrap(),
    );
    let linker = EntityLinker::new().with_vector_normalization(provider.space().normalization).add_provider(provider);
    Analyzer::builder()
        .given(Key::<Sentences>::DEFAULT)
        .given(Key::<Tokens>::DEFAULT)
        .given(Key::<Entities>::DEFAULT)
        .add(SubwordAnnotator::open(&tiny_bert_bundle()).unwrap())
        .add(EntityVectors(vec_ann))
        .add(linker)
        .build()
        .unwrap()
}

#[test]
fn entity_vectors_pipeline_and_zero_device_copy_linking() {
    let _guard = RUN_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (dev_opts, cpu_opts) = device_and_cpu_options();
    let tmp = TempDir::new("device-link");
    let ttl_path = tmp.write("grid.ttl", SIXTEEN_CONCEPT_TTL.as_bytes());
    let read_opts = SchemeReadOptions::new().with_languages(["en"]);
    let prov_opts = ConceptProviderOptions::default();

    let mut cpu_enc = ConceptEncoder::open(&tiny_bert_bundle(), &cpu_opts).unwrap();
    let cpu_provider = OntologyProvider::load_path(&ttl_path, &read_opts, &mut cpu_enc, prov_opts.clone()).unwrap();
    let mut dev_enc = ConceptEncoder::open(&tiny_bert_bundle(), &dev_opts).unwrap();
    let bound = check_execution_bound(dev_enc.execution());
    let dev_provider = OntologyProvider::load_path(&ttl_path, &read_opts, &mut dev_enc, prov_opts).unwrap();

    let text = "The Solar panel feeds the PV-INV while BESS and SCADA monitor the Sensor over TLS.";
    let mentions = [
        ("Solar panel", "CONCEPT"),
        ("PV-INV", "CONCEPT"),
        ("BESS", "CONCEPT"),
        ("SCADA", "CONCEPT"),
        ("Sensor", "CONCEPT"),
        ("TLS", "CONCEPT"),
    ];

    let cpu_pipe = build_entity_linking_pipeline(&cpu_opts, cpu_provider);
    let dev_pipe = build_entity_linking_pipeline(&dev_opts, dev_provider.clone());

    let mut cpu_docs = [doc_with_names(text, &mentions)];
    cpu_pipe.run(&mut cpu_docs).remove(0).unwrap();
    let mut dev_docs = [doc_with_names(text, &mentions)];
    dev_pipe.run(&mut dev_docs).remove(0).unwrap();

    let cpu_vecs = cpu_docs[0].require(&Key::<Vectors<Entities>>::DEFAULT).unwrap();
    let dev_vecs = dev_docs[0].require(&Key::<Vectors<Entities>>::DEFAULT).unwrap();
    let dev_exec = dev_docs[0].provenance(Key::<Vectors<Entities>>::DEFAULT.id()).unwrap().execution.as_ref().unwrap();
    let _ = check_execution_bound(dev_exec);
    for (a, b) in cpu_vecs.data.iter().zip(&dev_vecs.data) {
        assert!((a - b).abs() <= bound, "entity vector diff {} exceeds {bound}", (a - b).abs());
    }

    let expected_iris = [
        "https://purl.org/open-energy/skos#PvModule",
        "https://purl.org/open-energy/skos#Inverter",
        "https://purl.org/open-energy/skos#BatteryStorage",
        "https://purl.org/open-energy/skos#Scada",
        "http://www.w3.org/ns/sosa/Sensor",
        "https://purl.org/open-energy/skos#Tls",
    ];
    let cpu_linked = cpu_docs[0].require(&Key::<LinkedEntities>::DEFAULT).unwrap();
    let dev_linked = dev_docs[0].require(&Key::<LinkedEntities>::DEFAULT).unwrap();
    for (i, want_iri) in expected_iris.iter().enumerate() {
        let c_view = cpu_linked.get(Ix::new(i as u32));
        let d_view = dev_linked.get(Ix::new(i as u32));
        assert_eq!(c_view.kb_id, Some(*want_iri));
        assert_eq!(d_view.kb_id, Some(*want_iri));
        assert_eq!(d_view.provider_id, "https://purl.org/open-energy/skos#Scheme");
        assert!((c_view.score - d_view.score).abs() <= f64::from(bound));
    }

    let prepared_doc: &Document = &dev_docs[0];
    let standalone_linker =
        EntityLinker::new().with_vector_normalization(dev_provider.space().normalization).add_provider(dev_provider);
    let before_link = forwarded_rows();
    let linked_direct = standalone_linker.link(prepared_doc).unwrap();
    let after_link = forwarded_rows();
    assert_eq!(after_link, before_link, "no encoder runs or device copies occur during linking");
    assert_eq!(linked_direct.kb_id, dev_linked.kb_id);
}

#[test]
fn equivalent_skos_owl_and_ossie_schemes_produce_identical_concept_links() {
    let _guard = RUN_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (dev_opts, _) = device_and_cpu_options();
    let tmp = TempDir::new("three-formats");

    let skos_ttl = r#"
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix ex: <https://vocab.example.org/net#> .
ex:Scheme a skos:ConceptScheme .
ex:Protocol a skos:Concept ; skos:prefLabel "Network protocol"@en ;
    skos:definition "Formal rules governing packet exchange."@en .
ex:Quic a skos:Concept ; skos:prefLabel "QUIC transport"@en ; skos:altLabel "QUIC"@en ;
    skos:broader ex:Protocol ; skos:definition "Multiplexed UDP transport protocol with TLS encryption."@en .
"#;

    let owl_xml = r#"<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
                              xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
                              xmlns:owl="http://www.w3.org/2002/07/owl#"
                              xmlns:skos="http://www.w3.org/2004/02/skos/core#">
      <owl:Ontology rdf:about="https://vocab.example.org/net#Scheme"/>
      <owl:Class rdf:about="https://vocab.example.org/net#Protocol">
        <rdfs:label xml:lang="en">Network protocol</rdfs:label>
        <rdfs:comment xml:lang="en">Formal rules governing packet exchange.</rdfs:comment>
      </owl:Class>
      <owl:Class rdf:about="https://vocab.example.org/net#Quic">
        <rdfs:label xml:lang="en">QUIC transport</rdfs:label>
        <skos:altLabel xml:lang="en">QUIC</skos:altLabel>
        <skos:definition xml:lang="en">Multiplexed UDP transport protocol with TLS encryption.</skos:definition>
        <rdfs:subClassOf rdf:resource="https://vocab.example.org/net#Protocol"/>
      </owl:Class>
    </rdf:RDF>"#;

    let ossie_yaml = r#"
name: NetOntology
iri: https://vocab.example.org/net#Scheme
language: en
prefixes:
  ex: https://vocab.example.org/net#
ontology:
  - name: Network protocol
    iri: ex:Protocol
    description: Formal rules governing packet exchange.
  - name: QUIC transport
    iri: ex:Quic
    aliases: [QUIC]
    extends: [Network protocol]
    description: Multiplexed UDP transport protocol with TLS encryption.
"#;

    let paths = [
        tmp.write("net.ttl", skos_ttl.as_bytes()),
        tmp.write("net.owl", owl_xml.as_bytes()),
        tmp.write("net.yaml", ossie_yaml.as_bytes()),
    ];

    let mut enc = ConceptEncoder::open(&tiny_bert_bundle(), &dev_opts).unwrap();
    let read_opts = SchemeReadOptions::new().with_languages(["en"]);

    for path in &paths {
        let provider =
            OntologyProvider::load_path(path, &read_opts, &mut enc, ConceptProviderOptions::default()).unwrap();
        assert_eq!(provider.provider_id(), "https://vocab.example.org/net#Scheme");
        let mut doc = doc_with_names(
            "Clients negotiated QUIC over the Network protocol.",
            &[("QUIC", "CONCEPT"), ("Network protocol", "CONCEPT")],
        );
        let view = doc.require(&Key::<View>::DEFAULT).unwrap().clone();
        let vecs = {
            let ents = doc.require(&Key::<Entities>::DEFAULT).unwrap();
            enc.embed_mentions(&view, ents, PromptRole::Query).unwrap()
        };
        doc.add(&Key::<Vectors<Entities>>::DEFAULT, vecs, turbo_analysis::Provenance::by("test:vecs")).unwrap();

        let linker =
            EntityLinker::new().with_vector_normalization(provider.space().normalization).add_provider(provider);
        let linked = linker.link(&doc).unwrap();
        assert_eq!(linked.get(Ix::new(0)).kb_id, Some("https://vocab.example.org/net#Quic"));
        assert_eq!(linked.get(Ix::new(1)).kb_id, Some("https://vocab.example.org/net#Protocol"));
        assert!(linked.get(Ix::new(0)).candidates[0].coherence_score > 0.50);
    }
}

#[test]
fn concept_encoder_refuses_discontinuous_and_malformed_entity_mentions() {
    let _guard = RUN_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (dev_opts, _) = device_and_cpu_options();
    // Use tiny-nomic-bundle (max_batch = 8) so a discontinuous entity in batch 2
    // also proves validation runs before any batch is forwarded on the device.
    let mut enc = ConceptEncoder::open(&tiny_nomic_bundle(), &dev_opts).unwrap();
    let _ = check_execution_bound(enc.execution());
    assert_eq!(enc.max_batch(), 8);

    let text = "Zoë saw the Solar unrelated words panel work.";
    let doc = Document::new(text);
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let kinds = TagSet::new("ner", &["CONCEPT"]);
    let tag = kinds.tag("CONCEPT").unwrap();
    let build_ents = |spans: Spans<Entities>, score: f64| {
        let n = spans.len();
        Entities {
            spans,
            tokens: vec![IxRange::<Tokens>::new(0, 1); n],
            kind: vec![tag; n],
            kinds: Arc::clone(&kinds),
            score: vec![score; n],
        }
    };

    // 1. Discontinuous entity in batch 1 and in batch 2 (index 9, past max_batch=8)
    let mut disc_first = Spans::<Entities>::new(ViewId::SOURCE);
    disc_first.try_push_fragments(&[Span::new(13, 18), Span::new(35, 40)]).unwrap();
    let mut disc_second_batch = Spans::<Entities>::new(ViewId::SOURCE);
    for _ in 0..9 {
        disc_second_batch.push(Span::new(13, 18));
    }
    disc_second_batch.try_push_fragments(&[Span::new(13, 18), Span::new(35, 40)]).unwrap();

    for ents in [build_ents(disc_first, 1.0), build_ents(disc_second_batch, 1.0)] {
        let err = enc
            .embed_mentions(view, &ents, PromptRole::Query)
            .err()
            .expect("discontinuous entity mentions must be refused instead of embedding gap text");
        match err {
            SchemeError::EncodeError { detail } => {
                assert!(detail.contains("discontinuous"), "expected discontinuous mention error, got: {detail}");
            }
            other => panic!("expected SchemeError::EncodeError, got {other:?}"),
        }
        assert_eq!(enc.batches_forwarded(), 0, "no device forward pass may run when validation fails");
    }

    // 2. Out-of-bounds, mid-UTF-8 codepoint, inverted, NaN-scored, and wrong-view Entities
    let mut oob = Spans::<Entities>::new(ViewId::SOURCE);
    oob.push(Span::new(13, 999));
    let mut mid_utf8 = Spans::<Entities>::new(ViewId::SOURCE);
    mid_utf8.push(Span::new(0, 3)); // 'ë' occupies bytes 2..4 in "Zoë"
    let mut inverted = Spans::<Entities>::new(ViewId::SOURCE);
    inverted.push(Span { start: 18, end: 13 });
    let mut ok_span = Spans::<Entities>::new(ViewId::SOURCE);
    ok_span.push(Span::new(13, 18));
    let mut wrong_view = Spans::<Entities>::new(ViewId(9));
    wrong_view.push(Span::new(13, 18));

    for (label, ents) in [
        ("out-of-bounds span", build_ents(oob, 1.0)),
        ("mid-UTF-8 span", build_ents(mid_utf8, 1.0)),
        ("inverted span", build_ents(inverted, 1.0)),
        ("NaN score", build_ents(ok_span, f64::NAN)),
        ("wrong view", build_ents(wrong_view, 1.0)),
    ] {
        let err = enc.embed_mentions(view, &ents, PromptRole::Query).err().expect(label);
        assert!(matches!(err, SchemeError::EncodeError { .. }), "{label}: {err:?}");
        assert_eq!(enc.batches_forwarded(), 0, "{label}: no device batch should run");
    }
}
