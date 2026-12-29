//! Integration and device tests for [`ConceptTagger`] over `Entities`,
//! `Keywords` (`turbo:keywords`), and noun chunks (`PhraseChunks` `NP` and
//! POS-derived `NP`), verifying `Alias`, `Dense`, and `Both` candidate paths,
//! multilingual `pref_label` selection, and `DocumentGraph` binary round-trip.

mod common;

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use common::{TempDir, doc_with_names, spans_of, token_spans};
use turbo_analysis::export::{DocumentGraph, export, import};
use turbo_analysis::{
    Document, Execution, Ix, IxRange, Key, Provenance, Span, Spans, TagSet, View, ViewBuilder, ViewId,
};
use turbo_analysis_embed::{Device, EncoderOptions, Precision};
use turbo_analysis_layers::{
    ConceptCandidatePath, ConceptInputSource, Concepts, Entities, Language, PhraseChunks, PosTags, Sentences, Strs,
    Tokens,
};
use turbo_entity_linker::{
    ConceptEncoder, ConceptInputSelection, ConceptProviderEntry, ConceptProviderOptions, ConceptTagger,
    ConceptTaggerConfig, LinkerConfig, OntologyProvider, SchemeFormat, SchemeReadOptions, read_scheme,
};
use turbo_keywords::{Keywords, YAKE, algorithm_tagset};

static RUN_SERIAL: Mutex<()> = Mutex::new(());

fn test_bundle() -> PathBuf {
    let path = match std::env::var("TURBO_TEST_BUNDLE") {
        Ok(p) if !p.trim().is_empty() => PathBuf::from(p),
        _ => Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle"),
    };
    turbo_pins::require(path)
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

fn check_execution(exec: &Execution) -> f64 {
    if let Some(req) = required_backend() {
        assert_eq!(exec.backend, req, "session must run on required backend {req}");
    }
    if exec.precision.contains("f16") { 2e-2 } else { 1e-3 }
}

const ENERGY_SCHEME_TTL: &str = r#"
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix oeo: <https://purl.org/open-energy/skos#> .

oeo:Scheme a skos:ConceptScheme ; skos:prefLabel "Open Energy Scheme"@en .

oeo:PvModule a skos:Concept ;
    skos:prefLabel "Photovoltaic module"@en ;
    skos:prefLabel "Photovoltaikmodul"@de ;
    skos:altLabel "Solar panel"@en ;
    skos:definition "Framed assembly of solar cells generating electric power."@en .

oeo:BatteryStorage a skos:Concept ;
    skos:prefLabel "Battery energy storage"@en ;
    skos:prefLabel "Batteriespeicher"@de ;
    skos:altLabel "BESS"@en ;
    skos:definition "Stationary rechargeable lithium battery bank for grid balancing."@en .

oeo:WindTurbine a skos:Concept ;
    skos:prefLabel "Wind turbine"@en ;
    skos:prefLabel "Windkraftanlage"@de ;
    skos:altLabel "WTG"@en ;
    skos:definition "Rotary aerodynamic generator extracting kinetic energy from wind."@en .
"#;

#[test]
fn links_entities_keywords_and_noun_chunks_separately_and_combined() {
    let scheme = read_scheme(ENERGY_SCHEME_TTL.as_bytes(), SchemeFormat::Turtle, &SchemeReadOptions::new()).unwrap();
    let entry = ConceptProviderEntry::alias_only(scheme, ConceptProviderOptions::default())
        .unwrap()
        .with_provider_id("provider:energy-skos")
        .unwrap();

    let text = "The Solar panel charges BESS beside each Wind turbine today.";
    let mut doc = doc_with_names(text, &[("Solar panel", "CONCEPT")]);

    let yake_tag = algorithm_tagset().tag(YAKE).unwrap();
    let mut kw = Keywords::new(ViewId::SOURCE);
    let bess_start = text.find("BESS").unwrap() as u32;
    kw.push(Span::new(bess_start, bess_start + 4), "bess", 0.92, yake_tag, 1);
    // Overlapping keyword on "Solar panel" to verify deduplication when combined with Entities.
    let sp_start = text.find("Solar panel").unwrap() as u32;
    kw.push(Span::new(sp_start, sp_start + 11), "solar panel", 0.88, yake_tag, 2);
    doc.add(&Key::<Keywords>::DEFAULT, kw, Provenance::by("test:keywords")).unwrap();

    let chunk_kinds = TagSet::new("phrase-chunks", &["NP", "VP"]);
    let np_tag = chunk_kinds.tag("NP").unwrap();
    let vp_tag = chunk_kinds.tag("VP").unwrap();
    let wt_start = text.find("Wind turbine").unwrap() as u32;
    let vp_start = text.find("charges").unwrap() as u32;
    let toks = token_spans(text);
    let tok_range = |byte_start: u32, byte_end: u32| {
        let first = toks.iter().position(|t| t.end > byte_start && t.start < byte_end).unwrap();
        let last = toks.iter().rposition(|t| t.end > byte_start && t.start < byte_end).unwrap();
        IxRange::new(first as u32, (last + 1) as u32)
    };
    let chunks = PhraseChunks {
        spans: spans_of(ViewId::SOURCE, [Span::new(vp_start, vp_start + 7), Span::new(wt_start, wt_start + 12)]),
        tokens: vec![tok_range(vp_start, vp_start + 7), tok_range(wt_start, wt_start + 12)],
        kind: vec![vp_tag, np_tag],
        kinds: chunk_kinds,
    };
    doc.add(&Key::<PhraseChunks>::DEFAULT, chunks, Provenance::by("test:phrase-chunks")).unwrap();

    // 1. Entities only.
    let ent_tagger = ConceptTagger::new(ConceptTaggerConfig {
        inputs: ConceptInputSelection::entities_only(),
        ..Default::default()
    })
    .add_entry(entry.clone());
    let ent_concepts = ent_tagger.tag(&doc, None).unwrap();
    assert_eq!(ent_concepts.spans.len(), 1);
    let row0 = ent_concepts.get(Ix::new(0));
    assert_eq!(row0.scheme_id, "https://purl.org/open-energy/skos#Scheme");
    assert_eq!(row0.concept_iri, "https://purl.org/open-energy/skos#PvModule");
    assert_eq!(row0.pref_label, "Photovoltaic module");
    assert_eq!(row0.provider_id, "provider:energy-skos");
    assert_eq!(row0.candidate_path, ConceptCandidatePath::Alias);
    assert_eq!(row0.input_source, ConceptInputSource::Entity);

    // 2. Keywords only.
    let kw_tagger = ConceptTagger::new(ConceptTaggerConfig {
        inputs: ConceptInputSelection::keywords_only(),
        ..Default::default()
    })
    .add_entry(entry.clone());
    let kw_concepts = kw_tagger.tag(&doc, None).unwrap();
    assert_eq!(kw_concepts.spans.len(), 2);
    assert_eq!(kw_concepts.get(Ix::new(0)).concept_iri, "https://purl.org/open-energy/skos#PvModule");
    assert_eq!(kw_concepts.get(Ix::new(0)).input_source, ConceptInputSource::Keyword);
    assert_eq!(kw_concepts.get(Ix::new(1)).concept_iri, "https://purl.org/open-energy/skos#BatteryStorage");
    assert_eq!(kw_concepts.get(Ix::new(1)).input_source, ConceptInputSource::Keyword);

    // 3. Noun chunks only (VP "charges" is skipped; NP "Wind turbine" is linked).
    let np_tagger = ConceptTagger::new(ConceptTaggerConfig {
        inputs: ConceptInputSelection::noun_chunks_only(),
        ..Default::default()
    })
    .add_entry(entry.clone());
    let np_concepts = np_tagger.tag(&doc, None).unwrap();
    assert_eq!(np_concepts.spans.len(), 1);
    assert_eq!(np_concepts.get(Ix::new(0)).concept_iri, "https://purl.org/open-energy/skos#WindTurbine");
    assert_eq!(np_concepts.get(Ix::new(0)).input_source, ConceptInputSource::NounChunk);

    // 4. All three combined with same-span deduplication + DocumentGraph codec round-trip.
    let all_tagger =
        ConceptTagger::new(ConceptTaggerConfig { inputs: ConceptInputSelection::all(), ..Default::default() })
            .add_entry(entry);
    all_tagger.annotate_document(&mut doc, None).unwrap();
    let combined = doc.require(&Key::<Concepts>::DEFAULT).unwrap();
    assert_eq!(combined.spans.len(), 3, "overlapping Solar panel entity+keyword collapses to one row");
    assert_eq!(combined.get(Ix::new(0)).input_source, ConceptInputSource::Entity);
    assert_eq!(combined.get(Ix::new(1)).input_source, ConceptInputSource::Keyword);
    assert_eq!(combined.get(Ix::new(2)).input_source, ConceptInputSource::NounChunk);

    let mut codecs = turbo_analysis_layers::export::codecs();
    turbo_keywords::register_codecs(&mut codecs);
    let encoded = export(&doc, &codecs).unwrap().to_bytes().unwrap();
    let graph = DocumentGraph::from_bytes(&encoded).unwrap();
    let decoded = import(&graph, &codecs).unwrap();
    let rt = decoded.require(&Key::<Concepts>::DEFAULT).unwrap();
    assert_eq!(rt.spans.len(), 3);
    for i in 0..3u32 {
        assert_eq!(rt.get(Ix::new(i)), combined.get(Ix::new(i)));
    }
}

#[test]
fn derives_noun_chunks_from_pos_tags_and_selects_language_pref_label() {
    let scheme = read_scheme(ENERGY_SCHEME_TTL.as_bytes(), SchemeFormat::Turtle, &SchemeReadOptions::new()).unwrap();
    let entry = ConceptProviderEntry::alias_only(scheme, ConceptProviderOptions::default()).unwrap();

    let text = "Solar panel operates";
    let mut doc = Document::new(text);
    let toks = token_spans(text);
    doc.add(
        &Key::<Sentences>::DEFAULT,
        Sentences { spans: spans_of(ViewId::SOURCE, [Span::new(0, text.len() as u32)]) },
        Provenance::by("test:sentences"),
    )
    .unwrap();
    doc.add(
        &Key::<Tokens>::DEFAULT,
        Tokens { spans: spans_of(ViewId::SOURCE, toks.clone()), sentence: Some(vec![Ix::new(0); toks.len()]) },
        Provenance::by("test:tokens"),
    )
    .unwrap();
    let upos = TagSet::new("upos", &["ADJ", "NOUN", "VERB"]);
    doc.add(
        &Key::<PosTags>::DEFAULT,
        PosTags {
            tags: vec![upos.tag("ADJ").unwrap(), upos.tag("NOUN").unwrap(), upos.tag("VERB").unwrap()],
            tagset: upos,
            prob: None,
        },
        Provenance::by("test:pos"),
    )
    .unwrap();
    let mut lang_codes = Strs::default();
    lang_codes.push("deu");
    doc.add(&Key::<Language>::DEFAULT, Language { code: lang_codes, score: vec![0.99] }, Provenance::by("test:lang"))
        .unwrap();

    let tagger = ConceptTagger::new(ConceptTaggerConfig {
        inputs: ConceptInputSelection::noun_chunks_only(),
        ..Default::default()
    })
    .add_entry(entry);
    let concepts = tagger.tag(&doc, None).unwrap();
    assert_eq!(concepts.spans.len(), 1);
    let row = concepts.get(Ix::new(0));
    assert_eq!(row.concept_iri, "https://purl.org/open-energy/skos#PvModule");
    assert_eq!(row.pref_label, "Photovoltaikmodul", "German prefLabel selected from turbo:language=deu");
    assert_eq!(row.input_source, ConceptInputSource::NounChunk);
}

#[test]
fn records_alias_dense_and_both_candidate_paths_on_cpu_and_device() {
    let _guard = RUN_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (dev_opts, cpu_opts) = device_and_cpu_options();
    let tmp = TempDir::new("concept-paths");
    let ttl_path = tmp.write("energy.ttl", ENERGY_SCHEME_TTL.as_bytes());
    let read_opts = SchemeReadOptions::new();

    let bundle = test_bundle();
    let mut cpu_enc = ConceptEncoder::open(&bundle, &cpu_opts).unwrap();
    let mut dev_enc = ConceptEncoder::open(&bundle, &dev_opts).unwrap();
    println!("concept_tagger execution: {:?}", dev_enc.execution());
    let tol = check_execution(dev_enc.execution());

    // 1. Both + Dense paths: min_dense_similarity = -1.0 admits top dense hits for
    //    both an exact alias ("Solar panel" -> Both) and a lexical non-match
    //    ("sunlight silicon electricity generator" -> Dense only, fuzzy_threshold = 0.95).
    let permissive_opts = ConceptProviderOptions { min_dense_similarity: -1.0, ..Default::default() };
    let cpu_prov = OntologyProvider::load_path(&ttl_path, &read_opts, &mut cpu_enc, permissive_opts.clone()).unwrap();
    let dev_prov = OntologyProvider::load_path(&ttl_path, &read_opts, &mut dev_enc, permissive_opts).unwrap();

    let text = "A Solar panel is a sunlight silicon electricity generator.";
    let mentions = [("Solar panel", "CONCEPT"), ("sunlight silicon electricity generator", "CONCEPT")];

    let cfg = ConceptTaggerConfig {
        inputs: ConceptInputSelection::entities_only(),
        linker: LinkerConfig { nil_threshold: 0.15, fuzzy_threshold: 0.95, ..Default::default() },
        ..Default::default()
    };
    let cpu_tagger = ConceptTagger::new(cfg.clone()).add_provider(cpu_prov);
    let dev_tagger = ConceptTagger::new(cfg.clone()).add_provider(dev_prov);

    let doc = doc_with_names(text, &mentions);
    let cpu_concepts = cpu_tagger.tag(&doc, Some(&mut cpu_enc)).unwrap();
    let mut dev_doc = doc_with_names(text, &mentions);
    dev_tagger.annotate_document(&mut dev_doc, Some(&mut dev_enc)).unwrap();
    let dev_concepts = dev_doc.require(&Key::<Concepts>::DEFAULT).unwrap();
    let prov = dev_doc.provenance(Key::<Concepts>::DEFAULT.id()).unwrap();
    let _ = check_execution(prov.execution.as_ref().expect("device execution recorded on Concepts provenance"));

    assert_eq!(cpu_concepts.spans.len(), 2);
    assert_eq!(dev_concepts.spans.len(), 2);
    assert_eq!(dev_concepts.get(Ix::new(0)).concept_iri, "https://purl.org/open-energy/skos#PvModule");
    assert_eq!(dev_concepts.get(Ix::new(0)).candidate_path, ConceptCandidatePath::Both);
    assert_eq!(dev_concepts.get(Ix::new(1)).candidate_path, ConceptCandidatePath::Dense);
    for i in 0..2u32 {
        let c = cpu_concepts.get(Ix::new(i));
        let d = dev_concepts.get(Ix::new(i));
        assert_eq!(c.concept_iri, d.concept_iri);
        assert_eq!(c.candidate_path, d.candidate_path);
        assert!((c.score - d.score).abs() <= tol, "row {i} CPU score {} vs device {}", c.score, d.score);
    }

    // 2. Alias-only path on a dense provider when dense admission threshold exceeds cosine score.
    let strict_dense_opts = ConceptProviderOptions { min_dense_similarity: 1.0, ..Default::default() };
    let strict_prov = OntologyProvider::load_path(&ttl_path, &read_opts, &mut dev_enc, strict_dense_opts).unwrap();
    let strict_tagger = ConceptTagger::new(cfg).add_provider(strict_prov);
    let strict_concepts = strict_tagger.tag(&doc, Some(&mut dev_enc)).unwrap();
    assert_eq!(strict_concepts.spans.len(), 1);
    assert_eq!(strict_concepts.get(Ix::new(0)).concept_iri, "https://purl.org/open-energy/skos#PvModule");
    assert_eq!(strict_concepts.get(Ix::new(0)).candidate_path, ConceptCandidatePath::Alias);
}

#[test]
fn projects_discontinuous_child_view_occurrences_and_matches_native_view_text() {
    let scheme = read_scheme(ENERGY_SCHEME_TTL.as_bytes(), SchemeFormat::Turtle, &SchemeReadOptions::new()).unwrap();
    let entry = ConceptProviderEntry::alias_only(scheme, ConceptProviderOptions::default())
        .unwrap()
        .with_provider_id("provider:energy-skos")
        .unwrap();

    // Source text has no space ("Solarpanel"), while derived child view "expanded"
    // inserts " --- " ("Solar --- panel") so native fragments [0..5, 10..15] join to "Solar panel".
    let mut doc = Document::new("Solarpanel");
    let mut vb = ViewBuilder::new("Solarpanel");
    vb.keep(5);
    vb.replace(5, " --- ");
    let (child_text, alignment) = vb.finish();
    assert_eq!(child_text, "Solar --- panel");

    let src_view = doc.get::<View>().unwrap().clone();
    let child_key = Key::<View>::named("expanded");
    doc.add(&child_key, View::derived(&src_view, child_text, alignment), Provenance::by("test:expanded")).unwrap();
    let child_view = doc.get_key(&child_key).unwrap().id();

    // Child-view tokens for valid Entities token ranges.
    let mut tok_spans = Spans::<Tokens>::new(child_view);
    tok_spans.push(Span::new(0, 5));
    tok_spans.push(Span::new(6, 9));
    tok_spans.push(Span::new(10, 15));
    doc.add(&Key::<Tokens>::DEFAULT, Tokens { spans: tok_spans, sentence: None }, Provenance::by("test:tokens"))
        .unwrap();

    let mut ent_spans = Spans::<Entities>::new(child_view);
    // Entity 0: discontinuous fragments straddling the insertion -> coalesce to 0..10 on ViewId::SOURCE.
    ent_spans.try_push_fragments(&[Span::new(0, 5), Span::new(10, 15)]).unwrap();
    // Entity 1: discontinuous fragments wholly inside the child-only insertion -> collapse to empty and are skipped.
    ent_spans.try_push_fragments(&[Span::new(6, 7), Span::new(8, 9)]).unwrap();
    let kinds = TagSet::new("ner", &["CONCEPT"]);
    let ctag = kinds.tag("CONCEPT").unwrap();
    doc.add(
        &Key::<Entities>::DEFAULT,
        Entities {
            spans: ent_spans,
            tokens: vec![IxRange::new(0, 3), IxRange::new(1, 2)],
            kind: vec![ctag, ctag],
            kinds,
            score: vec![0.95, 0.90],
        },
        Provenance::by("test:entities"),
    )
    .unwrap();

    let mut chunk_spans = Spans::<PhraseChunks>::new(child_view);
    chunk_spans.try_push_fragments(&[Span::new(0, 5), Span::new(10, 15)]).unwrap();
    let chunk_kinds = TagSet::new("phrase-chunks", &["NP"]);
    let np_tag = chunk_kinds.tag("NP").unwrap();
    doc.add(
        &Key::<PhraseChunks>::DEFAULT,
        PhraseChunks { spans: chunk_spans, tokens: vec![IxRange::new(0, 3)], kind: vec![np_tag], kinds: chunk_kinds },
        Provenance::by("test:phrase-chunks"),
    )
    .unwrap();

    for (inputs, expected_src) in [
        (ConceptInputSelection::entities_only(), ConceptInputSource::Entity),
        (ConceptInputSelection::noun_chunks_only(), ConceptInputSource::NounChunk),
    ] {
        let tagger = ConceptTagger::new(ConceptTaggerConfig { inputs, ..Default::default() }).add_entry(entry.clone());
        let concepts = tagger.tag(&doc, None).unwrap();
        assert_eq!(concepts.spans.view(), ViewId::SOURCE);
        assert_eq!(concepts.spans.len(), 1);
        let row = concepts.get(Ix::new(0));
        assert_eq!(row.span, Span::new(0, 10));
        assert_eq!(concepts.spans.fragments(Ix::new(0)).collect::<Vec<_>>(), vec![Span::new(0, 10)]);
        assert_eq!(row.concept_iri, "https://purl.org/open-energy/skos#PvModule");
        assert_eq!(row.pref_label, "Photovoltaic module");
        assert_eq!(row.input_source, expected_src);
    }
}

#[test]
fn links_concepts_from_multiple_schemes_sharing_provider_id() {
    const GRID_SCHEME_TTL: &str = r#"
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix grid: <https://vocab.example.org/grid#> .

grid:Scheme a skos:ConceptScheme ; skos:prefLabel "Grid Operations Scheme"@en .

grid:Microgrid a skos:Concept ;
    skos:prefLabel "Islanded microgrid"@en ;
    skos:altLabel "Microgrid"@en ;
    skos:definition "Localized electrical distribution network capable of islanded operation."@en .
"#;

    let energy = read_scheme(ENERGY_SCHEME_TTL.as_bytes(), SchemeFormat::Turtle, &SchemeReadOptions::new()).unwrap();
    let grid = read_scheme(GRID_SCHEME_TTL.as_bytes(), SchemeFormat::Turtle, &SchemeReadOptions::new()).unwrap();

    let energy_entry = ConceptProviderEntry::alias_only(energy, ConceptProviderOptions::default())
        .unwrap()
        .with_provider_id("corporate-skos")
        .unwrap();
    let grid_entry = ConceptProviderEntry::alias_only(grid, ConceptProviderOptions::default())
        .unwrap()
        .with_provider_id("corporate-skos")
        .unwrap();

    let tagger = ConceptTagger::new(ConceptTaggerConfig {
        inputs: ConceptInputSelection::entities_only(),
        ..Default::default()
    })
    .add_entry(energy_entry)
    .add_entry(grid_entry);

    let doc =
        doc_with_names("The Solar panel feeds the Microgrid.", &[("Solar panel", "CONCEPT"), ("Microgrid", "CONCEPT")]);
    let concepts = tagger.tag(&doc, None).unwrap();
    assert_eq!(concepts.spans.len(), 2, "both schemes sharing provider_id must link their matched concepts");

    let r0 = concepts.get(Ix::new(0));
    assert_eq!(r0.scheme_id, "https://purl.org/open-energy/skos#Scheme");
    assert_eq!(r0.concept_iri, "https://purl.org/open-energy/skos#PvModule");
    assert_eq!(r0.provider_id, "corporate-skos");

    let r1 = concepts.get(Ix::new(1));
    assert_eq!(r1.scheme_id, "https://vocab.example.org/grid#Scheme");
    assert_eq!(r1.concept_iri, "https://vocab.example.org/grid#Microgrid");
    assert_eq!(r1.provider_id, "corporate-skos");
}

/// The place-name step reports the names it doubts with a low score. They
/// are no terms, and the same scores from another step are terms all.
#[test]
fn a_name_the_place_name_step_doubts_is_no_concept() {
    let scheme = read_scheme(ENERGY_SCHEME_TTL.as_bytes(), SchemeFormat::Turtle, &SchemeReadOptions::new()).unwrap();
    let entry = ConceptProviderEntry::alias_only(scheme, ConceptProviderOptions::default()).unwrap();
    let tagger = ConceptTagger::new(ConceptTaggerConfig::default()).add_entry(entry);
    let text = "The Solar panel charges BESS beside each Wind turbine today.";
    for (step, linked) in [("turbo-geo:names", 2), ("test:names", 3)] {
        let names =
            doc_with_names(text, &[("Solar panel", "CONCEPT"), ("BESS", "CONCEPT"), ("Wind turbine", "CONCEPT")]);
        let (e, t) = (names.get::<Entities>().unwrap(), names.get::<Tokens>().unwrap());
        // The last score is a layer's without scores.
        let entities = Entities {
            spans: e.spans.clone(),
            tokens: e.tokens.clone(),
            kind: e.kind.clone(),
            kinds: e.kinds.clone(),
            score: vec![0.22, 0.80, 0.0],
        };
        let mut doc = Document::new(text);
        let tokens = Tokens { spans: t.spans.clone(), sentence: None };
        doc.add(&Key::DEFAULT, tokens, Provenance::by("test:tokens")).unwrap();
        doc.add(&Key::DEFAULT, entities, Provenance::by(step)).unwrap();
        let concepts = tagger.tag(&doc, None).unwrap();
        assert_eq!(concepts.spans.len(), linked, "{step}");
    }
}
