use std::sync::Arc;
use std::time::Instant;

use turbo_analysis_layers::{Currency, DAY_SECONDS, Date, DateTime, Origin, TimeGrain};
use turbo_chunker::terms::{Bm25, LocalCollection, TermCounter, TermForm, TermStats, Vocabulary};
use turbo_geo::InMemoryGazetteer;
use turbo_glossary::{Case, Glossary};
use turbo_namefind::{Dictionary, DictionaryNameFinder};
use turbo_query::{FilterKind, QueryAnalysis, QueryAnalysisProfile, QueryProfileBuilder};
use turbo_unicode::Script;

fn assert_span_and_evidence_invariants(query: &str, analysis: &QueryAnalysis) {
    assert_eq!(analysis.query, query);
    for term in &analysis.terms {
        assert_eq!(&query[term.span.range()], term.surface, "token span surface mismatch");
    }
    for span in &analysis.free_text_spans {
        assert!(!query[span.range()].is_empty());
    }
    for filter in &analysis.filters {
        assert_eq!(&query[filter.span.range()], filter.surface, "filter surface must match exact query byte slice");
        assert!(!filter.evidence.layer_id.is_empty(), "filter must name its layer_id");
        assert!(!filter.evidence.annotator.is_empty(), "filter must name its annotator");
    }
    if let Some(ref lang) = analysis.language {
        assert!(!lang.best_code.is_empty());
        assert_eq!(lang.evidence.layer_id, "turbo:language");
        assert!(!lang.evidence.annotator.is_empty());
        for s in &lang.spans {
            assert_eq!(&query[s.span.range()], s.surface, "language span must match exact query byte slice");
            assert_eq!(s.evidence.layer_id, "turbo:language-spans");
            assert!(!s.evidence.annotator.is_empty());
        }
    }
}

#[test]
fn extracts_relative_and_absolute_temporal_filters_with_ranges() {
    let ref_date = Date::new(2026, 7, 14).unwrap();
    let profile = QueryAnalysisProfile::with_reference_date(ref_date);

    // 1. Relative date: "tomorrow" -> 2026-07-15 [start, end)
    let q1 = "cheap flights tomorrow";
    let a1 = profile.analyze(q1).unwrap();
    assert_span_and_evidence_invariants(q1, &a1);
    let temp1: Vec<_> = a1.temporal_filters().collect();
    assert_eq!(temp1.len(), 1);
    assert_eq!(temp1[0].0.surface, "tomorrow");
    let expected_tomorrow_start = DateTime::midnight(Date::new(2026, 7, 15).unwrap()).local_seconds();
    assert_eq!(temp1[0].1.start_epoch_seconds, Some(expected_tomorrow_start));
    assert_eq!(temp1[0].1.end_epoch_seconds, Some(expected_tomorrow_start + DAY_SECONDS));
    assert_eq!(temp1[0].1.grain, TimeGrain::Day);
    assert_eq!(temp1[0].1.origin, Origin::Relative);

    // 2. Relative week offset: "3 weeks ago" -> ISO week 2026-W26 [2026-06-22, 2026-06-29)
    let q2 = "logs from 3 weeks ago";
    let a2 = profile.analyze(q2).unwrap();
    assert_span_and_evidence_invariants(q2, &a2);
    let temp2: Vec<_> = a2.temporal_filters().collect();
    assert_eq!(temp2.len(), 1);
    assert_eq!(temp2[0].0.surface, "3 weeks ago");
    let expected_3w_start = DateTime::midnight(Date::new(2026, 6, 22).unwrap()).local_seconds();
    assert_eq!(temp2[0].1.start_epoch_seconds, Some(expected_3w_start));
    assert_eq!(temp2[0].1.end_epoch_seconds, Some(expected_3w_start + 7 * DAY_SECONDS));
    assert_eq!(temp2[0].1.grain, TimeGrain::Week);
    assert_eq!(temp2[0].1.origin, Origin::Relative);

    // 3. Calendar quarter: "Q3 2024" -> [2024-07-01, 2024-10-01)
    let q3 = "earnings report Q3 2024";
    let a3 = profile.analyze(q3).unwrap();
    assert_span_and_evidence_invariants(q3, &a3);
    let temp3: Vec<_> = a3.temporal_filters().collect();
    assert_eq!(temp3.len(), 1);
    assert_eq!(temp3[0].0.surface, "Q3 2024");
    assert_eq!(temp3[0].0.evidence.layer_id, "turbo:temporal");
    let q3_start = DateTime::midnight(Date::new(2024, 7, 1).unwrap()).local_seconds();
    let q3_end = DateTime::midnight(Date::new(2024, 10, 1).unwrap()).local_seconds();
    assert_eq!(temp3[0].1.start_epoch_seconds, Some(q3_start));
    assert_eq!(temp3[0].1.end_epoch_seconds, Some(q3_end));
    assert_eq!(temp3[0].1.grain, TimeGrain::Quarter);
    assert_eq!(temp3[0].1.origin, Origin::Absolute);

    // 4. Grammar date range: "from May to Oct 2020"
    let q4 = "incidents from May to Oct 2020";
    let a4 = profile.analyze(q4).unwrap();
    assert_span_and_evidence_invariants(q4, &a4);
    let temp4: Vec<_> = a4.temporal_filters().collect();
    assert_eq!(temp4.len(), 1);
    assert_eq!(temp4[0].0.surface, "from May to Oct 2020");
    assert_eq!(temp4[0].0.evidence.layer_id, "turbo:times");
    let may_start = DateTime::midnight(Date::new(2020, 5, 1).unwrap()).local_seconds();
    let nov_start = DateTime::midnight(Date::new(2020, 11, 1).unwrap()).local_seconds();
    assert_eq!(temp4[0].1.start_epoch_seconds, Some(may_start));
    assert_eq!(temp4[0].1.end_epoch_seconds, Some(nov_start));
    assert_eq!(temp4[0].1.duration_ms, Some((nov_start - may_start) * 1_000));
}

#[test]
fn extracts_money_and_quantity_filters_across_cursor_and_grammar() {
    let ref_date = Date::new(2026, 7, 14).unwrap();
    let profile = QueryAnalysisProfile::with_reference_date(ref_date);

    let q = "seed round $1.2M or 50 cents with 80 kg payload and 25% discount";
    let a = profile.analyze(q).unwrap();
    assert_span_and_evidence_invariants(q, &a);

    let money: Vec<_> = a.money_filters().collect();
    assert_eq!(money.len(), 2);
    assert_eq!(money[0].0.surface, "$1.2M");
    assert_eq!(money[0].0.evidence.layer_id, "turbo:money");
    assert_eq!(money[0].1.currency, Currency::parse("USD").unwrap());
    assert_eq!(money[0].1.decimal_text, "1200000.0");

    assert_eq!(money[1].0.surface, "50 cents");
    assert_eq!(money[1].0.evidence.layer_id, "turbo:money");
    assert_eq!(money[1].0.evidence.instance.as_deref(), Some("grammar"));
    assert_eq!(money[1].1.currency, Currency::parse("USD").unwrap());
    assert_eq!(money[1].1.decimal_text, "0.5");

    let quantities: Vec<_> = a.quantity_filters().collect();
    assert_eq!(quantities.len(), 2);
    assert_eq!(quantities[0].0.surface, "80 kg");
    assert_eq!(quantities[0].0.evidence.layer_id, "turbo:quantities");
    assert_eq!(quantities[0].1.decimal_text, "80");
    assert_eq!(quantities[0].1.unit, "kg");
    assert!(!quantities[0].1.is_percent);

    assert_eq!(quantities[1].0.surface, "25%");
    assert_eq!(quantities[1].1.decimal_text, "25");
    assert_eq!(quantities[1].1.unit, "%");
    assert!(quantities[1].1.is_percent);
}

#[test]
fn resolves_geographic_places_with_stable_ids_and_coordinates() {
    let ref_date = Date::new(2026, 7, 14).unwrap();
    let profile = QueryAnalysisProfile::with_reference_date(ref_date);

    let q = "direct trains from Paris to Madrid and flights to New York or Tokyo";
    let a = profile.analyze(q).unwrap();
    assert_span_and_evidence_invariants(q, &a);

    let places: Vec<_> = a.place_filters().collect();
    let surfaces: Vec<&str> = places.iter().map(|(f, _)| f.surface.as_str()).collect();
    assert_eq!(surfaces, vec!["Paris", "Madrid", "New York", "Tokyo"]);

    for (f, place) in &places {
        assert_eq!(f.evidence.layer_id, "turbo:locations");
        assert!(!place.record_id.is_empty());
        assert_eq!(place.source, "naturalearth");
        assert!(place.population > 100_000);
        assert!(place.confidence > 0.5);
    }
    assert_eq!(places[0].1.country_code.as_ref().map(|c| c.as_str()), Some("FR"));
    assert_eq!(places[1].1.country_code.as_ref().map(|c| c.as_str()), Some("ES"));
    assert_eq!(places[2].1.country_code.as_ref().map(|c| c.as_str()), Some("US"));
    assert_eq!(places[3].1.country_code.as_ref().map(|c| c.as_str()), Some("JP"));

    // Residual free text excludes the matched place spans and stopwords.
    assert!(!a.residual_terms.iter().any(|t| t == "pari" || t == "madrid" || t == "tokyo"));
    assert!(a.free_text.contains("direct"));
    assert!(a.free_text.contains("trains"));
}

#[test]
fn extracts_glossary_dictionary_and_regex_entities() {
    let mut glossary = Glossary::new();
    glossary.push("CONCEPT_ML", "machine learning").unwrap();
    glossary.push("CONCEPT_RAG", "retrieval augmented generation").unwrap();

    let dict = Dictionary::from_entries(
        false,
        [
            ("product".to_owned(), vec!["TurboEmbed".to_owned()]),
            ("product".to_owned(), vec!["OpenNLP".to_owned(), "Addons".to_owned()]),
        ],
    );
    let dict_finder = DictionaryNameFinder::new(dict).unwrap();

    let profile = QueryProfileBuilder::new()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_glossary(Arc::new(glossary), Case::Insensitive)
        .with_dictionary_finder(dict_finder)
        .build()
        .unwrap();

    let q = "TurboEmbed machine learning pipeline docs at https://example.org/docs or support@example.com";
    let a = profile.analyze(q).unwrap();
    assert_span_and_evidence_invariants(q, &a);

    let gloss: Vec<_> = a.glossary_filters().collect();
    assert_eq!(gloss.len(), 1);
    assert_eq!(gloss[0].0.surface, "machine learning");
    assert_eq!(gloss[0].0.evidence.layer_id, "turbo:glossary-terms");
    assert_eq!(gloss[0].1.id, "CONCEPT_ML");

    let entities: Vec<_> = a.entity_filters().collect();
    assert_eq!(entities.len(), 3);
    assert_eq!(entities[0].0.surface, "TurboEmbed");
    assert_eq!(entities[0].0.evidence.layer_id, "turbo:entities");
    assert_eq!(entities[0].0.evidence.instance.as_deref(), Some("dict"));
    assert_eq!(entities[0].1.entity_type, "product");

    assert_eq!(entities[1].0.surface, "https://example.org/docs");
    assert_eq!(entities[1].0.evidence.instance.as_deref(), Some("regex"));
    assert_eq!(entities[1].1.entity_type, "URL");

    assert_eq!(entities[2].0.surface, "support@example.com");
    assert_eq!(entities[2].0.evidence.instance.as_deref(), Some("regex"));
    assert_eq!(entities[2].1.entity_type, "EMAIL");
}

#[test]
fn preserves_script_evidence_and_extracts_multilingual_filters() {
    let ref_date = Date::new(2026, 7, 14).unwrap();
    let profile = QueryAnalysisProfile::with_reference_date(ref_date);

    // 1. Mixed Spanish + English query
    let q_es_en = "vuelos baratos a Madrid mañana. cheap flights tomorrow under $200";
    let a_es_en = profile.analyze(q_es_en).unwrap();
    assert_span_and_evidence_invariants(q_es_en, &a_es_en);

    let lang = a_es_en.language.as_ref().expect("language detected");
    assert_eq!(lang.best_code, "und");
    assert_eq!(lang.spans.len(), 1, "one Latin-script run");
    assert_eq!(lang.spans[0].script, Script::Latin);
    assert_eq!(lang.spans[0].confidence, 0.0);

    // Both Spanish "mañana" and English "tomorrow" resolve to 2026-07-15!
    let temporals: Vec<_> = a_es_en.temporal_filters().collect();
    assert_eq!(temporals.len(), 2);
    let expected_tomorrow = DateTime::midnight(Date::new(2026, 7, 15).unwrap()).local_seconds();
    assert_eq!(temporals[0].0.surface, "mañana");
    assert_eq!(temporals[0].0.evidence.layer_id, "turbo:times");
    assert_eq!(temporals[0].0.evidence.instance.as_deref(), Some("es"));
    assert_eq!(temporals[0].1.start_epoch_seconds, Some(expected_tomorrow));

    assert_eq!(temporals[1].0.surface, "tomorrow");
    assert_eq!(temporals[1].1.start_epoch_seconds, Some(expected_tomorrow));

    let places: Vec<_> = a_es_en.place_filters().collect();
    assert_eq!(places.len(), 1);
    assert_eq!(places[0].0.surface, "Madrid");

    let money: Vec<_> = a_es_en.money_filters().collect();
    assert_eq!(money.len(), 1);
    assert_eq!(money[0].0.surface, "$200");

    // 2. Mixed Cyrillic (Russian) + Latin (English) query
    let q_ru_en = "дешевые билеты в Париж cheap flights tomorrow";
    let a_ru_en = profile.analyze(q_ru_en).unwrap();
    assert_span_and_evidence_invariants(q_ru_en, &a_ru_en);
    let ru_lang = a_ru_en.language.as_ref().unwrap();
    assert!(ru_lang.spans.iter().any(|s| s.code == "und" && s.script == Script::Cyrillic));
    assert!(ru_lang.spans.iter().any(|s| s.code == "und" && s.script == Script::Latin));

    // 3. Mixed English + Spanish ASCII queries where whole-query language is "eng" still resolve Spanish time triggers
    let expected_today = DateTime::midnight(ref_date).local_seconds();
    for q_mix in ["flights to madrid hoy", "hotel hoy"] {
        let a_mix = profile.analyze(q_mix).unwrap();
        assert_span_and_evidence_invariants(q_mix, &a_mix);
        let t_mix: Vec<_> = a_mix.temporal_filters().collect();
        assert_eq!(t_mix.len(), 1, "expected Spanish temporal filter in {q_mix:?}");
        assert_eq!(t_mix[0].0.surface, "hoy");
        assert_eq!(t_mix[0].0.evidence.instance.as_deref(), Some("es"));
        assert_eq!(t_mix[0].1.start_epoch_seconds, Some(expected_today));
    }
}

#[test]
fn query_bm25_terms_match_paired_document_pipeline_across_term_forms() {
    let fixtures = [
        "cheap flights to Paris tomorrow under $200",
        "quarterly revenue report Q3 2024 with 15% growth in New York",
        "vuelos baratos a Madrid mañana. cheap flights tomorrow",
        "running, runners, and ran 10 km in Berlin 3 weeks ago",
        "дешевые билеты в Париж cheap flights tomorrow",
    ];

    for form in [TermForm::Stem, TermForm::Folded, TermForm::Surface] {
        let profile = QueryProfileBuilder::new()
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .with_term_form(form)
            .build()
            .unwrap();

        for q in fixtures {
            let analysis = profile.analyze(q).unwrap();
            let doc_terms = profile.document_terms(q).unwrap();
            assert_eq!(
                analysis.bm25_terms, doc_terms,
                "query bm25_terms must equal document_terms for form {form:?} on {q:?}"
            );
        }
    }

    // Verify end-to-end BM25 scoring against a document analyzed with the paired document_analyzer.
    let profile = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap());
    let mut doc = turbo_analysis::Document::new("We found cheap flights to Paris for our summer trip.");
    profile.document_analyzer().run(std::slice::from_mut(&mut doc)).into_iter().next().unwrap().unwrap();
    let count_analyzer = turbo_analysis::Analyzer::builder()
        .given(turbo_analysis::Key::<Vocabulary>::DEFAULT)
        .given(turbo_analysis::Key::<turbo_chunker::terms::IndexedTerms>::DEFAULT)
        .given(turbo_analysis::Key::<turbo_analysis_layers::Tokens>::DEFAULT)
        .add(TermCounter::<turbo_analysis::View>::new())
        .build()
        .unwrap();
    count_analyzer.run(std::slice::from_mut(&mut doc)).into_iter().next().unwrap().unwrap();

    let vocab = doc.get::<Vocabulary>().unwrap();
    let stats = doc.get::<TermStats<turbo_analysis::View>>().unwrap();
    let coll = LocalCollection::new(stats, vocab);
    let q_analysis = profile.analyze("cheap flights to Paris tomorrow under $200").unwrap();
    let bm25_q = q_analysis.residual_bm25_query(Bm25::LUCENE, &coll, vocab);
    let score = bm25_q.score(stats, turbo_analysis::Ix::new(0));
    assert!(score > 0.0, "residual BM25 query must score matching document positively");
    assert!(matches!(q_analysis.filters[0].kind, FilterKind::Place(_)));
}

#[test]
fn recognizes_numeric_clock_expressions_and_distinguishes_time_annotator_config_hashes() {
    use turbo_analysis::{Annotator, Key, ViewId};
    use turbo_analysis_layers::Times;
    use turbo_grammar::TimeAnnotator;
    use turbo_query::annotators::{GazetteerCandidateAnnotator, QueryGrammarAnnotator, QueryTimeAnnotator};

    let ref_july_14 = DateTime::midnight(Date::new(2026, 7, 14).unwrap());
    let ref_july_15 = DateTime::midnight(Date::new(2026, 7, 15).unwrap());

    // 1. Numeric clock expressions ("12:30") without alphabetic time keywords must be extracted.
    let direct_times = TimeAnnotator::english().find("12:30", ViewId::SOURCE, Some(ref_july_14));
    assert_eq!(direct_times.spans.len(), 1);

    let profile_14 = QueryAnalysisProfile::with_reference_datetime(ref_july_14);
    let (doc_14, a_clock) = profile_14.analyze_document("12:30").unwrap();
    assert_span_and_evidence_invariants("12:30", &a_clock);
    let clock_filters: Vec<_> = a_clock.temporal_filters().collect();
    assert_eq!(clock_filters.len(), 1, "expected temporal filter for numeric clock '12:30'");
    assert_eq!(clock_filters[0].0.surface, "12:30");
    assert_eq!(clock_filters[0].0.evidence.layer_id, "turbo:times");
    let direct_mention = direct_times.get(direct_times.spans.iter().next().unwrap().0);
    assert_eq!(clock_filters[0].1.start_epoch_seconds, direct_mention.start);
    assert_eq!(clock_filters[0].1.value_text, direct_mention.timex);

    // 2. QueryTimeAnnotator::config_hash() distinguishes grammar language and reference DateTime.
    let en_14 = QueryTimeAnnotator::english(Some(ref_july_14));
    let en_15 = QueryTimeAnnotator::english(Some(ref_july_15));
    let en_none = QueryTimeAnnotator::english(None);
    let es_14 = QueryTimeAnnotator::spanish(Some(ref_july_14));

    assert!(en_14.config_hash() != 0 && es_14.config_hash() != 0);
    assert_ne!(en_14.config_hash(), es_14.config_hash());
    assert_ne!(en_14.config_hash(), en_15.config_hash());
    assert_ne!(en_14.config_hash(), en_none.config_hash());
    assert_eq!(en_14.config_hash(), QueryTimeAnnotator::english(Some(ref_july_14)).config_hash());
    assert_ne!(QueryGrammarAnnotator::english().config_hash(), 0);
    let gaz = Arc::new(turbo_geo::BundledGazetteer::parse().unwrap());
    let custom_gaz = Arc::new(InMemoryGazetteer::from_entries(&[]).unwrap());
    let bundled_gaz_hash = GazetteerCandidateAnnotator::new(Arc::clone(&gaz)).config_hash();
    let custom_gaz_hash = GazetteerCandidateAnnotator::new(custom_gaz).config_hash();
    assert!(bundled_gaz_hash != 0 && custom_gaz_hash != 0 && bundled_gaz_hash != custom_gaz_hash);

    // Provenance stored on the analyzed document also reflects the distinct config hashes.
    let profile_15 = QueryAnalysisProfile::with_reference_datetime(ref_july_15);
    let (doc_15, _) = profile_15.analyze_document("12:30").unwrap();
    let prov_en_14 = doc_14.provenance(Key::<Times>::DEFAULT.id()).unwrap();
    let prov_es_14 = doc_14.provenance(Key::<Times>::named("es").id()).unwrap();
    let prov_en_15 = doc_15.provenance(Key::<Times>::DEFAULT.id()).unwrap();
    assert_ne!(prov_en_14.config, 0);
    assert_ne!(prov_en_14.config, prov_es_14.config);
    assert_ne!(prov_en_14.config, prov_en_15.config);

    // 3. >= 4-token Spanish queries ("vuelos baratos para mañana" and "vuelos baratos para hoy") extract Spanish times.
    let a_es_4 = profile_14.analyze("vuelos baratos para mañana").unwrap();
    assert_span_and_evidence_invariants("vuelos baratos para mañana", &a_es_4);
    assert_eq!(a_es_4.language.as_ref().unwrap().best_code, "und");
    let es_4_temp: Vec<_> = a_es_4.temporal_filters().collect();
    assert_eq!(es_4_temp.len(), 1);
    assert_eq!(es_4_temp[0].0.surface, "mañana");
    assert_eq!(es_4_temp[0].0.evidence.instance.as_deref(), Some("es"));
    assert_eq!(es_4_temp[0].1.start_epoch_seconds, Some(ref_july_15.local_seconds()));

    let a_es_hoy = profile_14.analyze("vuelos baratos para hoy").unwrap();
    assert_eq!(a_es_hoy.language.as_ref().unwrap().best_code, "und");
    let es_hoy_temp: Vec<_> = a_es_hoy.temporal_filters().collect();
    assert_eq!(es_hoy_temp.len(), 1);
    assert_eq!(es_hoy_temp[0].0.surface, "hoy");
    assert_eq!(es_hoy_temp[0].1.start_epoch_seconds, Some(ref_july_14.local_seconds()));

    // 4. Short and long Latin text remain undetermined without a language model.
    assert_eq!(profile_14.analyze("barato").unwrap().language.as_ref().unwrap().best_code, "und");
    let dense_feat_q = "the flights tomorrow yesterday weekend under with from next discount direct baggage allowance passengers meeting invoices over quarter best near open now vuelos baratos para hoy comprar zapatos";
    assert_eq!(profile_14.analyze(dense_feat_q).unwrap().language.as_ref().unwrap().best_code, "und");
    let qsd_fast = turbo_query::annotators::QuerySpanDetector::new(turbo_query::default_span_detector());
    let qsd_slow = turbo_query::annotators::QuerySpanDetector::new(turbo_query::default_span_detector());
    assert_eq!(qsd_fast.config_hash(), qsd_slow.config_hash());

    // 5. GazetteerCandidateAnnotator::config_hash() distinguishes custom gazetteers on non-sampled cities ("Rome").
    struct CustomGazetteer(InMemoryGazetteer);
    #[rustfmt::skip]
    impl turbo_geo::Gazetteer for CustomGazetteer {
        fn lookup(&self, name: &str) -> Vec<turbo_geo::Entry<'_>> { self.0.lookup(name) }
        fn by_id(&self, s: &str, id: &str) -> Option<turbo_geo::Entry<'_>> { self.0.by_id(s, id) }
        fn by_region(&self, c: turbo_geo::RegionCode) -> Option<turbo_geo::Entry<'_>> { self.0.by_region(c) }
        fn sources(&self) -> Vec<&str> { self.0.sources() }
        fn fingerprint(&self) -> u64 { self.0.fingerprint() }
    }
    let rome_hash = |id: &str, lat: f64, lon: f64, src: &str| {
        let entry = turbo_geo::GazetteerEntry::new(turbo_geo::EntryParts {
            source: src.to_owned(),
            record_id: id.to_owned(),
            name: "Rome".to_owned(),
            alternate_names: Vec::new(),
            location: turbo_geo::GeoPoint::new(lat, lon).unwrap(),
            bounding_box: None,
            country_code: None,
            containment: Vec::new(),
            population: 2_873_000,
            feature_class: Some(turbo_geo::FEATURE_CLASS_CITY.to_owned()),
            attributes: Vec::new(),
        })
        .unwrap();
        let g = Arc::new(CustomGazetteer(InMemoryGazetteer::from_entries(&[entry]).unwrap()));
        GazetteerCandidateAnnotator::new(g).config_hash()
    };
    let ha = rome_hash("a", 41.9028, 12.4964, "src_a");
    assert_ne!(ha, rome_hash("b", 41.9028, 12.4964, "src_a"));
    assert_ne!(ha, rome_hash("a", 42.0000, 12.4964, "src_a"));
    assert_ne!(ha, rome_hash("a", 41.9028, 12.4964, "src_b"));
}

#[test]
fn query_analysis_latency_stays_within_10ms_budget() {
    use std::path::Path;
    use turbo_analysis_embed::{SentenceVectors, SubwordAnnotator, VectorAnnotator, VectorOptions};
    use turbo_sentdetect::RuleSentenceDetector;

    let profile = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap());
    let static_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-static-bundle");
    let sub_static = SubwordAnnotator::open(&static_dir).unwrap();
    let vec_static = Arc::new(VectorAnnotator::open(&static_dir, &VectorOptions::default()).unwrap());
    let static_analyzer = turbo_analysis::Analyzer::builder()
        .add(RuleSentenceDetector::new("en"))
        .add(sub_static)
        .add(SentenceVectors(vec_static))
        .build()
        .unwrap();

    let queries = [
        "12:30",
        "cheap flights to paris",
        "invoices over $500 from last quarter",
        "hotels in Berlin next weekend under 200 euros",
        "best pizza near me open now",
        "meeting on mar 3 at 10am",
        "cheap direct flights from New York to Paris tomorrow morning under $850 with 25 kg baggage and 15% discount",
    ];

    fn min_median(mut f: impl FnMut() -> u128) -> u128 {
        let mut buf = [0u128; 41];
        (0..5)
            .map(|_| {
                buf.fill_with(&mut f);
                buf.sort_unstable();
                buf[20]
            })
            .min()
            .unwrap()
    }
    for q in queries {
        let warm = profile.analyze(q).unwrap();
        assert!(warm.terms.len() <= 32 && !warm.filters.is_empty());
        let mut warm_static = turbo_analysis::Document::new(q);
        static_analyzer.run(std::slice::from_mut(&mut warm_static)).into_iter().next().unwrap().unwrap();

        let med_q = min_median(|| {
            let t0 = Instant::now();
            let res = std::hint::black_box(profile.analyze(std::hint::black_box(q)).unwrap());
            let elapsed = t0.elapsed().as_nanos();
            assert!(!res.filters.is_empty());
            elapsed
        });
        let med_s = min_median(|| {
            let t1 = Instant::now();
            let mut d = turbo_analysis::Document::new(std::hint::black_box(q));
            static_analyzer.run(std::slice::from_mut(&mut d)).into_iter().next().unwrap().unwrap();
            std::hint::black_box(&d);
            t1.elapsed().as_nanos()
        });
        assert!(med_q < 10_000_000, "expected sub-10ms median query analysis latency for {q:?}, got {med_q} ns");
        #[cfg(not(debug_assertions))]
        assert!(
            med_q <= med_s,
            "expected release query analysis median ({med_q} ns) <= static embedding pipeline median ({med_s} ns) for {q:?}"
        );
        let _ = med_s;
    }
}

#[test]
fn business_range_verification_is_isolated_across_calls_and_threads() {
    let profile = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 17).unwrap());
    let long = format!("past 2 business days and {}1 hour; allow 1 hour", " ".repeat(150));
    let cases = [
        ("next 2 business days and 1 hour", None),
        ("allow 1 hour", Some(("1 hour", "PT1H"))),
        ("café: past 2 business days and 1 hour; meet at 3pm", Some(("3pm", "T15"))),
        ("next 2 business days", Some(("next 2 business days", "(2026-07-20,2026-07-22,P2BD)"))),
        (long.as_str(), Some(("1 hour", "PT1H"))),
    ];
    let check = |i: usize| {
        let (text, expected) = cases[i % cases.len()];
        let analysis = profile.analyze(text).unwrap();
        assert_eq!(analysis.filters.len(), usize::from(expected.is_some()), "{text}");
        if let Some((surface, value)) = expected {
            let filter = &analysis.filters[0];
            let start = text.rfind(surface).unwrap();
            assert_eq!(filter.span.range(), start..start + surface.len());
            assert_eq!(filter.surface, surface);
            assert!(matches!(&filter.kind, FilterKind::Temporal(t) if t.value_text == value));
        }
    };
    for i in 0..2 * cases.len() {
        check(i);
    }
    let barrier = std::sync::Barrier::new(4);
    std::thread::scope(|scope| {
        for worker in 0..4 {
            let barrier = &barrier;
            let check = &check;
            scope.spawn(move || {
                barrier.wait();
                for i in 0..4 * cases.len() {
                    check(i + worker);
                }
            });
        }
    });
}

#[test]
fn mixed_business_range_verification_preserves_grammar_context() {
    let profile = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 17).unwrap());
    for (query, expected) in [
        ("will last 2 business days and 1 hour", Some("1 hour")),
        ("within the next 2 business days and 1 hour", None),
        ("within 2 business days and 1 hour", None),
        ("next2 business days and 1 hour", None),
        ("within2 business days and 1 hour", None),
        ("within 2 weekdays and 1 hour", None),
        ("next 1 weekday and 1 hour", None),
        ("next2weekdays and 1 hour", None),
        ("next 2business days and 1 hour", None),
        ("next 2working days and 1 hour; allow 1 hour", Some("1 hour")),
    ] {
        let analysis = profile.analyze(query).unwrap();
        assert_eq!(analysis.filters.len(), usize::from(expected.is_some()), "{query}");
        if let Some(surface) = expected {
            let filter = &analysis.filters[0];
            let start = query.rfind(surface).unwrap();
            assert_eq!(filter.span.range(), start..start + surface.len());
            assert_eq!(filter.surface, surface);
            // After a verb cue the grammar reads one mixed duration, not a
            // rejected range, and the query keeps the hour as a measure.
            let kept = match &filter.kind {
                FilterKind::Temporal(t) => t.value_text == "PT1H",
                FilterKind::Quantity(q) => {
                    query.starts_with("will last") && (q.decimal_text.as_str(), q.unit.as_str()) == ("1", "hour")
                }
                _ => false,
            };
            assert!(kept, "{query}: {:?}", filter.kind);
        }
    }
}
