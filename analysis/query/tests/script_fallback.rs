use turbo_analysis::{Annotator, Document, Key, ModelRef, StageCacheStatus};
use turbo_analysis_layers::{Language, LanguageSpans, Sentences, Terms, Tokens};
use turbo_chunker::terms::{IndexedTerms, Vocabulary};
use turbo_langdetect::NgramModel;
use turbo_langspan::{NgramDetector, ScriptDetector};
use turbo_query::QueryAnalysisProfile;
use turbo_stopword::Stopwords;
use turbo_unicode::Script;

fn trained_profile(model_ref: &ModelRef) -> QueryAnalysisProfile {
    let model = NgramModel::new(vec!["eng".into()], vec![0.0; 16], vec![0.0], (1, 3), 16, model_ref.clone()).unwrap();
    QueryAnalysisProfile::builder().with_ngram_detector(NgramDetector::new(model)).build().unwrap()
}

fn assert_lexical_provenance(profile: &QueryAnalysisProfile, doc: &Document, model: Option<&ModelRef>) {
    let mut indexed_doc = Document::new(doc.source());
    profile.document_analyzer().run(std::slice::from_mut(&mut indexed_doc)).remove(0).unwrap();
    for doc in [doc, &indexed_doc] {
        for key in [Key::<Language>::DEFAULT.id(), Key::<LanguageSpans>::DEFAULT.id()] {
            assert_eq!(doc.provenance(key).unwrap().model.as_ref(), model, "{key}");
        }
        for key in [
            Key::<Sentences>::DEFAULT.id(),
            Key::<Tokens>::DEFAULT.id(),
            Key::<Terms>::DEFAULT.id(),
            Key::<Vocabulary>::DEFAULT.id(),
            Key::<IndexedTerms>::DEFAULT.id(),
            Key::<Stopwords>::DEFAULT.id(),
        ] {
            assert_eq!(doc.provenance(key).unwrap().model, None, "{key}");
        }
    }
}

#[test]
fn default_language_evidence_uses_scripts_without_a_model() {
    assert!(turbo_query::default_span_detector().model().is_none());
    let profile = QueryAnalysisProfile::new();
    let (doc, _) = profile.analyze_document("hello world").unwrap();
    assert_lexical_provenance(&profile, &doc, None);
    for (text, script) in [
        ("hello world", Script::Latin),
        ("Привет мир", Script::Cyrillic),
        ("中文文本", Script::Han),
        ("مرحبا بالعالم", Script::Arabic),
    ] {
        let analysis = profile.analyze(text).unwrap();
        let evidence = analysis.language.unwrap();
        assert_eq!(evidence.best_code, "und", "script cannot identify a language: {text}");
        assert!(!evidence.spans.is_empty(), "{text}");
        for span in evidence.spans {
            assert_eq!(span.script, script, "{text}");
            assert_eq!(span.code, "und", "{text}");
            assert!(!text[span.span.range()].is_empty());
        }
    }
}

#[test]
fn query_uses_trained_language_evidence() {
    let model_ref = ModelRef { id: "test-langid".into(), revision: "1".into(), sha256: "0".into() };
    let profile = trained_profile(&model_ref);
    let (doc, analysis) = profile.analyze_document("hello world").unwrap();
    assert_lexical_provenance(&profile, &doc, Some(&model_ref));
    let evidence = analysis.language.unwrap();
    assert_eq!(evidence.best_code, "eng");
    assert_eq!(evidence.spans.len(), 1);
    assert_eq!(evidence.spans[0].code, "eng");
    assert_eq!(evidence.spans[0].script, Script::Latin);
    assert_eq!(evidence.spans[0].span, turbo_analysis::Span::new(0, 11));
    assert!(evidence.spans[0].confidence > 0.99);
    let evidence = profile.analyze("  hello! ").unwrap().language.unwrap();
    assert_eq!(evidence.spans[0].span, turbo_analysis::Span::new(2, 7));
    assert_eq!(evidence.spans[0].script, Script::Latin);
    for text in ["1234", "   ", "!!"] {
        assert!(profile.analyze(text).unwrap().language.is_none(), "no letters: {text:?}");
    }
}

#[test]
fn language_layers_name_the_detector_that_wrote_them() {
    let model_ref = ModelRef { id: "test-langid".into(), revision: "1".into(), sha256: "0".into() };
    for (profile, annotator, version) in [
        (QueryAnalysisProfile::new(), ScriptDetector::ID, ScriptDetector::VERSION),
        (trained_profile(&model_ref), NgramDetector::ID, NgramDetector::VERSION),
    ] {
        let (doc, analysis) = profile.analyze_document("hello world").unwrap();
        for key in [Key::<Language>::DEFAULT.id(), Key::<LanguageSpans>::DEFAULT.id()] {
            let provenance = doc.provenance(key).unwrap();
            assert_eq!((provenance.annotator, provenance.version), (annotator, version), "{key}");
        }
        assert_eq!(analysis.language.unwrap().evidence.annotator, annotator);
        // The language step expects the provenance it stores, so a rerun reuses it.
        let mut indexed = Document::new("hello world");
        profile.document_analyzer().analyze_incremental(&mut indexed).unwrap();
        let rerun = profile.document_analyzer().analyze_incremental(&mut indexed).unwrap();
        let stage = rerun.stages.iter().find(|s| s.step == annotator).expect("language step");
        assert_eq!(stage.cache_status, StageCacheStatus::Skipped, "{annotator}");
    }
}
