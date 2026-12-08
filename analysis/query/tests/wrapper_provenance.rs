//! Query annotator wrappers forward their inner annotators' versions so
//! layer provenance matches the wrapped implementation.

use turbo_analysis::{Analyzer, Annotator, Document, Key};
use turbo_analysis_layers::{Entities, Language, LanguageSpans, Money, Numbers, Ordinals, Quantities, Times};
use turbo_geo::{BundledGazetteer, GeocodeAnnotator, Locations, PopulationPriorGeocoder};
use turbo_grammar::{GRAMMAR, GrammarAnnotator, TimeAnnotator};
use turbo_langspan::{NgramDetector, ScriptDetector};
use turbo_namefind::RegexNameFinder;
use turbo_query::annotators::QuerySpanDetector;
use turbo_query::{QueryAnalysisProfile, QueryGrammarAnnotator};
use turbo_tokenize::SimpleTokenizer;

#[test]
fn query_profile_records_inner_annotator_versions() {
    let profile = QueryAnalysisProfile::new();
    let (doc, _) = profile.analyze_document("twenty dollars near Paris tomorrow for alice@example.com").unwrap();

    for key_id in [
        Key::<Numbers>::named(GRAMMAR).id(),
        Key::<Quantities>::named(GRAMMAR).id(),
        Key::<Ordinals>::DEFAULT.id(),
        Key::<Money>::named(GRAMMAR).id(),
    ] {
        let prov = doc.provenance(key_id).expect("grammar layer provenance");
        assert_eq!(prov.version, GrammarAnnotator::VERSION);
    }

    let times_prov = doc.provenance(Key::<Times>::DEFAULT.id()).expect("times provenance");
    assert_eq!(times_prov.version, TimeAnnotator::VERSION);

    let regex_prov = doc.provenance(Key::<Entities>::named("regex").id()).expect("regex entity provenance");
    assert_eq!(regex_prov.version, RegexNameFinder::VERSION);

    let geo_prov = doc.provenance(Key::<Locations>::DEFAULT.id()).expect("locations provenance");
    assert_eq!(geo_prov.version, GeocodeAnnotator::<PopulationPriorGeocoder<BundledGazetteer>>::VERSION);

    for key_id in [Key::<LanguageSpans>::DEFAULT.id(), Key::<Language>::DEFAULT.id()] {
        let prov = doc.provenance(key_id).expect("language provenance");
        assert_eq!(prov.version, ScriptDetector::VERSION);
    }
    assert_eq!(ScriptDetector::VERSION, NgramDetector::VERSION);
}

#[test]
fn query_grammar_and_span_wrappers_forward_inner_versions() {
    let grammar_analyzer = Analyzer::builder()
        .add(SimpleTokenizer::default())
        .step(QueryGrammarAnnotator::english().bound())
        .build()
        .unwrap();
    let mut doc = Document::new("twenty dollars");
    grammar_analyzer.analyze_incremental(&mut doc).unwrap();
    assert_eq!(doc.provenance(Key::<Money>::named(GRAMMAR).id()).unwrap().version, GrammarAnnotator::VERSION);
    assert_eq!(QueryGrammarAnnotator::VERSION, GrammarAnnotator::VERSION);

    let span_analyzer = Analyzer::builder().add(QuerySpanDetector::new(ScriptDetector)).build().unwrap();
    let mut span_doc = Document::new("hello world");
    span_analyzer.analyze_incremental(&mut span_doc).unwrap();
    assert_eq!(span_doc.provenance(Key::<Language>::DEFAULT.id()).unwrap().version, ScriptDetector::VERSION);
    assert_eq!(QuerySpanDetector::VERSION, ScriptDetector::VERSION);
}
