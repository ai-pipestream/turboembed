//! A shifted date has day grain and the end of a day has second grain.
//! Both readings changed the `grain` column of `turbo:times`, so rows a
//! build wrote before them must not pass for this build's: the annotator
//! writes its rows under the source fingerprint, which no earlier build
//! reported, and the document's processing configuration digest differs.

use turbo_analysis::{Analyzer, Annotator, Document, Key};
use turbo_analysis_layers::{DateTime, TimeGrain, Times};
use turbo_grammar::TimeAnnotator;

/// `text`, analyzed, with its one time row then put back as an earlier
/// build stored it: `grain` under provenance version `version`.
fn stored_by_an_earlier_build(analyzer: &Analyzer, text: &str, version: &'static str, grain: TimeGrain) -> Document {
    let mut doc = Document::new(text);
    analyzer.analyze_incremental(&mut doc).unwrap();
    let key = Key::<Times>::DEFAULT;
    let mut provenance = doc.provenance(key.id()).unwrap().clone();
    provenance.version = version;
    let times = doc.get_key(&key).unwrap();
    let mut stored = Times::new(times.spans.view());
    for (ix, _) in times.spans.iter() {
        let mut mention = times.get(ix);
        mention.grain = grain;
        stored.push(mention);
    }
    assert!(doc.remove(key.id()));
    doc.add(&key, stored, provenance).unwrap();
    doc
}

#[test]
fn grain_rows_of_an_earlier_numbered_version_do_not_pass_for_this_build() {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let analyzer = Analyzer::builder().add(TimeAnnotator::english().with_reference(reference)).build().unwrap();
    let key = Key::<Times>::DEFAULT;
    // The numbers are the versions main carried just before each reading.
    for (text, earlier_version, earlier_grain, grain) in [
        ("2 weeks from today", "8", TimeGrain::Week, TimeGrain::Day),
        ("a year from Feb 29 2028", "17", TimeGrain::Year, TimeGrain::Day),
        ("end of tomorrow", "8", TimeGrain::Day, TimeGrain::Second),
        ("end of monday", "14", TimeGrain::Day, TimeGrain::Second),
    ] {
        let mut fresh = Document::new(text);
        analyzer.analyze_incremental(&mut fresh).unwrap();
        assert_eq!(fresh.get_key(&key).unwrap().grain, [grain], "{text}");
        assert_eq!(fresh.provenance(key.id()).unwrap().version, TimeAnnotator::VERSION, "{text}");

        let mut doc = stored_by_an_earlier_build(&analyzer, text, earlier_version, earlier_grain);
        assert_eq!(doc.get_key(&key).unwrap().grain, [earlier_grain], "{text}");
        assert_ne!(doc.provenance(key.id()).unwrap().version, TimeAnnotator::VERSION, "{text}");
        assert_ne!(doc.processing_config_digest(), fresh.processing_config_digest(), "{text}");

        assert!(analyzer.analyze_incremental(&mut doc).unwrap().was_executed(TimeAnnotator::ID), "{text}");
        assert_eq!(doc.get_key(&key).unwrap().grain, [grain], "{text}");
        assert_eq!(doc.provenance(key.id()).unwrap().version, TimeAnnotator::VERSION, "{text}");
        assert_eq!(doc.processing_config_digest(), fresh.processing_config_digest(), "{text}");
    }
}
