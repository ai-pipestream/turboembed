//! The place names of running text before the geocoder and the region vote,
//! which take every location entity for a place and do not look at its score.

use turbo_analysis::{Analyzer, Document};
use turbo_geo::{
    BundledGazetteer, DocumentRegionAnnotator, GeocodeAnnotator, NameAnnotator, NameFinder, NamePolicy,
    PopulationPriorGeocoder, Regions,
};
use turbo_glossary::ImageBuf;
use turbo_tokenize::uax29::UntypedWordTokenizer;

/// Windsor is a city in Canada, and here the family name of an Australian.
const FLOOD: &str = "The river rose fast in Sydney. Kevin Windsor lost his house and moved to Perth.";
const NO_PLACE: &str = "Kevin Windsor lost his house and wants $900 from his insurer.";

fn names() -> NameAnnotator {
    static IMAGE: std::sync::OnceLock<ImageBuf> = std::sync::OnceLock::new();
    let image = IMAGE.get_or_init(|| ImageBuf::copy_from(&BundledGazetteer::get().name_image().unwrap()));
    NameAnnotator::new(NameFinder::from_bytes(image.bytes()).unwrap()).with_policy(NamePolicy::Prose)
}

/// The countries of the vote on `text` with their shares, the first one
/// with the largest.
fn votes(names: NameAnnotator, text: &str) -> Vec<(String, f64)> {
    let mut doc = Document::new(text);
    let analyzer = Analyzer::builder()
        .add(UntypedWordTokenizer::default())
        .add(names)
        .add(GeocodeAnnotator::new(PopulationPriorGeocoder::new(BundledGazetteer::get())))
        .add(DocumentRegionAnnotator::new())
        .build()
        .unwrap();
    analyzer.run(std::slice::from_mut(&mut doc)).remove(0).unwrap();
    let ballot = doc.get::<Regions>().unwrap();
    ballot.country.iter().map(|c| c.as_str().to_string()).zip(ballot.share.iter().copied()).collect()
}

#[test]
fn a_family_name_has_no_vote_unless_the_caller_asks_for_doubtful_names() {
    assert_eq!(votes(names(), FLOOD), [("AU".to_string(), 1.0)]);
    assert_eq!(votes(names(), NO_PLACE), []);
}

/// What the two steps make of the doubtful names, which is why the default
/// has none: the score of 0.01 changes nothing, and Canada gets a vote as
/// good as that of a place.
#[test]
fn a_doubtful_name_votes_like_a_place_when_the_caller_asks_for_it() {
    for all in [names().with_both_readings(), names().with_min_score(0.0)] {
        let votes = votes(all, FLOOD);
        assert_eq!(votes.iter().map(|v| v.0.as_str()).collect::<Vec<_>>(), ["AU", "CA"]);
        assert!(votes[1].1 > 0.25, "{votes:?}");
    }
    assert_eq!(votes(names().with_both_readings(), NO_PLACE), [("CA".to_string(), 1.0)]);
}
