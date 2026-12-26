//! The least score a caller names for the location entities, in each of the
//! steps that read them, and the country names the steps know when asked.

use std::sync::OnceLock;

use turbo_analysis::{
    Analyzer, Annotator, Bound, Document, IxRange, Key, Provenance, Span, Spans, Tag, TagSet, ViewId,
};
use turbo_analysis_layers::{CountryEvidence, Entities, Regions, Tokens};
use turbo_geo::{
    BundledGazetteer, CountryAnnotator, DocumentCountryAnnotator, DocumentRegionAnnotator, GeoEntityLinker,
    GeocodeAnnotator, Locations, NATIONALITY_TYPE, PLACE_SCORE, PopulationPriorGeocoder,
};

type Geocode = GeocodeAnnotator<PopulationPriorGeocoder<&'static BundledGazetteer>>;
type Linker = GeoEntityLinker<&'static BundledGazetteer>;

fn geocode() -> Geocode {
    GeocodeAnnotator::new(PopulationPriorGeocoder::new(BundledGazetteer::get()))
}

fn linker() -> Linker {
    GeoEntityLinker::new(BundledGazetteer::get())
}

const HASH_OF_THE_VOTE: u64 = 0x86c8_94f0_aa9e_bb7b;

/// Boston at just the least score, a doubtful Paris, and an Oslo of a step
/// that gives no scores.
const CITIES: &str = "Boston Paris Oslo";
const CITY_SCORES: [(&str, &str, f64); 3] =
    [("Boston", "location", PLACE_SCORE), ("Paris", "location", 0.79), ("Oslo", "location", 0.0)];

/// A document with `given` as its entities: a name, its type and its score.
fn document(text: &str, given: &[(&str, &str, f64)]) -> Document {
    let mut doc = Document::new(text);
    let tokens = Tokens { spans: Spans::new(ViewId::SOURCE), sentence: None };
    doc.add(&Key::DEFAULT, tokens, Provenance::by("test")).unwrap();
    let kinds = ["location", NATIONALITY_TYPE, "person"];
    let mut spans = Spans::new(ViewId::SOURCE);
    for (name, _, _) in given {
        let at = text.find(name).unwrap() as u32;
        spans.push(Span::new(at, at + name.len() as u32));
    }
    let entities = Entities {
        spans,
        tokens: vec![IxRange::new(0, 0); given.len()],
        kind: given.iter().map(|g| Tag(kinds.iter().position(|k| *k == g.1).unwrap() as u16)).collect(),
        kinds: TagSet::new("test", &kinds),
        score: given.iter().map(|g| g.2).collect(),
    };
    doc.add(&Key::DEFAULT, entities, Provenance::by("test")).unwrap();
    doc
}

fn places<A: Annotator>(step: A, text: &str, given: &[(&str, &str, f64)]) -> Vec<String> {
    let mut doc = document(text, given);
    let analyzer = Analyzer::builder().given(Key::<Entities>::DEFAULT).step(Bound::new(step)).build().unwrap();
    analyzer.run(std::slice::from_mut(&mut doc)).remove(0).unwrap();
    let mut names: Vec<String> =
        doc.get::<Locations>().unwrap().spans.iter().map(|(_, s)| text[s.range()].to_string()).collect();
    names.dedup();
    names
}

fn votes(step: DocumentRegionAnnotator, text: &str, given: &[(&str, &str, f64)]) -> Vec<(String, f64)> {
    let mut doc = document(text, given);
    let analyzer = Analyzer::builder().given(Key::<Entities>::DEFAULT).add(geocode()).add(step).build().unwrap();
    analyzer.run(std::slice::from_mut(&mut doc)).remove(0).unwrap();
    let share = |share: f64| (share * 100.0).round() / 100.0;
    doc.get::<Regions>().unwrap().iter().map(|v| (v.country_code.as_str().to_string(), share(v.share))).collect()
}

fn countries(step: DocumentRegionAnnotator, text: &str, given: &[(&str, &str, f64)]) -> Vec<String> {
    let mut countries: Vec<String> = votes(step, text, given).into_iter().map(|v| v.0).collect();
    countries.sort();
    countries
}

#[test]
fn each_step_leaves_out_a_location_under_the_least_score() {
    let all = ["Boston", "Paris", "Oslo"];
    let sure = ["Boston", "Oslo"];
    assert_eq!(places(geocode(), CITIES, &CITY_SCORES), all);
    assert_eq!(places(geocode().with_min_score(PLACE_SCORE).unwrap(), CITIES, &CITY_SCORES), sure);
    assert_eq!(places(linker(), CITIES, &CITY_SCORES), all);
    assert_eq!(places(linker().with_min_score(PLACE_SCORE).unwrap(), CITIES, &CITY_SCORES), sure);
    let vote = DocumentRegionAnnotator::new;
    assert_eq!(countries(vote(), CITIES, &CITY_SCORES), ["FR", "NO", "US"]);
    assert_eq!(countries(vote().with_min_score(PLACE_SCORE).unwrap(), CITIES, &CITY_SCORES), ["NO", "US"]);
}

/// The entities can be those of a model, which gives names of its own.
#[test]
fn a_doubtful_place_is_counted_once_and_not_in_the_name_of_a_person() {
    let names = |text: &str, given: &[(&str, &str, f64)]| -> Vec<String> {
        let mut doc = document(text, given);
        let vote = DocumentRegionAnnotator::new().with_country_names().with_min_score(PLACE_SCORE).unwrap();
        let steps = Analyzer::builder().given(Key::<Entities>::DEFAULT).add(geocode());
        let analyzer = steps.add(DocumentCountryAnnotator::new(vote)).build().unwrap();
        analyzer.run(std::slice::from_mut(&mut doc)).remove(0).unwrap();
        let names = &doc.get::<CountryEvidence>().unwrap().names;
        let shown = names.iter().filter(|n| n.is_shown());
        shown.map(|n| format!("{} {}+{}", n.country, n.sure, n.doubtful)).collect()
    };
    let paris = ("Paris", "location", 0.3);
    let madrid = ("Madrid", "location", 0.3);
    assert_eq!(names("Paris Hilton left Madrid.", &[paris, madrid]), ["ES 0+1", "FR 0+1"]);
    let person = ("Paris Hilton", "person", 0.9);
    assert_eq!(names("Paris Hilton left Madrid.", &[person, paris, madrid]), ["ES 0+1"]);
    assert_eq!(names("Madrid met Paris Hilton.", &[madrid, person, paris]), ["ES 0+1"]);
    assert_eq!(names("It rained in Barcelona and Madrid.", &[("Barcelona", "location", 0.9), madrid]), ["ES 1+1"]);
    // One of less than a million people is a name first.
    assert_eq!(names("Paris Hilton left Oslo.", &[paris, ("Oslo", "location", 0.3)]), ["FR 0+1"]);
    assert_eq!(names("It rained in Oslo.", &[("Oslo", "location", 0.9)]), ["NO 1+0"]);
    // The family name of a first name, and a city that is too large for one.
    assert_eq!(names("Anna Oslo left.", &[("Oslo", "location", 0.9)]), [""; 0]);
    assert_eq!(names("Anna Madrid left.", &[("Madrid", "location", 0.9)]), ["ES 1+0"]);
    // A model can find a name in another one.
    let kansas = [("Kansas City", "location", 0.9), ("Kansas", "location", 0.9)];
    assert_eq!(names("It rained in Kansas City.", &kansas), ["US 1+1"]);
    // The step reads this one itself, and as two countries.
    assert_eq!(names("It rained in Georgia.", &[("Georgia", "location", 0.3)]), ["GE 0+1", "US 0+1"]);
    // A country and a large city by one name.
    assert_eq!(names("It rained in Singapore.", &[("Singapore", "location", 0.3)]), ["SG 0+1"]);
    assert_eq!(names("It rained in New Mexico.", &[("Mexico", "location", 0.3)]), ["US 0+1"]);
    // This one is a city in Uruguay too.
    assert_eq!(names("It rained in Florida.", &[("Florida", "location", 0.3)]), ["US 0+1"]);
}

#[test]
fn a_least_score_outside_0_to_1_is_refused_by_each_step() {
    for score in [f64::NAN, -0.1, 1.1, f64::INFINITY] {
        let refused = [
            CountryAnnotator::new().with_min_score(score).err(),
            DocumentRegionAnnotator::new().with_min_score(score).err(),
            geocode().with_min_score(score).err(),
            linker().with_min_score(score).err(),
        ];
        for error in refused {
            let error = error.expect("a score outside 0 to 1").to_string();
            assert!(error.contains(&score.to_string()) && error.contains("0 to 1"), "{error}");
        }
    }
    assert!(geocode().with_min_score(1.0).is_ok());
}

#[test]
fn the_vote_knows_more_country_names_when_asked() {
    let text = "Florida and Queensland, an Australian of Turkey and Texas";
    let given = [
        ("Florida", "location", 0.9),
        ("Queensland", "location", 0.9),
        ("Australian", "nationality", 0.6),
        ("Turkey", "location", 0.9),
        ("Texas", "person", 0.9),
    ];
    let vote = DocumentRegionAnnotator::new;
    assert_eq!(countries(vote(), text, &given), ["UY"]);
    // 0.95 for each name and 0.70 for the nationality word, whose score is
    // less than that of a place.
    let shares = [("AU".to_string(), 0.46), ("TR".to_string(), 0.27), ("US".to_string(), 0.27)];
    assert_eq!(votes(vote().with_country_names().with_min_score(PLACE_SCORE).unwrap(), text, &given), shares);
    // A city keeps its vote, and so does a name only the table knows.
    let given = [("Boston", "location", 0.9), ("Bosnia & Herzegovina", "location", 0.9)];
    let text = "Boston, Bosnia & Herzegovina";
    assert_eq!(countries(vote().with_country_names(), text, &given), ["BA", "US"]);
    assert_eq!(countries(vote(), text, &given), ["BA", "US"]);
    // A nationality word that is none, and a name in another type.
    let given = [("Boston", "nationality", 0.9), ("Kenya", "nationality", 0.9)];
    for step in [vote(), vote().with_country_names()] {
        assert_eq!(countries(step, "Boston Kenya", &given), Vec::<String>::new());
    }
}

#[test]
fn the_types_the_caller_names_stay_with_the_options() {
    let step = DocumentRegionAnnotator::with_location_types(["person"]).unwrap().with_country_names();
    let given = [("Texas", "person", 0.9), ("Norway", "location", 0.9)];
    assert_eq!(countries(step, "Texas, Norway", &given), ["US"]);
}

#[test]
fn a_country_name_is_resolved_in_its_country_alone() {
    let text = "Florida, Armenia, Singapore; Ontario, California. Boston";
    let names = ["Florida", "Armenia", "Singapore", "Ontario", "Boston"].map(|name| (name, "location", 0.9));
    assert_eq!(places(geocode(), text, &names), ["Florida", "Armenia", "Singapore", "Ontario", "Boston"]);
    assert_eq!(places(geocode().with_country_names(), text, &names), ["Singapore", "Ontario", "Boston"]);
}

#[test]
fn only_an_option_changes_the_hash_of_a_step() {
    static STEPS: OnceLock<(Geocode, Linker)> = OnceLock::new();
    let (geocoder, linker_step) = STEPS.get_or_init(|| (geocode(), linker()));
    let vote = DocumentRegionAnnotator::new;
    // The hash of the one label `location`, as before the options.
    assert_eq!(vote().config_hash(), HASH_OF_THE_VOTE);
    let votes = [
        vote().config_hash(),
        vote().with_min_score(0.5).unwrap().config_hash(),
        vote().with_min_score(0.6).unwrap().config_hash(),
        vote().with_country_names().config_hash(),
        vote().with_country_names().with_min_score(0.5).unwrap().config_hash(),
    ];
    let geocodes = [
        geocoder.config_hash(),
        geocode().with_min_score(0.5).unwrap().config_hash(),
        geocode().with_min_score(0.6).unwrap().config_hash(),
        geocode().with_country_names().config_hash(),
        geocode().with_country_names().with_min_score(0.5).unwrap().config_hash(),
    ];
    let linkers = [
        linker_step.config_hash(),
        linker().with_min_score(0.5).unwrap().config_hash(),
        linker().with_min_score(0.6).unwrap().config_hash(),
    ];
    for hashes in [&votes[..], &geocodes, &linkers] {
        for (i, hash) in hashes.iter().enumerate() {
            assert!(!hashes[..i].contains(hash), "{i} of {hashes:?}");
        }
    }
    assert_eq!(vote().with_min_score(0.0).unwrap().config_hash(), votes[0]);
    assert_eq!(geocode().with_min_score(0.0).unwrap().config_hash(), geocodes[0]);
    assert_eq!(linker().with_min_score(0.0).unwrap().config_hash(), linkers[0]);
}
