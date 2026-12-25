//! The names of organisations and people around a place: a second reading of
//! the same words, beside the place.

use turbo_analysis::{Analyzer, Annotator, Document};
use turbo_analysis_layers::Entities;
use turbo_geo::{BundledGazetteer, NameAnnotator, NameFinder, NameKind, NamePolicy, NameScratch, PLACE_SCORE};
use turbo_glossary::ImageBuf;
use turbo_tokenize::uax29::UntypedWordTokenizer;

/// An entity: its words, its kind and its score.
type Row = (&'static str, &'static str, f64);

const ORG: f64 = 0.77;
const PERSON: f64 = 0.57;

fn bundled() -> NameFinder<'static> {
    static IMAGE: std::sync::OnceLock<ImageBuf> = std::sync::OnceLock::new();
    let image = IMAGE.get_or_init(|| ImageBuf::copy_from(&BundledGazetteer::get().name_image().unwrap()));
    NameFinder::from_bytes(image.bytes()).unwrap()
}

/// The organisations and people of `text`.
fn around(text: &str) -> Vec<&str> {
    let mut found = Vec::new();
    bundled().find_in_prose(text, &mut NameScratch::new(), &mut found);
    found.iter().filter(|m| m.kind != NameKind::Location).map(|m| &text[m.span.range()]).collect()
}

fn check(rows: &[(&str, &[&str])]) {
    for (text, want) in rows {
        assert_eq!(around(text), *want, "{text:?}");
    }
}

fn analyzed(step: NameAnnotator, text: &str) -> Document {
    let mut doc = Document::new(text);
    let analyzer = Analyzer::builder().add(UntypedWordTokenizer::default()).add(step).build().unwrap();
    analyzer.run(std::slice::from_mut(&mut doc)).remove(0).unwrap();
    doc
}

fn entities(step: NameAnnotator, text: &str) -> Vec<(String, String, f64)> {
    let doc = analyzed(step, text);
    let e = doc.get::<Entities>().unwrap();
    let rows = e.spans.iter().zip(&e.kind).zip(&e.score);
    rows.map(|(((_, s), &k), &p)| (text[s.range()].to_string(), e.kinds.label(k).to_string(), p)).collect()
}

fn prose() -> NameAnnotator {
    NameAnnotator::new(bundled()).with_policy(NamePolicy::Prose).with_both_readings()
}

/// Each form the rules read, with both readings, their spans, kinds and
/// scores.
#[test]
fn a_place_in_a_longer_name_gives_both() {
    let rows: [(&str, &[Row]); 7] = [
        // The place, and a word that ends an organisation's name.
        (
            "He wrote for the Nottingham Journal.",
            &[("Nottingham", "location", 0.19), ("Nottingham Journal", "organization", ORG)],
        ),
        (
            "She studied at Glasgow School of Art.",
            &[("Glasgow", "location", 0.19), ("Glasgow School of Art", "organization", ORG)],
        ),
        // The word that starts it, `of` and the place, which is one as before.
        (
            "She works at the University of Leeds.",
            &[("University of Leeds", "organization", ORG), ("Leeds", "location", 0.80)],
        ),
        // A title, a first name, both.
        ("Then Lord Halifax rose.", &[("Lord Halifax", "person", PERSON), ("Halifax", "location", 0.01)]),
        ("Then Jack Lawton rose.", &[("Jack Lawton", "person", PERSON), ("Lawton", "location", 0.01)]),
        ("Then Mr. Jack Lawton rose.", &[("Mr. Jack Lawton", "person", PERSON), ("Lawton", "location", 0.01)]),
        // The same words, where the text gives the name to a person elsewhere.
        (
            "Lady Warwick rose. Warwick laughed.",
            &[
                ("Lady Warwick", "person", PERSON),
                ("Warwick", "location", 0.01),
                ("Warwick", "location", 0.01),
                ("Warwick", "person", PERSON),
            ],
        ),
    ];
    for (text, want) in rows {
        let want: Vec<_> = want.iter().map(|&(name, kind, p)| (name.to_string(), kind.to_string(), p)).collect();
        assert_eq!(entities(prose(), text), want, "{text:?}");
    }
}

#[test]
fn a_caller_can_have_the_places_and_no_other_name() {
    let text = "Lord Halifax left the University of Leeds for the Boston Globe in Paris.";
    let all = entities(prose(), text);
    assert_eq!(all.len(), 7, "{all:?}");
    let of = |kind: &str| all.iter().filter(|e| e.1 == kind).cloned().collect::<Vec<_>>();
    let (places, organisations) = (of("location"), of("organization"));
    assert_eq!((places.len(), organisations.len()), (4, 2));
    assert_eq!(entities(prose().with_kinds(&[NameKind::Location]), text), places);
    assert_eq!(entities(prose().with_kinds(&[NameKind::Organization; 2]), text), organisations);
    let two = [NameKind::Person, NameKind::Location];
    assert_eq!(entities(prose().with_kinds(&two), text).len(), 5);
    assert_eq!(entities(prose().with_kinds(&[]), text), []);
    // None of the longer names is as sure as a place.
    let sure: Vec<_> = places.iter().filter(|e| e.2 >= PLACE_SCORE).cloned().collect();
    assert_eq!(entities(prose().with_min_score(PLACE_SCORE), text), sure);
    // A caller that asks for no more gets the same, and for a longer name
    // the least score has to go down too.
    let plain = || NameAnnotator::new(bundled()).with_policy(NamePolicy::Prose);
    assert_eq!(entities(plain(), text), sure);
    let organisation = &[NameKind::Organization];
    assert_eq!(entities(plain().with_kinds(organisation), text), []);
    assert_eq!(entities(plain().with_kinds(organisation).with_min_score(ORG), text), organisations);
    assert_eq!(entities(plain().with_min_score(0.0), text), places);
    let hash = |step: NameAnnotator| step.config_hash();
    assert_ne!(hash(prose()), hash(prose().with_kinds(&[NameKind::Location])), "a graph names the kinds");
    let organisations = [NameKind::Organization; 2];
    assert_eq!(hash(prose().with_kinds(&organisations)), hash(prose().with_kinds(&organisations[1..])));
    // The other policy has no longer names, and a graph says when it is
    // asked for them alone.
    let every = || NameAnnotator::new(bundled());
    assert_eq!(entities(every().with_kinds(&organisations), text), []);
    assert_ne!(hash(every()), hash(every().with_kinds(&organisations)));
    assert_eq!(hash(every()), hash(every().with_min_score(0.0).with_kinds(&[NameKind::Location])));
    let all = NamePolicy::All;
    for step in [NameAnnotator::new(bundled()), prose().with_policy(all)] {
        let doc = analyzed(step, text);
        let every = doc.get::<Entities>().unwrap();
        assert!(every.kind.len() == 4 && every.kind.iter().all(|&k| every.kinds.label(k) == "location"));
    }
}

#[test]
fn an_organisation_goes_from_its_first_word_to_its_last() {
    check(&[
        // Over the words that such names go on with.
        ("The Oxford University Press office closed.", &["Oxford University Press"]),
        ("The Dover Area School District won.", &["Dover Area School District"]),
        ("the Boston Symphony Orchestra played", &["Boston Symphony Orchestra"]),
        ("He bought Columbia Pictures Entertainment Inc. in May.", &["Columbia Pictures Entertainment Inc"]),
        ("At Boston University School of Medicine they", &["Boston University School of Medicine"]),
        ("The London School of Economics and Law", &["London School of Economics"]),
        ("The New York Institute of Modern Art closed", &["New York Institute of Modern Art"]),
        ("The Atlanta Journal-Constitution wrote", &["Atlanta Journal-Constitution"]),
        ("The London School\nof\nEconomics closed.", &["London School\nof\nEconomics"]),
        // And no further.
        ("The Boston Globe Monday edition", &["Boston Globe"]),
        ("The Boston Globe press room", &["Boston Globe"]),
        ("The Boston Globe of today", &["Boston Globe"]),
        ("The Boston Globe’s News Service", &["Boston Globe"]),
        ("The Boston Globe, News of the day", &["Boston Globe"]),
        ("The Boston Globe-based writer", &["Boston Globe"]),
        // Without the mark that closes a quotation or a possessive.
        ("He called 'the Glasgow School of Art' a gem.", &["Glasgow School of Art"]),
        ("He called \u{2018}the Glasgow School of Art\u{2019} a gem.", &["Glasgow School of Art"]),
        (
            "The Glasgow School of Arts' trustees, the Glasgow School of Art's'' roof",
            &["Glasgow School of Arts", "Glasgow School of Art"],
        ),
        ("THE GLASGOW SCHOOL'S ROOF", &["GLASGOW SCHOOL"]),
        ("'He called it 'the Glasgow School of Art'' he said.", &["Glasgow School of Art"]),
        // Also on the word that shows the organisation.
        ("He read 'The New York Times' today.", &["New York Times"]),
        ("He read \u{2018}The New York Times\u{2019} today.", &["New York Times"]),
        ("the 'Columbia University' sign", &["Columbia University"]),
        ("the 'University of Leeds' sign", &["University of Leeds"]),
        ("he read 'the boston globe' today", &["boston globe"]),
        ("The Boston University School of Arts' Museum", &["Boston University School of Arts"]),
        // Before `of`, with words of the name before those.
        ("The University of Chicago Press closed.", &["University of Chicago Press"]),
        ("The Federal Reserve Bank of New York acted.", &["Federal Reserve Bank of New York"]),
        ("The Boys & Girls Clubs of Indianapolis met.", &["Boys & Girls Clubs of Indianapolis"]),
        ("At University of Leeds they met.", &["University of Leeds"]),
        ("the big Bank of Leeds", &["Bank of Leeds"]),
        // It goes on four times at most, on a line of any length.
        ("Dover School Board Trust Fund Group Press", &["Dover School Board Trust Fund Group"]),
        // The longest of two that share words.
        ("The Lord Halifax Bank of Leeds closed.", &["Lord Halifax Bank of Leeds"]),
        ("The Bank of Leeds’s News office", &["Bank of Leeds"]),
        ("One Two Three Four Bank of Leeds", &["Three Four Bank of Leeds"]),
        ("GRAND\nBank of Leeds", &["Bank of Leeds"]),
        ("a university of leeds that", &["university of leeds"]),
        ("he reads the boston globe magazine.", &["boston globe magazine"]),
        // No organisation: a town, a part of one, a word.
        ("The City of Leeds and the streets of Leeds, north of Leeds", &[]),
        ("The bank of Leeds, a museum in Leeds, School, Leeds", &[]),
        ("The School in Leeds and the Museum near Leeds", &[]),
        ("Of Leeds they know little, and of\n\nLeeds", &[]),
    ]);
}

/// Each word that a name goes on with, and each one before `of` that starts
/// one.
#[test]
fn an_organisation_has_each_word_of_the_lists() {
    const GOES_ON: &str = "Agency Association Bank Board Bureau Center Centre Club Commission Committee Council \
        Department District Division Entertainment Faculty Foundation Fund Group Holdings Hospital International \
        Library Magazine Museum Network News Press Review School Service Services Society Studios Syndicate System \
        Systems Team Trust Union";
    const BEFORE_OF: &str = "Academy Archdiocese Authority Bank Club Clubs College Diocese Institute League Museum \
        Orchestra Polytechnic School University";
    assert_eq!((GOES_ON.split_whitespace().count(), BEFORE_OF.split_whitespace().count()), (40, 15));
    for word in GOES_ON.split_whitespace() {
        let name = format!("Boston Globe {word}");
        assert_eq!(around(&format!("The {name} closed.")), [name]);
    }
    for word in BEFORE_OF.split_whitespace() {
        let name = format!("{word} of Leeds");
        assert_eq!(around(&format!("The {name} closed.")), [name]);
    }
}

#[test]
fn a_person_goes_from_the_first_title_to_the_family_name() {
    check(&[
        ("Then Prime Minister Eliza Warwick rose.", &["Prime Minister Eliza Warwick"]),
        ("Then Edward James Lawton rose.", &["Edward James Lawton"]),
        ("told Jack Lawton and Dr. Ogden", &["Jack Lawton", "Dr. Ogden"]),
        ("On Monday Captain Ogden left", &["Captain Ogden"]),
        ("My uncle Jack Lawton and Attorney Jack Lawton", &["Jack Lawton", "Jack Lawton"]),
        ("Miss London smiled. London is big.", &["Miss London"]),
        ("‘Jack Lawton!’", &["Jack Lawton"]),
        ("Mr.\nOgden left", &["Mr.\nOgden"]),
        ("Mr. Ogden's house", &["Mr. Ogden"]),
        // A first name after a title goes on to the family name.
        ("Then President George Bush rose.", &["President George Bush"]),
        ("Then Gov. George E. Pataki rose.", &["Gov. George E. Pataki"]),
        ("Then Mr. George laughed.", &["Mr. George"]),
        ("'Then President George Bush' he read, President George Bush\u{2019}", &["President George Bush"; 2]),
        ("Then Mr. George  Bush, Mr. George E", &["Mr. George", "Mr. George"]),
        ("Then Mr. Ogden Monday left", &["Mr. Ogden"]),
        ("Yours, John Brandon Executive Director", &["John Brandon"]),
        // No person, by the rules of the places.
        ("Alice left. Reading is fun. We met in Halifax.", &[]),
    ]);
}

/// A place that shares only a part of its words with the longer name keeps
/// that one out, so names lie inside one another or apart.
#[test]
fn the_longer_names_and_the_places_do_not_cross() {
    let rows: [(&str, &[(&str, &str)]); 2] = [
        // Council Bluffs is a city, and no part of a council's name.
        ("The Dover College Council Bluffs office", &[("Dover", "location"), ("Council Bluffs", "location")]),
        // Both cities are read as parts of a school's name; the first has it.
        (
            "The Boston Cambridge School closed.",
            &[("Boston", "location"), ("Boston Cambridge School", "organization"), ("Cambridge", "location")],
        ),
    ];
    for (text, want) in rows {
        let found = entities(prose(), text);
        assert_eq!(found.iter().map(|e| (&*e.0, &*e.1)).collect::<Vec<_>>(), want, "{text:?}");
    }
}
