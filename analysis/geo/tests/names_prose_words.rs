//! The words the place-name rules read, each in a text of its own, and the
//! edges of the rules that count words or letters.

use turbo_geo::{BundledGazetteer, NameFinder, NameScratch};
use turbo_glossary::ImageBuf;

fn places(text: &str) -> Vec<&str> {
    static IMAGE: std::sync::OnceLock<ImageBuf> = std::sync::OnceLock::new();
    let image = IMAGE.get_or_init(|| ImageBuf::copy_from(&BundledGazetteer::get().name_image().unwrap()));
    let finder = NameFinder::from_bytes(image.bytes()).unwrap();
    let mut found = Vec::new();
    finder.find_in_prose(text, &mut NameScratch::new(), &mut found);
    found.iter().map(|m| &text[m.span.range()]).collect()
}

#[track_caller]
fn check(rows: &[(&str, &[&str])]) {
    for (text, want) in rows {
        assert_eq!(places(text), *want, "{text:?}");
    }
}

#[test]
fn every_title_makes_a_person() {
    const TITLES: &str = "Admiral Baron Baroness Captain Chairman Colonel Commander Congressman Countess Dame Doctor \
                          Duchess Emperor Empress Father Frau General Governor Grandma Herr Inspector Judge Justice \
                          King Lady Lieutenant Lord Madame Mademoiselle Master Minister Miss Mister Monsieur Mother \
                          President Prince Princess Professor Queen Representative Reverend Secretary Senator Sergeant \
                          Sir Sister Uncle Capt. Col. Dr. Gen. Gov. Lt. Mme. Mr. Mrs. Ms. Prof. Rep. Rev. Sen. Sgt. Mr";
    for title in TITLES.split(' ') {
        let text = format!("Then {title} Lawton spoke.");
        assert_eq!(places(&text), [""; 0], "{text:?}");
        let text = format!("Then {} Lawton spoke.", title.to_lowercase());
        assert_eq!(places(&text), ["Lawton"], "{text:?}");
    }
}

#[test]
fn an_office_has_the_word_of_a_title_and_no_name() {
    check(&[
        ("Department of Justice Warwick, Office of the Governor Dover", &["Warwick", "Dover"]),
        ("the Prime Minister Warwick", &["Warwick"]),
        ("the wife of Captain Warwick, the Reverend Ogden, General Lord Dover", &[]),
    ]);
}

#[test]
fn a_persons_name_starts_at_a_line_or_a_quotation_mark() {
    check(&[
        ("They left Oslo\nMr. Warwick stayed.", &["Oslo"]),
        ("He cried: 'Jack Warwick!'", &[]),
        ("Church of St. Edward Dover", &["Dover"]),
        // The first name is that of a place, too, and has a title.
        ("Mrs. Florence Warwick", &[]),
    ]);
}

#[test]
fn a_list_goes_on_with_a_word_but_not_with_a_person() {
    check(&[
        ("We like Boston and Phoenix a lot.", &["Boston", "Phoenix"]),
        ("Lady Warwick rose. Oslo and Warwick agreed.", &["Oslo"]),
        ("the Oslo Port Traffic Authority", &[]),
    ]);
}

#[test]
fn a_person_or_a_skill_follows_these_words_and_at() {
    const WORDS: &str = "aimed anger angry bad best better fired frowned gaze gazed gazing glance glanced glancing glared \
                         glares good grinned laugh laughed laughing look looked looking looks mad nodded nods peered \
                         point pointed pointing points screamed shouted smile smiled smiling snapped sneered stare \
                         stared staring stones swore up waved winked yelled";
    for word in WORDS.split(' ') {
        let text = format!("It was {word} at Reading then.");
        assert_eq!(places(&text), [""; 0], "{text:?}");
    }
    check(&[("It was held at Reading then.", &["Reading"])]);
}

#[test]
fn a_form_that_people_stand_in_ends_with_the_name() {
    check(&[
        ("We visited Cologne last year.", &["Cologne"]),
        ("We visited Cologne's mother. He went to Cologne-born friends.", &[]),
    ]);
}

#[test]
fn what_a_city_is_said_to_be_takes_three_words() {
    check(&[
        ("Mobile is a very large old city.", &["Mobile"]),
        ("Mobile is a very very large old city.", &[]),
        ("Mobile was one of the first towns.", &["Mobile"]),
        // And the name of a country four.
        ("Reading, British Indian Ocean Territory", &["Reading"]),
    ]);
}

#[test]
fn a_field_ends_at_the_last_colon() {
    check(&[
        ("Office: City: Boston\nTimes and places", &["Boston"]),
        ("He met them all in the lab: Boston\nTimes", &[]),
        ("A. Boston\nTimes and places", &["Boston"]),
    ]);
}

#[test]
fn a_line_without_capitals_keeps_the_rules_for_one_word() {
    check(&[
        // Three letters or more, and the words of other languages.
        ("flights to bo, in bo, near ye", &[]),
        ("he sat in van and near leo", &[]),
        ("leo, burkina faso", &["leo"]),
        ("offices in lima, cali and medan", &["lima", "cali", "medan"]),
        // `to` is evidence, and a large city is seldom a person.
        ("then back to oslo", &["oslo"]),
        ("then back to houston", &["houston"]),
        ("then back to charlotte", &[]),
        ("reading, uk; nice, usa", &["reading", "nice"]),
        // An article that English has as it is, too.
        ("las vegas is hot. los angeles is big. la victoria", &["las vegas", "los angeles"]),
    ]);
}
