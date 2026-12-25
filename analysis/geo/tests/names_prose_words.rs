//! The words the place-name rules read, each in a text of its own, and the
//! edges of the rules that count words or letters.

use turbo_geo::{BundledGazetteer, NameFinder, NameScratch, PLACE_SCORE};
use turbo_glossary::ImageBuf;

fn places(text: &str) -> Vec<&str> {
    static IMAGE: std::sync::OnceLock<ImageBuf> = std::sync::OnceLock::new();
    let image = IMAGE.get_or_init(|| ImageBuf::copy_from(&BundledGazetteer::get().name_image().unwrap()));
    let finder = NameFinder::from_bytes(image.bytes()).unwrap();
    let mut found = Vec::new();
    finder.find_in_prose(text, &mut NameScratch::new(), &mut found);
    found.iter().filter(|m| m.score >= PLACE_SCORE).map(|m| &text[m.span.range()]).collect()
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

/// A title that may end the name of a street or an office, and a first name,
/// after each word that a sentence starts with, and after what belongs to it.
#[test]
fn a_persons_name_starts_after_these_words() {
    const STARTS: &str = "A About After Again Also Although And April Are As Ask At August Aye Because Before Both But By Can \
        Could Dear December Did Do Does Even February Finally For Friday From Had Has He Hello Her Here Hi \
        His How However I If In Is It January July June Later Let Like March May Maybe Meanwhile Meet Monday \
        My No Not November Now October Of Old On Once Only Or Our Perhaps Please Poor Said Saturday \
        September She Should Since So Still Sunday Tell Than Thank Thanks That The Their Then There These \
        They This Though Thursday Thus To Today Tuesday Under Unless Until Was We Wednesday Were What When \
        Where While Who Why Will With Would Yes Yesterday Yet Young Your";
    const RANKS: &str = "Acting Assistant Associate Attorney Brigadier Chief Crown Defence Defense Democratic Deputy District \
        Finance First Foreign Former Interior Major Prime Rear Republican Staff Vice";
    const JOBS: &str = "Actor Actress Architect Artist Attorney Aunt Author Ceo Coach Comedian Cousin Designer Detective \
        Director Editor Grandpa Journalist Lawyer Manager Mayor Officer Painter Pastor Poet Singer Spokesman \
        Spokeswoman Striker Writer";
    let before = |words: &'static str, name: &'static str| words.split(' ').map(move |word| format!("{word} {name}"));
    let titles = before(STARTS, "Captain Ogden spoke.").chain(before(RANKS, "Captain Ogden spoke."));
    let first_names = before(STARTS, "Jack Lawton spoke.").chain(before(JOBS, "Jack Lawton spoke."));
    for text in titles.chain(first_names) {
        assert_eq!(places(&text), [""; 0], "{text:?}");
    }
    check(&[
        // Not after another capital, nor the word of the other list.
        ("Burger Captain Ogden, Burger Jack Lawton", &["Ogden", "Lawton"]),
        ("Coach Captain Ogden", &["Ogden"]),
        ("Lt. Gen. Ogden, Prof Capt Lawton, Captain Dr. Warwick, Lt Jack Pendleton", &[]),
    ]);
}

#[test]
fn a_title_that_ends_no_other_name_makes_a_person_after_any_word() {
    const TITLES: &str = "Frau Herr Lady Madame Mademoiselle Miss Mister Mme. Monsieur Mr. Mrs. Ms. Sir";
    for title in TITLES.split(' ') {
        let text = format!("In Chapter 3 {title} Ogden sat, and Chief Clerk {title} Lawton. Ogden was tired.");
        assert_eq!(places(&text), [""; 0], "{text:?}");
    }
    check(&[
        ("In 2019 General Ogden retired. On May 5 Jack Lawton did.", &[]),
        ("9 Dr Dover, Room 12 Captain Ogden", &["Dover", "Ogden"]),
        ("He met Mr.\nOgden, Ms.\nWarwick and Mrs\r\nLawton, and Ogden laughed.", &[]),
        ("He met Mr.\n\nOgden. The Captain\nLawton", &["Ogden", "Lawton"]),
    ]);
}

#[test]
fn an_office_has_the_word_of_a_title_and_no_name() {
    check(&[
        ("Department of Justice Warwick, Office of the Governor Dover", &["Warwick", "Dover"]),
        ("the Prime Minister Warwick, the chairman of the board", &["Warwick"]),
        ("Office of the Chairman Warwick, Office of the President Dover", &["Warwick", "Dover"]),
        ("Office of the Secretary Warwick, Office of the Minister Dover", &["Warwick", "Dover"]),
        ("Prime Minister Warwick, Attorney General Lawton and President Ogden", &[]),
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

#[test]
fn a_name_goes_on_only_on_its_line_and_not_where_each_word_has_a_capital() {
    check(&[
        ("We met at Mobile World Congress. He went to Bath & Body Works.", &[]),
        ("We visited Shanghai\nBeijing was next.", &["Shanghai", "Beijing"]),
        ("He went to Phoenix\nThen he left.", &["Phoenix"]),
        ("We went to Phoenix I think. He went to Phoenix I.", &["Phoenix", "Phoenix"]),
        ("He went to Phoenix Iron Works.", &[]),
        ("WE WENT TO PHOENIX LAST WEEK", &["PHOENIX"]),
        ("VISIT PHOENIX TODAY", &["PHOENIX"]),
        ("We Visited Phoenix Last Week", &["Phoenix"]),
        ("Visit Phoenix Iron Works.", &[]),
    ]);
}

#[test]
fn a_refused_name_leaves_the_names_beside_and_inside_it() {
    check(&[("Nice Paris, and in new York City", &["Paris"]), ("Same London fog", &["London"])]);
}

/// A large city after a title and a first name is a person's name in the rest
/// of the text too, unless the text shows it as a place, and so is one after
/// a title here and a first name there. After one of the two alone it is a
/// person's there and nowhere else.
#[test]
fn a_title_and_a_first_name_make_a_person_of_a_large_city() {
    check(&[
        ("Sir Walter Raleigh was a poet. Raleigh was tired.", &[]),
        ("Admiral Christopher Columbus sailed. Columbus was born in Genoa.", &["Genoa"]),
        ("Mr. Jack Houston lives in Houston. Houston is hot.", &["Houston"]),
        ("Dr. Mary Ellen Raleigh spoke. Raleigh left.", &[]),
        ("Senator Mary Jane Ellen Oslo spoke. Oslo left.", &[]),
        ("Queen Mary Jane London", &["London"]),
        ("Mr. Jack met Jane Oslo. Oslo is cold.", &["Oslo"]),
        ("Ms. Oslo came. Jack Oslo came. We met in Oslo. Oslo is cold.", &["Oslo", "Oslo"]),
        // A title in capitals is one before a name in capitals.
        ("MS Jack London sailed. London is big.", &["London"]),
        ("MR JACK LONDON CAME. LONDON LEFT.", &[]),
        ("Mr. Oslo came. Oslo is cold.", &["Oslo"]),
        ("Jack London wrote it. London is big.", &["London"]),
        // One that is a name of people as well is a person's in all the text.
        ("Whitney Houston sang in Houston. Houston cheered.", &["Houston"]),
        ("Queen Mary Houston sailed.", &[]),
        ("Queen Mary London, Prince Charles Boston, Lord Nelson Oslo", &["London", "Boston", "Oslo"]),
        ("King Charles London, Princess Mary Oslo", &["London", "Oslo"]),
    ]);
}

/// Each word of the lists that decide on organisations over a line break,
/// each mark and each space.
#[test]
fn an_organisations_name_over_a_line_break() {
    for word in ["Authority", "College", "Company", "Exchange", "Institute", "School", "University"] {
        let one = format!("They moved to Boston\n{word} is on Monday.");
        assert_eq!(places(&one), ["Boston"], "{one:?}");
        for mark in [".", ",", ";", ")"] {
            let ended = format!("(We went to the Boston\n{word}{mark} and left");
            assert_eq!(places(&ended), [""; 0], "{ended:?}");
        }
    }
    for next in ["are", "by", "college", "have", "of", "were"] {
        let text = format!("They lived near Boston\nSchools {next} open. The Boston\nTimes {next} here.");
        assert_eq!(places(&text), ["Boston", "Boston"], "{text:?}");
    }
    check(&[
        ("The Boston\tTimes, the Boston\n\tTimes and the Boston \nTimes", &["Boston", "Boston"]),
        ("a report by the Boston\nTimes today", &[]),
    ]);
}

#[test]
fn words_of_another_language_after_its_prepositions() {
    for preposition in ["en", "\u{e0}", "em", "nach", "aus", "naar", "uit"] {
        let text = format!("vive {preposition} la paz, {preposition} paro, {preposition} oslo");
        assert_eq!(places(&text), ["oslo"], "{text:?}");
    }
    for name in ["alta", "nome", "potenza", "salto", "tete"] {
        // After an English word, too; a state or a country is enough.
        let text = format!("in {name}. we live near {name}. {name}, usa.");
        assert_eq!(places(&text), [name], "{text:?}");
    }
    check(&[
        ("dans les trois rivi\u{e8}res, les sept iles, em loja, en manta, en montes claros, en son la", &[]),
        ("we live in loja, in manta and in montes claros", &["loja", "manta", "montes claros"]),
        ("in campo grande", &["campo grande"]),
        ("the les cayes road, a son la road", &[]),
        ("in les cayes, in son la", &["les cayes", "son la"]),
    ]);
}

#[test]
fn a_family_name_and_a_first_name_need_more_than_a_verb() {
    check(&[
        (
            "He went to Medina. We visited Mendoza, she visited Rosario. We visited Trujillo.",
            &["Medina", "Mendoza", "Rosario", "Trujillo"],
        ),
        ("We visited Castro. We visited Lancaster.", &[]),
        ("Allen Lawton, Dale Ogden and Sue Warwick came.", &[]),
    ]);
    for look in ["barked", "beamed", "lunged", "is excellent", "is great", "is skilled"] {
        let text = format!("She {look} at Reading.");
        assert_eq!(places(&text), [""; 0], "{text:?}");
    }
}
