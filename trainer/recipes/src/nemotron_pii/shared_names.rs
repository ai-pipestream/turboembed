//! Project-written sentences on names a person and a city share (#2398),
//! added to the `Nemotron-PII` training mix as `nemotron-pii-names`.
//!
//! The head trained on `Nemotron-PII` alone reads a capitalized name at
//! a sentence's start by the name, not by the sentence: `Paris won the
//! race` is a city and `Paris is lovely in the spring` a first name. The
//! sentences here put the same names in both roles, as a subject and as
//! an object, with and without a preposition before them, so the words
//! around a name decide. Each document is a few sentences drawn by a
//! fixed generator from the lists below, some joined into one so a name
//! also stands inside a sentence, and it draws most names from three
//! shared ones, so the same name is a person and a city in one document
//! as in the memos; a person is labelled
//! `first_name` and a city `city`, and nothing else in a sentence is of
//! any `Nemotron-PII` type (no dates, times, jobs or companies).
//!
//! The names of the three person-name memos that score the head
//! (`places-person-names.txt` and its `-2` and `-3` of `turbo-pii`) are
//! left out, and no sentence of the memos is used, so
//! the memos stay held out. Nor is any name of the single sentences of
//! the real-head gate (`pii_shared_name_sentences.rs` of `turbo-tagger`).
//!
//! The name lists and the sentence templates are cut into three parts
//! ([`Part`]): training, development and a frozen holdout, which share
//! no name and no template. The holdout is not part of the corpus; it
//! is checked in as a memo pair under `analysis/pii/tests/data/human-eval`
//! ([`HOLDOUT_TEXT`], [`HOLDOUT_LABELS`]) for scoring a candidate once
//! after selection on development (#2596).

use crate::Result;
use crate::corpus::Sentence;

use super::spans;

/// Documents added to the training split.
pub const TRAIN_DOCUMENTS: usize = 6_000;
/// Documents added to the development split.
pub const DEV_DOCUMENTS: usize = 600;

/// Names a person and a city share. None is a name of the memos or of
/// the single sentences of `pii_shared_name_sentences`.
pub const SHARED: [&str; 35] = [
    "Abilene",
    "Alexandria",
    "Augusta",
    "Aurora",
    "Bethany",
    "Beverly",
    "Bristol",
    "Brooklyn",
    "Camden",
    "Carmel",
    "Carson",
    "Chelsea",
    "Clayton",
    "Cleveland",
    "Devon",
    "Elizabeth",
    "Eugene",
    "Geneva",
    "Helena",
    "Irving",
    "Jackson",
    "Kimberley",
    "Lancaster",
    "Lincoln",
    "Lourdes",
    "Marion",
    "Memphis",
    "Odessa",
    "Olympia",
    "Preston",
    "Regina",
    "Selma",
    "Shelby",
    "Trenton",
    "Tyler",
];

/// Given names that are no well-known city.
pub const PEOPLE: [&str; 30] = [
    "Anika", "Beatriz", "Caleb", "Dmitri", "Elena", "Emma", "Felix", "Greta", "Hannah", "Hugo", "Imani", "Ingrid",
    "Kenji", "Leila", "Liam", "Marcus", "Mateo", "Naomi", "Nikhil", "Noah", "Olivia", "Omar", "Priya", "Rashid",
    "Rosa", "Soren", "Tobias", "Tomas", "Wanjiru", "Yara",
];

/// Cities whose name is no usual given name.
pub const CITIES: [&str; 30] = [
    "Accra", "Bergen", "Bogota", "Boston", "Calgary", "Chicago", "Dublin", "Fresno", "Hanoi", "Jakarta", "Lagos",
    "Leeds", "Lisbon", "Lyon", "Munich", "Nairobi", "Omaha", "Osaka", "Ottawa", "Perth", "Prague", "Pune", "Quito",
    "Seattle", "Tampa", "Toronto", "Tucson", "Tulsa", "Turin", "Zagreb",
];

/// Sentences about a person; `{}` is the name, `{2}` a second person.
pub const PERSON_SENTENCES: [&str; 56] = [
    "{} wrote the summary before lunch.",
    "{} walked the dog around the block.",
    "{} mislaid the umbrella again.",
    "{} is stuck in traffic.",
    "{} was pleased with the outcome.",
    "{} will join us after all.",
    "{} has a cold and stayed in bed.",
    "{} wants to swap desks.",
    "{} brought cake for everyone.",
    "{} laughed and shook it off.",
    "{} needs a ride to the station.",
    "{} cooked dinner for the whole team.",
    "{} plays the violin on weekends.",
    "{} signed the card and passed it on.",
    "{} sat down next to me.",
    "{} borrowed my charger.",
    "{} can explain it better than I can.",
    "{} looked tired after the trip.",
    "{} waved from across the street.",
    "{} paid for the coffee.",
    "After that {} went quiet.",
    "Then {} opened the window.",
    "Luckily {} had a spare.",
    "Meanwhile {} set the table.",
    "We waited for {} outside.",
    "They picked {} for the team.",
    "I gave {} the spare ticket.",
    "Nobody told {} about the change.",
    "She helped {} carry the boxes.",
    "He taught {} how to swim.",
    "We surprised {} with a party.",
    "I sat beside {} at dinner.",
    "The dog followed {} everywhere.",
    "Everyone likes {}.",
    "I trust {} completely.",
    "It was a gift from {}.",
    "I shared a cab with {}.",
    "Hand the folder to {} when it is ready.",
    "We owe {} an apology.",
    "{} and {2} share an office.",
    "Both {} and {2} came by bike.",
    "It was {} who noticed the leak.",
    "My neighbor {} keeps bees.",
    "The idea came from {} and {2}.",
    "We asked around until {} turned up.",
    "I waited until {} was ready.",
    "Nobody left before {} spoke.",
    "She smiled when {} walked in.",
    "He said that {} would handle it.",
    "I think {} already knows.",
    "We clapped when {} sat down.",
    "They emailed {} yesterday.",
    "I ran into {} at the bakery.",
    "Someone should tell {} soon.",
    "Ask whether {} can stay late.",
    "By then {} had left for the day.",
];

/// Sentences about a city; `{}` is the name, `{2}` a second city.
pub const CITY_SENTENCES: [&str; 52] = [
    "{} gets crowded in summer.",
    "{} has three bridges over the river.",
    "{} is two hours north of here.",
    "{} began as a trading post.",
    "{} lies in a wide valley.",
    "{} has doubled in size since the railway came.",
    "{} banned cars from the old town.",
    "{} is known for its street food.",
    "{} faces the open sea.",
    "{} elected a new mayor.",
    "{} has about half a million people.",
    "{} is cheaper than the capital.",
    "{} will build a second airport.",
    "{} flooded twice that decade.",
    "{} was the place my grandparents settled.",
    "{} gets very little rain.",
    "Downtown {} empties out at night.",
    "Then {} came into view.",
    "{} has the better museums.",
    "{} raised its bus fares.",
    "We toured {} on foot.",
    "They explored {} by tram.",
    "The storm missed {} entirely.",
    "The river divides {} in two.",
    "I love {} in the autumn.",
    "The new line connects {} with the coast.",
    "We reached {} by nightfall.",
    "She moved to {} for work.",
    "The train from {} was full.",
    "They live near {}.",
    "He grew up in {}.",
    "The {} branch closes early.",
    "A {} court heard the case.",
    "The road between {} and {2} is closed.",
    "{} and {2} are sister cities.",
    "Tickets to {} sold out.",
    "It rained all week in {}.",
    "We passed through {} on the way.",
    "The mayor of {} resigned.",
    "Rents in {} keep climbing.",
    "The bus from {} to {2} takes all day.",
    "They drove to {} overnight.",
    "He travels to {} every month.",
    "Our flight to {} was delayed.",
    "We arrived in {} before dawn.",
    "The ferry leaves {} at noon.",
    "She trained in {} for a year.",
    "They are moving from {} to {2}.",
    "A letter came from {} this morning.",
    "The parcel was sent to {} by mistake.",
    "We stopped in {} for fuel.",
    "It is a long way from {} to the border.",
];

/// The words that join two sentences into one, so a name also stands
/// inside a sentence (`..., and Austin paid for the coffee`).
pub const JOINS: [&str; 6] = [", and ", ", but ", ", so ", " while ", " before ", " after "];

/// Sentences that name nobody and no place.
pub const PLAIN_SENTENCES: [&str; 12] = [
    "The printer is out of paper again.",
    "Nobody had read the notes.",
    "It took longer than we planned.",
    "The room was too warm.",
    "We agreed to try again later.",
    "The coffee machine is broken.",
    "That was not the plan.",
    "Nothing else needs doing.",
    "The rest can wait.",
    "It was a quiet week.",
    "The list keeps growing.",
    "Everything fit in one box.",
];

/// The three parts the lists are cut into, so that training, development
/// and the frozen holdout share no name and no sentence template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Train,
    Dev,
    Holdout,
}

impl Part {
    /// The part of the entry at `index` of a list: one in eight to the
    /// holdout, one in eight to development, the rest to training.
    pub fn of(index: usize) -> Self {
        match index % 8 {
            0 => Self::Holdout,
            1 => Self::Dev,
            _ => Self::Train,
        }
    }

    /// The entries of `list` that fall to this part, in list order.
    pub fn take(self, list: &[&'static str]) -> Vec<&'static str> {
        list.iter().enumerate().filter(|&(i, _)| Self::of(i) == self).map(|(_, &s)| s).collect()
    }
}

/// The lists of one part.
struct Lists {
    shared: Vec<&'static str>,
    people: Vec<&'static str>,
    cities: Vec<&'static str>,
    person_sentences: Vec<&'static str>,
    city_sentences: Vec<&'static str>,
}

impl Lists {
    fn of(part: Part) -> Self {
        Self {
            shared: part.take(&SHARED),
            people: part.take(&PEOPLE),
            cities: part.take(&CITIES),
            person_sentences: part.take(&PERSON_SENTENCES),
            city_sentences: part.take(&CITY_SENTENCES),
        }
    }
}

/// Documents in the frozen holdout, which no training or selection reads.
pub const HOLDOUT_DOCUMENTS: usize = 300;

/// A fixed linear congruential generator, so the documents are the same
/// on every run.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as usize) % n
    }

    /// A name for a slot: three times in five one of the document's shared
    /// names, so a document has the same name as a person and as a city,
    /// else one of `own`.
    fn name(&mut self, pool: &[&'static str; 3], own: &[&'static str]) -> &'static str {
        if self.below(5) < 3 { pool[self.below(3)] } else { own[self.below(own.len())] }
    }
}

/// A sentence template, the names of its own kind and its label.
type Template<'a> = (&'static str, &'a [&'static str], &'static str);

fn template<'a>(rng: &mut Lcg, lists: &'a Lists) -> Template<'a> {
    match rng.below(9) {
        0 => (PLAIN_SENTENCES[rng.below(PLAIN_SENTENCES.len())], &[], ""),
        1..=4 => {
            (lists.person_sentences[rng.below(lists.person_sentences.len())], lists.people.as_slice(), "first_name")
        }
        _ => (lists.city_sentences[rng.below(lists.city_sentences.len())], lists.cities.as_slice(), "city"),
    }
}

/// A generated document: its text and the spans of its names as (start,
/// end, label).
pub type Document = (String, Vec<(usize, usize, &'static str)>);

/// One document of a part.
fn document(rng: &mut Lcg, lists: &Lists) -> Document {
    let mut text = String::new();
    let mut names = Vec::new();
    let pool = [(); 3].map(|()| lists.shared[rng.below(lists.shared.len())]);
    // Whether the sentence before was left open for a joining word.
    let mut open = false;
    for _ in 0..3 + rng.below(5) {
        let (template, own, label) = template(rng, lists);
        let mut rest = template;
        if open {
            text.push_str(JOINS[rng.below(JOINS.len())]);
            // A joined sentence starts small, but for a name and `I`.
            if !rest.starts_with('{') && !rest.starts_with("I ") {
                text.extend(rest[..1].chars().flat_map(char::to_lowercase));
                rest = &rest[1..];
            }
        } else if !text.is_empty() {
            text.push(' ');
        }
        let mut first = "";
        while let Some(at) = rest.find('{') {
            text.push_str(&rest[..at]);
            let close = at + rest[at..].find('}').expect("a closed slot");
            // The second name of a sentence is another than the first.
            let mut name = rng.name(&pool, own);
            while name == first {
                name = rng.name(&pool, own);
            }
            first = name;
            names.push((text.len(), text.len() + name.len(), label));
            text.push_str(name);
            rest = &rest[close + 1..];
        }
        // One sentence in four is joined to the next.
        open = rng.below(4) == 0;
        text.push_str(if open { rest.trim_end_matches('.') } else { rest });
    }
    if open {
        text.push('.');
    }
    (text, names)
}

/// `count` documents of `part`, each from a generator seeded by the part.
pub fn generate(part: Part, count: usize) -> Vec<Document> {
    let lists = Lists::of(part);
    let seed = match part {
        Part::Train => 2398,
        Part::Dev => 2399,
        Part::Holdout => 2596,
    };
    let mut rng = Lcg(seed);
    (0..count).map(|_| document(&mut rng, &lists)).collect()
}

/// A document tokenized and labelled as the `Nemotron-PII` rows are.
fn to_sentence(file: &str, row: usize, (text, names): &Document) -> Result<Sentence> {
    let repr: Vec<String> = names
        .iter()
        .map(|(s, e, label)| format!("{{'start': {s}, 'end': {e}, 'text': 'x', 'label': '{label}'}}"))
        .collect();
    let sentence = spans::to_sentence(file, row, text, &format!("[{}]", repr.join(", ")))?;
    Ok(sentence.expect("a document has words"))
}

/// The documents added to the training and the development split, each
/// tokenized and labelled as the `Nemotron-PII` rows are. The holdout
/// part is not among them; it is checked in as the memo files
/// [`HOLDOUT_TEXT`] and [`HOLDOUT_LABELS`].
///
/// # Errors
///
/// A span that does not fall on word boundaries, which no document here
/// has.
pub fn documents() -> Result<(Vec<Sentence>, Vec<Sentence>)> {
    let make = |part: Part, count: usize, file: &str| -> Result<Vec<Sentence>> {
        generate(part, count).iter().enumerate().map(|(row, d)| to_sentence(file, row, d)).collect()
    };
    Ok((make(Part::Train, TRAIN_DOCUMENTS, "shared-names-train")?, make(Part::Dev, DEV_DOCUMENTS, "shared-names-dev")?))
}

/// The holdout text, one document a line, under
/// `analysis/pii/tests/data/human-eval`.
pub const HOLDOUT_TEXT: &str = "shared-names-holdout.txt";
/// The holdout's gold spans in the memo label format.
pub const HOLDOUT_LABELS: &str = "labels-shared-names-holdout.tsv";

/// The holdout files' contents: the text, and its labels with `city` and
/// `first-name` spans counted in bytes over the whole text.
pub fn holdout_files() -> (String, String) {
    let mut text = String::new();
    let mut labels = String::from("# document\tstart\tend\tkind\tcovered_text\n");
    for (doc, names) in generate(Part::Holdout, HOLDOUT_DOCUMENTS) {
        let base = text.len();
        for (s, e, label) in names {
            let kind = if label == "city" { "city" } else { "first-name" };
            labels.push_str(&format!("shared-names-holdout\t{}\t{}\t{kind}\t{}\n", base + s, base + e, &doc[s..e]));
        }
        text.push_str(&doc);
        text.push('\n');
    }
    (text, labels)
}

#[cfg(test)]
#[path = "shared_names_tests.rs"]
mod tests;
