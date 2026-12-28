//! Few-NERD, supervised setting (Ding et al., ACL-IJCNLP 2021, CC BY-SA
//! 4.0): 66 fine entity types over English Wikipedia sentences, read as
//! one open-span corpus, `fewnerd`, for `train-gliner` mixes.
//!
//! The publisher's download links no longer answer, so the files are the
//! Hugging Face mirror `DFKI-SLT/few-nerd` at [`REVISION`], whose
//! `fine_ner_tags` column gives each token's fine type as an index into
//! [`FINE`]. Only the train file is read: a mix keeps the dev sentences
//! of its other corpora. The tags are IO, so a run of tokens with the
//! same fine type is one span.
//!
//! A sentence with a span of a held-out kind of the open-span release bar
//! (`location`, `VisualWork`, `Scientist`, `Clothing`), under any name,
//! is removed whole, so those spans are not trained as negatives
//! ([`excluded`]). Every other fine type trains as the label [`label`]
//! gives: the current label of the same meaning where there is one, a new
//! label otherwise, or none for a catch-all with no clear meaning, whose
//! spans then train as outside. The record gives how many sentences each
//! rule removed; a sentence can match more than one.
use std::path::Path;

use turbo_eval::read::parquet::Parquet;

use crate::corpus::{Corpus, CorpusRecord, Counts, Pin, Sentence, Splits, Task, check_pin, read_file};
use crate::{Error, Result};

pub const ID: &str = "fewnerd";
/// The mirror revision the pin below was taken at.
pub const REVISION: &str = "205f3e9c9f3577ea2561d43f2f62dc249ab92d5b";
pub const TRAIN: Pin = Pin {
    path: "supervised/train-00000-of-00001.parquet",
    size: 16_873_779,
    sha256: "6ccb192b1accd3d1754db2244d18ddf64040357fb5b9076a338ec421a72d7d61",
};
pub const LICENCE: &str = "CC BY-SA 4.0";
/// LICENCE as the zoo names it.
pub const SPDX: &str = "CC-BY-SA-4.0";
pub const TERMS: &str = "https://github.com/thunlp/Few-NERD (README, dataset licence CC BY-SA 4.0)";
pub const ATTRIBUTION: &str = "Trained on Few-NERD (Ding, Xu, Chen, Wang, Hu, Xie, Zheng and Liu, \
    Few-NERD: A Few-shot Named Entity Recognition Dataset, ACL-IJCNLP 2021), published at \
    https://github.com/thunlp/Few-NERD under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/), \
    read from the Hugging Face mirror DFKI-SLT/few-nerd.";

/// The fine types, in the order of the mirror's `fine_ner_tags` values.
pub const FINE: [&str; 67] = [
    "O",
    "art-broadcastprogram",
    "art-film",
    "art-music",
    "art-other",
    "art-painting",
    "art-writtenart",
    "building-airport",
    "building-hospital",
    "building-hotel",
    "building-library",
    "building-other",
    "building-restaurant",
    "building-sportsfacility",
    "building-theater",
    "event-attack/battle/war/militaryconflict",
    "event-disaster",
    "event-election",
    "event-other",
    "event-protest",
    "event-sportsevent",
    "location-GPE",
    "location-bodiesofwater",
    "location-island",
    "location-mountain",
    "location-other",
    "location-park",
    "location-road/railway/highway/transit",
    "organization-company",
    "organization-education",
    "organization-government/governmentagency",
    "organization-media/newspaper",
    "organization-other",
    "organization-politicalparty",
    "organization-religion",
    "organization-showorganization",
    "organization-sportsleague",
    "organization-sportsteam",
    "other-astronomything",
    "other-award",
    "other-biologything",
    "other-chemicalthing",
    "other-currency",
    "other-disease",
    "other-educationaldegree",
    "other-god",
    "other-language",
    "other-law",
    "other-livingthing",
    "other-medical",
    "person-actor",
    "person-artist/author",
    "person-athlete",
    "person-director",
    "person-other",
    "person-politician",
    "person-scholar",
    "person-soldier",
    "product-airplane",
    "product-car",
    "product-food",
    "product-game",
    "product-other",
    "product-ship",
    "product-software",
    "product-train",
    "product-weapon",
];

/// The rules that remove a sentence, by the held-out kind each keeps out.
pub const RULES: [&str; 4] = ["location", "VisualWork", "Scientist", "Clothing"];

/// The rule a fine type falls under, if any.
///
/// - `location`: every `location-*` type, and every `building-*` type,
///   since WNUT-17's `location` takes named built places too;
/// - `VisualWork`: films, broadcast programs and paintings, and the
///   `art-other` and `product-game` types, which take sculptures and
///   video games;
/// - `Scientist`: `person-scholar`;
/// - `Clothing`: `product-other`, the only product type clothing falls in.
pub fn excluded(fine: &str) -> Option<&'static str> {
    if fine.starts_with("location-") || fine.starts_with("building-") {
        return Some(RULES[0]);
    }
    match fine {
        "art-film" | "art-broadcastprogram" | "art-painting" | "art-other" | "product-game" => Some(RULES[1]),
        "person-scholar" => Some(RULES[2]),
        "product-other" => Some(RULES[3]),
        _ => None,
    }
}

/// The label a fine type trains as. The current labels are used where
/// their guideline (`records/open-span-guidelines-v1.json`) takes the
/// type; the new labels have guidelines in
/// `records/open-span-guidelines-fewnerd-v1.json`. `None` for `O`, for a
/// type [`excluded`] removes, and for a catch-all with no clear meaning.
pub fn label(fine: &str) -> Option<&'static str> {
    Some(match fine {
        "art-music" => "MusicalWork",
        "art-writtenart" => "WrittenWork",
        "event-attack/battle/war/militaryconflict" => "military-conflict",
        "event-disaster" => "disaster",
        "event-election" => "election",
        "event-protest" => "protest",
        "event-sportsevent" => "sports-event",
        "organization-company" => "corporation",
        "organization-education" => "educational-institution",
        "organization-government/governmentagency" => "government-agency",
        "organization-media/newspaper" => "media-organization",
        "organization-politicalparty" => "political-party",
        "organization-religion" => "religious-group",
        "organization-sportsleague" | "organization-sportsteam" => "SportsGRP",
        "other-astronomything" => "astronomical-object",
        "other-award" => "award",
        "other-chemicalthing" => "chemical",
        "other-currency" => "currency",
        "other-disease" => "Disease",
        "other-educationaldegree" => "academic-degree",
        "other-god" => "deity",
        "other-language" => "language",
        "other-law" => "law",
        "person-actor" | "person-artist/author" | "person-director" => "Artist",
        "person-athlete" => "Athlete",
        "person-politician" => "Politician",
        "person-soldier" => "soldier",
        "product-airplane" | "product-car" | "product-ship" | "product-train" => "Vehicle",
        "product-food" => "Food",
        "product-software" => "Software",
        "product-weapon" => "weapon",
        _ => return None,
    })
}

/// The labels the corpus trains, sorted.
pub const TYPES: [&str; 31] = [
    "Artist",
    "Athlete",
    "Disease",
    "Food",
    "MusicalWork",
    "Politician",
    "Software",
    "SportsGRP",
    "Vehicle",
    "WrittenWork",
    "academic-degree",
    "astronomical-object",
    "award",
    "chemical",
    "corporation",
    "currency",
    "deity",
    "disaster",
    "educational-institution",
    "election",
    "government-agency",
    "language",
    "law",
    "media-organization",
    "military-conflict",
    "political-party",
    "protest",
    "religious-group",
    "soldier",
    "sports-event",
    "weapon",
];

/// One sentence of the train file, read: kept with BIO labels, or removed
/// by the rules it matches.
#[derive(Debug, PartialEq, Eq)]
pub enum Read {
    Kept(Sentence),
    Removed(Vec<&'static str>),
}

/// Reads sentence `row`: its tokens and the index into [`FINE`] of each
/// token's fine type.
pub fn sentence(row: usize, words: Vec<String>, tags: &[i64]) -> Result<Read> {
    let fail = |m: String| Error(format!("{}: row {row}: {m}", TRAIN.path));
    if words.is_empty() || words.len() != tags.len() {
        return Err(fail(format!("{} tokens and {} tags", words.len(), tags.len())));
    }
    if words.iter().any(|w| w.is_empty()) {
        return Err(fail("an empty token".into()));
    }
    let fine = tags
        .iter()
        .map(|&t| usize::try_from(t).ok().and_then(|i| FINE.get(i).copied()).ok_or_else(|| fail(format!("tag {t}"))))
        .collect::<Result<Vec<&str>>>()?;
    let mut rules: Vec<&str> = fine.iter().filter_map(|f| excluded(f)).collect();
    if !rules.is_empty() {
        rules.sort_unstable();
        rules.dedup();
        return Ok(Read::Removed(rules));
    }
    let labels = fine
        .iter()
        .enumerate()
        .map(|(i, f)| match label(f) {
            Some(l) if i > 0 && fine[i - 1] == *f => format!("I-{l}"),
            Some(l) => format!("B-{l}"),
            None => "O".to_owned(),
        })
        .collect();
    Ok(Read::Kept(Sentence { words, labels }))
}

/// Reads the pinned train file. Unrecorded data is for local experiments,
/// never a release.
pub fn read(dir: &Path, unrecorded: bool) -> Result<Corpus> {
    let (file, bytes) = read_file(dir, TRAIN.path)?;
    let mismatch = check_pin(&file, &TRAIN).err();
    if let Some(e) = &mismatch
        && !unrecorded
    {
        return Err(Error(format!("Few-NERD is not the recorded release: {e}")));
    }
    let pq = Parquet::open(TRAIN.path, &bytes).map_err(Error)?;
    let tokens = pq.string_lists("tokens").map_err(Error)?;
    let tags = pq.int_lists("fine_ner_tags").map_err(Error)?;
    if tokens.len() != tags.len() {
        return Err(Error(format!("{}: {} token lists and {} tag lists", TRAIN.path, tokens.len(), tags.len())));
    }
    let mut train = Vec::new();
    let mut removed = [0usize; RULES.len()];
    for row in 0..tokens.len() {
        let words = tokens.at(row).map_err(Error)?.into_iter().map(str::to_owned).collect();
        match sentence(row, words, &tags.at(row).map_err(Error)?)? {
            Read::Kept(s) => train.push(s),
            Read::Removed(rules) => {
                for r in rules {
                    removed[RULES.iter().position(|x| *x == r).expect("a known rule")] += 1;
                }
            }
        }
    }
    if train.is_empty() {
        return Err(Error(format!("{}: no sentence is left", TRAIN.path)));
    }
    let total = tokens.len();
    let skipped = total - train.len();
    let record = CorpusRecord {
        id: ID.into(),
        name: "Few-NERD supervised (train file)".into(),
        task: Task::Bio,
        licence: LICENCE.into(),
        spdx: SPDX.into(),
        terms: TERMS.into(),
        attribution: ATTRIBUTION.into(),
        recorded: mismatch.is_none(),
        corpus_sha256: String::new(),
        files: vec![file],
        split: format!(
            "mirror train file at {REVISION}; validation and test not read; {skipped} of {total} sentences removed \
             for a span of a held-out kind: location {}, VisualWork {}, Scientist {}, Clothing {}",
            removed[0], removed[1], removed[2], removed[3]
        ),
        train: Counts::of(&train),
        dev: Counts::default(),
        test: Counts::default(),
        skipped,
        recipe_only: false,
    };
    Ok(Corpus { record, splits: Splits { train, ..Splits::default() } })
}
