//! CrossNER (Liu et al., AAAI 2021): five English domains of Wikipedia
//! sentences with domain-specific entity types, read as one open-span
//! corpus a domain (`crossner-ai`, `crossner-literature`,
//! `crossner-music`, `crossner-politics`, `crossner-science`).
//!
//! Only each domain's publisher train file is read. Its dev and test
//! files are left out, so adding a CrossNER domain to a `train-gliner`
//! mix leaves the dev score of the other corpora as it was.
//!
//! A sentence with a span of a held-out kind of the open-span release
//! bar (`location`, `VisualWork`, `Scientist`, `Clothing`), under any
//! name, is removed whole, so those spans are not trained as negatives:
//!
//! - `location`, and `country`, which WNUT-17's `location` also covers;
//! - `scientist` and `researcher`, MultiCoNER's `Scientist`;
//! - `misc`, a catch-all that includes film titles (`VisualWork`).
//!
//! The record gives how many sentences each rule removed; a sentence can
//! match more than one.
//!
//! The repository's `LICENSE` is MIT; the sentences are Wikipedia text
//! (the paper's dataset section, arXiv 2012.04373), so it is taken as
//! CC BY-SA 4.0, as Re-DocRED is, and a head trained on it is share-alike.
//!
//! The directory given is the publisher's `ner_data` folder at the
//! pinned commit, with one folder a domain.
use crate::corpus::{Corpus, CorpusRecord, Counts, Pin, Sentence, Splits, Task, check_pin, read_file};
use crate::{Error, Result};
use std::path::Path;

/// The publisher commit the pins below were taken at.
pub const COMMIT: &str = "2e7ba2a7798c961e3f29fbc51252c5a8d40224bf";
pub const LICENCE: &str = "CC BY-SA 4.0";
/// LICENCE as the zoo names it.
pub const SPDX: &str = "CC-BY-SA-4.0";
pub const ATTRIBUTION: &str = "Trained on CrossNER (Liu, Xu, Yu, Dai, Ji, Cahyawijaya, Madotto and Fung, \
    CrossNER: Evaluating Cross-Domain Named Entity Recognition, AAAI 2021), published at \
    https://github.com/zliucr/CrossNER under the MIT licence, over Wikipedia text under \
    CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/).";

/// One CrossNER domain: its corpus id, its pinned train file, the
/// source labels it declares and the types it trains, which are those
/// labels less the excluded ones.
pub struct Domain {
    pub id: &'static str,
    pub name: &'static str,
    pub train: Pin,
    pub labels: &'static [&'static str],
    pub types: &'static [&'static str],
}

pub const DOMAINS: [Domain; 5] = [
    Domain {
        id: "crossner-ai",
        name: "CrossNER AI",
        train: Pin {
            path: "ai/train.txt",
            size: 40_202,
            sha256: "484217a660f52927bd5157507c22fc103b36306364329f62f80fc8acb897b187",
        },
        labels: &[
            "algorithm",
            "conference",
            "country",
            "field",
            "location",
            "metrics",
            "misc",
            "organisation",
            "person",
            "product",
            "programlang",
            "researcher",
            "task",
            "university",
        ],
        types: &[
            "algorithm",
            "conference",
            "field",
            "metrics",
            "organisation",
            "person",
            "product",
            "programlang",
            "task",
            "university",
        ],
    },
    Domain {
        id: "crossner-literature",
        name: "CrossNER literature",
        train: Pin {
            path: "literature/train.txt",
            size: 36_623,
            sha256: "0647e403a85040742c2f4041cf002146a81aa2e13adda19d0e82a8bcd493c18b",
        },
        labels: &[
            "award",
            "book",
            "country",
            "event",
            "literarygenre",
            "location",
            "magazine",
            "misc",
            "organisation",
            "person",
            "poem",
            "writer",
        ],
        types: &["award", "book", "event", "literarygenre", "magazine", "organisation", "person", "poem", "writer"],
    },
    Domain {
        id: "crossner-music",
        name: "CrossNER music",
        train: Pin {
            path: "music/train.txt",
            size: 40_997,
            sha256: "3774c38e0ebbeb4b98dbfae137071e4911e8764cdb7f247599009841f68d9fb5",
        },
        labels: &[
            "album",
            "award",
            "band",
            "country",
            "event",
            "location",
            "misc",
            "musicalartist",
            "musicalinstrument",
            "musicgenre",
            "organisation",
            "person",
            "song",
        ],
        types: &[
            "album",
            "award",
            "band",
            "event",
            "musicalartist",
            "musicalinstrument",
            "musicgenre",
            "organisation",
            "person",
            "song",
        ],
    },
    Domain {
        id: "crossner-politics",
        name: "CrossNER politics",
        train: Pin {
            path: "politics/train.txt",
            size: 97_283,
            sha256: "1d8be31abb58463349496fe21b13d70114cf015294a9ff9cce77af9b83e8aa84",
        },
        labels: &[
            "country",
            "election",
            "event",
            "location",
            "misc",
            "organisation",
            "person",
            "politicalparty",
            "politician",
        ],
        types: &["election", "event", "organisation", "person", "politicalparty", "politician"],
    },
    Domain {
        id: "crossner-science",
        name: "CrossNER science",
        train: Pin {
            path: "science/train.txt",
            size: 78_701,
            sha256: "8f6a26096cc7be6790b5790bf5f5b5c8928d8b73d4632e7d45dc8bffad0504ac",
        },
        labels: &[
            "academicjournal",
            "astronomicalobject",
            "award",
            "chemicalcompound",
            "chemicalelement",
            "country",
            "discipline",
            "enzyme",
            "event",
            "location",
            "misc",
            "organisation",
            "person",
            "protein",
            "scientist",
            "theory",
            "university",
        ],
        types: &[
            "academicjournal",
            "astronomicalobject",
            "award",
            "chemicalcompound",
            "chemicalelement",
            "discipline",
            "enzyme",
            "event",
            "organisation",
            "person",
            "protein",
            "theory",
            "university",
        ],
    },
];

/// The domain with corpus id `id`.
pub fn find(id: &str) -> Option<&'static Domain> {
    DOMAINS.iter().find(|d| d.id == id)
}

/// The rules that remove a sentence, by the held-out kind each keeps out.
pub const RULES: [&str; 3] = ["location", "Scientist", "misc"];

/// The rule a source label falls under, if any.
pub fn excluded(label: &str) -> Option<&'static str> {
    match label {
        "location" | "country" => Some(RULES[0]),
        "scientist" | "researcher" => Some(RULES[1]),
        "misc" => Some(RULES[2]),
        _ => None,
    }
}

/// The rules a sentence's spans fall under.
fn rules(s: &Sentence) -> Vec<&'static str> {
    let mut out: Vec<&str> = s.labels.iter().filter_map(|l| l.get(2..)).filter_map(excluded).collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Reads one domain's pinned train file. Unrecorded data is for local
/// experiments, never a release.
pub fn read(domain: &Domain, dir: &Path, unrecorded: bool) -> Result<Corpus> {
    let (file, bytes) = read_file(dir, domain.train.path)?;
    let mismatch = check_pin(&file, &domain.train).err();
    if let Some(e) = &mismatch
        && !unrecorded
    {
        return Err(Error(format!("{} is not the recorded release: {e}", domain.name)));
    }
    let parsed = parse(domain, &bytes)?;
    if parsed.is_empty() {
        return Err(Error(format!("{}: the train file has no sentences", domain.name)));
    }
    let mut removed = [0usize; RULES.len()];
    let total = parsed.len();
    let train: Vec<Sentence> = parsed
        .into_iter()
        .filter(|s| {
            let found = rules(s);
            for r in &found {
                removed[RULES.iter().position(|x| x == r).expect("a known rule")] += 1;
            }
            found.is_empty()
        })
        .collect();
    if train.is_empty() {
        return Err(Error(format!("{}: every sentence has a span of a held-out kind", domain.name)));
    }
    let skipped = total - train.len();
    let record = CorpusRecord {
        id: domain.id.into(),
        name: format!("{} (train file)", domain.name),
        task: Task::Bio,
        licence: LICENCE.into(),
        spdx: SPDX.into(),
        terms: format!("LICENSE at https://github.com/zliucr/CrossNER/blob/{COMMIT}/LICENSE"),
        attribution: ATTRIBUTION.into(),
        recorded: mismatch.is_none(),
        corpus_sha256: String::new(),
        files: vec![file],
        split: format!(
            "publisher train file at {COMMIT}; dev and test files not read; {skipped} of {total} sentences removed \
             for a span of a held-out kind: location or country {}, scientist or researcher {}, misc {}",
            removed[0], removed[1], removed[2]
        ),
        train: Counts::of(&train),
        dev: Counts::default(),
        test: Counts::default(),
        skipped,
        recipe_only: false,
    };
    Ok(Corpus { record, splits: Splits { train, ..Splits::default() } })
}

/// Parses `token<TAB>BIO label` lines with blank lines between sentences.
/// Every label is checked against the domain's source labels, so an
/// unknown annotation is refused rather than read as some other kind.
pub fn parse(domain: &Domain, bytes: &[u8]) -> Result<Vec<Sentence>> {
    let file = domain.train.path;
    let text = std::str::from_utf8(bytes).map_err(|e| Error(format!("{file}: UTF-8: {e}")))?;
    let mut out = Vec::new();
    let mut current = Sentence { words: Vec::new(), labels: Vec::new() };
    let mut previous: Option<&str> = None;
    for (i, line) in text.lines().enumerate() {
        let fail = |m: &str| Error(format!("{file}:{}: {m}", i + 1));
        if line.trim().is_empty() {
            if !current.words.is_empty() {
                out.push(std::mem::replace(&mut current, Sentence { words: Vec::new(), labels: Vec::new() }));
            }
            previous = None;
            continue;
        }
        let mut fields = line.split('\t');
        let word = fields.next().unwrap_or_default();
        let label = fields.next().ok_or_else(|| fail("expected token and BIO label"))?;
        if word.is_empty() || fields.next().is_some() {
            return Err(fail("expected nonempty token and BIO label"));
        }
        let out_label = if label == "O" {
            previous = None;
            "O".to_owned()
        } else {
            let (prefix, kind) = label.split_once('-').ok_or_else(|| fail("invalid BIO label"))?;
            if !matches!(prefix, "B" | "I") || !domain.labels.contains(&kind) {
                return Err(fail("unknown BIO label"));
            }
            if prefix == "I" && previous != Some(kind) {
                return Err(fail("I label does not continue the preceding entity"));
            }
            previous = Some(kind);
            label.to_owned()
        };
        current.words.push(word.to_owned());
        current.labels.push(out_label);
    }
    if !current.words.is_empty() {
        out.push(current);
    }
    Ok(out)
}
