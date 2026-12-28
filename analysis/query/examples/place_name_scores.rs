//! Counts how often the names of `turbo-geo`'s place-name step are what the
//! step takes them for, by the labels of three sets of English texts: the
//! counts behind the scores of `analysis/geo/src/names/prose/score.rs`.
//!
//! ```sh
//! cargo run --release -p turbo-query --example place_name_scores -- LITBANK MASC-3.0.0 emerging_entities_17
//! ```
//!
//! Each argument is the folder of one collection, at these revisions:
//!
//! - LitBank, <https://github.com/dbamman/litbank> at the commit of
//!   `turbo_train_recipes::litbank::LITBANK`: the 100 texts of
//!   `entities/brat`. A place is a `GPE`, `LOC` or `FAC`, a person a `PER`,
//!   an organisation an `ORG`.
//! - MASC 3.0.0, the archive of `turbo_train_recipes::masc::RELEASE`, whose
//!   digest is checked: the 390 documents that have a named entity layer,
//!   without the Twitter genre. A place is a `location`, a person a `person`,
//!   an organisation an `org`.
//! - WNUT 2017, <https://github.com/leondz/emerging_entities_17> at the
//!   commit of `turbo_train_recipes::wnut17::WNUT_17`: all three splits,
//!   the messages of `wnut17train.conll`, `emerging.dev.conll` and
//!   `emerging.test.annotated` (SHA-256 `2aa79b76...78f0`; the labels of
//!   `emerging.test.conll` differ), each a text of its words with a space
//!   between them. A place is a `location`, a person a `person`, an
//!   organisation a `group` or `corporation`.
//!
//! A location of the step is right where a label of a place has all of it
//! inside (`York` in the label `New York` is). An organisation or a person is
//! counted twice: with the same words as a label of its kind, and with at
//! least one character in common with one. Nothing is held out: the rules
//! were written with these texts in sight.

use std::collections::BTreeMap;
use std::path::Path;

use turbo_analysis::Span;
use turbo_formats::masc::MascCorpus;
use turbo_formats::ner::LitbankReader;
use turbo_formats::ner::brat::Fragment;
use turbo_formats::ner::{Wnut17Reader, Wnut17Types};
use turbo_geo::{BundledGazetteer, NameFinder, NameKind, NameMatch, NameScratch};
use turbo_train_recipes::masc::{RELEASE, check_corpus};
use turbo_unicode::utf16::utf16_to_byte;

type Fail = Box<dyn std::error::Error>;

/// The labels of a text that count here.
type Labels = Vec<(Span, NameKind)>;

/// A text with its labels.
type Text = (String, Labels);

fn kind(label: &str) -> Option<NameKind> {
    match label {
        "GPE" | "LOC" | "FAC" | "location" => Some(NameKind::Location),
        "PER" | "person" => Some(NameKind::Person),
        "ORG" | "org" | "group" | "corporation" => Some(NameKind::Organization),
        _ => None,
    }
}

fn litbank(dir: &Path) -> Result<Vec<Text>, Fail> {
    let mut texts = Vec::new();
    for base in LitbankReader::documents(&dir.join("entities/brat"))? {
        let doc = LitbankReader::read_document(&base.with_extension("txt"), &base.with_extension("ann"))?;
        let mut labels = Labels::new();
        for a in doc.annotations() {
            let (Some(kind), Some(first), Some(last)) = (kind(&a.kind), a.fragments().first(), a.fragments().last())
            else {
                continue;
            };
            labels.push((bytes(doc.text(), first, last)?, kind));
        }
        texts.push((doc.text().to_owned(), labels));
    }
    Ok(texts)
}

/// The bytes from the start of `first` to the end of `last`.
fn bytes(text: &str, first: &Fragment, last: &Fragment) -> Result<Span, Fail> {
    let at = |unit: i32| usize::try_from(unit).ok().and_then(|unit| utf16_to_byte(text, unit));
    let (start, end) = at(first.start).zip(at(last.end)).ok_or("a label outside the text")?;
    Ok(Span::new(start as u32, end as u32))
}

fn masc(dir: &Path) -> Result<Vec<Text>, Fail> {
    check_corpus(dir, RELEASE, false)?;
    let mut texts = Vec::new();
    for doc in MascCorpus::read(dir)?.documents() {
        if !doc.has_named_entities() || doc.path().components().any(|c| c.as_os_str() == "twitter") {
            continue;
        }
        let tokens = doc.document_tokens().ok_or("a document with names and no words")?;
        let words = doc.token_spans(tokens)?;
        let mut labels = Labels::new();
        for e in tokens.entities().iter().filter(|e| e.start < e.end) {
            if let Some(kind) = e.kind.as_deref().and_then(kind) {
                labels.push((Span::new(words[e.start as usize].start, words[e.end as usize - 1].end), kind));
            }
        }
        texts.push((doc.text().to_owned(), labels));
    }
    Ok(texts)
}

fn wnut(dir: &Path) -> Result<Vec<Text>, Fail> {
    let mut texts = Vec::new();
    for file in ["wnut17train.conll", "emerging.dev.conll", "emerging.test.annotated"] {
        // The training file has a line with only a tab between two messages.
        let source = std::fs::read_to_string(dir.join(file))?.replace("\n\t\n", "\n\n");
        for sample in Wnut17Reader::new(&source, Wnut17Types::ALL)? {
            let sample = sample?;
            let mut text = String::new();
            let mut words = Vec::new();
            for token in sample.tokens() {
                if !text.is_empty() {
                    text.push(' ');
                }
                let start = text.len() as u32;
                text.push_str(&token.text);
                words.push(Span::new(start, text.len() as u32));
            }
            text.push('\n');
            let names = sample.names().iter().filter(|n| !n.is_empty());
            let label = |n: &turbo_formats::sample::Name| {
                let span = Span::new(words[n.start as usize].start, words[n.end as usize - 1].end);
                n.kind.and_then(kind).map(|kind| (span, kind))
            };
            let labels = names.filter_map(label).collect();
            texts.push((text, labels));
        }
    }
    Ok(texts)
}

/// How many names of a row there are, how many are right, and how many
/// share a character with a label of their kind.
#[derive(Clone, Copy, Default)]
struct Count {
    names: usize,
    right: usize,
    shared: usize,
}

impl Count {
    fn add(&mut self, m: &NameMatch, labels: &Labels) {
        let mut of_kind = labels.iter().filter(|l| l.1 == m.kind).map(|l| l.0);
        let right = |l: Span| match m.kind {
            NameKind::Location => l.start <= m.span.start && l.end >= m.span.end,
            _ => l == m.span,
        };
        self.names += 1;
        self.right += usize::from(of_kind.clone().any(right));
        self.shared += usize::from(of_kind.any(|l| l.start < m.span.end && l.end > m.span.start));
    }
}

fn main() -> Result<(), Fail> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [lit, mas, wnu] = args.as_slice() else {
        eprintln!("usage: place_name_scores <LitBank folder> <MASC-3.0.0 folder> <emerging_entities_17 folder>");
        std::process::exit(2);
    };
    let sets = [litbank(Path::new(lit))?, masc(Path::new(mas))?, wnut(Path::new(wnu))?];
    println!("texts: LitBank {}, MASC {}, WNUT 2017 {}", sets[0].len(), sets[1].len(), sets[2].len());

    let image = BundledGazetteer::get().name_image()?;
    let finder = NameFinder::from_bytes(&image)?;
    let mut scratch = NameScratch::new();
    let mut found = Vec::new();
    // By kind and score, one count a set. Each reading has a score of its own.
    let mut rows: BTreeMap<(&str, u64), [Count; 3]> = BTreeMap::new();
    for (set, texts) in sets.iter().enumerate() {
        for (text, labels) in texts {
            found.clear();
            finder.find_in_prose(text, &mut scratch, &mut found);
            for m in &found {
                rows.entry((m.kind.label(), m.score.to_bits())).or_default()[set].add(m, labels);
            }
        }
    }
    println!(
        "{:14}{:>6}  {:>17}  {:>12}{:>12}{:>12}  {:>12}",
        "kind", "score", "right", "LitBank", "MASC", "WNUT", "shared"
    );
    for ((kind, score), sets) in rows.iter().rev() {
        let sum = |f: fn(&Count) -> usize| sets.iter().map(f).sum::<usize>();
        let (names, right, shared) = (sum(|c| c.names), sum(|c| c.right), sum(|c| c.shared));
        let of = |c: &Count| format!("{} of {}", c.right, c.names);
        let share = right as f64 / names as f64;
        println!(
            "{kind:14}{:>6.2}  {:>17}  {:>12}{:>12}{:>12}  {:>12}",
            f64::from_bits(*score),
            format!("{right} of {names} {share:.2}"),
            of(&sets[0]),
            of(&sets[1]),
            of(&sets[2]),
            format!("{shared} of {names}"),
        );
    }
    Ok(())
}
