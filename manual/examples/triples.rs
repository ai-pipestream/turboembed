//! The run block `triples` as a program: who did what in a text, one row
//! for each verb with a subject and an object. The server parses the
//! text. The rows are then found in this process, by the library's
//! dependency matcher and three patterns in spaCy's format.

use std::error::Error;

use turbo_analysis::{Ix, Span, Spans, TagSet, ViewId};
use turbo_analysis_layers::{Dependencies, Tokens};
use turbo_manual_examples::lines::columns;
use turbo_manual_examples::trees::{Trees, trees_of};
use turbo_manual_examples::{Answer, Settings, finish};
use turbo_matcher::spacy::read_dependency_pattern;
use turbo_matcher::{DependencyMatcher, Input};

/// The block's settings, as `manual/blocks.md` lists them.
pub const SETTINGS: [&str; 2] = ["model", "text+"];

/// A verb with a subject and an object of its own.
pub const ACTIVE: &str = r#"[
    {"RIGHT_ID": "verb", "RIGHT_ATTRS": {}},
    {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "what", "RIGHT_ATTRS": {"DEP": "obj"}},
    {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "who", "RIGHT_ATTRS": {"DEP": "nsubj"}}
]"#;

/// A passive verb: its subject is what it was done to.
pub const PASSIVE: &str = r#"[
    {"RIGHT_ID": "verb", "RIGHT_ATTRS": {}},
    {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "what", "RIGHT_ATTRS": {"DEP": "nsubj:pass"}},
    {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "who", "RIGHT_ATTRS": {"DEP": "obl:agent"}}
]"#;

/// A verb that is joined to another one, and the subject of that one.
pub const SHARED: &str = r#"[
    {"RIGHT_ID": "verb", "RIGHT_ATTRS": {"DEP": "conj"}},
    {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "what", "RIGHT_ATTRS": {"DEP": "obj"}},
    {"LEFT_ID": "verb", "REL_OP": "<", "RIGHT_ID": "first", "RIGHT_ATTRS": {}},
    {"LEFT_ID": "first", "REL_OP": ">", "RIGHT_ID": "who", "RIGHT_ATTRS": {"DEP": {"IN": ["nsubj", "nsubj:pass"]}}}
]"#;

/// Who did what, and the pattern that found it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Row {
    pub who: String,
    pub verb: String,
    pub what: String,
    pub pattern: String,
}

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let rows = rows(&trees_of(settings).await?)?;
    if rows.is_empty() {
        return Ok("No verb here has both a subject and an object.\n".to_owned());
    }
    let mut lines = vec![["who", "did", "what", "pattern"].map(str::to_owned).to_vec()];
    lines.extend(rows.into_iter().map(|row| vec![row.who, row.verb, row.what, row.pattern]));
    Ok(columns(&lines))
}

/// The rows of a text, in the order of their verbs.
pub fn rows(trees: &Trees) -> Result<Vec<Row>, Box<dyn Error>> {
    let mut matcher = DependencyMatcher::new();
    for (name, pattern) in [("active", ACTIVE), ("passive", PASSIVE), ("shared subject", SHARED)] {
        matcher.add(name, &read_dependency_pattern(pattern)?)?;
    }
    // The matcher reads the words, their heads and their relations as layers of the library.
    let mut spans = Spans::new(ViewId::SOURCE);
    for word in &trees.words {
        spans.push(Span::new(word.place.start as u32, word.place.end as u32));
    }
    let tokens = Tokens { spans, sentence: None };
    let mut names: Vec<&str> = trees.words.iter().map(|word| word.relation.as_str()).collect();
    names.sort_unstable();
    names.dedup();
    let relations = TagSet::new("UD", &names);
    let dependencies = Dependencies {
        head: trees.words.iter().map(|word| word.head.map(|head| Ix::new(head as u32))).collect(),
        relation: trees.words.iter().filter_map(|word| relations.tag(&word.relation)).collect(),
        relations,
    };
    let mut found = matcher.find(&Input::new(&trees.text, &tokens)?.with_dependencies(&dependencies)?)?;
    // A verb with a subject of its own shares none, which no pattern can say.
    let subject = |relation: &str| matches!(relation, "nsubj" | "nsubj:pass");
    let own = |verb: u32| trees.words.iter().any(|w| w.head == Some(verb as usize) && subject(&w.relation));
    found.retain(|m| matcher.label_name(m.label) != "shared subject" || !own(m.tokens[0]));
    found.sort_by(|a, b| a.tokens.cmp(&b.tokens));
    found.dedup_by_key(|m| m.tokens[0]);
    // The words of a match are in the order its pattern names them: the verb, what, and at the end who.
    let row = |m: &turbo_matcher::DependencyMatch| {
        let [verb, what, .., who] = m.tokens[..] else { return None };
        Some(Row {
            who: trees.phrase(who as usize),
            verb: trees.written(verb as usize).to_owned(),
            what: trees.phrase(what as usize),
            pattern: matcher.label_name(m.label).to_owned(),
        })
    };
    Ok(found.iter().filter_map(row).collect())
}
