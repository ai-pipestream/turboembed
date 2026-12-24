//! The run block `parse` as a program: a text through three steps of
//! `AnalyzeDocumentProgressive`, the last of which has a model say each
//! word's head and the relation between the two. For each sentence it
//! prints a line per word, indented by as many steps as it is from the
//! root, and then the subject and the object of the root, or in a passive
//! sentence its passive subject and its agent.

use turbo_manual_examples::lines::columns;
use turbo_manual_examples::trees::{Trees, trees_of};
use turbo_manual_examples::{Answer, Settings, finish};

/// The block's settings, as `manual/blocks.md` lists them.
pub const SETTINGS: [&str; 2] = ["model", "text+"];

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let trees = trees_of(settings).await?;
    if trees.words.is_empty() {
        return Err("the text has no word in it".into());
    }
    Ok(printed(&trees))
}

/// The printout: a table for each sentence, whose words are numbered from 1.
pub fn printed(trees: &Trees) -> String {
    let sentence = |its: &std::ops::Range<usize>| {
        let number = |i: usize| i - its.start + 1;
        let mut rows = vec![["#", "word", "head", "relation"].map(str::to_owned).to_vec()];
        for i in its.clone() {
            let word = &trees.words[i];
            let depth = trees.up(i).count() - 1;
            let head = word.head.map_or("none".to_owned(), |h| format!("{} ({})", trees.written(h), number(h)));
            let shown = format!("{}{}", "  ".repeat(depth), trees.written(i));
            rows.push(vec![number(i).to_string(), shown, head, word.relation.clone()]);
        }
        let mut out = columns(&rows);
        let root = its.clone().find(|&i| trees.words[i].head.is_none());
        for (relation, name) in
            [("nsubj", "subject"), ("obj", "object"), ("nsubj:pass", "passive subject"), ("obl:agent", "agent")]
        {
            let of = |i: &usize| trees.words[*i].head == root && trees.words[*i].relation == relation;
            if let Some((root, i)) = root.zip(its.clone().find(of)) {
                out.push_str(&format!("{name} of {}: {}\n", trees.written(root), trees.phrase(i)));
            }
        }
        out
    };
    trees.sentences.iter().map(sentence).collect::<Vec<_>>().join("\n")
}
