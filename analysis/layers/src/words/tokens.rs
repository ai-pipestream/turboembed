//! Linear token-to-word projection for readers that align morphosyntactic
//! word layers ([`WordPosTags`], [`WordLemmas`], [`WordDependencies`]) back
//! onto surface [`Tokens`].

use std::borrow::Cow;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::Arc;

use turbo_analysis::{Ix, IxRange, Layer, Tag};

use super::{MorphPosTags, WordLemmas, WordPosTags, Words};
use crate::{Dependencies, DependencyGraph, Tokens, WordDependencies};

impl Words {
    /// Maps each surface token `0..token_count` to its contiguous range of
    /// syntactic words in `O(token_count + self.len())` time. A mark is no
    /// token's word and is in no range.
    ///
    /// Requires `self` to satisfy [`Layer::check`] (non-decreasing token
    /// ranges without partial overlaps), under which entry `t` equals
    /// [`Self::of_token`]`(Ix::new(t as u32))`.
    pub fn by_token(&self, token_count: usize) -> Vec<IxRange<Words>> {
        let mut out = Vec::with_capacity(token_count);
        let mut w = 0usize;
        let m = self.tokens.len();
        while w < m && out.len() < token_count {
            let r = self.tokens[w];
            let w_start = w as u32;
            w += 1;
            while w < m && self.tokens[w] == r {
                w += 1;
            }
            // A gap before this run has its insertion point at the
            // first word of the run. Both endpoints advance monotonically.
            out.resize(r.start.get().min(token_count), IxRange::new(w_start, w_start));
            out.resize(r.end.get().min(token_count), IxRange::new(w_start, w as u32));
        }
        out.resize(token_count, IxRange::new(m as u32, m as u32));
        out
    }

    /// Resolves the lemma of a surface token from the syntactic words `range`
    /// covering it:
    /// - One word: borrows that word's lemma directly without allocating.
    /// - Split token (`>= 2` words): joins the words' non-empty lemmas in word
    ///   order separated by a single ASCII space (`"did"` + `"n't"` -> `"do not"`).
    /// - Zero words: returns `None`.
    pub fn token_lemma<'a>(&self, range: IxRange<Words>, lemmas: &'a WordLemmas) -> Option<Cow<'a, str>> {
        let start = range.start.get();
        let end = range.end.get().min(lemmas.len());
        if start >= end {
            return None;
        }
        if end - start == 1 {
            return Some(Cow::Borrowed(lemmas.lemma.get(start)));
        }
        let mut count = 0usize;
        let mut only = start;
        let mut bytes = 0usize;
        for w in start..end {
            let s = lemmas.lemma.get(w);
            if !s.is_empty() {
                count += 1;
                only = w;
                bytes += s.len();
            }
        }
        match count {
            0 => Some(Cow::Borrowed("")),
            1 => Some(Cow::Borrowed(lemmas.lemma.get(only))),
            _ => {
                let mut joined = String::with_capacity(bytes + count - 1);
                for w in start..end {
                    let s = lemmas.lemma.get(w);
                    if !s.is_empty() {
                        if !joined.is_empty() {
                            joined.push(' ');
                        }
                        joined.push_str(s);
                    }
                }
                Some(Cow::Owned(joined))
            }
        }
    }

    /// Resolves the part-of-speech tag label of a surface token from the
    /// syntactic words `range` covering it: that word's tag when `range` holds
    /// one word, the first word's tag on a split token, or `None` when no word
    /// covers the token.
    pub fn token_pos_label<'a>(&self, range: IxRange<Words>, pos: &'a WordPosTags) -> Option<&'a str> {
        let start = range.start.get();
        let end = range.end.get().min(pos.tags.len());
        (start < end).then(|| pos.label(start)).flatten()
    }

    /// Contracts word-anchored `deps` onto `token_count` surface tokens in
    /// `O(token_count + self.len())` time, dropping intra-token arcs while
    /// preserving an acyclic [`DependencyGraph`] forest.
    ///
    /// For a split token whose words have multiple arcs leaving the token, the
    /// word nearest the word-tree root (ties broken by first word in the
    /// token) supplies the token's external or root arc, guaranteeing that
    /// every token arc strictly decreases minimum word depth and cannot form a
    /// self-loop or multi-token cycle.
    ///
    /// A mark is no token and has no arc of its own. A word whose head is a
    /// mark takes the token of the nearest word above the mark that has one,
    /// keeping its relation, so the same guarantee holds. Where only marks
    /// are above, the first such token under a root mark is the root in its
    /// place, under the `root` relation, and the later ones hang from it: a
    /// tree of words with one root gives a tree of tokens with one root.
    pub fn project_dependencies(&self, token_count: usize, deps: &WordDependencies) -> Result<DependencyGraph, String> {
        self.check()?;
        if deps.len() != self.len() {
            return Err(format!("word dependencies ({}) do not match words ({})", deps.len(), self.len()));
        }
        deps.check_forest()?;
        if let Some(last) = self.tokens.last()
            && last.end.get() > token_count
        {
            return Err(format!("word points at token {} of {token_count}", last.end.get() - 1));
        }
        if token_count == 0 {
            return Ok(Dependencies { head: Vec::new(), relation: Vec::new(), relations: Arc::clone(&deps.relations) });
        }
        let depth = word_depths(&deps.head);
        let above_marks = self.words_above_marks(&deps.head);
        // The token that stands in for each root mark, by the mark.
        let mut stand_in: HashMap<usize, usize> = HashMap::new();
        let fallback_tag = deps.relations.tag("root").unwrap_or(Tag(0));
        let mut head: Vec<Option<Ix<Tokens>>> = vec![None; token_count];
        let mut relation: Vec<Tag> = vec![fallback_tag; token_count];
        let mut covered = 0usize;
        let mut w = 0usize;
        let m = self.tokens.len();
        while w < m {
            let r = self.tokens[w];
            let w_start = w;
            w += 1;
            while w < m && self.tokens[w] == r {
                w += 1;
            }
            if r.is_empty() {
                continue;
            }
            let best_w = (w_start..w).min_by_key(|&ix| depth[ix]).expect("non-empty word run");
            let t_start = r.start.get();
            let t_end = r.end.get();
            covered += t_end - t_start;
            let above = deps.head[best_w].map(|hw| match above_marks.get(hw.get()) {
                Some(Some(above)) => *above,
                _ => Above::Word(hw.get()),
            });
            let governor = match above {
                None => None,
                Some(Above::Word(hw)) => Some(self.tokens[hw].start.get()),
                Some(Above::RootMark(mark)) => match stand_in.entry(mark) {
                    Entry::Occupied(root) => Some(*root.get()),
                    Entry::Vacant(free) => {
                        free.insert(t_start);
                        None
                    }
                },
            };
            head[t_start] = governor.map(|t| Ix::new(t as u32));
            relation[t_start] =
                if governor.is_none() && above.is_some() { fallback_tag } else { deps.relation[best_w] };
            for t in (t_start + 1)..t_end {
                head[t] = Some(Ix::new(t_start as u32));
                relation[t] = deps.relation[best_w];
            }
        }
        if covered < token_count && deps.relations.is_empty() {
            return Err("cannot project uncovered tokens with an empty dependency relation tagset".into());
        }
        let out = Dependencies { head, relation, relations: Arc::clone(&deps.relations) };
        debug_assert!(out.check_forest().is_ok());
        Ok(out)
    }
}

/// What a mark's place in the word forest is, read up from the mark.
#[derive(Copy, Clone)]
enum Above {
    /// The nearest word above it that lies in a token.
    Word(usize),
    /// The root over it, a mark too, as every word between is (the mark
    /// itself when it is the root).
    RootMark(usize),
}

impl Words {
    /// For each mark, what is above it in the acyclic word forest `heads`.
    /// `None` for every word of a token, and empty when no word is a mark.
    fn words_above_marks(&self, heads: &[Option<Ix<Words>>]) -> Vec<Option<Above>> {
        if !self.tokens.iter().any(IxRange::is_empty) {
            return Vec::new();
        }
        let mut above = vec![None; heads.len()];
        let mut chain = Vec::new();
        for start in (0..heads.len()).filter(|&w| self.tokens[w].is_empty()) {
            // Up through the marks to a word of a token, a root, or a mark
            // already resolved; every mark passed takes that answer.
            let mut at = start;
            let found = loop {
                if !self.tokens[at].is_empty() {
                    break Above::Word(at);
                }
                if let Some(found) = above[at] {
                    break found;
                }
                chain.push(at);
                match heads[at] {
                    Some(h) => at = h.get(),
                    None => break Above::RootMark(at),
                }
            };
            for w in chain.drain(..) {
                above[w] = Some(found);
            }
        }
        above
    }
}

/// Computes each word's distance to its root in an acyclic word forest.
fn word_depths(heads: &[Option<Ix<Words>>]) -> Vec<u32> {
    let m = heads.len();
    let mut depth = vec![u32::MAX; m];
    let mut chain = Vec::new();
    for start in 0..m {
        if depth[start] != u32::MAX {
            continue;
        }
        let mut at = start;
        while depth[at] == u32::MAX {
            match heads[at] {
                None => {
                    depth[at] = 0;
                    break;
                }
                Some(h) => {
                    chain.push(at);
                    at = h.get();
                }
            }
        }
        let mut d = depth[at];
        while let Some(w) = chain.pop() {
            d += 1;
            depth[w] = d;
        }
    }
    depth
}
