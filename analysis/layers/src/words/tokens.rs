//! Linear token-to-word projection for readers that align morphosyntactic
//! word layers ([`WordPosTags`], [`WordLemmas`], [`WordDependencies`]) back
//! onto surface [`Tokens`].

use std::borrow::Cow;
use std::sync::Arc;

use turbo_analysis::{Ix, IxRange, Layer, Tag};

use super::{MorphPosTags, WordLemmas, WordPosTags, Words};
use crate::{Dependencies, DependencyGraph, Tokens, WordDependencies};

impl Words {
    /// Maps each surface token `0..token_count` to its contiguous range of
    /// syntactic words in `O(token_count + self.len())` time.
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
            let best_w = (w_start..w).min_by_key(|&ix| depth[ix]).expect("non-empty word run");
            let t_start = r.start.get();
            let t_end = r.end.get();
            covered += t_end - t_start;
            head[t_start] = deps.head[best_w].map(|hw| Ix::new(self.tokens[hw.get()].start.get() as u32));
            relation[t_start] = deps.relation[best_w];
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
