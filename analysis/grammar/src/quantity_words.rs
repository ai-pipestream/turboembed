//! The words a unit grammar reads around an amount, for a caller that
//! asks whether a text can hold a quantity before it parses one.
//!
//! - A number word is a word of the number grammar's lexicon (`tres`,
//!   `drie`, `media`), or a word a unit rule opens with (`mezzo giro`).
//! - A unit word is a word of the unit grammar's own lexicon (`metros`,
//!   `km`, `meter`), a word a unit rule opens with (`square`) or puts
//!   right after its amount (`yo`), or a word that can follow the amount
//!   of a percentage (`%`, `por`, `procent`).
//!
//! Words are kept in the form the lexer looks them up in: lowercase, and
//! without accents when the grammar folds them.

use std::collections::HashSet;

use crate::engine::{Dim, Grammar, Item, Output, fold};

/// The longest word form [`QuantityWords`] folds on the stack; no word
/// of a lexicon is longer.
const LONGEST: usize = 64;

/// A grammar's number words and unit words, built once.
pub struct QuantityWords {
    numbers: HashSet<&'static str>,
    units: HashSet<&'static str>,
    folds: bool,
}

impl QuantityWords {
    /// The words of `grammar`.
    ///
    /// # Panics
    ///
    /// When a word of the lexicon is longer than the fold buffer.
    pub fn of(grammar: &'static dyn Grammar) -> QuantityWords {
        let lexicon = grammar.lexicon();
        let from = grammar.unit_dims_from();
        let mut numbers = HashSet::new();
        let mut units = HashSet::new();
        for e in lexicon.entries() {
            assert!(e.word.len() <= LONGEST, "lexicon word `{}` is longer than {LONGEST} bytes", e.word);
            if e.dim.0 < from {
                numbers.insert(e.word);
            } else {
                units.insert(e.word);
            }
        }
        for rule in grammar.rules() {
            let percent = grammar.output(rule.dim) == Some(Output::Percent);
            if rule.dim.0 < from && !percent {
                continue;
            }
            match rule.items {
                [Item::Word { text, optional: false, .. }, ..] => {
                    units.insert(*text);
                    numbers.insert(*text);
                }
                [Item::Node { .. }, Item::Word { text, optional: false, .. }, ..] => {
                    units.insert(*text);
                }
                [Item::Node { .. }, Item::Node { dim, .. }, ..] if percent => {
                    left_corner_words(grammar, *dim, &mut units);
                }
                _ => {}
            }
        }
        QuantityWords { numbers, units, folds: grammar.words().folds() }
    }

    /// Whether `token` is a unit word: one lookup of its lowercase form.
    pub fn is_unit(&self, token: &str) -> bool {
        self.with_form(token, |w| self.units.contains(w))
    }

    /// Whether `token` is a number word, or a compound that ends in one
    /// (`vijfentwintig`).
    pub fn is_number(&self, token: &str) -> bool {
        self.with_form(token, |w| w.char_indices().any(|(i, _)| self.numbers.contains(&w[i..])))
    }

    /// Hands `read` the lexer's form of `token`, folded on the stack. A
    /// token longer than any word is none of them.
    fn with_form(&self, token: &str, read: impl FnOnce(&str) -> bool) -> bool {
        let mut buf = [0u8; LONGEST];
        let mut len = 0;
        for c in token.chars() {
            for l in c.to_lowercase() {
                let l = if self.folds { fold(l) } else { l };
                if self.folds && ('\u{300}'..='\u{36f}').contains(&l) {
                    continue;
                }
                if len + l.len_utf8() > LONGEST {
                    return false;
                }
                len += l.encode_utf8(&mut buf[len..]).len();
            }
        }
        read(std::str::from_utf8(&buf[..len]).expect("whole characters are valid UTF-8"))
    }
}

/// Adds the words a node of `dim` can start with: its lexicon words and
/// the first words of its rules, through the nodes it can start with.
fn left_corner_words(grammar: &dyn Grammar, dim: Dim, words: &mut HashSet<&'static str>) {
    let mut dims = vec![dim];
    let mut i = 0;
    while let Some(&d) = dims.get(i) {
        i += 1;
        for rule in grammar.rules().iter().filter(|r| r.dim == d) {
            match rule.items.first() {
                Some(Item::Word { text, .. }) => {
                    words.insert(*text);
                }
                Some(&Item::Node { dim, .. }) if !dims.contains(&dim) => dims.push(dim),
                _ => {}
            }
        }
    }
    words.extend(grammar.lexicon().entries().iter().filter(|e| dims.contains(&e.dim)).map(|e| e.word));
}
