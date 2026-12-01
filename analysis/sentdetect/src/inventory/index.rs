//! The active entries of an inventory, derived from its classes,
//! additions and exclusions when it is built or changed, so that judging
//! a full stop costs a few binary searches and no scan of the entries:
//!
//! - one sorted table of the one-token entries;
//! - the multi-token entries (`et al.`, `op. cit.`), indexed by each of
//!   their space-separated parts;
//! - two bit filters, on a hash of every token an entry or a part can
//!   match and on a hash of every never-abbreviation word, which turn
//!   away most words before any search.

use std::borrow::Cow;

use super::judge::MAX_TOKEN;
use super::{AbbreviationInventory, ContextRule};

/// One part of a multi-token entry: the entry, the part's position in it
/// and its byte range in the entry's text.
#[derive(Copy, Clone, Debug)]
struct Part {
    entry: u32,
    k: u8,
    start: u16,
    end: u16,
}

#[derive(Clone, Debug)]
pub(super) struct Index {
    /// The one-token entries, sorted, unique, without exclusions, an
    /// addition in place of a bundled entry of the same text.
    singles: Vec<(Cow<'static, str>, ContextRule)>,
    /// `singles[starts[b]..starts[b + 1]]` are the one-token entries whose
    /// first byte is `b`, so that a token is looked for among the entries
    /// that begin as it does.
    starts: [u32; 257],
    /// The multi-token entries in the order they are tried: the
    /// additions, then the bundled entries class by class; each with its
    /// rule and number of parts.
    entries: Vec<(Cow<'static, str>, ContextRule, u8)>,
    /// Every part of every multi-token entry, sorted by its text, then by
    /// entry and position.
    parts: Vec<Part>,
    /// The bits of [`entry_key`] of every token that may match an entry
    /// or a part, then those of [`word_key`] of every never-abbreviation
    /// word; empty when nothing is set. A bit may stay set after an
    /// exclusion; it only costs a search.
    filters: Vec<u64>,
    /// The length of the longest entry or part a token whose byte before
    /// its last is an ASCII lower case letter can match; see
    /// [`lower_len`]. It may stay high after an exclusion.
    max_lower: u8,
    /// The length of the longest never-abbreviation word.
    max_word: u8,
}

/// The words of the entry filter, then of the word filter.
const ENTRY_WORDS: usize = 64;
const WORD_WORDS: usize = 16;

const FNV_BASIS: u64 = turbo_analysis::FNV1A_OFFSET_BASIS;

/// One byte of FNV-1a.
fn step(h: u64, b: u8) -> u64 {
    (h ^ u64::from(b)).wrapping_mul(turbo_analysis::FNV1A_PRIME)
}

/// The filter bit of an FNV-1a hash in a filter of `2^bits` bits, mixed
/// so that its top bits spread.
fn bit(h: u64, bits: u32) -> usize {
    (h.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - bits)) as usize
}

const ENTRY_BITS: u32 = 12;
const WORD_BITS: u32 = 10;

/// The filter bit of a token, the same with its first letter in either
/// case.
pub(super) fn entry_key(token: &str) -> usize {
    let mut h = FNV_BASIS;
    for (i, &b) in token.as_bytes().iter().enumerate() {
        h = step(h, if i == 0 { b.to_ascii_lowercase() } else { b });
    }
    bit(h, ENTRY_BITS)
}

/// The filter bit of a word, the same in any ASCII case.
pub(super) fn word_key(word: &str) -> usize {
    bit(word.bytes().fold(FNV_BASIS, |h, b| step(h, b.to_ascii_lowercase())), WORD_BITS)
}

/// [`entry_key`] of `token` and [`word_key`] of `token` without its last
/// byte (the full stop), in one pass.
pub(super) fn keys(token: &str) -> (usize, usize) {
    let b = token.as_bytes();
    let (mut e, mut w) = (FNV_BASIS, FNV_BASIS);
    for (i, &c) in b.iter().enumerate() {
        let lower = c.to_ascii_lowercase();
        e = step(e, if i == 0 { lower } else { c });
        if i + 1 < b.len() {
            w = step(w, lower);
        }
    }
    (bit(e, ENTRY_BITS), bit(w, WORD_BITS))
}

/// The length of `text` as an entry or a part a token whose byte before
/// its last is an ASCII lower case letter may match: 0 when its own byte
/// there is something else and is not its first byte, the only one a
/// match may fold.
fn lower_len(text: &str) -> usize {
    let b = text.as_bytes();
    if b.len() >= 3 && !b[b.len() - 2].is_ascii_lowercase() { 0 } else { b.len() }
}

/// Sets bit `key` of the filter at word `base`.
fn set(filters: &mut Vec<u64>, base: usize, key: usize) {
    if filters.is_empty() {
        filters.resize(ENTRY_WORDS + WORD_WORDS, 0);
    }
    filters[base + key / 64] |= 1 << (key % 64);
}

fn get(filters: &[u64], base: usize, key: usize) -> bool {
    filters.get(base + key / 64).is_some_and(|w| w & (1 << (key % 64)) != 0)
}

/// A multi-token entry a token may be part `k` of, of `n` parts.
pub(super) struct Entry<'a> {
    pub text: &'a str,
    pub rule: ContextRule,
    pub k: usize,
    pub n: usize,
}

fn part_text<'e>(entries: &'e [(Cow<'static, str>, ContextRule, u8)], p: &Part) -> &'e str {
    &entries[p.entry as usize].0[p.start as usize..p.end as usize]
}

impl Index {
    pub(super) const EMPTY: Index = Index {
        singles: Vec::new(),
        starts: [0; 257],
        entries: Vec::new(),
        parts: Vec::new(),
        filters: Vec::new(),
        max_lower: 0,
        max_word: 0,
    };

    /// The index of everything `inv` holds and does not exclude.
    pub(super) fn build(inv: &AbbreviationInventory) -> Index {
        let mut index = Index::EMPTY;
        // Class order decides between bundled entries of the same text:
        // the stable sort keeps it and `dedup_by` keeps the first.
        let mut singles: Vec<_> = inv
            .bundled()
            .filter(|(_, a)| !a.text.contains(' '))
            .map(|(_, a)| (Cow::Borrowed(a.text), a.rule))
            .collect();
        singles.sort_by(|a, b| a.0.cmp(&b.0));
        singles.dedup_by(|b, a| a.0 == b.0);
        for (text, _) in &singles {
            index.mark(text);
        }
        if !inv.classes.is_empty() {
            for w in inv.bundle.map_or(&[][..], |b| b.penultimates) {
                set(&mut index.filters, ENTRY_WORDS, word_key(w));
                index.max_word = index.max_word.max(w.len().min(MAX_TOKEN) as u8);
            }
        }
        index.singles = singles;
        for (text, rule) in inv.additions.iter().filter(|(t, _)| !t.contains(' ')) {
            index.add_single(text, *rule);
        }
        index.singles.retain(|(t, _)| !inv.excluded(t));
        index.index_singles();
        index.build_multis(inv);
        index
    }

    /// Rebuilds the multi-token part of the index.
    pub(super) fn build_multis(&mut self, inv: &AbbreviationInventory) {
        self.entries.clear();
        self.parts.clear();
        let added = inv.additions.iter().map(|(t, r)| (Cow::Owned(t.to_string()), *r));
        let bundled = inv.bundled().map(|(_, a)| (Cow::Borrowed(a.text), a.rule));
        for (text, rule) in added.chain(bundled).filter(|(t, _)| t.contains(' ') && !inv.excluded(t)) {
            let entry = self.entries.len() as u32;
            let mut start = 0;
            let mut n = 0;
            for (k, part) in text.split(' ').enumerate() {
                let end = start + part.len();
                self.parts.push(Part { entry, k: k as u8, start: start as u16, end: end as u16 });
                self.mark(part);
                start = end + 1;
                n += 1;
            }
            self.entries.push((text, rule, n));
        }
        // Parts are pushed by entry and position; the stable sort keeps
        // that order among parts of the same text.
        let entries = &self.entries;
        self.parts.sort_by(|a, b| part_text(entries, a).cmp(part_text(entries, b)));
    }

    /// Adds or replaces a one-token entry the user added.
    pub(super) fn add_single(&mut self, text: &str, rule: ContextRule) {
        match self.singles.binary_search_by(|(t, _)| (**t).cmp(text)) {
            // The entry keeps its place: no bound moves.
            Ok(i) => self.singles[i].1 = rule,
            Err(i) => {
                self.singles.insert(i, (Cow::Owned(text.into()), rule));
                self.starts[first_byte(text) + 1..].iter_mut().for_each(|start| *start += 1);
            }
        }
        self.mark(text);
    }

    /// Notes where the one-token entries of each first byte lie, by a
    /// count of every entry: once, when the entries are built. An entry
    /// added or removed later moves the bounds after its own first byte.
    fn index_singles(&mut self) {
        self.starts = [0; 257];
        for (text, _) in &self.singles {
            self.starts[first_byte(text) + 1] += 1;
        }
        for b in 0..256 {
            self.starts[b + 1] += self.starts[b];
        }
    }

    /// Notes an entry or a part in the filter and the lengths.
    fn mark(&mut self, text: &str) {
        set(&mut self.filters, 0, entry_key(text));
        self.max_lower = self.max_lower.max(lower_len(text).min(MAX_TOKEN) as u8);
    }

    /// Whether a token of `len` bytes ending in a full stop, its byte
    /// before the stop an ASCII lower case letter, is too long for every
    /// entry, every part and every never-abbreviation word, so that the
    /// stop has no verdict.
    pub(super) fn too_long_lower(&self, len: usize) -> bool {
        len > usize::from(self.max_lower) && len - 1 > usize::from(self.max_word)
    }

    /// Removes a one-token entry.
    pub(super) fn remove_single(&mut self, text: &str) {
        if let Ok(i) = self.singles.binary_search_by(|(t, _)| (**t).cmp(text)) {
            self.singles.remove(i);
            self.starts[first_byte(text) + 1..].iter_mut().for_each(|start| *start -= 1);
        }
    }

    /// Whether a token of `len` bytes and [`entry_key`] `entry_key`, as
    /// written or with its first letter in the other case, may be an
    /// entry or a part of one; false means it is neither.
    pub(super) fn may_match(&self, len: usize, entry_key: usize) -> bool {
        len <= MAX_TOKEN && get(&self.filters, 0, entry_key)
    }

    /// Whether a word of [`word_key`] `word_key` may be a
    /// never-abbreviation word in some ASCII case; false means it is not.
    pub(super) fn may_be_word(&self, word_key: usize) -> bool {
        get(&self.filters, ENTRY_WORDS, word_key)
    }

    /// The rule of the one-token entry `token`.
    pub(super) fn single(&self, token: &str) -> Option<ContextRule> {
        let among = match token.as_bytes().first() {
            Some(&b) => &self.singles[self.starts[usize::from(b)] as usize..self.starts[usize::from(b) + 1] as usize],
            None => &self.singles[..],
        };
        among.binary_search_by(|(t, _)| (**t).cmp(token)).ok().map(|i| among[i].1)
    }

    /// [`single`](Self::single) by a search of every one-token entry, and
    /// the entries, for the tests.
    #[cfg(test)]
    pub(super) fn single_among_all(&self, token: &str) -> Option<ContextRule> {
        self.singles.binary_search_by(|(t, _)| (**t).cmp(token)).ok().map(|i| self.singles[i].1)
    }

    #[cfg(test)]
    pub(super) fn single_texts(&self) -> Vec<String> {
        self.singles.iter().map(|(t, _)| t.to_string()).collect()
    }

    /// Whether the bounds are those a count of every entry gives, for
    /// the tests.
    #[cfg(test)]
    pub(super) fn bounds_as_counted(&self) -> bool {
        let mut counted = self.clone();
        counted.index_singles();
        counted.starts == self.starts
    }

    /// The parts whose text is `token`.
    fn range(&self, token: &str) -> &[Part] {
        let lo = self.parts.partition_point(|p| part_text(&self.entries, p) < token);
        let len = self.parts[lo..].partition_point(|p| part_text(&self.entries, p) == token);
        &self.parts[lo..lo + len]
    }

    /// The multi-token entries with a part `token`, or a first part
    /// `folded`, in the order they are tried.
    pub(super) fn entries<'s>(&'s self, token: &str, folded: Option<&str>) -> impl Iterator<Item = Entry<'s>> + 's {
        let mut exact = self.range(token).iter().peekable();
        let mut first = folded.map_or(&[][..], |f| self.range(f)).iter().filter(|p| p.k == 0).peekable();
        std::iter::from_fn(move || {
            let p = match (exact.peek(), first.peek()) {
                (Some(a), Some(b)) if (b.entry, b.k) < (a.entry, a.k) => first.next(),
                (Some(_), _) => exact.next(),
                (None, _) => first.next(),
            }?;
            let (text, rule, n) = &self.entries[p.entry as usize];
            Some(Entry { text, rule: *rule, k: p.k as usize, n: *n as usize })
        })
    }

    /// The number of multi-token entries.
    pub(super) fn multi_len(&self) -> usize {
        self.entries.len()
    }
}

/// The first byte a one-token entry is filed under. An entry ends with a
/// full stop, so it has one; an entry without would sort first, where the
/// entries of byte 0 begin.
fn first_byte(text: &str) -> usize {
    text.as_bytes().first().map_or(0, |&b| usize::from(b))
}

#[cfg(test)]
thread_local! {
    /// How many multi-token entries `judge` has compared with the tokens
    /// around a stop, and how many binary searches it has made, for the
    /// tests.
    pub(super) static PROBES: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// Counts a probe in the tests; nothing otherwise.
#[inline(always)]
pub(super) fn probe(_entries: usize, _searches: usize) {
    #[cfg(test)]
    PROBES.with(|c| {
        let (e, s) = c.get();
        c.set((e + _entries, s + _searches));
    });
}
