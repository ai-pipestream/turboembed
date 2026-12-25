//! Place names found in running text with a gazetteer's match keys as one
//! mapped automaton, for candidate mentions before geocoding or linking.
//!
//! [`name_image`] writes the distinct match keys of a gazetteer's index as
//! a `turbo-glossary` automaton image ([`MappedGlossaryWriter`], the keys
//! as terms, case sensitive, since keys are folded already).
//! [`NameFinder`] reads the image in place and finds, in a text, every run
//! of word tokens whose match key is one of the image's keys: the text's
//! UAX #29 word tokens are folded one by one as [`Folder`] folds a name,
//! joined by one space, and the automaton matches over that at token
//! edges. A match is a byte span of the text and the key it folds to, and
//! [`Gazetteer::lookup`](crate::Gazetteer::lookup) of the span's text
//! gives the same records as a lookup of the key.
//!
//! The image adds to the gazetteer rather than replacing it: a match names
//! a key, and the gazetteer gives its records ([`lookup_key`]). Nothing in
//! the image ties it to one gazetteer; one written from another table, or
//! from an older version of this one, misses the names it lacks and
//! reports keys the gazetteer does not hold, so write it again when the
//! table changes.
//!
//! A word longer than 255 UTF-16 units is cut into pieces, as the match
//! key's tokenizer cuts it, and a name that starts partway into such a
//! word is not found, though a lookup of its text alone would find it: the
//! finder sees the piece as the text's tokenizer made it. Names next to
//! ordinary words are not affected.
//!
//! [`lookup_key`]: crate::InMemoryGazetteer::lookup_key
//!
//! The image needs no heap structure per state and loads in place from a
//! byte slice or a mapped file, so a catalog of millions of names starts
//! without rebuilding its automaton; [`NameAnnotator`] writes the matches
//! as location entities for [`GeocodeAnnotator`](crate::GeocodeAnnotator)
//! and [`GeoEntityLinker`](crate::GeoEntityLinker). In running text most of
//! the matches are words, letters and first names; [`NamePolicy::Prose`]
//! and [`NameFinder::find_in_prose`] leave those out, and give each name a
//! score, by which a caller tells the doubtful ones from the places. Where a
//! place's name is a part of an organisation's or a person's, they give that
//! longer name too ([`NameKind`]); one without a place in it they do not see.
//! The annotator writes only the places unless it is asked for the rest.

mod annotate;
mod common_words;
mod prose;

pub use annotate::NameAnnotator;
pub use common_words::is_common_word_or_name;
pub use prose::NamePolicy;
pub use turbo_analysis_layers::{PLACE_SCORE, least_entity_score};

use std::fmt;

use turbo_analysis::Span;
use turbo_glossary::{
    BuildError, Candidate, Case, GlossaryMatch, ImageError, MappedGlossaryMatcher, MappedGlossaryWriter, Scratch,
    select,
};
use turbo_glossary_layers::{EntryIx, Glossary};

use crate::fold::Folder;
use crate::index::GazetteerIndex;

/// The image of `index`'s match keys, key `k` as entry `k`.
pub(crate) fn name_image(index: &GazetteerIndex) -> Result<Vec<u8>, BuildError> {
    let names = &index.names;
    let mut glossary = Glossary::new();
    let mut id = String::new();
    for k in 0..names.len() as u32 {
        id.clear();
        id.push_str(itoa(k, &mut [0; 10]));
        glossary.push(&id, names.key(k)).map_err(|_| BuildError::BlankTerm { entry: EntryIx(k) })?;
    }
    MappedGlossaryWriter::write(&glossary, Case::Sensitive)
}

fn itoa(mut n: u32, buf: &mut [u8; 10]) -> &str {
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    std::str::from_utf8(&buf[i..]).unwrap()
}

/// What a [`NameMatch`] names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NameKind {
    Location,
    /// An organisation with the name of a place in its own.
    Organization,
    /// A person with the name of a place in theirs.
    Person,
}

impl NameKind {
    /// The kind as entities have it, in the words of the name finders of
    /// this repository.
    pub fn label(self) -> &'static str {
        match self {
            NameKind::Location => "location",
            NameKind::Organization => "organization",
            NameKind::Person => "person",
        }
    }
}

/// One name found in a text: its bytes, and the key that the place's name
/// folds to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NameMatch {
    pub span: Span,
    /// The key of the place, also when the match is the longer name around it.
    pub key: EntryIx,
    /// [`NameKind::Location`], but for the longer names that
    /// [`NameFinder::find_in_prose`] finds around a place.
    pub kind: NameKind,
    /// How often a name that the text uses like this one is a place, from 0
    /// to 1, when [`NameFinder::find_in_prose`] found it. The other finders
    /// read no more than the name and give 0.
    pub score: f64,
}

/// Why a name image was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NameImageError {
    /// The bytes are not a valid automaton image.
    Image(ImageError),
    /// An image that folds case itself: match keys are folded already, and
    /// a name image matches them as they are.
    Insensitive,
}

impl fmt::Display for NameImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NameImageError::Image(e) => write!(f, "name image: {e}"),
            NameImageError::Insensitive => f.write_str("a name image matches case sensitively"),
        }
    }
}

impl std::error::Error for NameImageError {}

/// The buffers a [`NameFinder`] works in, kept by the caller between texts.
#[derive(Default)]
pub struct NameScratch {
    folder: Folder,
    folded: String,
    spans: Vec<Span>,
    starts: Vec<u32>,
    ends: Vec<u32>,
    /// Per byte of the folded text, one more than the token that starts
    /// there, and one more than the token that ends there; 0 for none.
    start_at: Vec<u32>,
    end_at: Vec<u32>,
    glossary: Scratch,
    candidates: Vec<Candidate>,
    matches: Vec<GlossaryMatch>,
    /// The keys of one word that the text writes in lower case.
    lower: Vec<EntryIx>,
    /// What the text says of each candidate.
    verdicts: Vec<prose::Verdict>,
    chosen: prose::Chosen,
}

impl NameScratch {
    pub fn new() -> NameScratch {
        NameScratch::default()
    }
}

/// Finds a gazetteer's names in text with its key image, read in place.
#[derive(Clone, Copy, Debug)]
pub struct NameFinder<'a> {
    matcher: MappedGlossaryMatcher<'a>,
}

impl<'a> NameFinder<'a> {
    /// Checks `bytes` as a name image (see [`MappedGlossaryMatcher::from_bytes`])
    /// and reads it in place.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<NameFinder<'a>, NameImageError> {
        let matcher = MappedGlossaryMatcher::from_bytes(bytes).map_err(NameImageError::Image)?;
        if matcher.case() != Case::Sensitive {
            return Err(NameImageError::Insensitive);
        }
        Ok(NameFinder { matcher })
    }

    /// How many keys the image holds.
    pub fn keys(&self) -> usize {
        self.matcher.entries()
    }

    /// The match key of `key`, or `None` past the last one.
    pub fn key(&self, key: EntryIx) -> Option<&'a str> {
        self.matcher.term(key)
    }

    /// Appends to `out` every run of word tokens in `text` whose match key
    /// is in the image, nested and overlapping runs included, in text order
    /// (by start, then end).
    pub fn find_all(&self, text: &str, scratch: &mut NameScratch, out: &mut Vec<NameMatch>) {
        let first = out.len();
        self.hits(text, scratch, |span, key| out.push(NameMatch { span, key, kind: NameKind::Location, score: 0.0 }));
        out[first..].sort_unstable_by_key(|m| (m.span, m.key));
    }

    /// Appends to `out` the names in `text` without overlaps: those of
    /// [`NameFinder::find_all`], leftmost first, then the longest, as the
    /// glossary matcher selects.
    pub fn find(&self, text: &str, scratch: &mut NameScratch, out: &mut Vec<NameMatch>) {
        let mut candidates = std::mem::take(&mut scratch.candidates);
        candidates.clear();
        self.hits(text, scratch, |span, entry| candidates.push(Candidate { span, tokens: 0, entry }));
        scratch.matches.clear();
        select(&mut candidates, &mut scratch.matches);
        out.extend(scratch.matches.iter().map(|m| NameMatch {
            span: m.span,
            key: m.entry,
            kind: NameKind::Location,
            score: 0.0,
        }));
        scratch.candidates = candidates;
    }

    /// Appends to `out` the names in running text ([`NamePolicy::Prose`])
    /// with their scores, in text order (by start, then end). The locations
    /// do not overlap: the places, with a score of [`PLACE_SCORE`] or more,
    /// are selected first, as [`NameFinder::find`] selects, and a doubtful
    /// name comes only where it overlaps none of them. A word that is no name
    /// covers none beside or inside it. The names of organisations and
    /// persons do not overlap one another, and each has a location inside
    /// its span, or over the same words.
    pub fn find_in_prose(&self, text: &str, scratch: &mut NameScratch, out: &mut Vec<NameMatch>) {
        let mut candidates = std::mem::take(&mut scratch.candidates);
        candidates.clear();
        self.hits(text, scratch, |span, entry| candidates.push(Candidate { span, tokens: 0, entry }));
        self.possessives(text, scratch, |span, entry| candidates.push(Candidate { span, tokens: 0, entry }));
        prose::read_names(self, text, &mut candidates, &mut scratch.lower, &mut scratch.verdicts);
        prose::select(text, &candidates, &scratch.verdicts, &mut scratch.chosen, out);
        scratch.candidates = candidates;
    }

    /// Calls `hit` with the text span and key of every automaton hit that
    /// starts at a token's start and ends at a token's end. Only those are
    /// names: a key of another image that starts or ends inside a token is
    /// left out before any selection.
    fn hits(&self, text: &str, scratch: &mut NameScratch, mut hit: impl FnMut(Span, EntryIx)) {
        let s = &mut *scratch;
        s.folder.fold_text(text, &mut s.folded, &mut s.spans, &mut s.starts, &mut s.ends);
        let n = s.folded.len() + 1;
        for (at, edges) in [(&mut s.start_at, &s.starts), (&mut s.end_at, &s.ends)] {
            at.clear();
            at.resize(n, 0);
            for (t, &e) in edges.iter().enumerate() {
                at[e as usize] = t as u32 + 1;
            }
        }
        let (spans, start_at, end_at) = (&s.spans, &s.start_at, &s.end_at);
        self.matcher.scan(&s.folded, &mut s.glossary, |h, key| {
            let (i, j) = (start_at[h.start as usize], end_at[h.end as usize]);
            if i > 0 && j > 0 {
                hit(Span::new(spans[i as usize - 1].start, spans[j as usize - 1].end), key);
            }
        });
    }

    /// Calls `hit` with the names that end before a possessive `'s` of
    /// `text`, which [`hits`](NameFinder::hits) folded last (`Oslo` in
    /// `Oslo's`), and which UAX #29 keeps in one word with the name. A key
    /// that holds the `'s` itself (`St. John's`) is a hit of its own already.
    ///
    /// The mark is read in the text as well as in its fold, each at its own
    /// length: a fold makes an `s` of other letters too (`ś`, `ş`), which
    /// are no possessive and take more bytes than the `s` they fold to.
    fn possessives(&self, text: &str, scratch: &mut NameScratch, mut hit: impl FnMut(Span, EntryIx)) {
        /// The words before the last one that a scan starts at, more than
        /// a name holds.
        const WORDS_BEFORE: usize = 8;
        let s = &mut *scratch;
        for t in 0..s.spans.len() {
            let written = &text[s.spans[t].range()];
            let Some(name) = written.strip_suffix(['s', 'S']).and_then(|w| w.strip_suffix(['\'', '\u{2019}'])) else {
                continue;
            };
            let word = &s.folded[s.starts[t] as usize..s.ends[t] as usize];
            let Some(stem) = word.strip_suffix("'s").or_else(|| word.strip_suffix("\u{2019}s")) else { continue };
            let end = s.spans[t].start + name.len() as u32;
            let from = s.starts[t.saturating_sub(WORDS_BEFORE)] as usize;
            let to = s.starts[t] as usize + stem.len();
            let (spans, start_at) = (&s.spans, &s.start_at);
            self.matcher.scan(&s.folded[from..to], &mut s.glossary, |h, key| {
                let i = start_at[from + h.start as usize];
                if i > 0 && from + h.end as usize == to {
                    hit(Span::new(spans[i as usize - 1].start, end), key);
                }
            });
        }
    }
}
