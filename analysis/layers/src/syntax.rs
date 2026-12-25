use std::sync::Arc;

use turbo_analysis::{
    Anchor, FilterRule, Ix, IxRange, Key, KeyId, Layer, LayerName, Overlap, Span, Spans, Tag, TagSet,
};

use crate::{Strs, Tokens, WordOrTokenAnchor, Words};

/// Every tag is one of its tag set, and the probabilities, when given,
/// are one per tag: what [`PosTags`] and [`ChunkTags`] both hold to.
fn check_tags(tagset: &TagSet, tags: &[Tag], prob: Option<&[f64]>) -> Result<(), String> {
    if tags.iter().any(|t| t.0 as usize >= tagset.len()) {
        return Err(format!("a tag outside {}", tagset.name));
    }
    if prob.is_some_and(|p| p.len() != tags.len()) {
        return Err("a probability for every tag".into());
    }
    Ok(())
}

/// The instance of the part-of-speech layers ([`PosTags`], and
/// [`WordPosTags`](crate::WordPosTags) over the syntactic words) that
/// holds a language's own tags, such as the Penn Treebank tags of English:
/// the CoNLL-U `XPOS` column. The default instance holds the universal
/// tags (`UPOS`), and nothing that reads it reads this one.
pub const XPOS_INSTANCE: &str = "xpos";

/// One tag per token.
pub struct PosTags {
    pub tagset: Arc<TagSet>,
    pub tags: Vec<Tag>,
    pub prob: Option<Vec<f64>>,
}

impl Layer for PosTags {
    const ID: &'static str = turbo_analysis::ids::POS;
    fn anchor() -> Anchor {
        Anchor::aligned::<Tokens>()
    }
    fn splicer() -> Option<Box<dyn turbo_analysis::LayerSplicer>> {
        Some(turbo_analysis::Splicer::<Self>::boxed())
    }
    fn len(&self) -> usize {
        self.tags.len()
    }
    fn content_hash(&self) -> Option<u64> {
        Some(self.payload_hash())
    }
    fn check(&self) -> Result<(), String> {
        check_tags(&self.tagset, &self.tags, self.prob.as_deref())
    }
}

/// A lemma per token.
pub struct Lemmas {
    pub lemma: Strs,
}

impl Layer for Lemmas {
    const ID: &'static str = turbo_analysis::ids::LEMMAS;
    fn anchor() -> Anchor {
        Anchor::aligned::<Tokens>()
    }
    fn splicer() -> Option<Box<dyn turbo_analysis::LayerSplicer>> {
        Some(turbo_analysis::Splicer::<Self>::boxed())
    }
    fn len(&self) -> usize {
        self.lemma.len()
    }
    fn content_hash(&self) -> Option<u64> {
        Some(self.lemma.content_hash())
    }
}

/// A stem per token: item `i` is the stem of token `i`
/// (OpenNLP's `StemmerAnnotator.STEMS`).
#[derive(Clone, Debug, Default)]
pub struct Stems {
    pub stem: Strs,
}

impl Layer for Stems {
    const ID: &'static str = "turbo:stems";
    fn anchor() -> Anchor {
        Anchor::aligned::<Tokens>()
    }
    fn len(&self) -> usize {
        self.stem.len()
    }
    fn content_hash(&self) -> Option<u64> {
        Some(self.stem.content_hash())
    }
}

/// One token's layered term forms in [`Terms`]: surface, folded, stem and
/// lemma slots.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TermSlot<'a> {
    pub surface: &'a str,
    pub folded: &'a str,
    pub stem: Option<&'a str>,
    pub lemma: Option<&'a str>,
}

/// Layered term forms per token (`turbo:terms`), aligned to [`Tokens`]:
/// `surface` (the original token text), `folded` (the character-normalized
/// form), and optional `stem` and `lemma` columns when a stemmer or
/// lemmatizer produced them.
#[derive(Clone, Debug, Default)]
pub struct Terms {
    pub surface: Strs,
    pub folded: Strs,
    pub stem: Option<Strs>,
    pub lemma: Option<Strs>,
}

impl Terms {
    /// Returns the surface, folded, stem and lemma forms for token `i`.
    pub fn get(&self, i: Ix<Tokens>) -> TermSlot<'_> {
        let idx = i.get();
        TermSlot {
            surface: self.surface.get(idx),
            folded: self.folded.get(idx),
            stem: self.stem.as_ref().map(|s| s.get(idx)),
            lemma: self.lemma.as_ref().map(|l| l.get(idx)),
        }
    }

    /// Iterates over every token's term slots in token order.
    pub fn iter(&self) -> impl Iterator<Item = TermSlot<'_>> {
        (0..self.surface.len() as u32).map(|i| self.get(Ix::new(i)))
    }
}

impl Layer for Terms {
    const ID: &'static str = "turbo:terms";
    fn anchor() -> Anchor {
        Anchor::aligned::<Tokens>()
    }
    fn len(&self) -> usize {
        self.surface.len()
    }
    fn content_hash(&self) -> Option<u64> {
        Some(self.payload_hash())
    }
    fn check(&self) -> Result<(), String> {
        let n = self.surface.len();
        if self.folded.len() != n {
            return Err(format!("{} surface forms and {} folded forms", n, self.folded.len()));
        }
        if let Some(stem) = &self.stem
            && stem.len() != n
        {
            return Err(format!("{} surface forms and {} stems", n, stem.len()));
        }
        if let Some(lemma) = &self.lemma
            && lemma.len() != n
        {
            return Err(format!("{} surface forms and {} lemmas", n, lemma.len()));
        }
        Ok(())
    }
}

/// A head and a relation per token or syntactic word (`A = Tokens` by
/// default: `turbo:dependencies`; `A = Words`:
/// `turbo:dependencies<turbo:words>`): the tree is the columns, no nodes.
/// `Layer::check` validates columns and head indices without allocating.
/// Call [`Self::check_forest`] to also reject multi-node cycles. Document
/// insertion alone permits such cycles; parser graphs and wire import do not.
pub struct Dependencies<A: WordOrTokenAnchor = Tokens> {
    pub head: Vec<Option<Ix<A>>>,
    pub relation: Vec<Tag>,
    pub relations: Arc<TagSet>,
}

impl<A: WordOrTokenAnchor> Clone for Dependencies<A> {
    fn clone(&self) -> Self {
        Dependencies { head: self.head.clone(), relation: self.relation.clone(), relations: self.relations.clone() }
    }
}

impl<A: WordOrTokenAnchor> std::fmt::Debug for Dependencies<A> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dependencies")
            .field("head", &self.head)
            .field("relation", &self.relation)
            .field("relations", &self.relations.name)
            .finish()
    }
}

/// Dependencies anchored on [`Tokens`] (`turbo:dependencies`).
pub type DependencyGraph = Dependencies<Tokens>;

/// Dependencies anchored on syntactic [`Words`] (`turbo:dependencies<turbo:words>`).
pub type WordDependencies = Dependencies<Words>;

impl<A: WordOrTokenAnchor> Layer for Dependencies<A> {
    const ID: &'static str = turbo_analysis::ids::DEPENDENCIES;
    const OF: Option<&'static LayerName> = A::TARGET_OF;
    fn anchor() -> Anchor {
        Anchor::aligned::<A>()
    }
    fn splicer() -> Option<Box<dyn turbo_analysis::LayerSplicer>> {
        Some(turbo_analysis::Splicer::<Self>::boxed())
    }
    fn len(&self) -> usize {
        self.head.len()
    }
    fn content_hash(&self) -> Option<u64> {
        Some(self.payload_hash())
    }
    fn check(&self) -> Result<(), String> {
        let n = self.head.len();
        if self.relation.len() != n {
            return Err("a relation for every dependency head".into());
        }
        if self.relation.iter().any(|r| r.0 as usize >= self.relations.len()) {
            return Err(format!("a relation outside {}", self.relations.name));
        }
        for (i, &h) in self.head.iter().enumerate() {
            if let Some(h) = h {
                if h.get() >= n {
                    return Err(format!("dependency head {} at {i} is out of bounds ({n})", h.get()));
                }
                if h.get() == i {
                    return Err(format!("dependency item {i} is its own head"));
                }
            }
        }

        Ok(())
    }
}

impl<A: WordOrTokenAnchor> Dependencies<A> {
    /// Validates the columns and proves that all head chains end at roots.
    /// Safe to call directly, without a preceding `Layer::check` call.
    /// Takes O(n) time and 4 bytes per item in scratch space; an all-root
    /// forest needs no scratch allocation. Counts must fit in `u32`.
    pub fn check_forest(&self) -> Result<(), String> {
        self.check()?;
        u32::try_from(self.head.len()).map_err(|_| "dependency count exceeds u32".to_owned())?;
        match dependency_cycle(&self.head) {
            Some(at) => Err(format!("dependency cycle at item {at}")),
            None => Ok(()),
        }
    }
}

/// Requires in-range heads and a count that fits in `u32`.
pub(crate) fn dependency_cycle<A>(head: &[Option<Ix<A>>]) -> Option<usize> {
    if head.iter().all(Option::is_none) {
        return None;
    }
    // A prior walk ended at a root; this walk's own tag proves a cycle.
    let mut seen = vec![0u32; head.len()];
    for start in 0..head.len() as u32 {
        let tag = start + 1;
        let start = start as usize;
        if seen[start] != 0 {
            continue;
        }
        let mut at = start;
        while seen[at] == 0 {
            seen[at] = tag;
            match head[at] {
                Some(h) => at = h.get(),
                None => break,
            }
        }
        if seen[at] == tag && head[at].is_some() {
            return Some(at);
        }
    }
    None
}

pub struct Entities {
    pub spans: Spans<Entities>,
    /// The bounding token range of each entity (for a discontinuous entity,
    /// from the first fragment's start token to the last fragment's end
    /// token, gap tokens included).
    pub tokens: Vec<IxRange<Tokens>>,
    pub kind: Vec<Tag>,
    pub kinds: Arc<TagSet>,
    pub score: Vec<f64>,
}

impl Entities {
    /// Resolves overlapping, nested or crossing entities into an
    /// [`Entities`] layer whose bounding envelopes do not overlap, in text
    /// order, according to `rule`.
    pub fn filter(&self, rule: FilterRule) -> Entities {
        let kept = self.spans.filter(Some(&self.score), rule);
        <Self as turbo_analysis::FilterableLayer>::retain_indices(self, &kept)
    }

    /// Whether entity `i` has a score and it is less than `least`. A score
    /// of 0 is what a recognizer without scores writes, so it is never less.
    ///
    /// A nationality word of the country-name step is never less either,
    /// since its score is no doubt about a place. In a layer of that step's
    /// own kinds ([`COUNTRY_NAMES`](crate::COUNTRY_NAMES)) the bound is for
    /// the locations only.
    pub fn is_below(&self, i: usize, least: f64) -> bool {
        self.score[i] > 0.0 && self.score[i] < least && crate::place_names::has_bound(self, i)
    }

    /// Concept IRI carried by entity `i`'s label, when present.
    pub fn iri(&self, i: Ix<Entities>) -> Option<&str> {
        self.kinds.iri(self.kind[i.get()])
    }

    /// Concept-scheme identifier carried by entity `i`'s label, when present.
    pub fn scheme(&self, i: Ix<Entities>) -> Option<&str> {
        self.kinds.scheme(self.kind[i.get()])
    }
}

impl Layer for Entities {
    const ID: &'static str = turbo_analysis::ids::ENTITIES;
    const OVERLAP: Overlap = Overlap::Any;
    positional!(Entities);
    fn splicer() -> Option<Box<dyn turbo_analysis::LayerSplicer>> {
        Some(turbo_analysis::Splicer::<Self>::boxed())
    }
    fn indexes(&self) -> Vec<(KeyId, usize)> {
        vec![(Key::<Tokens>::DEFAULT.id(), self.tokens.iter().map(|r| r.end.get()).max().unwrap_or(0))]
    }
    fn content_hash(&self) -> Option<u64> {
        Some(self.payload_hash())
    }
    fn check(&self) -> Result<(), String> {
        let n = self.spans.len();
        if self.tokens.len() != n || self.kind.len() != n || self.score.len() != n {
            return Err("tokens, a kind and a score for every entity".into());
        }
        if self.tokens.iter().any(|r| r.start > r.end) {
            return Err("no token range that ends before it starts".into());
        }
        if self.kind.iter().any(|k| k.0 as usize >= self.kinds.len()) {
            return Err(format!("a kind outside {}", self.kinds.name));
        }
        self.kinds.check_concepts()?;
        if self.score.iter().any(|s| s.is_nan()) {
            return Err("a score that is NaN".into());
        }
        self.spans.check(Self::OVERLAP)?;
        Ok(())
    }
}

/// A phrase chunk tag per token (`B-NP`, `I-NP`, `O`, the outcomes of a
/// chunker model) and its probability, as `ChunkerME.chunk` and `probs`
/// give them.
pub struct ChunkTags {
    pub tagset: Arc<TagSet>,
    pub tags: Vec<Tag>,
    pub prob: Option<Vec<f64>>,
}

impl Layer for ChunkTags {
    const ID: &'static str = turbo_analysis::ids::CHUNK_TAGS;
    fn anchor() -> Anchor {
        Anchor::aligned::<Tokens>()
    }
    fn len(&self) -> usize {
        self.tags.len()
    }
    fn content_hash(&self) -> Option<u64> {
        Some(self.payload_hash())
    }
    fn check(&self) -> Result<(), String> {
        check_tags(&self.tagset, &self.tags, self.prob.as_deref())
    }
}

/// The phrases a chunker's tags make (`ChunkerME.chunkAsSpans`): each a
/// run of tokens with its kind (`NP`, `VP`, ...), as a span of the text
/// and a token range. Not `turbo:chunks`, which are retrieval units.
pub struct PhraseChunks {
    pub spans: Spans<PhraseChunks>,
    pub tokens: Vec<IxRange<Tokens>>,
    pub kind: Vec<Tag>,
    pub kinds: Arc<TagSet>,
}

impl Layer for PhraseChunks {
    const ID: &'static str = turbo_analysis::ids::PHRASE_CHUNKS;
    /// Phrases are runs of tokens, and two UTF-16 tokens that split a
    /// character outside the Basic Multilingual Plane are both widened to
    /// it, so two phrases meeting there share its bytes.
    const OVERLAP: Overlap = Overlap::Any;
    positional!(PhraseChunks);
    fn indexes(&self) -> Vec<(KeyId, usize)> {
        vec![(Key::<Tokens>::DEFAULT.id(), self.tokens.iter().map(|r| r.end.get()).max().unwrap_or(0))]
    }
    fn content_hash(&self) -> Option<u64> {
        Some(self.payload_hash())
    }
    fn check(&self) -> Result<(), String> {
        let n = self.spans.len();
        if self.tokens.len() != n || self.kind.len() != n {
            return Err("tokens and a kind for every phrase".into());
        }
        if self.tokens.iter().any(|r| r.start >= r.end) {
            return Err("a phrase has at least one token".into());
        }
        if self.kind.iter().any(|k| k.0 as usize >= self.kinds.len()) {
            return Err(format!("a kind outside {}", self.kinds.name));
        }
        self.spans.check(Self::OVERLAP)?;
        Ok(())
    }
}

/// Constituency phrases from a parser (`ParserAnnotator.PHRASES`,
/// `"turbo:phrases"`): every non-terminal phrase node above the
/// part-of-speech level (excluding `TOP`, `INC` and `TK`), in pre-order,
/// with its span in the document text, its token range, its syntactic
/// category (`NP`, `VP`, `S`, ...), its head token and its enclosing
/// parent phrase when nested.
#[derive(Clone, Debug)]
pub struct Phrases {
    pub spans: Spans<Phrases>,
    pub tokens: Vec<IxRange<Tokens>>,
    pub kind: Vec<Tag>,
    pub kinds: Arc<TagSet>,
    /// The head token of each phrase (`Parse.getHead` / `Parse.getHeadIndex`).
    pub head: Vec<Ix<Tokens>>,
    /// The enclosing phrase in this layer, or `None` for a top-level phrase
    /// directly under `TOP` or `INC`.
    pub parent: Vec<Option<Ix<Phrases>>>,
}

impl Phrases {
    /// Returns the document byte span of the head token of phrase `i`
    /// (`ParserAnnotator.Head.span`).
    pub fn head_span(&self, i: Ix<Phrases>, tokens: &Tokens) -> Span {
        tokens.spans.get(self.head[i.get()])
    }
}

impl Layer for Phrases {
    const ID: &'static str = turbo_analysis::ids::PHRASES;
    /// Two UTF-16 tokens that split a character outside the Basic
    /// Multilingual Plane are both widened to that character, so two
    /// adjacent phrases meeting there share its bytes.
    const OVERLAP: Overlap = Overlap::Any;
    positional!(Phrases);
    fn indexes(&self) -> Vec<(KeyId, usize)> {
        vec![(Key::<Tokens>::DEFAULT.id(), self.tokens.iter().map(|r| r.end.get()).max().unwrap_or(0))]
    }
    fn content_hash(&self) -> Option<u64> {
        Some(self.payload_hash())
    }
    fn check(&self) -> Result<(), String> {
        let n = self.spans.len();
        if self.tokens.len() != n || self.kind.len() != n || self.head.len() != n || self.parent.len() != n {
            return Err("tokens, a kind, a head and a parent for every phrase".into());
        }
        if self.tokens.iter().any(|r| r.start >= r.end) {
            return Err("a phrase has at least one token".into());
        }
        if self.kind.iter().any(|k| k.0 as usize >= self.kinds.len()) {
            return Err(format!("a kind outside {}", self.kinds.name));
        }
        for i in 0..n {
            let range = self.tokens[i];
            let head = self.head[i];
            if head < range.start || head >= range.end {
                return Err(format!(
                    "phrase {i} has head token {} outside its tokens {}..{}",
                    head.get(),
                    range.start.get(),
                    range.end.get()
                ));
            }
            if let Some(p) = self.parent[i] {
                let p = p.get();
                if p >= i {
                    return Err(format!("phrase {i} has a parent at or after it"));
                }
                let parent_range = self.tokens[p];
                if range.start < parent_range.start || range.end > parent_range.end {
                    return Err(format!("phrase {i} is outside its parent {p}"));
                }
            }
        }
        self.spans.check(Self::OVERLAP)?;
        Ok(())
    }
}
