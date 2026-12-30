//! Running a bundle's word heads over the features its encoder gives,
//! the same from every caller: the token tagger's labels and their
//! probabilities, the biaffine parser's trees, the edit-tree
//! lemmatizer's lemmas, and the windows a long sequence is read in
//! (`plan`). The analysis annotators (`turbo-tagger`) and the in-process
//! analyzer of the C interface both decode through here, so a head gives
//! one answer whichever asks.

use std::borrow::Cow;
use std::ops::Range;

pub use super::pieces::MAX_PARSE_WORDS;
use super::pieces::pieces;
use super::{BiaffineParser, EditTreeLemmatizer, TokenTagger, lemmatizer, parser, tagger};
use crate::status::{Error, INVALID_ARGUMENT, INVALID_SHAPE, Result};

/// What a sequence decoded to: each word's label and the softmax
/// probability of that label among the word's own scores.
#[derive(Debug, Clone, PartialEq)]
pub struct Decoded {
    pub tags: Vec<u32>,
    pub prob: Vec<f64>,
}

/// One sentence parsed: each word's head (0 the root, else the word's
/// position from 1) and relation label.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parse {
    pub heads: Vec<u32>,
    pub relations: Vec<u32>,
}

/// A lemma lookup that overrides a lemmatizer head where it has an answer.
pub trait LemmaDictionary: Send + Sync {
    /// The lemma listed for `form` under `tag` (the tag head's label, None
    /// when the lemmatizer reads no tags), or None to keep the head's.
    fn lemma(&self, form: &str, tag: Option<&str>) -> Option<String>;
}

impl<F: Fn(&str, Option<&str>) -> Option<String> + Send + Sync> LemmaDictionary for F {
    fn lemma(&self, form: &str, tag: Option<&str>) -> Option<String> {
        self(form, tag)
    }
}

/// Whether a head's layer id names the layer `id`. A head's id is always
/// `turboembed:<name>`; until the analysis layer ids move to that
/// namespace too, the names after the namespaces are compared.
pub fn same_layer(head: &str, id: &str) -> bool {
    let name = |s: &str| s.rsplit_once(':').map_or(s, |(_, n)| n).to_owned();
    name(head) == name(id)
}

/// Keeps the last `want` of the `have` layer taps of each sequence's
/// `[have, words, hidden]` features: what a head reading fewer layers
/// than the encoder gave takes.
pub fn tail_taps(features: &[Vec<f32>], have: usize, want: usize) -> Cow<'_, [Vec<f32>]> {
    if have == want {
        return Cow::Borrowed(features);
    }
    Cow::Owned(features.iter().map(|f| f[f.len() - (f.len() / have) * want..].to_vec()).collect())
}

/// The words `range` of one sequence's `[taps, words, hidden]` features.
pub fn slice_tapped(features: &[f32], taps: usize, hidden: usize, range: &Range<usize>) -> Vec<f32> {
    let stride = features.len() / taps;
    let rows = |t: usize| &features[t * stride + range.start * hidden..t * stride + range.end * hidden];
    (0..taps).flat_map(rows).copied().collect()
}

/// Each sequence decoded by `tagger` from its word features `[taps *
/// words * hidden]` and its words' text, which a head with a `hash_embed`
/// reads.
pub fn decode_tagger(tagger: &TokenTagger, features: &[Vec<f32>], forms: &[Vec<&str>]) -> Result<Vec<Decoded>> {
    decode_tagger_language(tagger, features, forms, None)
}

/// As [`decode_tagger`], selecting a language embedding by name.
pub fn decode_tagger_language(
    tagger: &TokenTagger,
    features: &[Vec<f32>],
    forms: &[Vec<&str>],
    language: Option<&str>,
) -> Result<Vec<Decoded>> {
    let (mut scores, mut work) = (Vec::new(), tagger::Work::default());
    let labels = tagger.labels().len();
    let lens = tagger.scores_sequences_language(features, forms, language, &mut scores, &mut work)?;
    let mut out = Vec::with_capacity(lens.len());
    let mut at = 0usize;
    for n in lens {
        let seq_scores = &scores[at * labels..][..n * labels];
        at += n;
        let mut tags = Vec::new();
        tagger.decode(seq_scores, n, &mut tags)?;
        let prob = tags
            .iter()
            .enumerate()
            .map(|(w, &t)| {
                let row = &seq_scores[w * labels..][..labels];
                let m = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
                let z: f64 = row.iter().map(|&v| (v as f64 - m).exp()).sum();
                (row[t as usize] as f64 - m).exp() / z
            })
            .collect();
        out.push(Decoded { tags, prob });
    }
    Ok(out)
}

/// Each sequence parsed by `parser` from its word features and its words'
/// text. One of more than [`MAX_PARSE_WORDS`] words is parsed in pieces.
pub fn parse_sequences(parser: &BiaffineParser, features: &[Vec<f32>], forms: &[Vec<&str>]) -> Result<Vec<Parse>> {
    parse_sequences_language(parser, features, forms, None)
}

/// As [`parse_sequences`], selecting a language embedding by name.
pub fn parse_sequences_language(
    parser: &BiaffineParser,
    features: &[Vec<f32>],
    forms: &[Vec<&str>],
    language: Option<&str>,
) -> Result<Vec<Parse>> {
    if features.len() != forms.len() {
        let message = format!("the forms of {} sequences for the features of {}", forms.len(), features.len());
        return Err(Error::new(INVALID_SHAPE, message));
    }
    let mut work = ParseWork::default();
    features.iter().zip(forms).map(|(f, words)| parse_sequence(parser, f, words, language, &mut work)).collect()
}

#[derive(Default)]
struct ParseWork {
    arcs: Vec<f32>,
    scores: Vec<f32>,
    parser: parser::Work,
}

/// One sentence parsed. The pieces of a long one ([`pieces()`]) are each
/// parsed as a sentence, and the roots of the later ones hang from the
/// first one's root, so the sentence still has one tree with one root.
fn parse_sequence(
    parser: &BiaffineParser,
    features: &[f32],
    words: &[&str],
    language: Option<&str>,
    w: &mut ParseWork,
) -> Result<Parse> {
    let one = |features: &[f32], n: usize, w: &mut ParseWork| -> Result<Parse> {
        let ids: Vec<u32> = (0..n as u32).collect();
        parser.arcs_language(features, &ids, language, &mut w.arcs, &mut w.parser)?;
        let (mut heads, mut relations) = (Vec::new(), Vec::new());
        parser.decode(&w.arcs, n, &mut heads)?;
        parser.relations(&heads, &mut w.scores, &w.parser)?;
        parser.relation_labels(&w.scores, n, &mut relations)?;
        Ok(Parse { heads, relations })
    };
    let n = words.len();
    if n <= MAX_PARSE_WORDS {
        return one(features, n, w);
    }
    let (hidden, labels) = (parser.hidden(), parser.labels().len());
    let taps = features.len() / (n * hidden);
    if taps == 0 || taps * n * hidden != features.len() {
        let message = format!("{} feature values for {n} words of {hidden}", features.len());
        return Err(Error::new(INVALID_SHAPE, message));
    }
    let mut out = Parse { heads: Vec::with_capacity(n), relations: Vec::with_capacity(n) };
    let mut first_root = 0;
    for piece in pieces(words) {
        let mut parse = one(&slice_tapped(features, taps, hidden, &piece), piece.len(), w)?;
        let root = parse.heads.iter().position(|&h| h == 0).expect("a tree has a root");
        parse.heads.iter_mut().for_each(|h| *h += piece.start as u32);
        if piece.start == 0 {
            first_root = root as u32 + 1;
            parse.heads[root] = 0;
        } else {
            parse.heads[root] = first_root;
            parse.relations[root] = joining_relation(parser.labels(), &w.scores[root * labels..][..labels]);
        }
        out.heads.append(&mut parse.heads);
        out.relations.append(&mut parse.relations);
    }
    Ok(out)
}

/// The relation of a later piece's root to the first root: `parataxis`,
/// Universal Dependencies' name for clauses side by side without a joining
/// word, or without that label the best of its `scores` but `root`'s.
fn joining_relation(labels: &[String], scores: &[f32]) -> u32 {
    if let Some(at) = labels.iter().position(|l| l == "parataxis") {
        return at as u32;
    }
    let mut best = None;
    for (l, &score) in scores.iter().enumerate().filter(|&(l, _)| labels[l] != "root") {
        if best.is_none_or(|(_, b)| score > b) {
            best = Some((l, score));
        }
    }
    best.map_or(0, |(l, _)| l as u32)
}

/// The tags the lemmatizer `lem` reads for each sequence, when its
/// `pos_input` names a tagger: `given` as they are, else decoded by
/// `pos_tagger` from `pos` (the tagger's features, or the lemmatizer's
/// own when both pool words alike and read the same layer taps).
pub struct LemmaTags<'a> {
    pub pos_tagger: Option<&'a TokenTagger>,
    pub pos: Option<&'a [Vec<f32>]>,
    pub given: Option<&'a [Vec<u32>]>,
}

/// Each sequence's lemmas by `lem`, from its features `head`, `forms` its
/// words' text; `dictionary` over the head where it lists a lemma.
pub fn lemmatize_sequences(
    lem: &EditTreeLemmatizer,
    tags: LemmaTags<'_>,
    dictionary: Option<&dyn LemmaDictionary>,
    head: &[Vec<f32>],
    forms: &[Vec<&str>],
) -> Result<Vec<Vec<String>>> {
    lemmatize_sequences_language(lem, tags, dictionary, head, forms, None)
}

/// As [`lemmatize_sequences`], selecting a language embedding by name.
pub fn lemmatize_sequences_language(
    lem: &EditTreeLemmatizer,
    tags: LemmaTags<'_>,
    dictionary: Option<&dyn LemmaDictionary>,
    head: &[Vec<f32>],
    forms: &[Vec<&str>],
    language: Option<&str>,
) -> Result<Vec<Vec<String>>> {
    let stride = lem.taps() * lem.hidden();
    let (mut scores, mut decoded, mut trees) = (Vec::new(), Vec::new(), Vec::new());
    let (mut tw, mut lw) = (tagger::Work::default(), lemmatizer::Work::default());
    let mut out = Vec::with_capacity(head.len());
    for (s, f) in head.iter().enumerate() {
        let n = f.len() / stride;
        let ids: Vec<u32> = (0..n as u32).collect();
        let words = &forms[s];
        if words.len() != n {
            return Err(Error::new(INVALID_ARGUMENT, format!("{} forms for {n} words", words.len())));
        }
        let tagged: Option<&[u32]> = match (tags.pos_tagger, tags.given) {
            (Some(_), Some(given)) => Some(&given[s]),
            (Some(t), None) => {
                let pf = tags.pos.map_or(f, |p| &p[s]);
                // A hashed tag head reads each word's text too.
                let language = t.spec().language.as_ref().and(language);
                t.scores_language(pf, &ids, Some(words), language, &mut scores, &mut tw)?;
                t.decode(&scores, n, &mut decoded)?;
                Some(&decoded[..])
            }
            (None, _) => None,
        };
        let language = lem.spec().language.as_ref().and(language);
        lem.scores_language(f, &ids, tagged, language, &mut scores, &mut lw)?;
        lem.decode(&scores, words, &mut trees)?;
        let mut lemmas = lem.lemmas_tagged(&trees, words, tagged)?;
        if let Some(d) = dictionary {
            let labels = tags.pos_tagger.map(TokenTagger::labels);
            for (k, lemma) in lemmas.iter_mut().enumerate() {
                let tag = labels.zip(tagged).map(|(l, t)| l[t[k] as usize].as_str());
                if let Some(listed) = d.lemma(words[k], tag) {
                    *lemma = listed;
                }
            }
        }
        out.push(lemmas);
    }
    Ok(out)
}

/// The windows a sequence is read in whose words have `lens` pieces each
/// (every one at least 1 and at most `width`), as words `a..b`, and the
/// window each word's features come from. A sequence whose pieces fit
/// one window is read in one; a longer one in windows of whole words,
/// each starting about half a window after the last, and each word's
/// features come from the window where it has the most pieces of context
/// on its nearer side (the earlier on a tie).
pub fn plan(lens: &[usize], width: usize) -> (Vec<(usize, usize)>, Vec<usize>) {
    let n = lens.len();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut a = 0;
    while a < n {
        let (mut b, mut used) = (a, 0);
        while b < n && used + lens[b] <= width {
            used += lens[b];
            b += 1;
        }
        spans.push((a, b));
        if b == n {
            break;
        }
        // The next window starts at the first word of the second half.
        let (mut next, mut seen) = (a, 0);
        while next < b && seen < used / 2 {
            seen += lens[next];
            next += 1;
        }
        a = next.max(a + 1);
    }
    // A word's context in a window: the pieces on its nearer side, a
    // sequence's own ends counting as all the context there is.
    let context = |&(a, b): &(usize, usize), w: usize| -> usize {
        let before = if a == 0 { usize::MAX } else { lens[a..w].iter().sum() };
        let after = if b == n { usize::MAX } else { lens[w + 1..b].iter().sum() };
        before.min(after)
    };
    let owner = (0..n)
        .map(|w| {
            let mut best: Option<(usize, usize)> = None;
            for (i, span) in spans.iter().enumerate() {
                if span.0 <= w && w < span.1 {
                    let c = context(span, w);
                    if best.is_none_or(|(_, bc)| c > bc) {
                        best = Some((i, c));
                    }
                }
            }
            best.map_or(0, |(i, _)| i)
        })
        .collect();
    (spans, owner)
}
