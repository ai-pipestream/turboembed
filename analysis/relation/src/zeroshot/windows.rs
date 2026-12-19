//! Score a document that exceeds the encoder context one candidate sentence
//! at a time. Pair indices in the output still refer to the original entities.
use std::collections::{BTreeMap, BTreeSet};

use turbo_analysis::{Ix, Span};
use turbo_analysis_layers::Sentences;

use super::{Mention, RelationError, RelationScorer, ZeroShotRelationConfig};

pub(super) struct Schema<'a> {
    pub config: &'a ZeroShotRelationConfig,
    pub kinds: &'a super::annotate::Kinds,
}

// Index in the document's pair list, head and tail in the document entity layer.
type Candidate = (usize, u32, u32);

impl Schema<'_> {
    /// A question need not assert a fact. Two different labels for the
    /// same pair may be compatible, so check them rather than choosing a
    /// winner. Count only labels the schema would actually emit.
    fn uncertain(&self, question: bool, group: &[Candidate], scores: &[f32]) -> BTreeSet<(u32, u32)> {
        let mut first = BTreeMap::new();
        let mut check = BTreeSet::new();
        let labels = &self.config.labels;
        for (&(_, h, t), row) in group.iter().zip(scores.chunks_exact(labels.len())) {
            let pair = (h.min(t), h.max(t));
            for (l, label) in labels.iter().enumerate() {
                if row[l] >= label.threshold.unwrap_or(self.config.threshold) as f32
                    && self.kinds.admits(l, h as usize, t as usize)
                    && (question || *first.entry(pair).or_insert(l) != l)
                {
                    check.insert(pair);
                }
            }
        }
        check
    }

    fn confirm(&self, group: &[Candidate], uncertain: &BTreeSet<(u32, u32)>, scores: &mut [f32], context: &[f32]) {
        let n = self.config.labels.len();
        for (&(_, h, t), (row, other)) in group.iter().zip(scores.chunks_exact_mut(n).zip(context.chunks_exact(n))) {
            if !uncertain.contains(&(h.min(t), h.max(t))) {
                continue;
            }
            // The scorer can switch direction on a symmetric relation.
            // Rows retain the document's (head, tail) sort order.
            let reverse = group.binary_search_by_key(&(t, h), |&(_, a, b)| (a, b)).ok();
            for (l, label) in self.config.labels.iter().enumerate() {
                let mut support = other[l];
                if label.symmetric
                    && let Some(r) = reverse
                {
                    support = support.max(context[r * n + l]);
                }
                row[l] = row[l].min(support);
            }
        }
    }
}

pub(super) fn score(
    scorer: &impl RelationScorer,
    text: &str,
    mentions: &[Mention<'_>],
    pairs: &[(u32, u32)],
    schema: Schema<'_>,
    sentences: &Sentences,
    out: &mut Vec<f32>,
) -> Result<(), RelationError> {
    let labels: Vec<_> = schema.config.labels.iter().map(|l| l.name.as_str()).collect();
    let mut groups = BTreeMap::new();
    for (i, &(head, tail)) in pairs.iter().enumerate() {
        let sentence = sentences
            .spans
            .covering_at(mentions[head as usize].span.start)
            .ok_or_else(|| RelationError::InvalidInput("relation outside sentence".into()))?;
        groups.entry(sentence.get()).or_insert_with(Vec::new).push((i, head, tail));
    }
    out.clear();
    out.resize(pairs.len() * labels.len(), 0.0);
    for (i, group) in groups {
        let span = sentences.spans.get(Ix::new(i as u32));
        let mut ids = BTreeMap::new();
        let mut local = Vec::new();
        let mut remap = |id: u32| -> Result<u32, RelationError> {
            let m = mentions[id as usize];
            if m.span.start < span.start || m.span.end > span.end {
                return Err(RelationError::InvalidInput("entity crosses relation sentence boundary".into()));
            }
            Ok(*ids.entry(id).or_insert_with(|| {
                local.push(Mention {
                    span: Span::new(m.span.start - span.start, m.span.end - span.start),
                    kind: m.kind,
                });
                (local.len() - 1) as u32
            }))
        };
        let local_pairs =
            group.iter().map(|&(_, h, t)| Ok((remap(h)?, remap(t)?))).collect::<Result<Vec<_>, RelationError>>()?;
        let sentence = &text[span.start as usize..span.end as usize];
        let mut scores = score_labels(scorer, sentence, &local, &local_pairs, &labels)?;
        let question = sentence
            .trim_end_matches(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '”' | '’' | '»' | ')' | ']'))
            .ends_with(['?', '？', '؟']);
        if scorer.confirm_sentence_scores()
            && let Some(context) = context_span(sentences, mentions, i, span, question)
            && let uncertain = schema.uncertain(question, &group, &scores)
            && !uncertain.is_empty()
        {
            let shift = span.start - context.start;
            for m in &mut local {
                m.span = Span::new(m.span.start + shift, m.span.end + shift);
            }
            let mut check = Vec::new();
            let passage = &text[context.start as usize..context.end as usize];
            match scorer.score(passage, &local, &local_pairs, &labels, &mut check) {
                Ok(()) => {
                    validate(&check, scores.len())?;
                    schema.confirm(&group, &uncertain, &mut scores, &check);
                }
                // Optional context must never displace the original sentence or labels.
                Err(RelationError::OverLimit { limit: "encoder max_sequence", .. }) => {}
                Err(e) => return Err(e),
            }
        }
        for ((position, _, _), row) in group.iter().zip(scores.chunks_exact(labels.len())) {
            let offset = position * labels.len();
            out[offset..offset + labels.len()].copy_from_slice(row);
        }
    }
    Ok(())
}

/// A reply can repeat a question's premise without asserting it. Use the
/// lead-in when available, independent of how many entities NER detected
/// there. For competing labels, avoid introducing another pair of mentions.
fn context_span(
    sentences: &Sentences,
    mentions: &[Mention<'_>],
    i: usize,
    focus: Span,
    question: bool,
) -> Option<Span> {
    if question && i > 0 {
        return Some(Span::new(sentences.spans.get(Ix::new((i - 1) as u32)).start, focus.end));
    }
    [i.checked_sub(1), (i + 1 < sentences.spans.len()).then_some(i + 1)]
        .into_iter()
        .flatten()
        .map(|j| sentences.spans.get(Ix::new(j as u32)))
        .map(|s| {
            let count = mentions.iter().filter(|m| m.span.start < s.end && s.start < m.span.end).take(2).count();
            (count, s)
        })
        .filter(|(count, _)| *count < 2)
        .min_by_key(|(count, _)| *count)
        .map(|(_, s)| Span::new(focus.start.min(s.start), focus.end.max(s.end)))
}

/// Validate both passes before taking a minimum, which could hide NaN.
fn validate(scores: &[f32], expected: usize) -> Result<(), RelationError> {
    if scores.len() != expected {
        return Err(RelationError::BadScorerOutput("wrong number of sentence scores".into()));
    }
    if let Some(s) = scores.iter().find(|s| !(0.0..=1.0).contains(*s)) {
        return Err(RelationError::BadScorerOutput(format!("a score outside [0, 1]: {s}")));
    }
    Ok(())
}

/// Keep the complete sentence when the combined label prompt is the part
/// that exceeds the encoder window. Restore pair-major, label-minor order.
fn score_labels(
    scorer: &impl RelationScorer,
    text: &str,
    mentions: &[Mention<'_>],
    pairs: &[(u32, u32)],
    labels: &[&str],
) -> Result<Vec<f32>, RelationError> {
    let mut scores = Vec::new();
    match scorer.score(text, mentions, pairs, labels, &mut scores) {
        Err(RelationError::OverLimit { limit: "encoder max_sequence", .. }) if labels.len() > 1 => {
            let (left, right) = labels.split_at(labels.len() / 2);
            let a = score_labels(scorer, text, mentions, pairs, left)?;
            let b = score_labels(scorer, text, mentions, pairs, right)?;
            scores.clear();
            for (a, b) in a.chunks_exact(left.len()).zip(b.chunks_exact(right.len())) {
                scores.extend_from_slice(a);
                scores.extend_from_slice(b);
            }
        }
        result => result?,
    }
    validate(&scores, pairs.len() * labels.len())?;
    Ok(scores)
}
