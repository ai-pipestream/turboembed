//! Score a document that exceeds the encoder context one candidate sentence
//! at a time. Pair indices in the output still refer to the original entities.
use std::collections::BTreeMap;

use turbo_analysis::{Ix, Span};
use turbo_analysis_layers::Sentences;

use super::{Mention, RelationError, RelationScorer};

pub(super) fn score(
    scorer: &impl RelationScorer,
    text: &str,
    mentions: &[Mention<'_>],
    pairs: &[(u32, u32)],
    labels: &[&str],
    sentences: &Sentences,
    out: &mut Vec<f32>,
) -> Result<(), RelationError> {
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
        let scores = score_labels(scorer, &text[span.start as usize..span.end as usize], &local, &local_pairs, labels)?;
        for ((position, _, _), row) in group.iter().zip(scores.chunks_exact(labels.len())) {
            let offset = position * labels.len();
            out[offset..offset + labels.len()].copy_from_slice(row);
        }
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
    if scores.len() != pairs.len() * labels.len() {
        return Err(RelationError::BadScorerOutput("wrong number of sentence scores".into()));
    }
    Ok(scores)
}
