//! Two-pass token windows for opt-in calibrated S32 packages. The first pass
//! keeps confident mentions and proposes other spans across labels. A proposal
//! must pass the original threshold in one balanced window to become a mention.
//!
//! The first pass is a prefilter, and it bounds recall. Only the source
//! windows are scored in it, so a span that every source window scores below
//! [`proposal_floor`] is never rescored, even where a balanced window alone
//! would score it over the threshold. Lowering [`PROPOSAL_FRACTION`] rescues
//! such spans at the cost of more second-pass windows.
use crate::{Candidate, ExtractionSchema, Model, heads::Work, window::Window};
use std::collections::{BTreeMap, BTreeSet};

/// The share of the threshold a first-pass score must reach for its span to
/// be proposed to a balanced window.
const PROPOSAL_FRACTION: f32 = 0.25;

/// The share of the room between the threshold and 1 that a first-pass score
/// may stay under 1 and still be kept without rescoring.
const CONFIDENT_MARGIN: f32 = 0.25;

/// The lowest first-pass score that proposes a span: 0.125 at a 0.5 threshold.
fn proposal_floor(threshold: f32) -> f32 {
    threshold * PROPOSAL_FRACTION
}

/// The lowest first-pass score kept as a mention with no second pass: 0.875
/// at a 0.5 threshold.
fn confident_floor(threshold: f32) -> f32 {
    1.0 - (1.0 - threshold) * CONFIDENT_MARGIN
}

pub(super) fn score(
    model: &Model,
    schema: &ExtractionSchema,
    windows: &[Window],
    work: &mut Work,
    scored: Vec<Vec<Candidate>>,
) -> Result<Vec<Candidate>, turbo_analysis_embed::RunFailure> {
    let Some(first) = windows.first() else { return Ok(vec![]) };
    let mut prefix = first.packed.clone();
    prefix.ids.truncate(prefix.words[0]);
    prefix.words.clear();
    let mut pieces = Vec::new();
    let mut proposals = BTreeSet::new();
    let confirm_ties = model.window_policy == crate::hailo_projection::WindowPolicy::ConfirmTies;
    let mut original = BTreeMap::new();
    let mut kept = Vec::with_capacity(windows.len());
    for (w, raw) in windows.iter().zip(scored) {
        let p = &w.packed;
        for (i, st) in p.words.iter().copied().enumerate() {
            let end = p.words.get(i + 1).copied().unwrap_or(p.ids.len() - 1);
            pieces.push(&p.ids[st..end]);
        }
        // Balanced windows can draw context from an adjacent source window.
        // Keep its pieces even when none of its own candidates need decoding.
        let mut confident = Vec::new();
        for mut c in raw {
            if c.score >= proposal_floor(schema.threshold()) {
                c.start += w.tokens.start;
                c.end += w.tokens.start;
                proposals.insert((c.start, c.end));
                if confirm_ties && c.score >= schema.threshold() {
                    original.insert((c.start, c.end, c.label), (w.tokens.start, c.clone()));
                }
                if c.score >= confident_floor(schema.threshold()) {
                    confident.push(c);
                }
            }
        }
        kept.push(crate::decode(confident, schema));
    }
    let budget = model.encoder_config().max_sequence - prefix.ids.len() - 1;
    let mut ends = Vec::with_capacity(pieces.len());
    let (mut right, mut used) = (0, 0);
    for left in 0..pieces.len() {
        while right < pieces.len() && used + pieces[right].len() <= budget && right - left < crate::schema::MAX_TOKENS {
            used += pieces[right].len();
            right += 1;
        }
        ends.push(right);
        used -= pieces[left].len();
    }
    let mut groups: BTreeMap<usize, BTreeSet<(usize, usize)>> = BTreeMap::new();
    let mut confirmation = BTreeSet::new();
    for (a, b) in proposals {
        let source = windows.partition_point(|w| w.tokens.end <= a);
        if kept[source].iter().any(|c| conflicts(a, b, c.start, c.end, schema.mode())) {
            continue;
        }
        let left = owner(&ends, a, b, budget).ok_or("no window for proposed span")?;
        groups.entry(left).or_default().insert((a - left, b - left));
        if confirm_ties
            && original.range((a, b, 0)..=(a, b, usize::MAX)).next().is_some()
            && let Some(other) = alternative(&ends, a, b, left, windows[source].tokens.start)
        {
            groups.entry(other).or_default().insert((a - other, b - other));
            confirmation.insert((other, a, b));
        }
    }
    let mut scores = vec![Vec::new(); windows.len()];
    for (left, targets) in groups {
        let mut p = prefix.clone();
        for word in &pieces[left..ends[left]] {
            p.words.push(p.ids.len());
            p.ids.extend_from_slice(word);
        }
        p.ids.push(model.config().eos_token);
        for mut c in model.score_window(&p, schema, work)? {
            if targets.contains(&(c.start, c.end)) {
                c.start += left;
                c.end += left;
                // Proposals never cross the original window boundary. Decoding
                // independently there bounds overlap comparisons on long documents.
                if confirmation.contains(&(left, c.start, c.end)) {
                    let Some((first, prior)) = original.get(&(c.start, c.end, c.label)) else { continue };
                    if *first == left {
                        continue;
                    }
                    cap_confirmation(&mut c, prior);
                }
                let source = windows.partition_point(|w| w.tokens.end <= c.start);
                scores[source].push(c);
            }
        }
    }
    let mut accepted = Vec::new();
    for (cs, mut strong) in scores.into_iter().zip(kept) {
        strong.extend(crate::decode(cs, schema));
        strong.sort_by_key(|c| (c.start, c.end));
        accepted.extend(strong);
    }
    Ok(accepted)
}

// Use the same overlap rule in both passes, including equal spans with different labels.
pub(super) fn conflicts(a: usize, b: usize, x: usize, y: usize, mode: crate::Decode) -> bool {
    a < y && x < b && (mode == crate::Decode::Flat || (a == x && b == y) || !((a <= x && y <= b) || (x <= a && b <= y)))
}

// Each end is exclusive. Prefer the earliest window when flank lengths tie.
fn owner(ends: &[usize], a: usize, b: usize, budget: usize) -> Option<usize> {
    let mut best = None;
    for (left, &right) in ends.iter().enumerate().take(a + 1).skip(b.saturating_sub(budget)) {
        if right < b {
            continue;
        }
        let balance = (a - left).min(right - b);
        if best.is_none_or(|(v, _)| balance > v) {
            best = Some((balance, left));
        }
    }
    best.map(|(_, left)| left)
}

// A second score can confirm the original only in a distinct, equally
// balanced window. Keep the first such tie so evaluation order is stable.
fn alternative(ends: &[usize], a: usize, b: usize, first: usize, original: usize) -> Option<usize> {
    let balance = (a - first).min(ends[first] - b);
    (first + 1..=a).find(|&left| left != original && ends[left] >= b && (a - left).min(ends[left] - b) == balance)
}

// Confirmation adds an alternative to the owner. Only that extra
// candidate is limited by the score of the original window.
fn cap_confirmation(candidate: &mut Candidate, prior: &Candidate) {
    if prior.logit < candidate.logit {
        candidate.logit = prior.logit;
        candidate.score = prior.score;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confirmation_competes_with_the_owner_after_capping() {
        let candidate =
            |logit: f32| Candidate { start: 3, end: 4, label: 0, logit, score: 1.0 / (1.0 + (-logit).exp()) };
        let original = candidate(1.0);
        for mode in [crate::Decode::Nested, crate::Decode::Flat] {
            let schema = ExtractionSchema::new(vec!["person".into()], 0.5, mode).unwrap();
            for (owner, alternate, expected) in [(1.0, 0.5, 1.0), (-0.5, 2.0, 1.0), (-0.5, 0.5, 0.5)] {
                let mut extra = candidate(alternate);
                cap_confirmation(&mut extra, &original);
                let decoded = crate::decode(vec![candidate(owner), extra], &schema);
                assert_eq!(decoded, [candidate(expected)]);
            }
        }
    }

    #[test]
    fn the_first_pass_floors_sit_a_quarter_in_from_each_end() {
        // Every value is exact in f32, so the floors are pinned to the bit:
        // a score at a floor is in, the next score below it is out.
        for (threshold, proposal, confident) in
            [(0.5, 0.125, 0.875), (0.25, 0.0625, 0.8125), (1.0, 0.25, 1.0), (0.0, 0.0, 0.75)]
        {
            assert_eq!(proposal_floor(threshold), proposal, "{threshold}");
            assert_eq!(confident_floor(threshold), confident, "{threshold}");
            assert!(proposal <= threshold && threshold <= confident, "{threshold}");
        }
    }

    #[test]
    fn confirmation_requires_an_equally_balanced_window_distinct_from_the_original() {
        let ends = [4, 5, 6, 7, 8, 8, 8, 8];
        assert_eq!(owner(&ends, 3, 4, 4), Some(1));
        assert_eq!(alternative(&ends, 3, 4, 1, 0), Some(2));
        assert_eq!(alternative(&ends, 3, 4, 1, 2), None);
        assert_eq!(alternative(&ends, 0, 1, 0, 0), None);
    }

    #[test]
    fn strong_spans_keep_their_boundaries_under_both_decode_modes() {
        use crate::Decode::{Flat, Nested};
        for mode in [Flat, Nested] {
            assert!(conflicts(3, 6, 3, 6, mode));
            assert!(conflicts(3, 6, 4, 7, mode));
            assert!(!conflicts(3, 6, 6, 9, mode));
        }
        assert!(conflicts(3, 6, 2, 7, Flat));
        assert!(!conflicts(3, 6, 2, 7, Nested));
    }

    #[test]
    fn balances_whole_words_with_stable_ties_and_clipped_ends() {
        let ends = [4, 5, 6, 7, 8, 8, 8, 8];
        assert_eq!(owner(&ends, 3, 4, 4), Some(1));
        assert_eq!(owner(&ends, 0, 1, 4), Some(0));
        assert_eq!(owner(&ends, 7, 8, 4), Some(4));
        assert_eq!(owner(&ends, 2, 6, 4), Some(2));
        assert_eq!(owner(&ends, 2, 7, 4), None);
    }
}
