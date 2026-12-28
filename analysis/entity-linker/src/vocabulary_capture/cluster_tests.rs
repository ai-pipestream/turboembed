//! The comparison of candidate groups: its shortcuts and its bound.

use super::*;

fn entry(term: &str, documents: u64) -> TermEvidenceEntry {
    let mut entry = TermEvidenceEntry::new(TermEvidenceKey::new(term, "en"));
    entry.surface_counts.insert(term.to_owned(), documents);
    (entry.term_count, entry.doc_frequency) = (documents, documents);
    entry
}

/// Vectors that lean one way, as an encoder's do, from a fixed sequence.
fn rows(n: usize) -> Vec<Vec<f32>> {
    let mut state = 7u64;
    let mut next = || {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (state >> 40) as f32 / (1u64 << 24) as f32
    };
    (0..n).map(|_| (0..16).map(|_| next() + 0.3).collect()).collect()
}

#[test]
fn the_guarded_threshold_is_the_mean_over_all_pairs() {
    let mut rows = rows(60);
    rows.push(vec![0.0; 16]);
    let slices: Vec<Option<&[f32]>> = rows.iter().map(|row| Some(row.as_slice())).chain([None]).collect();
    let (mut sum, mut pairs) = (0.0, 0);
    for (i, a) in rows.iter().enumerate() {
        for b in &rows[i + 1..] {
            sum += f64::from(cosine_sim(a, b));
            pairs += 1;
        }
    }
    let expected = (sum / f64::from(pairs)) as f32 + 0.05;
    let guarded = anisotropy_guarded_threshold(&slices, 0.1);
    assert!((guarded - expected).abs() < 1e-5, "{guarded} and {expected}");
    assert_eq!(anisotropy_guarded_threshold(&slices, 0.99), 0.99);
    assert_eq!(anisotropy_guarded_threshold(&slices[..2], 0.1), 0.1, "too few pairs for a mean");
}

#[test]
fn past_the_limit_the_groups_in_the_fewest_documents_are_not_compared() {
    let entries = [entry("feeder", 5), entry("busbar", 1), entry("relay", 9), entry("breaker", 3)];
    let groups: Vec<Vec<&TermEvidenceEntry>> = entries.iter().map(|e| vec![e]).collect();
    assert_eq!(most_seen(&groups, 4), [0, 1, 2, 3]);
    assert_eq!(most_seen(&groups, 2), [0, 2]);

    let same = [1.0f32, 0.0];
    let candidates: Vec<Candidate<'_>> =
        groups.iter().zip(&entries).map(|(g, e)| Candidate::new(g, &e.key.folded_surface, Some(&same))).collect();
    let mut sets = union_similar(&candidates, &[0, 2], 0.9);
    assert_eq!((0..4).map(|i| sets.find(i)).collect::<Vec<_>>(), [0, 1, 0, 3]);
}
