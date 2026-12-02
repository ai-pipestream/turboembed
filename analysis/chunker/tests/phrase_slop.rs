//! Regression, frequency, exhaustive-oracle, and worst-case latency tests for
//! positional phrase matching with repeated words and slop.

use std::time::Instant;

use turbo_chunker::terms::{Bm25, Bm25PostingIndex, Bm25PostingIndexBuilder};

const MAX_PHRASE_SLOP: u32 = 64;

fn build_single_row(tokens: &[&str]) -> Bm25PostingIndex {
    let mut b = Bm25PostingIndexBuilder::new();
    b.add_row_tokens(tokens).unwrap();
    b.build()
}

fn phrase_hits(tokens: &[&str], terms: &[&str], slop: u32) -> Vec<(u32, f64)> {
    build_single_row(tokens).phrase(Bm25::LUCENE, terms, slop, 10)
}

#[test]
fn repeated_word_requires_distinct_tokens_in_both_scoring_and_first_match() {
    // Issue #3022 reproduction: one "red" cannot satisfy "red blue red" at slop 2.
    let single_red = ["red", "blue", "x", "y"];
    assert!(phrase_hits(&single_red, &["red", "blue", "red"], 2).is_empty());
    assert_eq!(Bm25PostingIndex::first_phrase_match(&single_red, &["red", "blue", "red"], 2), None);

    // Exact match and sloppy match when two "red" tokens exist.
    let two_reds = ["red", "blue", "red", "x"];
    assert_eq!(phrase_hits(&two_reds, &["red", "blue", "red"], 0).len(), 1);
    assert_eq!(phrase_hits(&two_reds, &["red", "blue", "red"], 2).len(), 1);
    assert_eq!(Bm25PostingIndex::first_phrase_match(&two_reds, &["red", "blue", "red"], 0), Some(vec![0, 1, 2]));
    assert_eq!(Bm25PostingIndex::first_phrase_match(&two_reds, &["red", "blue", "red"], 2), Some(vec![0, 1, 2]));

    // Reordered repeated copies: "b a a b a c a c" with "a a b b" at slop 4.
    let reordered = ["b", "a", "a", "b", "a", "c", "a", "c"];
    assert_eq!(phrase_hits(&reordered, &["a", "a", "b", "b"], 4).len(), 1);
    let matched = Bm25PostingIndex::first_phrase_match(&reordered, &["a", "a", "b", "b"], 4)
        .expect("reordered repeated phrase must match at slop 4");
    assert_eq!(matched, vec![1, 2, 0, 3]);
    assert_distinct_valid_match(&reordered, &["a", "a", "b", "b"], 4, &matched);
}

#[test]
fn repeated_word_phrase_frequency_does_not_overcount() {
    // A 3-token row holding one "red blue red" must score tf = 1 even at slop 4
    // (where both forward and reverse starts would otherwise match).
    let one_copy = ["red", "blue", "red"];
    let two_copies = ["red", "blue", "red", "red", "blue", "red"];

    let mut b = Bm25PostingIndexBuilder::new();
    let r_one = b.add_row_tokens(&one_copy).unwrap();
    let r_overlap = b.add_row_tokens(&["red", "blue", "x", "y", "red", "blue", "red"]).unwrap();
    let r_two = b.add_row_tokens(&two_copies).unwrap();
    let ix = b.build();

    let hits_slop2 = ix.phrase(Bm25::LUCENE, &["red", "blue", "red"], 2, 10);
    assert_eq!(hits_slop2.len(), 3);

    // Build an isolated reference where a row of the same length has exact tf = 1 vs tf = 2.
    let mut b_ref = Bm25PostingIndexBuilder::new();
    b_ref.add_row_tokens(&["red", "blue", "red"]).unwrap();
    let ref_ix = b_ref.build();
    let expected_tf1_len3 = ref_ix.phrase(Bm25::LUCENE, &["red", "blue", "red"], 0, 1)[0].1;

    // On a single-row index of ["red", "blue", "red"], slop = 4 must match tf = 1, not tf = 2.
    let single_slop4 = phrase_hits(&one_copy, &["red", "blue", "red"], 4)[0].1;
    assert_eq!(single_slop4, expected_tf1_len3, "slop 4 must not double-count a single occurrence");

    // In the 3-row index, r_overlap has only 3 "red"s so it can hold at most 1 occurrence (tf = 1),
    // while r_two holds 2 disjoint occurrences (tf = 2) and must score strictly higher than r_overlap
    // (even after length normalization, r_two is shorter AND has tf = 2 vs tf = 1).
    let score_of = |row: u32| hits_slop2.iter().find(|&&(r, _)| r == row).unwrap().1;
    assert!(score_of(r_two) > score_of(r_one));
    assert!(score_of(r_one) > score_of(r_overlap));

    // A single "b" with three preceding "a"s must count tf = 1, not tf = 3.
    let single_b = phrase_hits(&["a", "a", "a", "b"], &["a", "b"], 3)[0].1;
    let one_ab = phrase_hits(&["a", "x", "x", "b"], &["a", "b"], 3)[0].1;
    assert_eq!(single_b, one_ab, "repeated 'a' must not multiply matches against a single 'b'");

    // Two disjoint occurrences "a b a b" must score higher than one occurrence in same length "a a a b".
    let two_ab = phrase_hits(&["a", "b", "a", "b"], &["a", "b"], 3)[0].1;
    assert!(two_ab > single_b);
}

#[test]
fn slop_clamps_to_max_and_handles_empty_and_single_term_phrases() {
    assert!(phrase_hits(&["a", "b"], &[], 0).is_empty());
    assert_eq!(Bm25PostingIndex::first_phrase_match(&["a", "b"], &[], 0), None);
    assert_eq!(Bm25PostingIndex::first_phrase_match(&["", "a", "b"], &["b"], 0), Some(vec![1]));
    assert_eq!(phrase_hits(&["a", "a", "b"], &["a"], 0).len(), 1);

    let mut row = vec!["a"];
    row.extend(std::iter::repeat_n("x", 64));
    row.push("a");
    // Distance between the two "a"s is 65 (gap of 64); slop = 64 suffices.
    assert_eq!(phrase_hits(&row, &["a", "a"], u32::MAX).len(), 1);
    assert!(Bm25PostingIndex::first_phrase_match(&row, &["a", "a"], u32::MAX).is_some());

    // One more filler token pushes distance to 66 (span 65 > MAX_PHRASE_SLOP = 64).
    let mut too_far = vec!["a"];
    too_far.extend(std::iter::repeat_n("x", 65));
    too_far.push("a");
    assert!(phrase_hits(&too_far, &["a", "a"], u32::MAX).is_empty());
    assert_eq!(Bm25PostingIndex::first_phrase_match(&too_far, &["a", "a"], u32::MAX), None);
}

fn assert_distinct_valid_match(row: &[&str], terms: &[&str], slop: u32, matched: &[u32]) {
    assert_eq!(matched.len(), terms.len());
    for (i, (&p, &want)) in matched.iter().zip(terms).enumerate() {
        assert_eq!(row[p as usize], want, "term mismatch at {i}");
        assert!(!matched[..i].contains(&p), "duplicate token position {p} in {matched:?}");
    }
    let min_off = matched.iter().enumerate().map(|(i, &p)| p as i64 - i as i64).min().unwrap();
    let max_off = matched.iter().enumerate().map(|(i, &p)| p as i64 - i as i64).max().unwrap();
    assert!(
        max_off - min_off <= i64::from(slop.min(MAX_PHRASE_SLOP)),
        "span {} exceeds slop {slop} for {matched:?}",
        max_off - min_off
    );
}

/// Exhaustive backtracking oracle over distinct token positions under Lucene
/// relative-offset span: `max_i(p_i - i) - min_i(p_i - i) <= slop`.
fn oracle_exists(row: &[&str], terms: &[&str], slop: u32) -> bool {
    let slop = i64::from(slop.min(MAX_PHRASE_SLOP));
    let mut lists: Vec<Vec<u32>> = vec![Vec::new(); terms.len()];
    for (pos, &tok) in row.iter().enumerate() {
        for (list, &want) in lists.iter_mut().zip(terms) {
            if tok == want {
                list.push(pos as u32);
            }
        }
    }
    if lists.iter().any(Vec::is_empty) {
        return false;
    }
    let mut used = vec![false; row.len()];
    fn dfs(i: usize, lists: &[Vec<u32>], slop: i64, min_o: i64, max_o: i64, used: &mut [bool]) -> bool {
        if i == lists.len() {
            return true;
        }
        for &p in &lists[i] {
            if used[p as usize] {
                continue;
            }
            let off = p as i64 - i as i64;
            let lo = min_o.min(off);
            let hi = max_o.max(off);
            if hi - lo <= slop {
                used[p as usize] = true;
                if dfs(i + 1, lists, slop, lo, hi, used) {
                    return true;
                }
                used[p as usize] = false;
            }
        }
        false
    }
    dfs(0, &lists, slop, i64::MAX, i64::MIN, &mut used)
}

fn run_oracle_cases(cases: usize) {
    const VOCAB: [&str; 4] = ["a", "b", "c", "d"];
    let mut seed: u64 = 0x517c_c1b7_2722_0a95;
    let mut next = || -> usize {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as usize
    };
    for case in 0..cases {
        let alpha = 2 + (next() % 3); // 2, 3, or 4 distinct words
        let row_len = 2 + (next() % 11); // 2..=12 tokens
        let phrase_len = 2 + (next() % 5); // 2..=6 terms
        let slop = (next() % 10) as u32;
        let row: Vec<&str> = (0..row_len).map(|_| VOCAB[next() % alpha]).collect();
        let terms: Vec<&str> = (0..phrase_len).map(|_| VOCAB[next() % alpha]).collect();

        let want = oracle_exists(&row, &terms, slop);
        let first = Bm25PostingIndex::first_phrase_match(&row, &terms, slop);
        let hits = phrase_hits(&row, &terms, slop);

        assert_eq!(
            first.is_some(),
            want,
            "case {case}: first_phrase_match != oracle for row={row:?} terms={terms:?} slop={slop}"
        );
        assert_eq!(!hits.is_empty(), want, "case {case}: phrase != oracle for row={row:?} terms={terms:?} slop={slop}");
        if let Some(ref matched) = first {
            assert_distinct_valid_match(&row, &terms, slop, matched);
        }
    }
}

#[test]
fn oracle_matches_exhaustive_distinct_token_search() {
    run_oracle_cases(2_000);
}

#[test]
#[ignore = "run in --release for 200,000-case exhaustive oracle receipt"]
fn oracle_200k_release_verification() {
    let start = Instant::now();
    run_oracle_cases(200_000);
    println!("200,000 oracle cases passed in {:?}", start.elapsed());
}

#[test]
fn worst_case_dense_repeated_row_stays_polynomial() {
    const WORDS3: [&str; 3] = ["a", "b", "c"];
    let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = || -> usize {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as usize
    };
    let row: Vec<&str> = (0..80).map(|_| WORDS3[next() % 3]).collect();
    let ix = build_single_row(&row);

    for phrase_len in [24usize, 64usize] {
        // 1) Repeating 3-word pattern matching the row's distribution.
        let dense_pattern: Vec<&str> = (0..phrase_len).map(|i| WORDS3[i % 3]).collect();
        // 2) Near-match that satisfies 63 positions and only lacks enough "a"s (all "a"s).
        let heavy_a: Vec<&str> = vec!["a"; phrase_len];
        // 3) Failing dense query where every word exists in the row, so every window must be scanned:
        //    80 tokens only have ~27 of each word, so 30x "a" + 34x "b" fails on multiplicity or window.
        let mut dense_near_miss: Vec<&str> = (0..phrase_len - 1).map(|i| WORDS3[i % 2]).collect();
        dense_near_miss.push("c");
        // 4) Substring of the row with reversed pairs to exercise full sloppy window search.
        let mut scrambled: Vec<&str> = row[..phrase_len].to_vec();
        scrambled.reverse();

        for (label, terms) in [
            ("dense_pattern", &dense_pattern),
            ("heavy_a", &heavy_a),
            ("dense_near_miss", &dense_near_miss),
            ("scrambled", &scrambled),
        ] {
            let t0 = Instant::now();
            let hits = ix.phrase(Bm25::LUCENE, terms, MAX_PHRASE_SLOP, 10);
            let first = Bm25PostingIndex::first_phrase_match(&row, terms, MAX_PHRASE_SLOP);
            let elapsed = t0.elapsed();
            println!("{label} len={phrase_len}: matched={} elapsed={elapsed:?}", !hits.is_empty());
            assert_eq!(!hits.is_empty(), first.is_some(), "{label} len={phrase_len}");
            assert!(elapsed.as_millis() < 250, "{label} len={phrase_len} took {:?} (expected polynomial ms)", elapsed);
        }
    }

    // Adversarial 200-token row where every term easily passes `tf >= group_count`
    // (forcing full window scan across `anchor_pos`) with `phrase_len = 64` and `slop = 64`.
    let mut adv_row: Vec<&str> = (0..120).map(|i| ["a", "b"][i % 2]).collect();
    adv_row.extend(std::iter::repeat_n("x", 40));
    adv_row.extend((0..40).map(|_| "c"));
    let adv_ix = build_single_row(&adv_row);
    let mut adv_terms: Vec<&str> = (0..32).map(|i| ["a", "b"][i % 2]).collect();
    adv_terms.extend(std::iter::repeat_n("c", 32));
    let t0 = Instant::now();
    let adv_hits = adv_ix.phrase(Bm25::LUCENE, &adv_terms, MAX_PHRASE_SLOP, 10);
    let adv_first = Bm25PostingIndex::first_phrase_match(&adv_row, &adv_terms, MAX_PHRASE_SLOP);
    let adv_elapsed = t0.elapsed();
    println!("adversarial_200tok len=64: matched={} elapsed={adv_elapsed:?}", !adv_hits.is_empty());
    assert_eq!(!adv_hits.is_empty(), adv_first.is_some());
    assert!(adv_elapsed.as_millis() < 250, "adversarial 200-tok took {adv_elapsed:?}");
}

#[test]
fn sloppy_phrase_frequency_counts_non_overlapping_spans() {
    let terms = ["a", "b"];
    let overlapping = ["a", "a", "b", "b"];
    let single = ["a", "b", "x", "x"];
    let disjoint = ["a", "b", "a", "b"];
    assert_eq!(Bm25PostingIndex::first_phrase_match(&overlapping, &terms, 1), Some(vec![0, 2]));
    let score = |row: &[&str]| phrase_hits(row, &terms, 1)[0].1;
    assert_eq!(score(&overlapping), score(&single));
    assert!(score(&disjoint) > score(&single));
}

#[test]
fn exact_repeated_phrase_counts_only_non_overlapping_occurrences() {
    let cases: &[(&[&str], u32)] = &[(&["a", "a", "a"], 1), (&["a", "a", "x", "a", "a"], 2)];
    for &(row, frequency) in cases {
        // In a single-row index each query term has the same IDF and the row has mean length.
        let length = row.len() as u32;
        let expected = 2.0 * Bm25::idf(1, 1) * Bm25::LUCENE.weight(frequency, length, f64::from(length));
        assert_eq!(phrase_hits(row, &["a", "a"], 0), [(0, expected)], "row {row:?}");
    }
}

#[test]
fn single_assignment_slop_uses_relative_offsets_in_query_order() {
    let terms = ["red", "blue", "green"];
    for prefix in [0, 7] {
        let mut row = vec!["filler"; prefix];
        row.extend(["green", "blue", "red"]);
        let first = |slop| Bm25PostingIndex::first_phrase_match(&row, &terms, slop);
        let index = build_single_row(&row);
        let hits = |slop| index.phrase(Bm25::LUCENE, &terms, slop, 1);
        let start = prefix as u32;
        let exact = index.phrase(Bm25::LUCENE, &["green", "blue", "red"], 0, 1);
        assert_eq!(first(3), None);
        assert!(hits(3).is_empty());
        assert_eq!(first(4), Some(vec![start + 2, start + 1, start]));
        assert_eq!(hits(4), exact);
        assert_eq!(hits(64), exact);
    }

    // The first green is out of range, but its second position completes the match.
    let row = ["green", "red", "x", "blue", "green"];
    assert_eq!(Bm25PostingIndex::first_phrase_match(&row, &terms, 1), Some(vec![1, 3, 4]));
    assert_eq!(phrase_hits(&row, &terms, 1).len(), 1);
}

/// A phrase of more than sixteen distinct words keeps its cursors in the
/// scratch that outlives a row: each row starts them again at its first
/// positions.
#[test]
fn a_long_distinct_phrase_counts_each_row_from_its_start() {
    let words: Vec<String> = (0..20).map(|i| format!("w{i}")).collect();
    let phrase: Vec<&str> = words.iter().map(String::as_str).collect();
    let mut swapped = phrase.clone();
    swapped.swap(7, 8);
    let twice: Vec<&str> = phrase.iter().chain(&phrase).copied().collect();
    let once_then_more: Vec<&str> = swapped.iter().copied().chain(["w0"]).collect();
    let reversed: Vec<&str> = phrase.iter().rev().copied().chain(["w0"]).collect();
    let rows = [twice, once_then_more, reversed];

    let mut builder = Bm25PostingIndexBuilder::new();
    for row in &rows {
        builder.add_row_tokens(row).unwrap();
    }
    let index = builder.build();
    let mut hits: Vec<u32> = index.phrase(Bm25::LUCENE, &phrase, 2, 10).into_iter().map(|(row, _)| row).collect();
    hits.sort_unstable();
    assert_eq!(hits, [0, 1]);
    for (row, tokens) in rows.iter().enumerate() {
        let first = Bm25PostingIndex::first_phrase_match(tokens, &phrase, 2);
        assert_eq!(first.is_some(), hits.contains(&(row as u32)), "row {row}");
    }
}
