//! The maximum spanning tree against the same algorithm written with a new
//! score matrix for every merged cycle: the trees are the same, ties and
//! rounding included. That form holds every matrix at once, so its memory
//! grows with the cube of the words; the decoder must not.

use super::tree::mst;

const NEG: f64 = f64::NEG_INFINITY;

/// The first index of the greatest value; -inf rows give 0.
fn argmax(row: &[f64]) -> usize {
    let mut best = 0;
    for (j, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = j;
        }
    }
    best
}

/// The nodes of the first cycle the head map has, by lowest node, as a
/// mask; none for a tree. Node 0 is its own head and never in a cycle.
fn cycle(tree: &[usize]) -> Option<Vec<bool>> {
    let n = tree.len();
    // 0 unvisited, 1 on the current walk, 2 done.
    let mut state = vec![0u8; n];
    state[0] = 2;
    for start in 1..n {
        let mut v = start;
        while state[v] == 0 {
            state[v] = 1;
            v = tree[v];
        }
        if state[v] == 1 {
            let mut mask = vec![false; n];
            let mut u = v;
            loop {
                mask[u] = true;
                u = tree[u];
                if u == v {
                    break;
                }
            }
            return Some(mask);
        }
        let mut u = start;
        while state[u] == 1 {
            state[u] = 2;
            u = tree[u];
        }
    }
    None
}

/// Chu-Liu-Edmonds over `s` [dep][head]; row 0 is the root's.
fn chu_liu_edmonds(s: &[Vec<f64>]) -> Vec<usize> {
    let n = s.len();
    let mut tree: Vec<usize> = s.iter().map(|row| argmax(row)).collect();
    tree[0] = 0;
    let Some(in_cycle) = cycle(&tree) else { return tree };
    let cyc: Vec<usize> = (0..n).filter(|&v| in_cycle[v]).collect();
    let rest: Vec<usize> = (0..n).filter(|&v| !in_cycle[v]).collect();
    let cycle_scores: Vec<f64> = cyc.iter().map(|&v| s[v][tree[v]]).collect();
    let total: f64 = cycle_scores.iter().sum();
    // For each outside node as the cycle's head: the best cycle node to
    // hang from it, and the score of the cycle broken there.
    let gain = |c: usize, o: usize| {
        let v = s[cyc[c]][rest[o]] - cycle_scores[c] + total;
        if v.is_nan() { NEG } else { v }
    };
    let m = rest.len();
    let mut meta_head = vec![0usize; m];
    let mut meta_head_score = vec![NEG; m];
    for o in 0..m {
        meta_head_score[o] = gain(0, o);
        for c in 1..cyc.len() {
            let g = gain(c, o);
            if g > meta_head_score[o] {
                meta_head_score[o] = g;
                meta_head[o] = c;
            }
        }
    }
    // For each outside node as a dependent of the cycle: its best head in it.
    let mut meta_dep = vec![0usize; m];
    let mut meta_dep_score = vec![NEG; m];
    for o in 0..m {
        let row: Vec<f64> = cyc.iter().map(|&c| s[rest[o]][c]).collect();
        meta_dep[o] = argmax(&row);
        meta_dep_score[o] = row[meta_dep[o]];
    }
    let mut sub = vec![vec![NEG; m + 1]; m + 1];
    for a in 0..m {
        for b in 0..m {
            sub[a][b] = s[rest[a]][rest[b]];
        }
        sub[m][a] = meta_head_score[a];
        sub[a][m] = meta_dep_score[a];
    }
    let contracted = chu_liu_edmonds(&sub);
    let mut out = tree.clone();
    for a in 0..m {
        let h = contracted[a];
        out[rest[a]] = if h < m { rest[h] } else { cyc[meta_dep[a]] };
    }
    let cycle_head = contracted[m];
    out[cyc[meta_head[cycle_head]]] = rest[cycle_head];
    out[0] = 0;
    out
}

fn total(s: &[Vec<f64>], tree: &[usize]) -> f64 {
    (1..tree.len()).map(|d| s[d][tree[d]]).sum()
}

/// The maximum spanning tree of `scores` [n, n + 1] with exactly one word
/// on the root, into `heads`.
fn plain_mst(scores: &[f32], n: usize) -> Vec<u32> {
    let mut s = vec![vec![NEG; n + 1]; n + 1];
    for d in 1..=n {
        for h in (0..=n).filter(|&h| h != d) {
            s[d][h] = scores[(d - 1) * (n + 1) + h] as f64;
        }
    }
    let tree = chu_liu_edmonds(&s);
    let roots: Vec<usize> = (1..=n).filter(|&d| tree[d] == 0).collect();
    let best = if roots.len() == 1 {
        tree
    } else {
        let mut best: Option<(f64, Vec<usize>)> = None;
        for r in roots {
            let mut t = s.clone();
            for row in t.iter_mut().skip(1) {
                row[0] = NEG;
            }
            t[r] = vec![NEG; n + 1];
            t[r][0] = s[r][0];
            let tree = chu_liu_edmonds(&t);
            let score = total(&t, &tree);
            if score > NEG && best.as_ref().is_none_or(|(b, _)| score > *b) {
                best = Some((score, tree));
            }
        }
        best.unwrap().1
    };
    best[1..].iter().map(|&h| h as u32).collect()
}

/// Scores in [-1, 1), `levels` of them when it is not 0.
fn scores(seed: u64, n: usize, levels: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n * (n + 1))
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let bits = (s.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as u32;
            if levels > 0 { (bits % levels) as f32 - 1.0 } else { bits as f32 / (1u64 << 23) as f32 - 1.0 }
        })
        .collect()
}

#[test]
fn the_tree_is_the_plain_algorithms_whatever_the_ties() {
    let mut heads = Vec::new();
    for n in (1..=24).chain([40, 63, 97]) {
        for (seed, levels) in (0..24).zip([0, 0, 2, 3, 7, 50].into_iter().cycle()) {
            let mut scores = scores(seed * 1000 + n as u64, n, levels);
            // Words that all prefer the root, words that prefer a neighbour
            // (cycles of two, then cycles of cycles), and neither.
            for d in 0..n {
                let row = &mut scores[d * (n + 1)..][..n + 1];
                match seed % 3 {
                    0 => row[0] += 2.0,
                    1 => row[(d ^ 1) + 1 - usize::from(d ^ 1 == n)] += 3.0,
                    _ => {}
                }
            }
            mst(&scores, n, &mut heads).unwrap();
            assert_eq!(heads, plain_mst(&scores, n), "{n} words, seed {seed}, {levels} levels");
        }
    }
}

/// Every cycle of this sentence holds the one before and one word more, so
/// the plain algorithm merges once a word.
#[test]
fn a_cycle_for_every_word_takes_no_matrix_for_each() {
    let nested = |n: usize| {
        let mut scores = vec![-1e4f32; n * (n + 1)];
        for d in 1..=n {
            for h in 1..=n {
                // A word prefers the first word, the first the second, and
                // the two as one are the best head of the third.
                scores[(d - 1) * (n + 1) + h] = -(d.max(h) as f32) - h as f32 / 4096.0;
            }
        }
        scores
    };
    let mut heads = Vec::new();
    mst(&nested(60), 60, &mut heads).unwrap();
    assert_eq!(heads, plain_mst(&nested(60), 60));
    // Held at once, the matrices of 2,000 words would be 21 GB.
    let n = 2000;
    mst(&nested(n), n, &mut heads).unwrap();
    assert_eq!(heads.len(), n);
    assert_eq!(heads.iter().filter(|&&h| h == 0).count(), 1);
}
