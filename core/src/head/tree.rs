//! Decoding a biaffine parser's arc scores to a tree (parser.rs): the
//! maximum spanning tree with one word on the root (Chu-Liu-Edmonds), or
//! the best projective tree with one word on the root (Eisner).
//!
//! Scores are [n, n + 1]: row `d - 1` holds dependent `d`'s score for
//! each head `h` in `0..=n`, node 0 being the root. A tree is each
//! word's head, `heads[d - 1]`. Sums are taken in f64 in a fixed order,
//! and every choice among equal scores goes to the lower index, so a
//! decode is the same on every machine. The one-root search follows
//! Stanza's `chuliu_edmonds_one_root` (Apache-2.0); Eisner is the
//! textbook first-order algorithm with the root's split fixed at 0.

use crate::status::{Error, INVALID_ARGUMENT, INVALID_SHAPE, Result};

const NEG: f64 = f64::NEG_INFINITY;

/// The scores [node as dependent][node as head] over `0..=n` in one block,
/// row after row, the root's row and every self loop at -inf.
fn square(scores: &[f32], n: usize) -> Result<Vec<f64>> {
    if Some(scores.len()) != n.checked_mul(n + 1) {
        return Err(Error::new(INVALID_SHAPE, format!("{} arc scores for {n} words", scores.len())));
    }
    if !scores.iter().all(|v| v.is_finite()) {
        return Err(Error::new(INVALID_ARGUMENT, "an arc score is not finite"));
    }
    let k = n + 1;
    let mut s = vec![NEG; k];
    s.reserve_exact(k * n);
    s.extend(scores.iter().map(|&v| v as f64));
    for d in 1..k {
        s[d * k + d] = NEG;
    }
    Ok(s)
}

/// The first of the nodes `order` with the greatest value in `row`, and
/// whether no other node has that value. A row of -inf gives the first node.
fn best_head(row: &[f64], order: &[usize]) -> (usize, bool) {
    let (mut best, mut alone) = (order[0], true);
    for &h in &order[1..] {
        if row[h] > row[best] {
            (best, alone) = (h, true);
        } else if row[h] == row[best] {
            alone = false;
        }
    }
    (best, alone)
}

/// The nodes of the first cycle the heads `best` have, looked for from each
/// node in `order`, as a mask over all nodes; none for a tree. Node 0 is
/// its own head and never in a cycle.
fn cycle(order: &[usize], best: &[usize]) -> Option<Vec<bool>> {
    // 0 unvisited, 1 on the current walk, 2 done.
    let mut state = vec![0u8; best.len()];
    state[0] = 2;
    for &start in &order[1..] {
        let mut v = start;
        while state[v] == 0 {
            state[v] = 1;
            v = best[v];
        }
        if state[v] == 1 {
            let mut mask = vec![false; best.len()];
            let mut u = v;
            loop {
                mask[u] = true;
                u = best[u];
                if u == v {
                    break;
                }
            }
            return Some(mask);
        }
        let mut u = start;
        while state[u] == 1 {
            state[u] = 2;
            u = best[u];
        }
    }
    None
}

/// A cycle made into one node, which takes the place of the cycle's first
/// node. What undoing it needs.
struct Merged {
    /// Each node of the cycle and its head in it.
    cycle: Vec<(usize, usize)>,
    /// The nodes left outside.
    rest: Vec<usize>,
    /// For each of those, the cycle's node that hangs from it when it is
    /// the head of the whole cycle.
    enters: Vec<usize>,
    /// For each of those, its best head in the cycle.
    leaves: Vec<usize>,
}

/// Chu-Liu-Edmonds over the `k` nodes of `s` [dep][head], where row 0 is
/// the root's. The cycles are merged in place, so the scores are held once
/// however many cycles there are.
fn chu_liu_edmonds(s: &mut [f64], k: usize) -> Vec<usize> {
    // The nodes in order, a merged cycle last: the order ties go by.
    let mut order: Vec<usize> = (0..k).collect();
    // Each node's best head, and whether no other head scores the same.
    let (mut best, mut alone) = (vec![0; k], vec![true; k]);
    for d in 1..k {
        (best[d], alone[d]) = best_head(&s[d * k..][..k], &order);
    }
    let mut merged = Vec::new();
    while let Some(in_cycle) = cycle(&order, &best) {
        let (cyc, rest): (Vec<usize>, Vec<usize>) = order.iter().partition(|&&v| in_cycle[v]);
        let cycle_scores: Vec<f64> = cyc.iter().map(|&v| s[v * k + best[v]]).collect();
        let total: f64 = cycle_scores.iter().sum();
        // For each outside node as the cycle's head: the best cycle node
        // to hang from it, and the score of the cycle broken there.
        let mut enters = vec![cyc[0]; rest.len()];
        let mut enter_score = vec![NEG; rest.len()];
        for (&c, &own) in cyc.iter().zip(&cycle_scores) {
            let row = &s[c * k..][..k];
            for (o, &h) in rest.iter().enumerate() {
                // -inf less -inf is no number, and no better than -inf.
                let gain = row[h] - own + total;
                if gain > enter_score[o] {
                    (enter_score[o], enters[o]) = (gain, c);
                }
            }
        }
        let node = cyc[0];
        let mut leaves = Vec::with_capacity(rest.len());
        for &d in &rest {
            // As a dependent of the cycle: the best head in it.
            let row = &mut s[d * k..][..k];
            let (head, _) = best_head(row, &cyc);
            row[node] = row[head];
            leaves.push(head);
        }
        for (&h, &v) in rest.iter().zip(&enter_score) {
            s[node * k + h] = v;
        }
        s[node * k + node] = NEG;
        let cycle_heads = cyc.iter().map(|&v| (v, best[v])).collect();
        order.clone_from(&rest);
        order.push(node);
        // A best head outside the cycle stays the best. One inside it is
        // now the merged node, unless an outside one scores the same.
        for &d in &rest[1..] {
            if in_cycle[best[d]] {
                if alone[d] {
                    best[d] = node;
                } else {
                    (best[d], alone[d]) = best_head(&s[d * k..][..k], &order);
                }
            }
        }
        (best[node], alone[node]) = best_head(&s[node * k..][..k], &order);
        merged.push(Merged { cycle: cycle_heads, rest, enters, leaves });
    }
    for m in merged.iter().rev() {
        let node = m.cycle[0].0;
        for (&d, &head) in m.rest.iter().zip(&m.leaves).skip(1) {
            if best[d] == node {
                best[d] = head;
            }
        }
        let outside = best[node];
        for &(v, head) in &m.cycle {
            best[v] = head;
        }
        let entered = m.rest.iter().position(|&h| h == outside).expect("a cycle's head is outside it");
        best[m.enters[entered]] = outside;
    }
    best
}

/// The maximum spanning tree of `scores` [n, n + 1] with exactly one word
/// on the root, into `heads`.
pub fn mst(scores: &[f32], n: usize, heads: &mut Vec<u32>) -> Result<()> {
    let s = square(scores, n)?;
    heads.clear();
    if n == 0 {
        return Ok(());
    }
    let k = n + 1;
    let mut t = s.clone();
    let tree = chu_liu_edmonds(&mut t, k);
    let roots: Vec<usize> = (1..=n).filter(|&d| tree[d] == 0).collect();
    let best = if roots.len() == 1 {
        tree
    } else {
        let mut best: Option<(f64, Vec<usize>)> = None;
        for r in roots {
            // The root for `r` alone, and nothing else for `r`.
            t.copy_from_slice(&s);
            for d in 1..k {
                t[d * k] = NEG;
            }
            t[r * k..][..k].fill(NEG);
            t[r * k] = s[r * k];
            let tree = chu_liu_edmonds(&mut t, k);
            let arc = |d: usize| if tree[d] == 0 && d != r { NEG } else { s[d * k + tree[d]] };
            let score: f64 = (1..k).map(arc).sum();
            if score > NEG && best.as_ref().is_none_or(|(b, _)| score > *b) {
                best = Some((score, tree));
            }
        }
        best.map(|(_, t)| t).ok_or_else(|| Error::new(INVALID_ARGUMENT, "no tree has one word on the root"))?
    };
    heads.extend(best[1..].iter().map(|&h| h as u32));
    Ok(())
}

/// The best projective tree of `scores` [n, n + 1] with exactly one word
/// on the root, into `heads`.
pub fn eisner(scores: &[f32], n: usize, heads: &mut Vec<u32>) -> Result<()> {
    let s = square(scores, n)?;
    heads.clear();
    if n == 0 {
        return Ok(());
    }
    let k = n + 1;
    let at = |a: usize, b: usize| a * k + b;
    // Complete and incomplete spans [a, b], left (head b) and right
    // (head a), with the split each was built from. An incomplete right
    // span is the arc a -> b, so it adds s[b][a] (dependent b, head a).
    let (mut cl, mut cr, mut il, mut ir) = (vec![NEG; k * k], vec![NEG; k * k], vec![NEG; k * k], vec![NEG; k * k]);
    let (mut bcl, mut bcr, mut bil, mut bir) = (vec![0; k * k], vec![0; k * k], vec![0; k * k], vec![0; k * k]);
    for i in 0..k {
        cl[at(i, i)] = 0.0;
        cr[at(i, i)] = 0.0;
    }
    for w in 1..k {
        for a in 0..k - w {
            let b = a + w;
            // Incomplete: an arc between a and b over a split a..r | r+1..b.
            // The root heads one word only, so its split is always at 0.
            let last = if a == 0 { a } else { b - 1 };
            let (mut best, mut arg) = (NEG, a);
            for r in a..=last {
                let v = cr[at(a, r)] + cl[at(r + 1, b)];
                if v > best {
                    best = v;
                    arg = r;
                }
            }
            if a > 0 {
                il[at(a, b)] = best + s[at(a, b)];
                bil[at(a, b)] = arg;
            }
            ir[at(a, b)] = best + s[at(b, a)];
            bir[at(a, b)] = arg;
            let (mut best, mut arg) = (NEG, a);
            for r in a..b {
                let v = cl[at(a, r)] + il[at(r, b)];
                if v > best {
                    best = v;
                    arg = r;
                }
            }
            cl[at(a, b)] = best;
            bcl[at(a, b)] = arg;
            let (mut best, mut arg) = (NEG, b);
            for r in a + 1..=b {
                let v = ir[at(a, r)] + cr[at(r, b)];
                if v > best {
                    best = v;
                    arg = r;
                }
            }
            cr[at(a, b)] = best;
            bcr[at(a, b)] = arg;
        }
    }
    if cr[at(0, n)] == NEG {
        return Err(Error::new(INVALID_ARGUMENT, "no projective tree has one word on the root"));
    }
    let mut tree = vec![0usize; k];
    // (a, b, complete, right)
    let mut stack = vec![(0usize, n, true, true)];
    while let Some((a, b, complete, right)) = stack.pop() {
        if a == b {
            continue;
        }
        match (complete, right) {
            (true, true) => {
                let r = bcr[at(a, b)];
                stack.push((a, r, false, true));
                stack.push((r, b, true, true));
            }
            (true, false) => {
                let r = bcl[at(a, b)];
                stack.push((a, r, true, false));
                stack.push((r, b, false, false));
            }
            (false, right) => {
                if right {
                    tree[b] = a;
                } else {
                    tree[a] = b;
                }
                let r = if right { bir[at(a, b)] } else { bil[at(a, b)] };
                stack.push((a, r, true, true));
                stack.push((r + 1, b, true, false));
            }
        }
    }
    heads.extend(tree[1..].iter().map(|&h| h as u32));
    Ok(())
}
