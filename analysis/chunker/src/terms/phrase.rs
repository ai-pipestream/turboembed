//! Positional phrase matching with slop over sorted per-term token
//! position lists (`Bm25PostingIndex::phrase_with` and `first_phrase_match`).
//!
//! A phrase `terms[0..m]` matches token positions `p_0, ..., p_{m-1}` within
//! `slop` when:
//! 1. Each `p_i` is a distinct position in the row holding `terms[i]`.
//! 2. The relative-offset span satisfies
//!    `max_i (p_i - i) - min_i (p_i - i) <= slop`.
//!
//! Equivalently, there exists an integer window start `L` such that every
//! phrase index `i` matches a distinct token in `[L + i, L + i + slop]`.
//! Within a single unique term `t`, those intervals are translates of
//! `[0, slop]` with strictly increasing left and right endpoints, so greedy
//! assignment of the smallest available position in increasing phrase-index order
//! is exact. After counting a match, the next match must start after its
//! rightmost token.

/// Precomputed grouping of phrase terms for matching and counting.
pub(super) struct PhrasePlan {
    /// For each unique term: `(first_query_index, sorted_phrase_indices)`.
    groups: Vec<(usize, Vec<usize>)>,
    /// For each phrase position `0..len`: its index into `groups`.
    group_of: Vec<usize>,
}

/// Reusable scratch buffers across candidate rows in a `phrase_with` query.
#[derive(Default)]
pub(super) struct PhraseScratch {
    cursors: Vec<usize>,
    tentative: Vec<usize>,
}

enum Step {
    Match,
    Jump(i64),
    Done,
}

/// Returns `true` when any term appears more than once in `terms`.
pub(super) fn has_repeated_term(terms: &[&str]) -> bool {
    terms.iter().enumerate().any(|(i, t)| terms[..i].contains(t))
}

fn single_pos_span_ok<S: AsRef<[u32]>>(pos_lists: &[S], slop: u32) -> bool {
    let first = i64::from(pos_lists[0].as_ref()[0]);
    let (mut min, mut max) = (first, first);
    for (i, list) in pos_lists.iter().enumerate().skip(1) {
        let offset = i64::from(list.as_ref()[0]) - i as i64;
        min = min.min(offset);
        max = max.max(offset);
    }
    max - min <= i64::from(slop)
}

fn distinct_exact_at<S: AsRef<[u32]>>(pos_lists: &[S], p0: u32) -> bool {
    pos_lists[1..].iter().enumerate().all(|(offset, list)| {
        p0.checked_add((offset + 1) as u32).is_some_and(|want| list.as_ref().binary_search(&want).is_ok())
    })
}

/// Advances `cursors` until a distinct-term match within `slop` is found or a
/// position list is exhausted.
#[inline]
fn seek_distinct_match<S: AsRef<[u32]>>(pos_lists: &[S], slop: i64, cursors: &mut [usize]) -> bool {
    loop {
        let p0 = i64::from(pos_lists[0].as_ref()[cursors[0]]);
        let (mut min_i, mut min_o, mut max_o) = (0usize, p0, p0);
        for (i, list) in pos_lists.iter().enumerate().skip(1) {
            let o = i64::from(list.as_ref()[cursors[i]]) - i as i64;
            if o < min_o {
                min_o = o;
                min_i = i;
            } else if o > max_o {
                max_o = o;
            }
        }
        if max_o - min_o <= slop {
            return true;
        }
        let need = max_o - slop + min_i as i64;
        let list = pos_lists[min_i].as_ref();
        let mut c = cursors[min_i] + 1;
        while c < list.len() && i64::from(list[c]) < need {
            c += 1;
        }
        if c == list.len() {
            return false;
        }
        cursors[min_i] = c;
    }
}

/// Counts non-overlapping distinct-term matches within `slop` without
/// building a [`PhrasePlan`].
pub(super) fn distinct_count_matches(pos_lists: &[&[u32]], slop: u32, scratch: &mut PhraseScratch) -> u32 {
    if pos_lists.is_empty() || pos_lists.iter().any(|l| l.is_empty()) {
        return 0;
    }
    if slop == 0 {
        if pos_lists.iter().all(|l| l.len() == 1) {
            return u32::from(distinct_exact_at(pos_lists, pos_lists[0][0]));
        }
        let len = pos_lists.len() as u32;
        let mut count = 0u32;
        let mut next_min_p0 = 0u32;
        for &p0 in pos_lists[0] {
            if p0 < next_min_p0 {
                continue;
            }
            if distinct_exact_at(pos_lists, p0) {
                count += 1;
                let Some(next) = p0.checked_add(len) else {
                    break;
                };
                next_min_p0 = next;
            }
        }
        return count;
    }
    if pos_lists.iter().all(|l| l.len() == 1) {
        return u32::from(single_pos_span_ok(pos_lists, slop));
    }
    let mut stack = [0usize; 16];
    let cursors = if pos_lists.len() <= stack.len() {
        &mut stack[..pos_lists.len()]
    } else {
        scratch.cursors.resize(pos_lists.len(), 0);
        scratch.cursors.fill(0);
        &mut scratch.cursors[..pos_lists.len()]
    };
    let s = i64::from(slop);
    let mut count = 0u32;
    while seek_distinct_match(pos_lists, s, cursors) {
        count += 1;
        let rightmost = pos_lists.iter().enumerate().map(|(i, l)| l[cursors[i]]).max().unwrap_or(0);
        for (i, list) in pos_lists.iter().enumerate() {
            let mut c = cursors[i] + 1;
            while c < list.len() && list[c] <= rightmost {
                c += 1;
            }
            if c == list.len() {
                return count;
            }
            cursors[i] = c;
        }
    }
    count
}

/// Returns the token positions of the first distinct-term match within `slop`,
/// or `None` if no match exists, without building a [`PhrasePlan`].
pub(super) fn distinct_first_match<S: AsRef<[u32]>>(pos_lists: &[S], slop: u32) -> Option<Vec<u32>> {
    if pos_lists.is_empty() || pos_lists.iter().any(|l| l.as_ref().is_empty()) {
        return None;
    }
    if slop == 0 {
        let len = pos_lists.len() as u32;
        for &p0 in pos_lists[0].as_ref() {
            if distinct_exact_at(pos_lists, p0) {
                return Some((0..len).map(|i| p0 + i).collect());
            }
        }
        return None;
    }
    if pos_lists.iter().all(|l| l.as_ref().len() == 1) {
        return single_pos_span_ok(pos_lists, slop).then(|| pos_lists.iter().map(|l| l.as_ref()[0]).collect());
    }
    let mut stack = [0usize; 64];
    let mut heap;
    let cursors = if pos_lists.len() <= stack.len() {
        &mut stack[..pos_lists.len()]
    } else {
        heap = vec![0usize; pos_lists.len()];
        &mut heap
    };
    seek_distinct_match(pos_lists, i64::from(slop), cursors)
        .then(|| pos_lists.iter().enumerate().map(|(i, l)| l.as_ref()[cursors[i]]).collect())
}

impl PhrasePlan {
    /// Builds a grouping plan for `terms` (`terms.len() >= 2`).
    pub(super) fn new(terms: &[&str]) -> Self {
        let mut groups: Vec<(usize, Vec<usize>)> = Vec::with_capacity(terms.len());
        let mut group_of = Vec::with_capacity(terms.len());
        for (i, &t) in terms.iter().enumerate() {
            if let Some(g) = groups.iter().position(|&(first, _)| terms[first] == t) {
                groups[g].1.push(i);
                group_of.push(g);
            } else {
                let g = groups.len();
                groups.push((i, vec![i]));
                group_of.push(g);
            }
        }
        Self { groups, group_of }
    }

    /// The first query index of each unique term in `terms`.
    pub(super) fn unique_query_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.groups.iter().map(|&(first, _)| first)
    }

    /// Number of occurrences of unique group `g` in the phrase.
    pub(super) fn group_count(&self, g: usize) -> usize {
        self.groups[g].1.len()
    }

    /// Total phrase length.
    pub(super) fn len(&self) -> usize {
        self.group_of.len()
    }

    /// Counts non-overlapping, token-disjoint phrase matches in one row,
    /// reusing `scratch` across rows of a query.
    ///
    /// `group_pos` must be aligned with `self.groups`, each slice strictly
    /// ascending.
    pub(super) fn count_matches(&self, group_pos: &[&[u32]], slop: u32, scratch: &mut PhraseScratch) -> u32 {
        if !self.has_enough_positions(group_pos) {
            return 0;
        }
        if slop == 0 {
            return self.count_exact(group_pos);
        }
        let mut out = None;
        self.scan_sloppy(group_pos, slop, scratch, &mut out)
    }

    /// Returns the token positions (in phrase order) of the first valid match
    /// within `slop`, or `None` if no match exists.
    pub(super) fn first_match(&self, group_pos: &[&[u32]], slop: u32) -> Option<Vec<u32>> {
        if !self.has_enough_positions(group_pos) {
            return None;
        }
        if slop == 0 {
            return self.first_exact(group_pos);
        }
        let mut scratch = PhraseScratch::default();
        let mut out = Some(Vec::with_capacity(self.len()));
        let count = self.scan_sloppy(group_pos, slop, &mut scratch, &mut out);
        (count > 0).then(|| out.expect("populated on match"))
    }

    fn has_enough_positions(&self, group_pos: &[&[u32]]) -> bool {
        self.groups.iter().enumerate().all(|(g, (_, indices))| group_pos[g].len() >= indices.len())
    }

    fn exact_at(&self, group_pos: &[&[u32]], p0: u32) -> bool {
        self.group_of[1..].iter().enumerate().all(|(offset, &g)| {
            p0.checked_add((offset + 1) as u32).is_some_and(|want| group_pos[g].binary_search(&want).is_ok())
        })
    }

    fn first_exact(&self, group_pos: &[&[u32]]) -> Option<Vec<u32>> {
        let len = self.len() as u32;
        for &p0 in group_pos[self.group_of[0]] {
            if self.exact_at(group_pos, p0) {
                return Some((0..len).map(|i| p0 + i).collect());
            }
        }
        None
    }

    fn count_exact(&self, group_pos: &[&[u32]]) -> u32 {
        let len = self.len() as u32;
        let mut count = 0u32;
        let mut next_min_p0 = 0u32;
        for &p0 in group_pos[self.group_of[0]] {
            if p0 < next_min_p0 {
                continue;
            }
            if self.exact_at(group_pos, p0) {
                count += 1;
                let Some(next) = p0.checked_add(len) else {
                    break;
                };
                next_min_p0 = next;
            }
        }
        count
    }

    fn scan_sloppy(
        &self,
        group_pos: &[&[u32]],
        slop: u32,
        scratch: &mut PhraseScratch,
        first_out: &mut Option<Vec<u32>>,
    ) -> u32 {
        // Both callers checked multiplicity. With one position per group, every
        // term is distinct and the lists are already in query order.
        if group_pos.iter().all(|positions| positions.len() == 1) {
            if !single_pos_span_ok(group_pos, slop) {
                return 0;
            }
            if let Some(out) = first_out {
                out.extend(group_pos.iter().map(|positions| positions[0]));
            }
            return 1;
        }

        let num_groups = self.groups.len();
        let anchor_g = (0..num_groups).min_by_key(|&g| group_pos[g].len()).unwrap_or(0);
        let anchor_pos = group_pos[anchor_g];
        let anchor_i0 = self.groups[anchor_g].1[0] as i64;
        let s = i64::from(slop);

        scratch.cursors.resize(num_groups, 0);
        scratch.cursors.fill(0);
        scratch.tentative.resize(self.len(), 0);
        let cursors = &mut scratch.cursors[..num_groups];
        let tentative = &mut scratch.tentative[..self.len()];

        let mut count = 0u32;
        let mut next_l = i64::MIN;
        'outer: for &q in anchor_pos {
            let lo = i64::from(q) - anchor_i0 - s;
            let hi = i64::from(q) - anchor_i0;
            let mut l = lo.max(next_l);
            while l <= hi {
                match self.try_window(group_pos, l, s, cursors, tentative) {
                    Step::Match => {
                        if let Some(out) = first_out.as_mut() {
                            self.write_match(group_pos, tentative, out);
                            return 1;
                        }
                        count += 1;
                        let rightmost = self
                            .groups
                            .iter()
                            .zip(group_pos)
                            .map(|((_, indices), positions)| positions[tentative[indices[indices.len() - 1]]])
                            .max()
                            .expect("a match has at least one term");
                        for (positions, cursor) in group_pos.iter().zip(&mut *cursors) {
                            *cursor += positions[*cursor..].partition_point(|&p| p <= rightmost);
                        }
                    }
                    Step::Jump(target) => l = target.max(l + 1),
                    Step::Done => break 'outer,
                }
            }
            next_l = next_l.max(l);
        }
        count
    }

    fn try_window(
        &self,
        group_pos: &[&[u32]],
        l: i64,
        slop: i64,
        cursors: &mut [usize],
        tentative: &mut [usize],
    ) -> Step {
        for (g, (_, indices)) in self.groups.iter().enumerate() {
            let pos = group_pos[g];
            let mut ix = cursors[g];
            let mut prev_p = 0i64;
            for (k, &phrase_ix) in indices.iter().enumerate() {
                let off = phrase_ix as i64;
                let need = if k == 0 { l + off } else { (l + off).max(prev_p + 1) };
                if ix < pos.len() && i64::from(pos[ix]) < need {
                    ix += pos[ix..].partition_point(|&p| i64::from(p) < need);
                }
                if k == 0 {
                    cursors[g] = ix;
                }
                if ix >= pos.len() {
                    return Step::Done;
                }
                let p = i64::from(pos[ix]);
                if p > l + off + slop {
                    return Step::Jump(p - off - slop);
                }
                tentative[phrase_ix] = ix;
                prev_p = p;
                ix += 1;
            }
        }
        Step::Match
    }

    fn write_match(&self, group_pos: &[&[u32]], tentative: &[usize], out: &mut Vec<u32>) {
        out.resize(self.len(), 0);
        for (g, (_, indices)) in self.groups.iter().enumerate() {
            for &phrase_ix in indices {
                out[phrase_ix] = group_pos[g][tentative[phrase_ix]];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verify_distinct_equivalence(cases: usize) {
        const TERMS: [&str; 5] = ["t0", "t1", "t2", "t3", "t4"];
        let mut seed: u64 = 0x7a31_9c5b_4d2e_f013;
        let mut next = || -> usize {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as usize
        };
        let mut scratch = PhraseScratch::default();
        for case in 0..cases {
            let m = 2 + (next() % 4); // 2..=5 distinct terms
            let row_len = 2 + (next() % 19); // 2..=20 positions
            let slop = (next() % 13) as u32;
            let mut lists: Vec<Vec<u32>> = vec![Vec::new(); m];
            for pos in 0..row_len {
                let tok = next() % (m + 1);
                if tok < m {
                    lists[tok].push(pos as u32);
                }
            }
            let slices: Vec<&[u32]> = lists.iter().map(Vec::as_slice).collect();
            let plan = PhrasePlan::new(&TERMS[..m]);
            let want_count = plan.count_matches(&slices, slop, &mut scratch);
            let got_count = distinct_count_matches(&slices, slop, &mut scratch);
            assert_eq!(got_count, want_count, "case {case} count mismatch slop={slop} lists={lists:?}");

            let want_first = plan.first_match(&slices, slop);
            let got_first = distinct_first_match(&slices, slop);
            assert_eq!(got_first, want_first, "case {case} first_match mismatch slop={slop} lists={lists:?}");
        }
    }

    #[test]
    fn distinct_fast_path_matches_phrase_plan_count_and_positions() {
        verify_distinct_equivalence(5_000);
    }

    #[test]
    #[ignore = "run in --release for 200,000-case distinct-term equivalence receipt"]
    fn distinct_fast_path_200k_release_verification() {
        verify_distinct_equivalence(200_000);
    }
}
