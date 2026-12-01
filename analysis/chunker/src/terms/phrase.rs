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
//! assignment of the smallest unused position in increasing phrase-index order
//! is exact. Sweeping `L` upward and marking matched positions consumed counts
//! non-overlapping, token-disjoint phrase occurrences without overcounting.

/// Precomputed grouping of phrase terms for matching and counting.
pub(super) struct PhrasePlan {
    /// For each unique term: `(first_query_index, sorted_phrase_indices)`.
    groups: Vec<(usize, Vec<usize>)>,
    /// For each phrase position `0..len`: its index into `groups`.
    group_of: Vec<usize>,
    /// Whether any term appears more than once in the phrase.
    has_repeats: bool,
}

enum Step {
    Match,
    Jump(i64),
    Done,
}

impl PhrasePlan {
    /// Builds a grouping plan for `terms` (`terms.len() >= 2`).
    pub(super) fn new(terms: &[&str]) -> Self {
        let mut groups: Vec<(usize, Vec<usize>)> = Vec::with_capacity(terms.len());
        let mut group_of = Vec::with_capacity(terms.len());
        let mut has_repeats = false;
        for (i, &t) in terms.iter().enumerate() {
            if let Some(g) = groups.iter().position(|&(first, _)| terms[first] == t) {
                groups[g].1.push(i);
                group_of.push(g);
                has_repeats = true;
            } else {
                let g = groups.len();
                groups.push((i, vec![i]));
                group_of.push(g);
            }
        }
        Self { groups, group_of, has_repeats }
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

    /// Counts non-overlapping, token-disjoint phrase matches in one row.
    ///
    /// `group_pos` must be aligned with `self.groups`, each slice strictly
    /// ascending.
    pub(super) fn count_matches(&self, group_pos: &[&[u32]], slop: u32) -> u32 {
        if !self.has_enough_positions(group_pos) {
            return 0;
        }
        if slop == 0 {
            return self.count_exact(group_pos);
        }
        let mut out = None;
        self.scan_sloppy(group_pos, slop, &mut out)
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
        let mut out = Some(Vec::with_capacity(self.len()));
        let count = self.scan_sloppy(group_pos, slop, &mut out);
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

    fn scan_sloppy(&self, group_pos: &[&[u32]], slop: u32, first_out: &mut Option<Vec<u32>>) -> u32 {
        let first_only = first_out.is_some();
        let num_groups = self.groups.len();
        let anchor_g = (0..num_groups).min_by_key(|&g| group_pos[g].len()).unwrap_or(0);
        let anchor_pos = group_pos[anchor_g];
        let anchor_i0 = self.groups[anchor_g].1[0] as i64;
        let s = i64::from(slop);

        let mut cursors = vec![0usize; num_groups];
        let mut tentative = vec![0usize; self.len()];
        let mut used: Vec<Vec<bool>> = if !first_only && self.has_repeats {
            self.groups
                .iter()
                .enumerate()
                .map(|(g, (_, ix))| if ix.len() > 1 { vec![false; group_pos[g].len()] } else { Vec::new() })
                .collect()
        } else {
            vec![Vec::new(); num_groups]
        };

        let mut count = 0u32;
        let mut next_l = i64::MIN;
        'outer: for &q in anchor_pos {
            let lo = i64::from(q) - anchor_i0 - s;
            let hi = i64::from(q) - anchor_i0;
            let mut l = lo.max(next_l);
            while l <= hi {
                match self.try_window(group_pos, l, s, &mut cursors, &used, &mut tentative) {
                    Step::Match => {
                        if let Some(out) = first_out.as_mut() {
                            self.write_match(group_pos, &tentative, out);
                            return 1;
                        }
                        count += 1;
                        self.commit_match(group_pos, &tentative, &mut cursors, &mut used);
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
        used: &[Vec<bool>],
        tentative: &mut [usize],
    ) -> Step {
        for (g, (_, indices)) in self.groups.iter().enumerate() {
            let pos = group_pos[g];
            let used_g = &used[g];
            let mut ix = cursors[g];
            let mut prev_p = 0i64;
            for (k, &phrase_ix) in indices.iter().enumerate() {
                let off = phrase_ix as i64;
                let need = if k == 0 { l + off } else { (l + off).max(prev_p + 1) };
                if ix < pos.len() && i64::from(pos[ix]) < need {
                    ix += pos[ix..].partition_point(|&p| i64::from(p) < need);
                }
                if !used_g.is_empty() {
                    while ix < pos.len() && used_g[ix] {
                        ix += 1;
                    }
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

    fn commit_match(&self, group_pos: &[&[u32]], tentative: &[usize], cursors: &mut [usize], used: &mut [Vec<bool>]) {
        for (g, (_, indices)) in self.groups.iter().enumerate() {
            if indices.len() == 1 {
                cursors[g] = tentative[indices[0]] + 1;
            } else {
                let used_g = &mut used[g];
                for &phrase_ix in indices {
                    used_g[tentative[phrase_ix]] = true;
                }
                let limit = group_pos[g].len();
                while cursors[g] < limit && used_g[cursors[g]] {
                    cursors[g] += 1;
                }
            }
        }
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
