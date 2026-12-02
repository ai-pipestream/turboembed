//! Positional phrase matching (`phrase`, `phrase_with`, `first_phrase_match`)
//! and binary snapshot persistence (`to_bytes`, `from_bytes`) for
//! [`Bm25PostingIndex`].

use turbo_analysis::TopK;

use super::super::bm25::{Bm25, Collection};
use super::super::collection::CollectionStatistics;
use super::super::phrase::{
    PhrasePlan, PhraseScratch, distinct_count_matches, distinct_first_match, has_repeated_term,
};
use super::Bm25PostingIndex;
use super::Posting;

const MAGIC: &[u8; 8] = b"TBM25PI\x01";

/// Maximum positional slop permitted in a phrase query.
pub const MAX_PHRASE_SLOP: u32 = 64;

impl Bm25PostingIndex {
    /// Evaluates a positional phrase query (`terms` within `slop` token
    /// movements, capped at `MAX_PHRASE_SLOP`) and returns the top `k`
    /// matching `(row, score)` pairs scored by BM25 phrase frequency.
    ///
    /// A phrase matches when each query position `i` binds to a distinct token
    /// position `p_i` for `terms[i]` in the row and the relative-offset span
    /// `max_i(p_i - i) - min_i(p_i - i)` is at most `slop` (capped at
    /// `MAX_PHRASE_SLOP`). Repeated phrase terms require distinct token
    /// occurrences, and frequency counts non-overlapping token-disjoint matches.
    pub fn phrase(&self, model: Bm25, terms: &[&str], slop: u32, k: usize) -> Vec<(u32, f64)> {
        self.phrase_with(model, &self.statistics, terms, slop, k)
    }

    /// Evaluates a positional phrase query against `collection` statistics.
    ///
    /// Uses the same distinct-token relative-offset rule as
    /// [`Bm25PostingIndex::phrase`] and [`Bm25PostingIndex::first_phrase_match`].
    pub fn phrase_with(
        &self,
        model: Bm25,
        collection: &impl Collection,
        terms: &[&str],
        slop: u32,
        k: usize,
    ) -> Vec<(u32, f64)> {
        if k == 0 || terms.is_empty() {
            return Vec::new();
        }
        let slop = slop.min(MAX_PHRASE_SLOP);
        let (units, mean) = (collection.units(), collection.mean_length());
        let idf_sum: f64 = terms.iter().map(|&t| Bm25::idf(units, collection.df(t))).sum();
        if terms.len() == 1 {
            let Some(p) = self.posting(terms[0]) else {
                return Vec::new();
            };
            let mut top = TopK::new(k);
            for &(row, tf) in &p.rows {
                if tf > 0 {
                    top.offer(row, idf_sum * model.weight(tf, self.length[row as usize], mean));
                }
            }
            return top.into_sorted();
        }

        let mut top = TopK::new(k);
        let mut pos_lists: Vec<&[u32]> = Vec::new();
        let mut scratch = PhraseScratch::default();

        if !has_repeated_term(terms) {
            let Some(postings) = terms.iter().map(|&t| self.posting(t)).collect::<Option<Vec<&Posting>>>() else {
                return Vec::new();
            };
            pos_lists.reserve(postings.len());
            let anchor = shortest_posting_index(&postings);
            for &(row, _) in &postings[anchor].rows {
                let all_rows = postings
                    .iter()
                    .enumerate()
                    .all(|(idx, p)| idx == anchor || p.rows.binary_search_by_key(&row, |&(r, _)| r).is_ok());
                if !all_rows || !collect_row_positions(&postings, row, &mut pos_lists) {
                    continue;
                }
                let freq = distinct_count_matches(&pos_lists, slop, &mut scratch);
                if freq > 0 {
                    top.offer(row, idf_sum * model.weight(freq, self.length[row as usize], mean));
                }
            }
            return top.into_sorted();
        }

        let plan = PhrasePlan::new(terms);
        let Some(postings) =
            plan.unique_query_indices().map(|i| self.posting(terms[i])).collect::<Option<Vec<&Posting>>>()
        else {
            return Vec::new();
        };
        pos_lists.reserve(postings.len());
        let anchor = shortest_posting_index(&postings);
        let anchor_min_tf = plan.group_count(anchor) as u32;
        for &(row, anchor_tf) in &postings[anchor].rows {
            if anchor_tf < anchor_min_tf {
                continue;
            }
            let enough_tf = postings.iter().enumerate().all(|(idx, p)| {
                idx == anchor
                    || p.rows
                        .binary_search_by_key(&row, |&(r, _)| r)
                        .is_ok_and(|pos| p.rows[pos].1 >= plan.group_count(idx) as u32)
            });
            if !enough_tf || !collect_row_positions(&postings, row, &mut pos_lists) {
                continue;
            }
            let freq = plan.count_matches(&pos_lists, slop, &mut scratch);
            if freq > 0 {
                top.offer(row, idf_sum * model.weight(freq, self.length[row as usize], mean));
            }
        }
        top.into_sorted()
    }

    /// The token positions of the first match of `terms` within `slop` in
    /// one row's `row_terms`, one position per phrase term, in phrase order.
    /// Positions count the non-empty terms, as `add_row_tokens` numbers
    /// them, and a match follows the same distinct-token relative-offset rule
    /// as [`Bm25PostingIndex::phrase`] (`max_i(p_i - i) - min_i(p_i - i) <= slop`).
    pub fn first_phrase_match(row_terms: &[&str], terms: &[&str], slop: u32) -> Option<Vec<u32>> {
        if terms.is_empty() {
            return None;
        }
        if terms.len() == 1 {
            return row_terms.iter().filter(|t| !t.is_empty()).position(|&t| t == terms[0]).map(|pos| vec![pos as u32]);
        }
        let slop = slop.min(MAX_PHRASE_SLOP);
        if !has_repeated_term(terms) {
            let lists = collect_term_positions(row_terms, terms);
            if lists.iter().any(Vec::is_empty) {
                return None;
            }
            return distinct_first_match(&lists, slop);
        }
        let plan = PhrasePlan::new(terms);
        let unique_terms: Vec<&str> = plan.unique_query_indices().map(|i| terms[i]).collect();
        let lists = collect_term_positions(row_terms, &unique_terms);
        let slices: Vec<&[u32]> = lists.iter().map(Vec::as_slice).collect();
        plan.first_match(&slices, slop)
    }

    /// Serializes this posting index (including collection statistics, row
    /// lengths, term frequencies, and positional postings) into a
    /// deterministic binary snapshot.
    pub fn to_bytes(&self) -> Vec<u8> {
        let stats_bytes = self.statistics.to_bytes();
        let mut out = Vec::with_capacity(MAGIC.len() + 24 + stats_bytes.len() + self.length.len() * 4);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(stats_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&stats_bytes);
        out.extend_from_slice(&(self.length.len() as u64).to_le_bytes());
        for &len in &self.length {
            out.extend_from_slice(&len.to_le_bytes());
        }
        out.extend_from_slice(&(self.terms.len() as u64).to_le_bytes());
        for (term, p) in &self.terms {
            out.extend_from_slice(&(term.len() as u32).to_le_bytes());
            out.extend_from_slice(term.as_bytes());
            out.extend_from_slice(&(p.rows.len() as u32).to_le_bytes());
            for &(row, tf) in &p.rows {
                out.extend_from_slice(&row.to_le_bytes());
                out.extend_from_slice(&tf.to_le_bytes());
            }
            out.extend_from_slice(&(p.positions.len() as u32).to_le_bytes());
            for (row, pos_list) in &p.positions {
                out.extend_from_slice(&row.to_le_bytes());
                out.extend_from_slice(&(pos_list.len() as u32).to_le_bytes());
                for &pos in pos_list {
                    out.extend_from_slice(&pos.to_le_bytes());
                }
            }
        }
        out
    }

    /// Restores a [`Bm25PostingIndex`] from [`Bm25PostingIndex::to_bytes`],
    /// validating magic, collection statistics, row bounds, term ordering,
    /// and positional lists.
    pub fn from_bytes(bytes: &[u8]) -> Result<Bm25PostingIndex, String> {
        let mut r = ByteReader(bytes);
        if r.take(MAGIC.len())? != MAGIC {
            return Err("not a Bm25PostingIndex snapshot of version 1".into());
        }
        let stats_len = usize::try_from(r.u64()?).map_err(|_| "stats length overflow")?;
        let statistics = CollectionStatistics::from_bytes(r.take(stats_len)?)?;
        let num_rows = usize::try_from(r.u64()?).map_err(|_| "row count overflow")?;
        if num_rows > r.0.len() / 4 || num_rows > u32::MAX as usize {
            return Err(format!("{num_rows} rows in {} bytes", r.0.len()));
        }
        let mut length = Vec::with_capacity(num_rows);
        for _ in 0..num_rows {
            length.push(r.u32()?);
        }
        let num_terms = usize::try_from(r.u64()?).map_err(|_| "term count overflow")?;
        if num_terms > r.0.len() / 12 {
            return Err(format!("{num_terms} terms in {} bytes", r.0.len()));
        }
        let mut terms: Vec<(String, Posting)> = Vec::with_capacity(num_terms);
        for t_ix in 0..num_terms {
            let t_len = r.u32()? as usize;
            let term = std::str::from_utf8(r.take(t_len)?).map_err(|_| format!("term {t_ix} is not UTF-8"))?;
            if term.is_empty() || terms.last().is_some_and(|(prev, _)| prev.as_str() >= term) {
                return Err(format!("term {t_ix} is empty or out of byte order"));
            }
            let rows_len = r.u32()? as usize;
            if rows_len == 0 || rows_len > r.0.len() / 8 {
                return Err(format!("term {t_ix} has invalid posting length {rows_len}"));
            }
            let mut rows = Vec::with_capacity(rows_len);
            let mut max_tf = 0u32;
            let mut min_length = u32::MAX;
            for _ in 0..rows_len {
                let (row, tf) = (r.u32()?, r.u32()?);
                if (row as usize) >= num_rows || tf == 0 {
                    return Err(format!("term {t_ix} has invalid posting ({row}, {tf})"));
                }
                if rows.last().is_some_and(|&(prev_r, _)| prev_r >= row) {
                    return Err(format!("term {t_ix} postings out of row order"));
                }
                max_tf = max_tf.max(tf);
                min_length = min_length.min(length[row as usize]);
                rows.push((row, tf));
            }
            let pos_rows_len = r.u32()? as usize;
            if pos_rows_len > rows_len || pos_rows_len > r.0.len() / 8 {
                return Err(format!("term {t_ix} has invalid position rows length {pos_rows_len}"));
            }
            let mut positions = Vec::with_capacity(pos_rows_len);
            for _ in 0..pos_rows_len {
                let (row, count) = (r.u32()?, r.u32()? as usize);
                if (row as usize) >= num_rows || count == 0 || count > r.0.len() / 4 {
                    return Err(format!("term {t_ix} has invalid position list for row {row}"));
                }
                if positions.last().is_some_and(|&(prev_r, _): &(u32, Vec<u32>)| prev_r >= row) {
                    return Err(format!("term {t_ix} position rows out of order"));
                }
                let mut pos_list = Vec::with_capacity(count);
                for _ in 0..count {
                    let p = r.u32()?;
                    if pos_list.last().is_some_and(|&prev_p| prev_p >= p) {
                        return Err(format!("term {t_ix} row {row} positions not strictly ascending"));
                    }
                    pos_list.push(p);
                }
                positions.push((row, pos_list));
            }
            terms.push((term.to_owned(), Posting { rows, positions, max_tf, min_length }));
        }
        if !r.0.is_empty() {
            return Err(format!("{} trailing bytes past end of Bm25PostingIndex", r.0.len()));
        }
        Ok(Bm25PostingIndex { terms, length, statistics })
    }
}

fn shortest_posting_index(postings: &[&Posting]) -> usize {
    postings.iter().enumerate().min_by_key(|(_, p)| p.rows.len()).map_or(0, |(i, _)| i)
}

fn collect_row_positions<'a>(postings: &[&'a Posting], row: u32, out: &mut Vec<&'a [u32]>) -> bool {
    out.clear();
    for p in postings {
        let Ok(ix) = p.positions.binary_search_by_key(&row, |&(r, _)| r) else {
            return false;
        };
        out.push(p.positions[ix].1.as_slice());
    }
    true
}

fn collect_term_positions(row_terms: &[&str], wanted: &[&str]) -> Vec<Vec<u32>> {
    let mut lists = vec![Vec::new(); wanted.len()];
    for (pos, &t) in row_terms.iter().filter(|t| !t.is_empty()).enumerate() {
        for (list, &want) in lists.iter_mut().zip(wanted) {
            if t == want {
                list.push(pos as u32);
                break;
            }
        }
    }
    lists
}

struct ByteReader<'a>(&'a [u8]);

impl<'a> ByteReader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.0.len() < n {
            return Err("truncated Bm25PostingIndex snapshot".into());
        }
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        Ok(head)
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}
