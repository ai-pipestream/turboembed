//! A run over threads against the same run on one.

use super::*;

fn values(n: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|i| (((i * 7919 + seed * 104_729) % 2001) as f32 / 1000.0 - 1.0) * scale).collect()
}

/// Both directions, `input` to `hidden`.
fn lstm(input: usize, hidden: usize) -> Lstm {
    let part = |seed, n| values(n, seed, 0.3);
    let (wf, wb) = (part(1, 4 * hidden * input), part(2, 4 * hidden * input));
    let (uf, ub) = (part(3, 4 * hidden * hidden), part(4, 4 * hidden * hidden));
    let (bf, bb) = (part(5, 4 * hidden), part(6, 4 * hidden));
    let dirs = [Weights { w: &wf, u: &uf, b: &bf, reverse: false }, Weights { w: &wb, u: &ub, b: &bb, reverse: true }];
    Lstm::new(input, hidden, &dirs).unwrap()
}

/// `n` lengths from 1 to `longest`, the longest first.
fn lengths(n: usize, longest: usize) -> Vec<usize> {
    let mut v: Vec<usize> = (0..n).map(|i| 1 + (i * 7919) % longest).collect();
    v.sort_unstable_by(|a, b| b.cmp(a));
    v
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn a_run_is_the_same_bits_on_any_number_of_threads() {
    let (input, hidden) = (40, 96);
    let l = lstm(input, hidden);
    for lengths in [vec![300], vec![90, 4], lengths(33, 60), lengths(200, 25), vec![9; 64]] {
        let rows: usize = lengths.iter().sum();
        let x = values(rows * input, 7, 1.0);
        let mut want = vec![0.0; rows * l.width()];
        l.run_on(None, &x, &lengths, &mut want, &mut Work::default()).unwrap();
        for threads in [1, 2, 3, 8] {
            let mut pool = Pool::new(threads);
            let mut work = Work::default();
            let mut got = vec![f32::NAN; want.len()];
            l.run_on(Some(&mut pool), &x, &lengths, &mut got, &mut work).unwrap();
            assert_eq!(bits(&got), bits(&want), "{threads} threads, {} sequences", lengths.len());
            let index: Vec<usize> = (0..rows).collect();
            got.fill(f32::NAN);
            let table = std::mem::take(&mut work.projected);
            let table = &table[..rows * l.projected_width()];
            l.run_gathered_on(Some(&mut pool), table, &index, &lengths, &mut got, &mut work).unwrap();
            assert_eq!(bits(&got), bits(&want), "gathered: {threads} threads, {} sequences", lengths.len());
        }
    }
}

#[test]
fn a_batch_splits_into_parts_of_whole_sequences_and_about_equal_rows() {
    let l = lstm(8, 128);
    let batch = lengths(256, 40);
    let rows: usize = batch.iter().sum();
    let mut parts = Vec::new();
    l.split(8, &batch, rows, &mut parts);
    assert_eq!((parts[0], parts[parts.len() - 1], parts.len()), (0, 256, 9), "{parts:?}");
    for p in parts.windows(2) {
        let held: usize = batch[p[0]..p[1]].iter().sum();
        assert!(p[1] - p[0] >= PART_SEQUENCES && held.abs_diff(rows / 8) <= 2 * batch[0], "{parts:?}: {held} rows");
    }
    // One thread, one sequence, or too little work: one part.
    for (threads, batch) in [(1, &batch[..]), (8, &[4000][..]), (8, &[2; 16][..])] {
        l.split(threads, batch, batch.iter().sum(), &mut parts);
        assert_eq!(parts, [0, batch.len()]);
    }
}

/// Two sequences of different parts overflow a gate, the later one at an
/// earlier step: the refusal is the one a single thread meets first.
#[test]
fn a_refusal_names_the_same_row_on_any_number_of_threads() {
    let hidden = 128;
    let (w, u, b) = (vec![0.0; 4 * hidden], vec![1e37; 4 * hidden * hidden], vec![0.0; 4 * hidden]);
    let dirs = [false, true].map(|reverse| Weights { w: &w, u: &u, b: &b, reverse });
    let l = Lstm::new(1, hidden, &dirs).unwrap();
    let (n, steps) = (64, 40);
    // Rows read projections of 0, which keep the state at 0, or of 10,
    // which open every gate: the next step's gates overflow.
    let mut table = vec![0.0; l.projected_width()];
    table.resize(2 * l.projected_width(), 10.0);
    let mut index = vec![0; n * steps];
    index[3 * steps + 20] = 1;
    index[50 * steps + 5] = 1;
    let mut out = vec![0.0; n * steps * l.width()];
    for threads in [1, 2, 3, 8] {
        let mut pool = Pool::new(threads);
        let refused =
            l.run_gathered_on(Some(&mut pool), &table, &index, &vec![steps; n], &mut out, &mut Work::default());
        let e = refused.unwrap_err();
        let row = 50 * steps + 6;
        assert_eq!((e.code, e.message), (INVALID_ARGUMENT, format!("lstm: a gate is not finite at row {row}")));
    }
}
