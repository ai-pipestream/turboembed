//! Golden runs of the optimizer, `segment`, on the 17 sentences of the
//! chunking lesson (manual/chunking/exact-cuts.md): their token counts
//! and the cost of the boundary after each, as the development server
//! measured them with potion-base-8M. Its twin, `demo/web/test/vizcuts.test.ts`,
//! pins the same numbers for the page's port of the optimizer,
//! `demo/web/src/viz/cuts.ts`. If a number here changes, change it in the
//! twin too, and the other way round: the two files pin the same table.
//! (The totals of greedy chunking and the counts of ways to split are
//! pinned on the page's side, and against the real server by its browser
//! test.)

use turbo_chunker::{Budget, Lengths, no_term, penalty, segment};

/// Each sentence's tokens: four paragraphs of 60, 50, 45 and 58.
const TOKENS: [u32; 17] = [15, 13, 16, 16, 7, 12, 14, 17, 7, 15, 13, 10, 8, 13, 14, 12, 11];

/// The cost of the boundary after each sentence: 400 at the end of a
/// paragraph (after sentences 4, 8 and 12), 1000 after every other. The
/// last is never read: the end of the text costs nothing.
fn boundaries() -> Vec<i32> {
    (1..=17).map(|i| if [4, 8, 12].contains(&i) { 400 } else { 1000 }).collect()
}

/// The pipeline's budget for `max` tokens a chunk: target half of it (at
/// least 1), size weight 1000, and no overhead for this model.
fn budget(max: u32) -> Budget {
    Budget { max, target: (max / 2).max(1), size_weight: 1000, overhead: 0 }
}

/// One golden run: the splits with the lowest total at a budget, as
/// sentence numbers counted from 1 (a split after sentence 4 is `4`), each
/// chunk's cost and the total.
struct Golden {
    max: u32,
    cuts: &'static [usize],
    costs: &'static [i128],
    total: i128,
}

const GOLDEN: [Golden; 9] = [
    Golden {
        max: 20,
        cuts: &[1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        costs: &[1250, 1090, 1360, 760, 1810, 1160, 890, 1090, 1250, 1090, 400, 1040, 1090, 1160, 1040, 10],
        total: 16490,
    },
    Golden {
        max: 30,
        cuts: &[2, 3, 4, 6, 7, 8, 10, 12, 14, 15],
        costs: &[1751, 1004, 404, 1071, 1004, 417, 1217, 684, 1160, 1004, 284],
        total: 10000,
    },
    Golden { max: 46, cuts: &[2, 4, 6, 8, 12, 15], costs: &[1047, 553, 1030, 520, 1314, 1272, 0], total: 5736 },
    Golden { max: 59, cuts: &[2, 4, 8, 12], costs: &[1001, 410, 924, 704, 1000], total: 4039 },
    Golden { max: 60, cuts: &[4, 8, 12], costs: &[1400, 844, 650, 871], total: 3765 },
    Golden { max: 64, cuts: &[4, 8, 12], costs: &[1165, 716, 565, 660], total: 3106 },
    Golden { max: 114, cuts: &[4, 12], costs: &[402, 844, 0], total: 1246 },
    Golden { max: 140, cuts: &[8], costs: &[726, 222], total: 948 },
    Golden { max: 8192, cuts: &[], costs: &[898], total: 898 },
];

/// At 64, the lowest total from each sentence on, from sentence 1 to 17:
/// the `total` column of the lesson's table.
const FROM_64: [i128; 17] =
    [3106, 2506, 2341, 2591, 1941, 1743, 1625, 1844, 1225, 1095, 1139, 1024, 660, 316, 24, 79, 430];

#[test]
fn the_lessons_sentences_are_split_where_the_lesson_says() {
    let lengths = Lengths::of(&TOKENS).unwrap();
    let boundary = boundaries();
    assert_eq!(TOKENS.iter().sum::<u32>(), 213);
    for g in &GOLDEN {
        let chunks = segment(&boundary, |i, j| lengths.run(i, j), budget(g.max), no_term);
        let ends: Vec<usize> = chunks.iter().map(|c| c.end).filter(|&end| end < TOKENS.len()).collect();
        assert_eq!(ends, g.cuts, "the splits at {}", g.max);
        let costs: Vec<i128> = chunks.iter().map(|c| c.cost).collect();
        assert_eq!(costs, g.costs, "the chunk costs at {}", g.max);
        assert_eq!(costs.iter().sum::<i128>(), g.total, "the total at {}", g.max);
        assert_eq!(g.costs.len(), g.cuts.len() + 1);
        // Each cost is the boundary the chunk ends at and its size penalty.
        for c in &chunks {
            let closing = if c.end < TOKENS.len() { i128::from(boundary[c.end - 1]) } else { 0 };
            assert_eq!(c.cost, closing + penalty(c.tokens, budget(g.max)), "{c:?} at {}", g.max);
        }
    }
}

#[test]
fn at_64_the_lowest_total_from_every_sentence_is_the_lessons() {
    let lengths = Lengths::of(&TOKENS).unwrap();
    let boundary = boundaries();
    for (from, want) in FROM_64.iter().enumerate() {
        let chunks = segment(&boundary[from..], |i, j| lengths.run(from + i, from + j), budget(64), no_term);
        assert_eq!(chunks.iter().map(|c| c.cost).sum::<i128>(), *want, "from sentence {}", from + 1);
    }
    // The lesson's chunk 1 at 64: 400 for its boundary and 765 for its size.
    assert_eq!(penalty(60, budget(64)), 765);
}
