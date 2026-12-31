//! Golden runs of the spherical k-means Voronoi trainer on a small matrix
//! that both this file and its twin, `demo/web/test/vizkmeans.test.ts`,
//! build from the same formula. The centroids lesson replays k-means in
//! the browser with `demo/web/src/viz/kmeans.ts`, which must give the
//! same cells, centres and mean cosine as `train_voronoi_centroids`. If a
//! number here changes, change it in the twin too, and the other way
//! round: the two files pin the same table.

use std::f64::consts::FRAC_1_SQRT_2 as H;

use turbo_analysis::{Fnv1a, ModelRef, Tag};
use turbo_analysis_embed::{VoronoiOptions, train_voronoi_centroids};

const ROWS: usize = 18;
const DIM: usize = 6;

/// The sample matrix, 18 rows of 6: three loose groups (row `i` belongs to
/// group `i % 3`, which owns columns `2g` and `2g + 1` and adds 3 there),
/// plus scatter `(d * (i + 4)) % 7` halves. Every value is a whole number
/// or a half, so it is exact in f32 and in the twin's doubles.
fn matrix() -> Vec<f32> {
    let mut out = Vec::with_capacity(ROWS * DIM);
    for i in 0..ROWS {
        for d in 0..DIM {
            let group = if d / 2 == i % 3 { 3.0 } else { 0.0 };
            out.push(group + ((d * (i + 4)) % 7) as f32 / 2.0);
        }
    }
    out
}

/// One golden run: the trainer's answer for `k` centres and `seed`.
struct Golden {
    k: usize,
    seed: u64,
    /// The generator state the seed gives, as the twin's `seedState`.
    state: u64,
    counts: &'static [u64],
    mean_cosine: f64,
    centres: &'static [[f64; DIM]],
}

/// Seed 3: a good start, the three groups found after 4 passes.
/// Seed 12: a poor start, one row alone in a cell and the rest split 12 and 5.
/// Seed 31 with four centres: a centre takes no rows in the fourth pass and is
/// replaced by a seeded pick; the run settles after 6 passes.
const GOLDEN: &[Golden] = &[
    Golden {
        k: 3,
        seed: 3,
        state: 0x574f_6f1e_e99b_3f57,
        counts: &[6, 6, 6],
        mean_cosine: 0.9572476851644196,
        centres: &[
            [0.000000000, 0.201498635, 0.173056832, 0.221063231, 0.639106284, 0.687112683],
            [0.500636221, 0.745581782, 0.239185431, 0.229032370, 0.209715409, 0.199562348],
            [0.000000000, 0.215922662, 0.663309438, 0.642961018, 0.233548441, 0.213200020],
        ],
    },
    Golden {
        k: 3,
        seed: 12,
        state: 0x4d5e_17bc_2c91_a2b9,
        counts: &[12, 1, 5],
        mean_cosine: 0.8966890786836702,
        centres: &[
            [0.000000000, 0.233604135, 0.467429296, 0.483002606, 0.488965889, 0.504539199],
            [H, H, 0.000000000, 0.000000000, 0.000000000, 0.000000000],
            [0.443030174, 0.731589250, 0.281773332, 0.269812479, 0.247056057, 0.235095204],
        ],
    },
    Golden {
        k: 4,
        seed: 31,
        state: 0x9ba0_b5d0_5e2d_d0ed,
        counts: &[6, 1, 5, 6],
        mean_cosine: 0.9623296014987195,
        centres: &[
            [0.000000000, 0.201498635, 0.173056832, 0.221063231, 0.639106284, 0.687112683],
            [0.000000000, 0.000000000, H, H, 0.000000000, 0.000000000],
            [0.000000000, 0.256334468, 0.641787669, 0.617630864, 0.277259065, 0.253102260],
            [0.500636221, 0.745581782, 0.239185431, 0.229032370, 0.209715409, 0.199562348],
        ],
    },
];

const TWIN: &str = "demo/web/test/vizkmeans.test.ts";

#[test]
fn the_generator_state_matches_the_lesson_figure() {
    for g in GOLDEN {
        let state = Fnv1a::new().u64(g.seed).u64(ROWS as u64).u64(g.k as u64).finish() | 1;
        assert_eq!(state, g.state, "seed {} k {}: state {state:#018x}; update {TWIN} too", g.seed, g.k);
    }
}

#[test]
fn the_trainer_gives_the_golden_runs_the_lesson_figure_replays() {
    let samples = matrix();
    let model = ModelRef { id: "golden".into(), revision: "1".into(), sha256: "0".into() };
    for g in GOLDEN {
        let opts = VoronoiOptions { num_centroids: g.k, max_iters: 25, seed: g.seed, ..VoronoiOptions::default() };
        let run = train_voronoi_centroids(model.clone(), DIM, &samples, &opts).unwrap();
        let cents = run.label_centroids();
        println!("seed {} k {}: counts {:?} mean_cosine {:?}", g.seed, g.k, run.cluster_counts(), run.mean_cosine());
        for c in 0..g.k {
            println!("  centre {c}: {:?}", cents.centroid_of(Tag(c as u16)));
        }
        assert_eq!(run.cluster_counts(), g.counts, "seed {} k {}: cell sizes; update {TWIN} too", g.seed, g.k);
        assert!(
            (run.mean_cosine() - g.mean_cosine).abs() < 1e-12,
            "seed {} k {}: mean cosine {:?}; update {TWIN} too",
            g.seed,
            g.k,
            run.mean_cosine()
        );
        for (c, want) in g.centres.iter().enumerate() {
            let got = cents.centroid_of(Tag(c as u16));
            for (d, (&x, &w)) in got.iter().zip(want.iter()).enumerate() {
                assert!(
                    (f64::from(x) - w).abs() < 1e-6,
                    "seed {} k {}: centre {c} position {d} is {x}, golden {w}; update {TWIN} too",
                    g.seed,
                    g.k
                );
            }
        }
    }
}
