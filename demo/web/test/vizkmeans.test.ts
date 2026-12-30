// The golden runs below are pinned too by this file's twin,
// `analysis/embed/tests/voronoi_golden.rs`, which builds the same matrix
// and runs the library's `train_voronoi_centroids` on it. If a number
// here changes, change it in the twin too, and the other way round.

import { test } from "node:test";
import assert from "node:assert/strict";
import { kmeans, seedState } from "../src/viz/kmeans.js";

/** The sample matrix, 18 rows of 6: three loose groups (row `i` belongs to group `i % 3`, which owns columns `2g` and `2g + 1` and adds 3 there), plus scatter `(d * (i + 4)) % 7` halves. Exact in f32, as the twin needs. */
const rows = Array.from({ length: 18 }, (_, i) => Array.from({ length: 6 }, (_, d) => (Math.floor(d / 2) === i % 3 ? 3 : 0) + ((d * (i + 4)) % 7) / 2));

/** A row scaled to length 1 with the same sums as the trainer. */
const scaled = (r: number[]) => {
  let sq = 0;
  for (const x of r) sq += x * x;
  return r.map((x) => x / Math.sqrt(sq));
};

/** Half the square root of 2: a centroid midway between two axes. */
const H = Math.SQRT1_2;

const TWIN = "analysis/embed/tests/voronoi_golden.rs";

interface Golden {
  k: number;
  seed: number;
  state: string;
  picks: number[];
  moved: number[];
  counts: number[];
  meanCosine: number;
  centroids: number[][];
}

/** Seed 3: a good start, the three groups found after 4 passes. Seed 12: a poor start, one row alone in a cluster and the rest split 12 and 5. Seed 31 with four centroids: centroid 1 takes no rows in the fourth pass and is replaced by a seeded pick; the run settles after 6 passes. */
const GOLDEN: Golden[] = [
  {
    k: 3,
    seed: 3,
    state: "574f6f1ee99b3f57",
    picks: [7, 12, 10],
    moved: [8, 3, 1, 0],
    counts: [6, 6, 6],
    meanCosine: 0.9572476851644196,
    centroids: [
      [0.0, 0.201498635, 0.173056832, 0.221063231, 0.639106284, 0.687112683],
      [0.500636221, 0.745581782, 0.239185431, 0.22903237, 0.209715409, 0.199562348],
      [0.0, 0.215922662, 0.663309438, 0.642961018, 0.233548441, 0.21320002],
    ],
  },
  {
    k: 3,
    seed: 12,
    state: "4d5e17bc2c91a2b9",
    picks: [14, 3, 15],
    moved: [8, 1, 1, 0],
    counts: [12, 1, 5],
    meanCosine: 0.8966890786836702,
    centroids: [
      [0.0, 0.233604135, 0.467429296, 0.483002606, 0.488965889, 0.504539199],
      [H, H, 0.0, 0.0, 0.0, 0.0],
      [0.443030174, 0.73158925, 0.281773332, 0.269812479, 0.247056057, 0.235095204],
    ],
  },
  {
    k: 4,
    seed: 31,
    state: "9ba0b5d05e2dd0ed",
    picks: [6, 12, 10, 3],
    moved: [11, 1, 4, 2, 1, 0],
    counts: [6, 1, 5, 6],
    meanCosine: 0.9623296014987195,
    centroids: [
      [0.0, 0.201498635, 0.173056832, 0.221063231, 0.639106284, 0.687112683],
      [0.0, 0.0, H, H, 0.0, 0.0],
      [0.0, 0.256334468, 0.641787669, 0.617630864, 0.277259065, 0.25310226],
      [0.500636221, 0.745581782, 0.239185431, 0.22903237, 0.209715409, 0.199562348],
    ],
  },
];

test("the generator state matches the trainer's for each golden seed", () => {
  for (const g of GOLDEN) assert.equal(seedState(g.seed, rows.length, g.k).toString(16), g.state, `seed ${g.seed}: update ${TWIN} too`);
});

test("each golden run gives the trainer's clusters, mean cosine and centroids", () => {
  for (const g of GOLDEN) {
    const run = kmeans(rows, g.k, g.seed);
    const say = `seed ${g.seed} k ${g.k}: update ${TWIN} too`;
    assert.equal(run.seed, g.seed);
    assert.equal(run.k, g.k);
    assert.deepEqual(run.picks, g.picks, say);
    assert.deepEqual(run.start, g.picks.map((p) => scaled(rows[p])), say);
    assert.equal(run.passes.length, g.moved.length, say);
    assert.deepEqual(run.passes.map((p) => p.moved.length), g.moved, say);
    assert.deepEqual(run.counts, g.counts, say);
    assert.ok(Math.abs(run.meanCosine - g.meanCosine) < 1e-12, `${run.meanCosine}: ${say}`);
    run.centers.forEach((c, ci) => c.forEach((x, d) => assert.ok(Math.abs(x - g.centroids[ci][d]) < 1e-9, `centroid ${ci} position ${d} is ${x}: ${say}`)));
    assert.equal(run.converged, true);
    assert.deepEqual(run.assign, run.passes[run.passes.length - 1].assign);
    assert.deepEqual(run.centers, run.passes[run.passes.length - 1].centers);
  }
});

test("a centroid that takes no rows is replaced by one of the rows", () => {
  const run = kmeans(rows, 4, 31);
  const empty = run.passes.findIndex((p) => p.counts.includes(0));
  assert.equal(empty, 3);
  assert.deepEqual(run.passes[3].counts, [6, 0, 6, 6]);
  // The replacement is row 10, (0, 0, 3, 3, 0, 0), scaled to length 1.
  assert.deepEqual(run.passes[3].centers[1], scaled(rows[10]));
  assert.deepEqual(rows[10], [0, 0, 3, 3, 0, 0]);
});

test("the first pass counts rows as moved against the all-zero start", () => {
  const run = kmeans(rows, 3, 3);
  const first = run.passes[0];
  assert.deepEqual(first.moved, first.assign.flatMap((c, i) => (c !== 0 ? [i] : [])));
  assert.deepEqual(first.counts, [10, 6, 2]);
});

test("the same seed twice gives the same run", () => {
  assert.deepEqual(kmeans(rows, 3, 12), kmeans(rows, 3, 12));
});

test("a seed as a number and as a bigint agree", () => {
  const a = kmeans(rows, 3, 12);
  const b = kmeans(rows, 3, 12n);
  assert.deepEqual(b, a);
  assert.equal(typeof b.seed, "number");
  assert.equal(seedState(12, 18, 3), seedState(12n, 18, 3));
  // A seed past the safe integers is kept as a bigint.
  const big = kmeans(rows, 3, (1n << 64n) - 1n);
  assert.equal(big.seed, (1n << 64n) - 1n);
});

test("one pass gives one pass, not converged when rows moved", () => {
  const run = kmeans(rows, 3, 3, 1);
  assert.equal(run.passes.length, 1);
  assert.equal(run.converged, false);
  assert.ok(run.passes[0].moved.length > 0);
  // Zero means the trainer's 25.
  assert.equal(kmeans(rows, 3, 40, 0).passes.length, 6);
});

test("rows are scaled to length 1 first, so a row times 3 gives the same run", () => {
  const tripled = rows.map((r, i) => (i === 5 ? r.map((x) => x * 3) : r));
  const a = kmeans(rows, 3, 3);
  const b = kmeans(tripled, 3, 3);
  assert.deepEqual(b.assign, a.assign);
  assert.deepEqual(b.picks, a.picks);
  b.centers.forEach((c, ci) => c.forEach((x, d) => assert.ok(Math.abs(x - a.centers[ci][d]) < 1e-15)));
  assert.ok(Math.abs(b.meanCosine - a.meanCosine) < 1e-15);
});

test("k-means refuses what the trainer refuses, in plain words", () => {
  assert.throws(() => kmeans(rows, 0, 1), /at least one centroid/);
  assert.throws(() => kmeans(rows.slice(0, 2), 3, 1), /at least 3 rows to train 3 centroids, and has 2/);
  assert.throws(() => kmeans([[1, 2], [1, 2, 3]], 1, 1), /row 1 has 3 numbers, and row 0 has 2/);
  assert.throws(() => kmeans([[1, 2], [0, 0]], 1, 1), /row 1 has length 0/);
  assert.throws(() => kmeans([[1, NaN]], 1, 1), /row 0 holds NaN at position 1/);
  assert.throws(() => kmeans([[1, Infinity]], 1, 1), /not a finite number/);
  assert.throws(() => kmeans(rows, 3, -1), /not between 0 and 2\^64 - 1/);
  assert.throws(() => kmeans(rows, 3, 1n << 64n), /not between 0 and 2\^64 - 1/);
  assert.throws(() => kmeans(rows, 3, 2 ** 60), /not a safe integer/);
  assert.throws(() => kmeans(rows, 3, 1.5), /not a safe integer/);
});
