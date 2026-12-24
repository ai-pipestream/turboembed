// Spherical k-means as the library's `train_voronoi_centroids` does it,
// with every step kept so a figure can replay the run: the seeded
// k-means++ picks, then each pass's assignment and update. The sums run
// in the same order as the Rust code, so on the same rows and seed the
// page gets the same clusters, centroids and mean cosine as the server.

/** One pass: every row given to its nearest centroid, then every centroid moved. */
export interface Pass {
  /** The centroid of each row after this pass's assignment. */
  assign: number[];
  /** The rows whose centroid changed in this pass (in the first pass, compared with the all-zero start the trainer uses, so it can be read as "changed" exactly as the Rust loop reads it). */
  moved: number[];
  /** How many rows each centroid took in this pass. */
  counts: number[];
  /** Each centroid after this pass's update: the scaled mean of its rows, or a seeded pick from the rows for a centroid that took none. */
  centers: number[][];
}

/** A whole run, with every step kept so a figure can replay it. */
export interface Run {
  /** The seed given: a number when it is a safe integer, else the bigint. */
  seed: number | bigint;
  k: number;
  /** The rows picked as the starting centroids, in the order picked (k-means++ on the angle). */
  picks: number[];
  /** The starting centroids: copies of the picked rows. */
  start: number[][];
  passes: Pass[];
  /** The last pass's assignment. */
  assign: number[];
  /** The centroids after the last pass. */
  centers: number[][];
  /** How many rows each centroid holds at the end, as the trainer's `cluster_counts`. */
  counts: number[];
  /** The mean cosine of each row to its own centroid, as the trainer's `mean_cosine`. */
  meanCosine: number;
  /** Whether a pass changed no assignment before `maxIters` ran out. */
  converged: boolean;
}

const MASK = (1n << 64n) - 1n;
const FNV_OFFSET = 0xcbf29ce484222325n;
const FNV_PRIME = 0x100000001b3n;

/** The seed as a 64-bit unsigned bigint, refusing anything else. */
function seed64(seed: number | bigint): bigint {
  if (typeof seed === "number" && !Number.isSafeInteger(seed)) throw new Error(`the seed ${seed} is not a safe integer: pass a bigint`);
  const s = BigInt(seed);
  if (s < 0n || s > MASK) throw new Error(`the seed ${s} is not between 0 and 2^64 - 1`);
  return s;
}

/** The trainer's generator state for `seed`, `n` rows and `k` centroids (exported for the test that pins it). */
export function seedState(seed: number | bigint, n: number, k: number): bigint {
  let h = FNV_OFFSET;
  for (const v of [seed64(seed), BigInt(n), BigInt(k)]) {
    for (let b = 0n; b < 8n; b++) {
      h ^= (v >> (8n * b)) & 0xffn;
      h = (h * FNV_PRIME) & MASK;
    }
  }
  return h | 1n;
}

/** The trainer's xorshift generator: whole draws, and draws in [0, 1). */
class Rng {
  constructor(private state: bigint) {}
  next(): bigint {
    let x = this.state;
    x ^= (x << 13n) & MASK;
    x ^= x >> 7n;
    x ^= (x << 17n) & MASK;
    this.state = x;
    return x;
  }
  /** A row index below `n`, as `(next_u64() as usize) % n`. */
  below(n: number): number {
    return Number(this.next() % BigInt(n));
  }
  unit(): number {
    return Number(this.next() >> 11n) * (1 / 2 ** 53);
  }
}

function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/** A row scaled to length 1 as the trainer's `l2_normalize_f64` does it, with its reasons for refusing. */
function scaled(row: number[], index: number): number[] {
  let sq = 0;
  for (let d = 0; d < row.length; d++) {
    if (!Number.isFinite(row[d])) throw new Error(`row ${index} holds ${row[d]} at position ${d}, which is not a finite number`);
    sq += row[d] * row[d];
  }
  const n = Math.sqrt(sq);
  if (n <= 1e-12 || !Number.isFinite(n)) throw new Error(`row ${index} has length 0, so it has no direction to scale to length 1`);
  return row.map((x) => x / n);
}

/** Spherical k-means as `train_voronoi_centroids` does it. Rows are scaled to length 1 first. `maxIters` 0 means 25. Throws, with the trainer's own reasons in plain words, when k < 1, there are fewer rows than k, rows differ in width, or a row has length 0 or holds a number that is not finite. `seed` is a non-negative integer below 2^64; a JavaScript number is accepted when it is a safe integer, a bigint for larger seeds. */
export function kmeans(rows: number[][], k: number, seed: number | bigint, maxIters = 25): Run {
  if (!Number.isInteger(k) || k < 1) throw new Error(`k-means needs at least one centroid, not ${k}`);
  const n = rows.length;
  if (n < k) throw new Error(`k-means needs at least ${k} rows to train ${k} centroids, and has ${n}`);
  const dim = rows[0].length;
  if (dim === 0) throw new Error("k-means needs rows with at least one number");
  rows.forEach((r, i) => {
    if (r.length !== dim) throw new Error(`row ${i} has ${r.length} numbers, and row 0 has ${dim}`);
  });
  const iters = maxIters === 0 ? 25 : maxIters;
  const s = seed64(seed);
  const unitRows = rows.map(scaled);

  // k-means++ on the angle: each next pick is drawn in proportion to how
  // far a row is, as 1 - cosine, from the nearest centroid picked so far.
  const rng = new Rng(seedState(s, n, k));
  const picks = [rng.below(n)];
  const minDist = new Array<number>(n).fill(2);
  for (let c = 1; c < k; c++) {
    const last = unitRows[picks[picks.length - 1]];
    let total = 0;
    for (let i = 0; i < n; i++) {
      const cos = Math.min(1, Math.max(-1, dot(unitRows[i], last)));
      const d = Math.max(0, 1 - cos);
      if (d < minDist[i]) minDist[i] = d;
      total += minDist[i];
    }
    let chosen = n - 1;
    if (total <= 1e-12) chosen = rng.below(n);
    else {
      const target = rng.unit() * total;
      let acc = 0;
      for (let i = 0; i < n; i++) {
        acc += minDist[i];
        if (acc >= target) {
          chosen = i;
          break;
        }
      }
    }
    picks.push(chosen);
  }

  const start = picks.map((p) => unitRows[p].slice());
  const centers = start.map((c) => c.slice());
  const assign = new Array<number>(n).fill(0);
  const passes: Pass[] = [];
  let converged = false;
  for (let it = 0; it < iters; it++) {
    const moved: number[] = [];
    const counts = new Array<number>(k).fill(0);
    const sums = Array.from({ length: k }, () => new Array<number>(dim).fill(0));
    for (let i = 0; i < n; i++) {
      const row = unitRows[i];
      let best = 0;
      let bestCos = -Infinity;
      for (let c = 0; c < k; c++) {
        const cos = dot(row, centers[c]);
        if (cos > bestCos) {
          bestCos = cos;
          best = c;
        }
      }
      if (assign[i] !== best) {
        assign[i] = best;
        moved.push(i);
      }
      counts[best]++;
      const sum = sums[best];
      for (let d = 0; d < dim; d++) sum[d] += row[d];
    }
    for (let c = 0; c < k; c++) {
      if (counts[c] === 0) centers[c] = unitRows[rng.below(n)].slice();
      else {
        const norm = Math.sqrt(dot(sums[c], sums[c]));
        if (norm > 1e-12) centers[c] = sums[c].map((x) => x / norm);
      }
    }
    passes.push({ assign: assign.slice(), moved, counts, centers: centers.map((c) => c.slice()) });
    if (!moved.length) {
      converged = true;
      break;
    }
  }

  const counts = new Array<number>(k).fill(0);
  let cosSum = 0;
  for (let i = 0; i < n; i++) {
    counts[assign[i]]++;
    cosSum += dot(unitRows[i], centers[assign[i]]);
  }
  return {
    seed: s <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(s) : s,
    k,
    picks,
    start,
    passes,
    assign: assign.slice(),
    centers: centers.map((c) => c.slice()),
    counts,
    meanCosine: cosSum / n,
    converged,
  };
}
