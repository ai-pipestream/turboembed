// The frames of the `run kmeans` figure, with no page: the first shows
// the sentences in no cluster, the last shows each in its cluster with
// one centroid per cluster, and the number of frames follows from the run's
// passes.

import { test } from "node:test";
import assert from "node:assert/strict";
import { kmeans, type Run } from "../src/viz/kmeans.js";
import { cellHue, cellTag, kplan, kscenes, listed } from "../src/viz/kmeansstory.js";
import { HUES, arrived, mix } from "../src/viz/scene.js";

/** A small seeded generator, so every run draws the same numbers. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function numbers(x: unknown, out: number[] = []): number[] {
  if (typeof x === "number") out.push(x);
  else if (x instanceof Map) for (const v of x.values()) numbers(v, out);
  else if (Array.isArray(x)) for (const v of x) numbers(v, out);
  else if (x && typeof x === "object") for (const v of Object.values(x)) numbers(v, out);
  return out;
}

const unitN = (a: number[]) => {
  const n = Math.sqrt(a.reduce((s, x) => s + x * x, 0));
  return a.map((x) => x / n);
};

/** 24 rows of 16 at length 1, in three loose groups: row `i` belongs to group `i % 3`, which owns columns 5g to 5g + 4. */
const rand = mulberry32(17);
const rows = Array.from({ length: 24 }, (_, i) => unitN(Array.from({ length: 16 }, (_, d) => (Math.floor(d / 5) === i % 3 ? 1 : 0) + (rand() * 2 - 1) * 0.6)));
const texts = rows.map((_, i) => `sentence ${i + 1}`);
const p = kplan(texts, rows);
const runs: Run[] = [];
for (const k of [1, 2, 3, 6]) for (const seed of [1, 2, 7, 42]) runs.push(kmeans(rows, k, seed));

/**
 * The frames of a run: the sentences, the picks, two for the first pass
 * (the sentences join their nearest centroid, then the centroids move), one
 * for every later pass in which some sentence changed cluster, and the end.
 * A pass that changes nothing (the one that ends a converged run) has no
 * frame of its own.
 */
const expectedFrames = (run: Run): number => 2 + 2 + run.passes.slice(1).filter((pass) => pass.moved.length > 0).length + 1;

test("the runs are of more than one shape: some take several passes and some change clusters after the first", () => {
  assert.ok(runs.some((r) => r.passes.length > 2));
  assert.ok(runs.some((r) => r.passes.slice(1).some((pass) => pass.moved.length)));
});

test("the number of frames follows from the run's passes", () => {
  for (const run of runs) {
    const frames = kscenes(p, run);
    assert.equal(frames.length, expectedFrames(run), `k ${run.k} seed ${run.seed}`);
    // For a converged run, only the last pass changed nothing.
    if (run.converged && run.passes.length > 1) assert.equal(frames.length, run.passes.length + 3);
  }
  // With one centroid, nothing can change: five frames.
  assert.equal(kscenes(p, kmeans(rows, 1, 5)).length, 5);
});

test("the first frame has every sentence in no cluster, and the last has each in its cluster with k centroids", () => {
  for (const run of runs) {
    const frames = kscenes(p, run);
    const [first, last] = [frames[0], frames[frames.length - 1]];
    assert.equal(first.dots.length, rows.length);
    assert.ok(first.dots.every((d) => d.hue === -1), "a dot in the first frame has a cluster's colour");
    assert.equal(first.pins.length, 0);
    assert.equal(last.dots.length, rows.length);
    last.dots.forEach((d, i) => {
      assert.equal(d.id, `d${i}`);
      assert.equal(d.hue, cellHue(run.assign[i]), `dot ${i} of k ${run.k} seed ${run.seed}`);
    });
    assert.equal(last.pins.length, run.k);
    assert.deepEqual(last.pins.map((x) => x.label), Array.from({ length: run.k }, (_, j) => cellTag(j)));
    assert.deepEqual(last.pins.map((x) => x.hue), Array.from({ length: run.k }, (_, j) => cellHue(j)));
    // The picks frame has one centroid per cluster, on the picked sentences.
    assert.equal(frames[1].pins.length, run.k);
    run.picks.forEach((row, j) => assert.deepEqual(frames[1].pins[j].at, p.at[row].at));
  }
});

test("every frame has narration, with the seed, the count and the mean cosine where it gives them", () => {
  for (const run of runs) {
    const frames = kscenes(p, run);
    for (const f of frames) assert.ok(f.says.trim().length > 0);
    assert.ok(frames[0].says.includes(String(rows.length)), frames[0].says);
    assert.ok(frames[1].says.includes(String(run.seed)), frames[1].says);
    assert.ok(frames[frames.length - 1].says.includes(run.meanCosine.toFixed(3)));
  }
});

test("ids are unique within a frame, the dots stay put, and mixing neighbours gives no NaN", () => {
  for (const run of runs) {
    const frames = kscenes(p, run);
    frames.forEach((f, i) => {
      assert.equal(new Set(f.dots.map((d) => d.id)).size, f.dots.length, `dots of frame ${i}`);
      assert.equal(new Set(f.pins.map((d) => d.id)).size, f.pins.length, `pins of frame ${i}`);
      assert.equal(new Set(f.links.map((d) => d.id)).size, f.links.length, `links of frame ${i}`);
      // The globe keeps the sentences' own directions, so no frame moves a dot.
      f.dots.forEach((d, j) => assert.deepEqual(d.at, p.at[j].at));
    });
    for (let i = 0; i + 1 < frames.length; i++) {
      assert.deepEqual(numbers(mix(arrived(frames[i]), frames[i + 1], 0.5)).filter((x) => !Number.isFinite(x)), [], `frame ${i} to ${i + 1}`);
    }
  }
});

test("the dots stand where they do whatever the seed", () => {
  const [a, b] = [kscenes(p, kmeans(rows, 3, 1)), kscenes(p, kmeans(rows, 3, 2))];
  assert.deepEqual(a[0].dots.map((d) => d.at), b[0].dots.map((d) => d.at));
});

test("clusters take distinct colours below HUES, and are named cell_j as the trainer tags them", () => {
  const hues = Array.from({ length: HUES }, (_, j) => cellHue(j));
  assert.equal(new Set(hues).size, HUES);
  assert.ok(hues.every((h) => Number.isInteger(h) && h >= 0 && h < HUES));
  // The first cluster does not take the first label's colour.
  assert.notEqual(cellHue(0), 0);
  assert.equal(cellTag(0), "cell_0");
  assert.equal(cellTag(5), "cell_5");
});

test("listed joins one, two and three items", () => {
  assert.equal(listed([]), "");
  assert.equal(listed(["a"]), "a");
  assert.equal(listed(["a", "b"]), "a and b");
  assert.equal(listed(["a", "b", "c"]), "a, b and c");
});

test("duplicate inputs can stop after one pass with more than one centroid", () => {
  const same = [rows[0], rows[0], rows[0]];
  const run = kmeans(same, 3, 4);
  assert.deepEqual(run.counts, [3, 0, 0]);
  const frames = kscenes(kplan(["hello", "hello", "hello"], same), run);
  assert.match(frames.at(-1)!.says, /stayed in the first cluster/);
  for (const frame of frames.slice(-2)) {
    assert.match(frame.pins[0].reads, /cluster of 3 sentences/);
    for (const pin of frame.pins.slice(1)) assert.match(pin.reads, /is empty. Its centroid restarts/);
  }
});
