// The frames of the `run centroids` figure, with no page: the verdicts
// agree with nearest-centroid classification, the number of frames
// follows from the labels and texts, and the last frame colours each
// text by its nearest centroid.

import { test } from "node:test";
import assert from "node:assert/strict";
import { centroids, classify, type Labelled } from "../src/viz/centroids.js";
import { SOLO, plan, scenes, verdicts, type Plan } from "../src/viz/centroidstory.js";
import { arrived, mix, type Scene } from "../src/viz/scene.js";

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

const dot = (a: number[], b: number[]) => a.reduce((s, x, i) => s + x * b[i], 0);
const unitN = (a: number[]) => a.map((x) => x / Math.sqrt(dot(a, a)));
const WIDTH = 16;
const NAMES = ["sea", "rail", "air", "road", "post"];

/** `count` random directions of 16 dimensions, at right angles to each other. */
function directions(rand: () => number, count: number): number[][] {
  const out: number[][] = [];
  while (out.length < count) {
    let v = Array.from({ length: WIDTH }, () => rand() * 2 - 1);
    for (const o of out) v = v.map((x, i) => x - dot(v, o) * o[i]);
    out.push(unitN(v));
  }
  return out;
}

interface Sample {
  examples: Labelled[];
  exampleVectors: number[][];
  texts: string[];
  textVectors: number[][];
  /** For each text, the label it leans toward, or -1 for the one at right angles to all. */
  leans: number[];
}

/**
 * `labels` labels with `each` examples apiece, interleaved, each leaning
 * toward its own direction, and `texts` new sentences that lean toward
 * one label in turn; with `odd`, the last text is at right angles to
 * every label's direction, so a threshold catches it.
 */
function synthetic(seed: number, labels: number, each: number, texts: number, odd: boolean): Sample {
  const rand = mulberry32(seed);
  const dirs = directions(rand, labels + 1);
  const noisy = (d: number[]) => unitN(d.map((x) => x + (rand() * 2 - 1) * 0.08));
  const examples: Labelled[] = [];
  const exampleVectors: number[][] = [];
  for (let e = 0; e < each; e++) {
    for (let j = 0; j < labels; j++) {
      examples.push({ label: NAMES[j], text: `${NAMES[j]} example ${e + 1}` });
      exampleVectors.push(noisy(dirs[j]));
    }
  }
  const leans = Array.from({ length: texts }, (_, i) => (odd && i === texts - 1 ? -1 : i % labels));
  return { examples, exampleVectors, texts: leans.map((l, i) => `text ${i + 1} leaning ${l}`), textVectors: leans.map((l) => noisy(dirs[l < 0 ? labels : l])), leans };
}

const planOf = (s: Sample): Plan => plan(s.examples, s.exampleVectors, s.texts, s.textVectors);
const main = synthetic(1, 3, 4, 6, true);
const p = planOf(main);
const [T, THRESHOLD] = [0.1, 0.3];

/**
 * The frames a plan makes: one of the examples; one per label as its
 * centroid is found, and one more for the first label when it has more
 * than one example (its average, then the average scaled); one of the
 * territories; one per text up to SOLO; and one with every text.
 */
const expectedFrames = (q: Plan): number => 1 + q.cents.length + (q.cents[0].members.length > 1 ? 1 : 0) + 1 + Math.min(q.texts.length, SOLO) + 1;

const assertFinite = (frames: Scene[], what: string) => {
  frames.forEach((f, i) => assert.deepEqual(numbers(f).filter((x) => !Number.isFinite(x)), [], `${what}: frame ${i}`));
};

test("the set is what the tests need: each text leans toward its label, and the odd one toward none", () => {
  const cents = centroids(main.examples.map((e) => e.label), main.exampleVectors);
  main.textVectors.forEach((v, i) => {
    const cos = cents.map((c) => dot(v, c.unit));
    if (main.leans[i] >= 0) assert.equal(cos.indexOf(Math.max(...cos)), main.leans[i]);
    else assert.ok(Math.max(...cos) < THRESHOLD, `the odd text's best cosine ${Math.max(...cos)}`);
  });
});

test("verdicts agree with classify, and the threshold catches exactly the texts whose best cosine is under it", () => {
  const cents = centroids(main.examples.map((e) => e.label), main.exampleVectors);
  const said = verdicts(p, T, THRESHOLD);
  assert.equal(said.length, main.texts.length);
  said.forEach((v, i) => {
    const want = classify(main.textVectors[i], cents, T, THRESHOLD);
    assert.equal(v.best, want.best);
    assert.deepEqual(v.probabilities, want.probabilities);
    const best = Math.max(...cents.map((c) => dot(main.textVectors[i], c.unit)));
    assert.equal(v.under, best < THRESHOLD, `text ${i}`);
  });
  assert.deepEqual(said.map((v) => v.under), main.leans.map((l) => l < 0));
  assert.ok(verdicts(p, T, 1).every((v) => v.under), "a threshold of 1 leaves every text without a label");
});

test("the temperature changes the probabilities and never the best label", () => {
  const [cold, warm] = [verdicts(p, 0.05, THRESHOLD), verdicts(p, 1, THRESHOLD)];
  cold.forEach((v, i) => {
    assert.equal(v.best, warm[i].best);
    assert.notEqual(v.probabilities[v.best], warm[i].probabilities[v.best]);
    assert.ok(v.probabilities[v.best] > warm[i].probabilities[v.best], "a colder temperature gives the winner more");
  });
});

test("the number of frames follows from the labels and the texts", () => {
  // 3 labels of 4 examples and 6 texts: 1 + 3 + 1 + 1 + 6 + 1.
  assert.equal(scenes(p, T, THRESHOLD).length, 13);
  assert.equal(expectedFrames(p), 13);
  // 2 labels of 2 examples and 3 texts: 1 + 2 + 1 + 1 + 3 + 1.
  const small = planOf(synthetic(2, 2, 2, 3, false));
  assert.equal(scenes(small, T, THRESHOLD).length, 9);
  // One example per label: the first label takes one frame, like the rest.
  const single = planOf(synthetic(3, 3, 1, 2, false));
  assert.equal(scenes(single, T, THRESHOLD).length, 1 + 3 + 1 + 2 + 1);
  // More texts than SOLO: the rest land together in the last frame.
  const many = planOf(synthetic(4, 2, 3, SOLO + 3, false));
  assert.equal(scenes(many, T, THRESHOLD).length, 1 + 2 + 1 + 1 + SOLO + 1);
  for (const q of [small, single, many]) assert.equal(scenes(q, T, THRESHOLD).length, expectedFrames(q));
});

test("every frame has narration, with its counts and labels where it names them", () => {
  const frames = scenes(p, T, THRESHOLD);
  for (const f of frames) assert.ok(f.says.trim().length > 0);
  assert.ok(frames[0].says.includes(String(main.examples.length)), frames[0].says);
  // The frames that find the centroids name their labels.
  const finding = frames.slice(1, 1 + p.cents.length + 1).map((f) => f.says).join(" ");
  for (const c of p.cents) assert.ok(finding.includes(c.label), `${c.label} is not named`);
  // Each text's own frame names the label it lands nearest.
  const said = verdicts(p, T, THRESHOLD);
  const solo = frames.slice(expectedFrames(p) - 1 - main.texts.length, -1);
  solo.forEach((f, t) => assert.ok(f.says.includes(p.cents[said[t].best].label), f.says));
  assert.ok(frames[frames.length - 1].says.includes(String(main.texts.length)));
});

test("the last frame has every example and text as a dot, each text in its nearest centroid's colour", () => {
  const frames = scenes(p, T, THRESHOLD);
  const last = frames[frames.length - 1];
  assert.equal(last.dots.length, main.examples.length + main.texts.length);
  assert.equal(last.pins.length, p.cents.length);
  assert.deepEqual(last.pins.map((x) => x.hue), [0, 1, 2]);
  const cents = centroids(main.examples.map((e) => e.label), main.exampleVectors);
  main.examples.forEach((e, i) => assert.equal(last.dots.find((d) => d.id === `e${i}`)!.hue, NAMES.indexOf(e.label)));
  const said = verdicts(p, T, THRESHOLD);
  main.textVectors.forEach((v, i) => {
    const d = last.dots.find((x) => x.id === `t${i}`)!;
    const cos = cents.map((c) => dot(v, c.unit));
    const nearest = cos.indexOf(Math.max(...cos));
    if (main.leans[i] < 0) {
      // A text under the threshold is drawn as a text with no label: no colour, hollow.
      assert.equal(said[i].under, true);
      assert.equal(d.hue, -1);
      assert.equal(d.fill, 0);
    } else {
      assert.equal(d.hue, nearest, `text ${i}`);
      assert.equal(d.fill, 1);
    }
  });
});

test("dot ids are unique within each frame, and mixing each frame into the next gives no NaN", () => {
  for (const q of [p, planOf(synthetic(2, 2, 2, 3, false))]) {
    const frames = scenes(q, T, THRESHOLD);
    frames.forEach((f, i) => {
      for (const marks of [f.dots, f.pins, f.links]) assert.equal(new Set(marks.map((m) => m.id)).size, marks.length, `frame ${i}`);
      assert.ok(f.dots.every((d) => Math.abs(Math.hypot(...d.at) - 1) < 1e-9), `frame ${i} has a dot off the globe`);
    });
    for (let i = 0; i + 1 < frames.length; i++) {
      const stage = mix(arrived(frames[i]), frames[i + 1], 0.5);
      assert.deepEqual(numbers(stage).filter((x) => !Number.isFinite(x)), [], `frame ${i} to ${i + 1}`);
    }
  }
});

test("the plan says the globe is exact for three labels and not for five", () => {
  assert.equal(p.exact, true);
  assert.equal(planOf(synthetic(6, 5, 3, 4, false)).exact, false);
});

test("edge shapes give finite scenes: one label, one example per label, five labels", () => {
  const shapes: [string, Sample][] = [
    ["one label", synthetic(7, 1, 4, 3, false)],
    ["one example per label", synthetic(8, 3, 1, 3, true)],
    ["five labels", synthetic(9, 5, 3, 7, true)],
    ["one label, one example, one text", synthetic(10, 1, 1, 1, false)],
  ];
  for (const [what, s] of shapes) {
    const q = planOf(s);
    const frames = scenes(q, T, THRESHOLD);
    assert.equal(frames.length, expectedFrames(q), what);
    assertFinite(frames, what);
    for (const f of frames) assert.ok(f.says.trim().length > 0, what);
    for (let i = 0; i + 1 < frames.length; i++) assert.deepEqual(numbers(mix(arrived(frames[i]), frames[i + 1], 0.5)).filter((x) => !Number.isFinite(x)), [], what);
  }
});

test("repeated examples keep a unit average and an exact tie picks the first label", () => {
  const examples = ["sea", "sea", "rail"].map((label) => ({ label, text: "boats" }));
  const p = plan(examples, examples.map(() => [1, 0, 0]), ["boats"], [[1, 0, 0]]);
  assert.equal(verdicts(p, 0.1, 0)[0].best, 0);
  assert.ok(scenes(p, 0.1, 0).some((s) => s.says.includes("rounds to 1.000")));
});
