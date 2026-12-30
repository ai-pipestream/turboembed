// The geometry of the centroid figures' globe, with no page: eigenvectors,
// the directions a globe keeps, where a vector lands on it, the turns
// that face it to the reader, and the shortest path over its surface.

import { test } from "node:test";
import assert from "node:assert/strict";
import { cross, degrees, directions, dot3, eigen, facing, frame, place, qmul, qslerp, rotate, slerp, turn, type Quat, type Vec3 } from "../src/viz/sphere.js";

const near = (got: number, want: number, eps: number, what = "") => assert.ok(Math.abs(got - want) <= eps, `${what} ${got} is not ${want} within ${eps}`);
const nearVec = (got: number[], want: number[], eps: number, what = "") => {
  assert.equal(got.length, want.length);
  got.forEach((g, i) => near(g, want[i], eps, `${what}[${i}]`));
};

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

const dot = (a: number[], b: number[]) => a.reduce((s, x, i) => s + x * b[i], 0);
const norm = (a: number[]) => Math.sqrt(dot(a, a));
const unitN = (a: number[]) => a.map((x) => x / norm(a));
const randomVec = (rand: () => number, dim: number) => Array.from({ length: dim }, () => rand() * 2 - 1);
const randomUnit = (rand: () => number, dim: number) => unitN(randomVec(rand, dim));
const v3 = (a: number[]): Vec3 => [a[0], a[1], a[2]];

/** `count` orthonormal vectors of width `dim`, by Gram-Schmidt on random ones. */
function orthonormal(rand: () => number, count: number, dim: number): number[][] {
  const out: number[][] = [];
  while (out.length < count) {
    let v = randomVec(rand, dim);
    for (const o of out) {
      const along = dot(v, o);
      v = v.map((x, i) => x - along * o[i]);
    }
    if (norm(v) > 1e-6) out.push(unitN(v));
  }
  return out;
}

const assertOrthonormal = (vs: number[][], eps: number) => {
  vs.forEach((a, i) => vs.forEach((b, j) => near(dot(a, b), i === j ? 1 : 0, eps, `dot of ${i} and ${j}`)));
};

test("eigen of a symmetric matrix: largest first, orthonormal, A v = value v, and signs fixed", () => {
  const rand = mulberry32(11);
  for (const n of [1, 2, 3, 6]) {
    const m = Array.from({ length: n }, () => new Array<number>(n).fill(0));
    for (let i = 0; i < n; i++) for (let j = i; j < n; j++) m[i][j] = m[j][i] = rand() * 4 - 2;
    const { values, vectors } = eigen(m);
    assert.equal(values.length, n);
    for (let i = 1; i < n; i++) assert.ok(values[i - 1] >= values[i], `values out of order: ${values}`);
    assertOrthonormal(vectors, 1e-9);
    vectors.forEach((v, i) => {
      const av = m.map((row) => dot(row, v));
      nearVec(av, v.map((x) => values[i] * x), 1e-9, `A v${i}`);
      // The largest component, by size, is positive.
      const big = v.reduce((b, x, k) => (Math.abs(x) > Math.abs(v[b]) ? k : b), 0);
      assert.ok(v[big] > 0, `vector ${i} has its largest component negative`);
    });
    // The input is left alone, and the same input gives the same answer.
    assert.deepEqual(eigen(m.map((r) => r.slice())), { values, vectors });
  }
});

test("eigen of a diagonal matrix gives its entries and the unit axes", () => {
  const { values, vectors } = eigen([[1, 0, 0], [0, 3, 0], [0, 0, 2]]);
  assert.deepEqual(values, [3, 2, 1]);
  assert.deepEqual(vectors, [[0, 1, 0], [0, 0, 1], [1, 0, 0]]);
});

test("directions are orthonormal, keep the most of the rows, and are the same each time", () => {
  const rand = mulberry32(5);
  const rows = Array.from({ length: 30 }, () => randomUnit(rand, 16));
  const dirs = directions(rows, 3);
  assert.equal(dirs.length, 3);
  assertOrthonormal(dirs, 1e-9);
  assert.deepEqual(directions(rows, 3), dirs);
  // The first keeps at least as much of the rows as any other direction tried.
  const keeps = (d: number[]) => rows.reduce((s, r) => s + dot(r, d) ** 2, 0);
  for (let i = 0; i < 50; i++) assert.ok(keeps(dirs[0]) >= keeps(randomUnit(rand, 16)) - 1e-9);
  assert.deepEqual(directions([], 3), []);
  assert.deepEqual(directions(rows, 0), []);
});

test("rows in a 2-d plane of 16 dimensions give two directions that span that plane", () => {
  const rand = mulberry32(7);
  const [p, q] = orthonormal(rand, 2, 16);
  const rows = Array.from({ length: 20 }, () => {
    const [a, b] = [rand() * 2 - 1, rand() * 2 - 1];
    return p.map((x, i) => a * x + b * q[i]);
  });
  const dirs = directions(rows, 3);
  // A third direction would carry nothing, so it is left out.
  assert.equal(dirs.length, 2);
  assertOrthonormal(dirs, 1e-9);
  for (const d of dirs) near(dot(d, p) ** 2 + dot(d, q) ** 2, 1, 1e-9, "a direction outside the plane");
  for (const v of [p, q]) near(dot(v, dirs[0]) ** 2 + dot(v, dirs[1]) ** 2, 1, 1e-9, "a plane vector the directions miss");
});

test("with one to three anchors the frame is exact, and the nearest anchor is the nearest on the globe", () => {
  const rand = mulberry32(2026);
  const rows = Array.from({ length: 40 }, () => randomUnit(rand, 16));
  for (const count of [1, 2, 3]) {
    const anchors = Array.from({ length: count }, () => randomUnit(rand, 16));
    const { axes, exact } = frame(anchors, rows);
    assert.equal(exact, true, `${count} anchors`);
    assert.equal(axes.length, 3);
    assertOrthonormal(axes, 1e-9);
    const sites = anchors.map((a) => place(a, axes).at);
    let checked = 0;
    for (let n = 0; n < 300; n++) {
      const x = randomUnit(rand, 16);
      const cos = anchors.map((a) => dot(a, x));
      const sorted = cos.slice().sort((a, b) => b - a);
      if (count > 1 && sorted[0] - sorted[1] < 1e-9) continue;
      const at = place(x, axes).at;
      const onGlobe = sites.map((s) => dot3(s, at));
      assert.equal(onGlobe.indexOf(Math.max(...onGlobe)), cos.indexOf(sorted[0]), `vector ${n} with ${count} anchors`);
      checked++;
    }
    assert.ok(checked > 250);
  }
});

test("with four or more anchors the frame says it is not exact, and stays finite", () => {
  const rand = mulberry32(3);
  const rows = Array.from({ length: 20 }, () => randomUnit(rand, 16));
  for (const count of [4, 6]) {
    const { axes, exact } = frame(Array.from({ length: count }, () => randomUnit(rand, 16)), rows);
    assert.equal(exact, false);
    assert.equal(axes.length, 3);
    assert.ok(axes.flat().every(Number.isFinite));
    assertOrthonormal(axes, 1e-9);
  }
});

test("a placed vector lands at length 1 and keeps between 0 and 1 of itself, all of it in the axes' span", () => {
  const rand = mulberry32(9);
  const axes = orthonormal(rand, 3, 16);
  for (let n = 0; n < 100; n++) {
    const v = randomVec(rand, 16).map((x) => x * 3);
    const { at, kept } = place(v, axes);
    near(Math.hypot(...at), 1, 1e-12, "length of at");
    assert.ok(kept >= 0 && kept <= 1 + 1e-12, `kept ${kept}`);
    const [a, b, c] = [rand() * 2 - 1, rand() * 2 - 1, rand() * 2 - 1];
    const inside = axes[0].map((x, i) => a * x + b * axes[1][i] + c * axes[2][i]);
    const p = place(inside, axes);
    near(p.kept, 1, 1e-12, "kept of a vector in the span");
    nearVec(p.at, unitN([a, b, c]), 1e-12, "at of a vector in the span");
  }
  // A vector at right angles to every axis keeps nothing.
  const [o] = orthonormal(rand, 1, 16).map((v) => {
    let w = v;
    for (const ax of axes) w = w.map((x, i) => x - dot(v, ax) * ax[i]);
    return w;
  });
  near(place(o, axes).kept, 0, 1e-12, "kept of a vector outside the span");
  assert.equal(place(new Array<number>(16).fill(0), axes).kept, 0);
});

test("the identity turn leaves a vector alone, and a quarter turn about z takes x to y", () => {
  const id: Quat = [0, 0, 0, 1];
  assert.deepEqual(rotate(id, [0.3, -0.4, 0.5]), [0.3, -0.4, 0.5]);
  nearVec(rotate(turn([0, 0, 1], Math.PI / 2), [1, 0, 0]), [0, 1, 0], 1e-12);
  nearVec(rotate(turn([0, 0, 5], Math.PI / 2), [1, 0, 0]), [0, 1, 0], 1e-12, "an axis of any length");
});

test("rotate keeps lengths and dot products, and qmul(a, b) turns by b first, then a", () => {
  const rand = mulberry32(21);
  for (let n = 0; n < 50; n++) {
    const a = turn(v3(randomVec(rand, 3)), rand() * 6);
    const b = turn(v3(randomVec(rand, 3)), rand() * 6);
    const [u, w] = [v3(randomVec(rand, 3)), v3(randomVec(rand, 3))];
    const [ru, rw] = [rotate(a, u), rotate(a, w)];
    near(Math.hypot(...ru), Math.hypot(...u), 1e-12, "length");
    near(dot3(ru, rw), dot3(u, w), 1e-12, "dot product");
    nearVec(rotate(qmul(a, b), u), rotate(a, rotate(b, u)), 1e-12, "composition");
  }
});

test("facing brings face to the reader and up toward the top of the page", () => {
  const rand = mulberry32(33);
  const cases: [Vec3, Vec3][] = [[[0, 0, -1], [0, 1, 0]], [[1, 0, 0], [0, 0, 1]], [[0, -1, 0], [1, 0, 0]], [[0, 0, 1], [0, 1, 0]]];
  for (let n = 0; n < 60; n++) cases.push([v3(randomVec(rand, 3)), v3(randomVec(rand, 3))]);
  for (const [face, up] of cases) {
    const q = facing(face, up);
    near(Math.hypot(...q), 1, 1e-12, "a unit quaternion");
    const f = unitN(face);
    nearVec(rotate(q, v3(f)), [0, 0, 1], 1e-9, "face");
    // What of `up` is at right angles to `face` points straight up the page.
    const ru = rotate(q, up);
    const upright = norm(cross(v3(f), up));
    near(ru[0], 0, 1e-9, "up has no sideways part");
    near(ru[1], upright, 1e-9, "up is toward the top");
  }
  // An up along the face still gives a turn that faces it to the reader.
  for (const face of [[0, 1, 0], [0, 0, -2], [1, 1, 1]] as Vec3[]) {
    const q = facing(face, face);
    assert.ok(q.every(Number.isFinite));
    nearVec(rotate(q, v3(unitN(face))), [0, 0, 1], 1e-9, "face with up along it");
  }
});

test("qslerp hits both ends, stays a unit quaternion, and copes with equal and opposite inputs", () => {
  const rand = mulberry32(44);
  const v: Vec3 = [0.2, 0.5, -0.7];
  for (let n = 0; n < 30; n++) {
    const a = turn(v3(randomVec(rand, 3)), rand() * 6);
    const b = turn(v3(randomVec(rand, 3)), rand() * 6);
    nearVec(qslerp(a, b, 0), a, 1e-12, "start");
    // The end is b, or -b, which is the same turn.
    nearVec(rotate(qslerp(a, b, 1), v), rotate(b, v), 1e-9, "end");
    for (const t of [0.25, 0.5, 0.75]) near(Math.hypot(...qslerp(a, b, t)), 1, 1e-9, "unit between");
  }
  const a = turn([1, 2, 3], 1);
  for (const t of [0, 0.5, 1]) {
    nearVec(qslerp(a, a, t), a, 1e-12, "equal inputs");
    const opposite = qslerp(a, [-a[0], -a[1], -a[2], -a[3]], t);
    assert.ok(opposite.every(Number.isFinite));
    nearVec(rotate(opposite, v), rotate(a, v), 1e-9, "a and -a are one turn");
  }
});

test("slerp hits both ends, stays on the sphere at an even pace, and copes with equal and opposite points", () => {
  const rand = mulberry32(55);
  for (let n = 0; n < 30; n++) {
    const [a, b] = [v3(randomUnit(rand, 3)), v3(randomUnit(rand, 3))];
    nearVec(slerp(a, b, 0), a, 1e-12, "start");
    nearVec(slerp(a, b, 1), b, 1e-9, "end");
    for (const t of [0.25, 0.5, 0.75]) {
      const p = slerp(a, b, t);
      near(Math.hypot(...p), 1, 1e-9, "unit between");
      near(degrees(a, p), t * degrees(a, b), 1e-6, "even pace");
    }
  }
  const a: Vec3 = [0, 0, 1];
  for (const t of [0, 0.5, 1]) assert.deepEqual(slerp(a, a, t), a);
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    const p = slerp(a, [0, 0, -1], t);
    assert.ok(p.every(Number.isFinite));
    near(Math.hypot(...p), 1, 1e-12, "unit between opposite points");
    near(degrees(a, p), 180 * t, 1e-9, "even pace between opposite points");
  }
});

test("degrees is the angle between two directions, and no rounding past 1 makes it NaN", () => {
  near(degrees([1, 0, 0], [0, 1, 0]), 90, 1e-12);
  near(degrees([1, 0, 0], [-1, 0, 0]), 180, 1e-12);
  assert.equal(degrees([1, 0, 0], [1 + 1e-15, 0, 0]), 0);
  assert.equal(degrees([-1, 0, 0], [1 + 1e-15, 0, 0]), 180);
});
