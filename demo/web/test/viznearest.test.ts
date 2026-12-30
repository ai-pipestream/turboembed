// The sums of the `run nearest` figure, with no page: the ranking, each
// text's place on the globe of its query, and where the globe is seen from.

import { test } from "node:test";
import assert from "node:assert/strict";
import { CLEAR, POLE, angle, camera, placement, rank, unitOrZero } from "../src/viz/nearest.js";
import type { Vec3 } from "../src/viz/sphere.js";

const near = (got: number, want: number, eps: number, what = "") => assert.ok(Math.abs(got - want) <= eps, `${what} ${got} is not ${want} within ${eps}`);
const dot3 = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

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
const random = (rand: () => number, width = 16): number[] => unitOrZero(Array.from({ length: width }, () => rand() * 2 - 1));

test("unitOrZero scales to length 1 and keeps a vector of zeros as zeros", () => {
  const v = unitOrZero([3, 4]);
  near(v[0], 0.6, 1e-15);
  near(v[1], 0.8, 1e-15);
  assert.deepEqual(unitOrZero([0, 0, 0]), [0, 0, 0]);
});

test("the angle of a cosine is in degrees, with the cosine held to [-1, 1]", () => {
  near(angle(1), 0, 1e-12);
  near(angle(0), 90, 1e-12);
  near(angle(-1), 180, 1e-12);
  near(angle(0.5), 60, 1e-12);
  assert.equal(angle(1 + 1e-12), 0);
  assert.equal(angle(-1 - 1e-12), 180);
});

test("rank orders the texts by cosine, highest first, ties to the earlier text", () => {
  const q = [1, 0, 0];
  const texts = [[0, 1, 0], [0.6, 0.8, 0], [1, 0, 0], [0.6, 0, 0.8], [-1, 0, 0]];
  const r = rank(q, texts);
  assert.deepEqual(r.cosines, [0, 0.6, 1, 0.6, -1]);
  assert.deepEqual(r.order, [2, 1, 3, 0, 4]);
  assert.deepEqual(r.ranks, [4, 2, 1, 3, 5]);
  near(r.degrees[0], 90, 1e-12);
  near(r.degrees[1], 53.13010235415598, 1e-9);
  near(r.degrees[4], 180, 1e-12);
  // A text equal to the query is 0 degrees and rank 1.
  const rand = mulberry32(3);
  const query = random(rand);
  const same = rank(query, [random(rand), query.slice(), random(rand)]);
  assert.equal(same.ranks[1], 1);
  near(same.degrees[1], 0, 1e-6);
  // A vector of zeros has cosine 0 to everything.
  assert.deepEqual(rank(query, [[...query].map(() => 0)]).cosines, [0]);
});

test("every text stands on the globe at its true angle from the top", () => {
  const rand = mulberry32(11);
  for (let round = 0; round < 20; round++) {
    const query = random(rand);
    const texts = Array.from({ length: 2 + (round % 9) }, () => random(rand));
    const r = rank(query, texts);
    const { at, longitude } = placement(query, texts, r);
    at.forEach((p, i) => {
      near(Math.hypot(...p), 1, 1e-12, `length of ${i}`);
      near(dot3(p, POLE), r.cosines[i], 1e-9, `cosine of ${i}`);
      assert.ok(Number.isFinite(longitude[i]));
      // Below the widest circle means a cosine below 0.
      if (r.cosines[i] < 0) assert.ok(p[1] < 0, `text ${i} with cosine ${r.cosines[i]} is below the 0 circle`);
    });
    // The nearest text is on the front half: within 90 degrees of longitude 0, where the camera leans.
    assert.ok(Math.abs(longitude[r.order[0]]) <= Math.PI / 2 + 1e-12, `the nearest at longitude ${longitude[r.order[0]]}`);
    // The next has a part along the second direction that is not below 0.
    if (texts.length > 1) assert.ok(longitude[r.order[1]] >= -1e-12, `the next at longitude ${longitude[r.order[1]]}`);
    // The same texts always stand in the same places.
    assert.deepEqual(placement(query.slice(), texts.map((t) => t.slice())), { at, longitude });
  }
});

test("a text equal to the query sits on the top, and a lone text at longitude 0", () => {
  const rand = mulberry32(5);
  const query = random(rand);
  const { at, longitude } = placement(query, [random(rand), query.slice(), random(rand)]);
  near(dot3(at[1], POLE), 1, 1e-9);
  assert.equal(longitude[1], 0);
  const lone = placement(query, [random(rand)]);
  near(lone.longitude[0], 0, 1e-12);
  // Only texts equal to the query: nothing is left off it, and every longitude is 0.
  assert.deepEqual(placement(query, [query.slice(), query.slice()]).longitude, [0, 0]);
});

test("the camera keeps the top up, leans toward the nearest, and keeps dots clear of the edge where it can", () => {
  const rand = mulberry32(21);
  const query = random(rand);
  const texts = Array.from({ length: 7 }, () => random(rand));
  const r = rank(query, texts);
  const { at, longitude } = placement(query, texts, r);
  const cam = camera(at, longitude[r.order[0]]);
  assert.deepEqual(cam.up, POLE);
  assert.ok(cam.lean >= 22 && cam.lean <= 58);
  near(Math.hypot(...cam.face), 1, 1e-12);
  // The top is in the upper part of the ball, the nearest in front of it.
  near(dot3(cam.face, POLE), Math.cos((cam.lean * Math.PI) / 180), 1e-12);
  assert.ok(dot3(cam.face, at[r.order[0]]) > 0);
  const seen = (face: Vec3) => at.filter((p) => dot3(p, face) >= CLEAR).length;
  for (let lean = 22; lean <= 58; lean++) {
    const s = Math.sin((lean * Math.PI) / 180);
    const l = longitude[r.order[0]];
    assert.ok(seen(cam.face) >= seen([s * Math.cos(l), Math.cos((lean * Math.PI) / 180), s * Math.sin(l)]), `lean ${lean} shows more dots`);
  }
  // With nothing to choose between, it leans 40 degrees.
  assert.equal(camera([], 0).lean, 40);
});
