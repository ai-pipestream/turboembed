// The frames, the counts and the scale of `run trips`.

import assert from "node:assert/strict";
import { test } from "node:test";
import { plain } from "../src/viz/sentence.js";
import { axisOf, cells, chance, clocked, measured, median, piled, RACE_MS, reads, story, tripOf, versus, type Runner, type TripDoc } from "../src/viz/tripstory.js";

const copy = (name: string, ms: number[], more: Partial<Runner> = {}): Runner => ({ name, on: "CPU", type: "float32", ms, ...more });
const near = (a: number, b: number, by = 1e-9): void => assert.ok(Math.abs(a - b) <= by, `${a} is not ${b}`);

/** Twenty rounds in which `b` is back first in 11. */
const even: TripDoc = {
  copies: [copy("a", Array.from({ length: 20 }, (_, i) => 1.5 + (i % 5) / 10)), copy("b", Array.from({ length: 20 }, (_, i) => 1.5 + (i % 5) / 10 + (i < 11 ? -0.1 : 0.1)), { type: "int8" })],
};
const gpu: TripDoc = {
  copies: [copy("cpu", Array.from({ length: 20 }, (_, i) => 30 + i)), copy("gpu", Array.from({ length: 20 }, (_, i) => 4 + i / 10), { on: "GPU" }), copy("gpu-fast", Array.from({ length: 20 }, (_, i) => (i === 3 ? 90 : 3)), { on: "GPU", type: "float16" })],
};

test("the median is the middle one, or halfway between the middle two", () => {
  assert.equal(median([5, 1, 3]), 3);
  assert.equal(median([4, 1, 3, 2]), 2.5);
});

test("the chance of a coin being as one-sided", () => {
  near(chance(20, 10), 1);
  near(chance(20, 0), 2 / 2 ** 20);
  near(chance(20, 5), 0.0413894653, 1e-9);
  near(chance(20, 15), 0.0413894653, 1e-9);
  near(chance(20, 14), 0.1153182983, 1e-9);
  near(chance(3, 1), 1);
});

test("a copy is told apart from the first at 15 of 20 rounds and not at 14", () => {
  const won = (k: number): TripDoc => ({ copies: [copy("a", new Array<number>(20).fill(2)), copy("b", Array.from({ length: 20 }, (_, i) => (i < k ? 1 : 3)))] });
  assert.deepEqual([14, 15, 6, 5].map((k) => versus(won(k), 1).sure), [false, true, false, true]);
  assert.deepEqual(versus({ copies: [copy("a", [1, 2, 3]), copy("b", [1, 1, 4])] }, 1), { before: 1, after: 1, same: 1, sure: false });
});

test("two copies that take turns at being first", () => {
  const says = story(even).map((f) => plain(f.says));
  assert.deepEqual(says, [
    "A train is one call: it takes the sentence to the server and brings the vector back.",
    "Round 1, slowed down about 1,700 times: a is back after 1.5 ms and b after 1.4 ms.",
    "Then 19 more rounds. Each round trip is a dot, and the further right it is, the longer the trip took.",
    "The bar marks the median. Sort the times and take the middle one, or average the middle pair.",
    "b was back before a in 11 of 20 rounds, the filled squares. A tossed coin can do that too, so these round trips don't tell the two copies apart.",
  ]);
  assert.deepEqual(story(even).map((f) => f.stage), ["start", "race", "rest", "median", "versus"]);
});

test("a frame for each copy after the first, and one that is always first", () => {
  const frames = story(gpu);
  assert.deepEqual(frames.map((f) => f.copy), [undefined, undefined, undefined, undefined, 1, 2]);
  assert.equal(plain(frames[4].says), "gpu was back before cpu in all 20 rounds. A tossed coin hardly ever does that.");
  assert.equal(plain(frames[5].says), "gpu-fast was back before cpu in 19 of 20 rounds, the filled squares. A tossed coin hardly ever does that.");
});

test("a copy that is always behind, and rounds in which the clock saw no difference", () => {
  const says = (a: number[], b: number[]): string => plain(story({ copies: [copy("a", a), copy("b", b)] }).at(-1)!.says);
  assert.equal(says(new Array<number>(10).fill(1), new Array<number>(10).fill(2)), "b was back after a in all 10 rounds. A tossed coin hardly ever does that.");
  assert.equal(says(new Array<number>(10).fill(1), [...new Array<number>(9).fill(2), 0.5]), "b was back after a in 9 of 10 rounds, the empty squares. A tossed coin hardly ever does that.");
  assert.equal(says([1, 1, 1], [1, 2, 0.5]), "b was back before a in 1 of 3 rounds, the filled squares, and in one they took the same time. The sign test counts 2 rounds. A tossed coin can do that too, so these round trips don't tell the two copies apart.");
  assert.equal(says([1, 1], [2, 2]), "b was back before a in 0 of 2 rounds. A tossed coin can do that too, so these round trips don't tell the two copies apart.");
  assert.equal(says([1, 1], [1, 1]), "b and a took the same time in all 2 rounds, as far as this browser's clock can tell. No round had a winner.");
});

test("a single round has no frame for the rest", () => {
  assert.deepEqual(story({ copies: [copy("a", [1]), copy("b", [2])] }).map((f) => f.stage), ["start", "race", "median", "versus"]);
});

test("a first round slower than its picture is not called slow motion", () => {
  assert.equal(plain(story({ copies: [copy("a", [RACE_MS + 1]), copy("b", [2])] })[1].says), `Round 1: a is back after ${RACE_MS + 1} ms and b after 2.0 ms.`);
});

test("the scale starts at 0, has whole steps, and does not stretch for one late train", () => {
  assert.deepEqual(axisOf(even), { end: 2, ticks: [0, 0.5, 1, 1.5, 2] });
  assert.deepEqual(axisOf(gpu), { end: 100, ticks: [0, 20, 40, 60, 80, 100] });
  const late = { copies: [copy("a", [1.4, 1.5, 1.6, 40]), copy("b", [1.3, 1.4, 1.5, 1.6])] };
  assert.deepEqual(axisOf(late), { end: 4, ticks: [0, 1, 2, 3, 4] });
  assert.deepEqual(axisOf({ copies: [copy("a", [0]), copy("b", [0])] }), { end: 1, ticks: [0, 1] });
});

test("dots that would lie on each other are piled up around the middle of their row, the first in it", () => {
  assert.deepEqual(piled([1, 3, 5]), [0, 0, 0]);
  assert.deepEqual(piled([5, 1, 5.5, 1]), [0, 0, 1, 1]);
  const same = piled([2, 2, 2]);
  assert.equal(new Set(same).size, 3);
  const at = Array.from({ length: 20 }, (_, i) => 5 + ((i * 7) % 20) / 6);
  const up = piled(at);
  for (let i = 0; i < 20; i++) for (let k = 0; k < i; k++) assert.ok(Math.hypot(at[i] - at[k], up[i] - up[k]) >= 0.97, `${i} on ${k}`);
});

test("the reading line and the table", () => {
  assert.equal(plain(reads(gpu, { copy: 2 })), "gpu-fast runs on the GPU and computes in float16. Its round trips took from 3.0 ms to 90 ms, and the longest was in round 4.");
  assert.equal(plain(reads(gpu, { round: 3 })), "Round 4: gpu took 4.3 ms, cpu took 33 ms and gpu-fast took 90 ms.");
  assert.deepEqual(gpu.copies.map((_, i) => cells(gpu, i)), [["40 ms", "30 ms", "49 ms", ""], ["5.0 ms", "4.0 ms", "5.9 ms", "20 of 20"], ["3.0 ms", "3.0 ms", "90 ms", "19 of 20"]]);
});

test("two trips of one length on the clock are a tie, whatever rest their binary digits leave", () => {
  // Readings of a clock that counts in tenths of a millisecond, and what is left when one is taken from the other.
  const [a, b] = [1.5999999940395355, 1.6000000089406967];
  assert.notEqual(a, b);
  assert.deepEqual([a, b, 0.1 + 0.2, 0, 24.299999997019768].map(clocked), [1.6, 1.6, 0.3, 0, 24.3]);
  assert.deepEqual(versus({ copies: [copy("a", [a, b, 2].map(clocked)), copy("b", [b, a, 1].map(clocked))] }, 1), { before: 1, after: 0, same: 2, sure: false });
});

test("a trip shorter than a step of the clock took less than the shortest time above 0", () => {
  const whole: TripDoc = { copies: [copy("a", [1, 0, 2]), copy("b", [0, 0, 3])] };
  assert.deepEqual([0, 1, 3].map((ms) => measured(whole, ms)), ["under 1.0 ms", "1.0 ms", "3.0 ms"]);
  assert.equal(plain(story(whole)[1].says), "Round 1, slowed down about 2,600 times: a is back after 1.0 ms and b after under 1.0 ms.");
  assert.equal(plain(reads(whole, { copy: 1 })), "b runs on the CPU and computes in float32. Its round trips took from under 1.0 ms to 3.0 ms, and the longest was in round 3.");
  assert.equal(plain(reads(whole, { round: 1 })), "Round 2: a took under 1.0 ms and b took under 1.0 ms.");
  assert.deepEqual(cells(whole, 1), ["under 1.0 ms", "under 1.0 ms", "3.0 ms", "1 of 3"]);
  assert.equal(measured({ copies: [copy("a", [0]), copy("b", [0])] }, 0), "0 ms");
});

test("a round trip has hundredths of a millisecond below one, and tenths below ten", () => {
  assert.deepEqual([0.84, 9.94, 10.4, 61.7].map(tripOf), ["0.84 ms", "9.9 ms", "10 ms", "62 ms"]);
});
