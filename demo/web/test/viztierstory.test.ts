// The frames, the reading lines and the table of `run tiers`.

import assert from "node:assert/strict";
import { test } from "node:test";
import { plain } from "../src/viz/sentence.js";
import { cells, differs, groups, linesOf, reads, story, watchesOf, type Copy, type TierDoc } from "../src/viz/tierstory.js";

/** A vector at `degrees` from (1, 0). */
const at = (degrees: number): number[] => [Math.cos((degrees * Math.PI) / 180), Math.sin((degrees * Math.PI) / 180)];
const copy = (name: string, first: number, second: number, more: Partial<Copy> = {}): Copy => ({ name, on: "CPU", type: "float32", vectors: [at(first), at(second)], ...more });
const doc = (...copies: Copy[]): TierDoc => ({ texts: ["a silver watch", "a silver coin"], copies, same: true });

const pair = doc(copy("model", 0, 24.157), copy("model-fast", 0.4894, 24.6, { type: "int8" }));
const trio = doc(copy("cpu", 0, 7.008), copy("gpu", 0.000061, 7.008, { on: "GPU" }), copy("gpu-fast", 0.0999, 7.1, { on: "GPU", type: "float16" }));

test("two copies: each vector gets its watch in turn, then the second sentence, then both distances", () => {
  const frames = story(pair);
  assert.deepEqual(frames.map((f) => plain(f.says)), [
    "The first sentence goes to two copies of one model, and each answers with a vector.",
    "The first vector comes from model. Its direction is 12 o'clock.",
    "The vector from model-fast is 0.49° away from the first. Look at the small dial, where the hand turns 60 times as far.",
    "Now the second sentence. Its vector from model is 24.16° away from the first.",
    "The two copies are 0.49° apart. The two sentences are 24.16° apart, 49 times as far.",
  ]);
  assert.deepEqual(frames.map((f) => f.set), [0, 1, 2, 3, 3]);
  assert.deepEqual(frames.map((f) => f.on), [[0, 1], [0], [1], [2], [0, 1, 2]]);
});

test("three copies: a distance nobody can see is said to be one, and the end names the furthest", () => {
  const says = story(trio).map((f) => plain(f.says));
  assert.equal(says.length, 6);
  assert.equal(says[2], "The vector from gpu is 0.000061° away from the first, far too little to move a hand.");
  assert.equal(says[3], "The vector from gpu-fast is 0.10° away from the first. Look at the small dial, where the hand turns 60 times as far.");
  assert.equal(says[5], "No copy is more than 0.10° from the first. The two sentences are 7.01° apart, 70 times as far.");
});

test("the small dial is pointed out only while its hand has not gone round", () => {
  const says = (degrees: number): string => plain(story(doc(copy("a", 0, 24), copy("b", degrees, 24)))[2].says);
  assert.match(says(5.99), /^The vector from b is 5\.99° away from the first\. Look at the small dial/);
  assert.equal(says(6.01), "The vector from b is 6.01° away from the first.");
  assert.match(says(0.011), /0\.011° away from the first\. Look at the small dial/);
  assert.match(says(0.0099), /0\.0099° away from the first, far too little to move a hand\.$/);
});

test("a copy that gives the same numbers is said to, and so is a second sentence that does", () => {
  const same = doc(copy("a", 0, 24), copy("b", 0, 24));
  assert.equal(plain(story(same)[2].says), "b gives the same vector, number for number. Its watch stays at 12.");
  assert.equal(plain(story(same)[4].says), "The copies give the same vector. The two sentences are 24.00° apart.");
  const twice = doc(copy("a", 0, 0), copy("b", 0.5, 0.5));
  assert.equal(plain(story(twice)[3].says), "Now the second sentence. a gives it the same vector as the first.");
  assert.equal(plain(story(twice)[4].says), "The two copies are 0.50° apart. The two sentences give the same vector.");
  assert.equal(plain(story(doc(copy("a", 0, 0), copy("b", 0, 0)))[4].says), "The copies give the same vector. The two sentences give the same vector.");
  assert.equal(plain(story(doc(copy("a", 0, 0.2), copy("b", 0.5, 0.5)))[4].says), "The two copies are 0.50° apart. The two sentences are 0.20° apart, which is less.");
});

test("models that are not one bundle are not called copies of one", () => {
  assert.equal(plain(story({ ...pair, same: false })[0].says), "The first sentence goes to two models, and each answers with a vector.");
});

test("the table has every copy with each sentence", () => {
  assert.deepEqual(linesOf(pair).map(cells), [
    ["1.000000", "0°"],
    ["0.999964", "0.49°"],
    ["0.912428", "24.16°"],
    ["0.912759", "24.11°"],
  ]);
  assert.deepEqual(groups(pair).map(plain), ["The first sentence: each copy against model", "The second sentence against the first, both from the same copy"]);
  assert.deepEqual(watchesOf(trio).map(({ copy: c, second }) => [c, second]), [[0, false], [1, false], [2, false], [0, true]]);
});

test("the reading line says where a copy runs, and what the copies make of the two sentences", () => {
  assert.equal(plain(reads(pair, { copy: 0, second: false })), "model runs on the CPU and computes in float32. Its vector for the first sentence is 12 o'clock on every watch.");
  assert.equal(plain(reads(pair, { copy: 1, second: false })), "model-fast runs on the CPU and computes in int8. The cosine between its vector and the first one is 0.999964, and none of its 2 numbers is off by more than 0.0085.");
  assert.equal(plain(reads(pair, { copy: 0, second: true })), "The cosine of the two sentences is 0.912428 with model and 0.912759 with model-fast.");
  assert.equal(plain(reads(trio, { copy: 0, second: true })), "The cosine of the two sentences is 0.992529 with cpu, 0.992529 with gpu and 0.992546 with gpu-fast.");
  assert.equal(plain(reads(doc(copy("a", 0, 1), copy("b", 0, 1)), { copy: 1, second: false })), "b runs on the CPU and computes in float32. Its vector has the same 2 numbers as the first one.");
});

test("the words in which two sentences differ", () => {
  const cut = (a: string, b: string): [string, string] => {
    const [x, y] = differs(a, b);
    return [a.slice(x.start, x.end), b.slice(y.start, y.end)];
  };
  assert.deepEqual(cut("an enormous silver watch from his pocket.", "an enormous silver coin from his pocket."), ["watch", "coin"]);
  assert.deepEqual(cut("He left.", "He never left."), ["", "never"]);
  assert.deepEqual(cut("same", "same"), ["", ""]);
  assert.deepEqual(cut("one two", "three four five"), ["one two", "three four five"]);
  assert.deepEqual(cut("die alte Uhr", "die Uhr"), ["alte", ""]);
  assert.deepEqual(cut("tick tick", "tick tick tick"), ["", "tick"]);
  assert.deepEqual(cut("Er kam an.", "Er kam an!"), [".", "!"]);
});
