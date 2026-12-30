// What `run quantize` tells of one vector: every dimension's numbers,
// the frames and their sentences. The vector is made up, with one
// dimension of each kind.

import { test } from "node:test";
import assert from "node:assert/strict";
import { binaryRow, int8Row, vectorOf } from "./bookfixture.js";
import { rangesOf, stepOf } from "../src/viz/codes.js";
import { plain } from "../src/viz/sentence.js";
import { dimensionOf, dimensionReads, dimensions, f4, HEADINGS, PARTS, quantNote, quantRow, quantStory, readBack, tableSays, type QuantDoc } from "../src/viz/quantstory.js";

function docOf(text: string, values: number[], samples: number[][]): QuantDoc {
  const ranges = rangesOf(samples.map((s) => Float32Array.from(s)));
  const v = Float32Array.from(values);
  return { text, values: v, codes: int8Row(v, ranges), bits: binaryRow(v), ranges, samples: samples.map((s) => Float32Array.from(s)) };
}

/** Four numbers, four times. */
const four = (xs: number[]): number[] => [...xs, ...xs, ...xs, ...xs];

// Above, inside, below, and inside again but below zero.
const doc = docOf("a cat", four([0.5, 0.25, -0.75, -0.125]), [[-0.25, 0, -0.5, -0.5], [0.25, 0.5, 0.5, 0.5], [0, 0.375, 0, 0]].map(four));
const told = (d: QuantDoc): string[] => quantStory(d).map((f) => plain(f.says));

test("a dimension has its value, its range, its code, the value the code stands for, and its bit", () => {
  assert.equal(dimensions(doc).length, 16);
  const all = dimensions(doc).slice(0, 4);
  assert.deepEqual(all.map((d) => d.side), ["above", "inside", "below", "inside"]);
  assert.deepEqual(all.map((d) => d.code), [127, -1, -128, -33]);
  assert.deepEqual(all.map((d) => d.bit), [1, 1, 0, 0]);
  assert.deepEqual(all.map(quantRow), [
    ["1", "0.5000", "-0.2500", "0.2500", "127", "0.2500", "0.2500", "1"],
    ["2", "0.2500", "0.0000", "0.5000", "-1", "0.2500", "0.0000", "1"],
    ["3", "-0.7500", "-0.5000", "0.5000", "-128", "-0.4980", "0.2520", "0"],
    ["4", "-0.1250", "-0.5000", "0.5000", "-33", "-0.1255", "0.0005", "0"],
  ]);
  assert.equal(HEADINGS.length, quantRow(all[0]).length);
});

test("the step a value is drawn in is the step the server's code has, for every value of many vectors", () => {
  const vectors = Array.from({ length: 60 }, (_, i) => vectorOf(`line ${i * 37} with some words of its own ${i % 7}`));
  const ranges = rangesOf(vectors.slice(0, 25));
  let outside = 0;
  for (const values of vectors) {
    const one: QuantDoc = { text: "", values, codes: int8Row(values, ranges), bits: binaryRow(values), ranges, samples: vectors.slice(0, 25) };
    for (const d of dimensions(one)) {
      assert.equal(Math.min(255, Math.max(0, d.index)) - 128, d.code);
      if (d.side === "inside") assert.ok(d.off <= stepOf(d.low, d.high) * 0.501);
      else {
        outside++;
        assert.equal(d.code, d.side === "above" ? 127 : -128);
      }
    }
  }
  assert.ok(outside > 20, "some values were outside, so both cases were checked");
});

test("the frames follow the first value inside its range, then the one that is furthest outside, then the bits", () => {
  const frames = quantStory(doc);
  assert.deepEqual(frames.map((f) => f.part), [...PARTS]);
  assert.deepEqual(frames.map((f) => f.dim), [1, 1, 1, 1, 1, 2, 1]);
  assert.deepEqual(told(doc), [
    'This is the vector of “a cat”. It has 16 numbers, and in float32 each of them takes 4 bytes.',
    "Take dimension 2. In the 3 calibration sentences its lowest value is 0.0000 and its highest is 0.5000. That is its range.",
    "The range is divided into 255 steps, numbered from -128 up. 0.2500 is in step -1, and that number is its int8 code.",
    "Read back, -1 stands for the middle of its step, 0.2500. The error is 0.0000.",
    "Every dimension has a range of its own. Read back, the 16 codes give a vector whose cosine with the float32 vector is 0.9801.",
    "8 of the 16 values are outside their range. The worst is dimension 3: -0.7500 is below -0.5000, so it gets the lowest code, -128, and reads back as -0.4980.",
    "Binary gives each number one bit: 1 when it is above zero, and 0 when it isn't. The 16 bits take 2 bytes.",
  ]);
});

test("with one value outside, and with none, the figure says so", () => {
  const above = docOf("a cat", [0.5, 0.25], [[-0.25, 0], [0.25, 0.5]]);
  assert.equal(told(above)[5], "1 of the 2 values is outside its range, in dimension 1: 0.5000 is above 0.2500, so it gets the highest code, 127, and reads back as 0.2500.");
  assert.equal(tableSays(dimensions(above)), "Every dimension of the vector. The value marked ▲ or ▼ is outside its range.");
  const none = docOf("a cat", [0.125, 0.25], [[-0.25, 0], [0.25, 0.5]]);
  assert.deepEqual(quantStory(none).map((f) => f.part), PARTS.filter((p) => p !== "outside"));
  assert.equal(tableSays(dimensions(none)), "Every dimension of the vector. No value is outside its range.");
  assert.equal(tableSays(dimensions(doc)), "Every dimension of the vector. The 8 values marked ▲ or ▼ are outside their range.");
});

test("calibrated on one sentence, every range has one value, and the figure says what that does", () => {
  const one = docOf("a cat", [0.5, 0.25], [[-0.25, 0.25]]);
  assert.deepEqual(told(one).slice(1, 4), [
    "Take dimension 1. In the one calibration sentence its value is -0.2500, so its range has only that value.",
    "A range with one value has no steps, and 0.5000 gets the code -128.",
    "Read back, -128 stands for that one value, -0.2500. The error is 0.7500.",
  ]);
  assert.equal(told(one)[5], "1 of the 2 values is outside its range, in dimension 1: 0.5000 is above -0.2500, the one value of its range, and reads back as -0.2500.");
  assert.equal(plain(dimensionReads(dimensionOf(one, 0))), "Dimension 1: 0.5000, and its range has only -0.2500. Its code is -128, which reads back as -0.2500. Its bit is 1.");
});

test("when every value is outside its range, the figure follows the first dimension and says it is", () => {
  const all = docOf("a cat", [0.5, -0.25], [[0, 0], [0.25, 0.5]]);
  assert.deepEqual(told(all).slice(2, 4), [
    "The range is divided into 255 steps, numbered from -128 up. 0.5000 is above all of them, so its int8 code is 127.",
    "Read back, 127 stands for 0.2500. The error is 0.2500.",
  ]);
});

test("the reading line has everything about one dimension", () => {
  assert.deepEqual(dimensions(doc).slice(0, 4).map((d) => plain(dimensionReads(d))), [
    "Dimension 1: 0.5000 is above its range, -0.2500 to 0.2500. Its code is 127, which reads back as 0.2500. Its bit is 1.",
    "Dimension 2: 0.2500 is inside its range, 0.0000 to 0.5000. Its code is -1, which reads back as 0.2500. Its bit is 1.",
    "Dimension 3: -0.7500 is below its range, -0.5000 to 0.5000. Its code is -128, which reads back as -0.4980. Its bit is 0.",
    "Dimension 4: -0.1250 is inside its range, -0.5000 to 0.5000. Its code is -33, which reads back as -0.1255. Its bit is 0.",
  ]);
});

test("a number never reads as minus zero, and the values read back make a vector", () => {
  assert.deepEqual([f4(-0.00001), f4(0), f4(-0.5)], ["0.0000", "0.0000", "-0.5000"]);
  assert.deepEqual([...readBack(dimensions(doc))].slice(0, 4).map(f4), ["0.2500", "0.2500", "-0.4980", "-0.1255"]);
});

test("the line over the figure names the model, the book and how many sentences gave the ranges", () => {
  assert.equal(quantNote(doc, "small", "CPU", "A Book"), "One vector of 16 dimensions from small on CPU. The ranges for int8 come from 3 sentences of A Book.");
  assert.equal(quantNote(docOf("a", [1, 0], [[1, 1]]), "small", "", "A Book"), "One vector of 2 dimensions from small. The ranges for int8 come from one sentence of A Book.");
  assert.ok(quantNote(docOf("🐱", [0, 0], [[1, 1]]), "small", "", "A Book").endsWith(" of A Book. The model found nothing to read in the text, so its vector is all zeros."));
  // A long text is told by its start, on one line.
  const long = docOf(`https://example.org/${"a".repeat(200)}\nand more`, [1, 0], [[1, 1]]);
  assert.ok(told(long)[0].startsWith(`This is the vector of “https://example.org/${"a".repeat(51)}…”. `), told(long)[0]);
});
