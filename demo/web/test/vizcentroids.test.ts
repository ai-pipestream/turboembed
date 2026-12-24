import { test } from "node:test";
import assert from "node:assert/strict";
import { centroids, classify, dot, labelled, length, mean, softmax, unit } from "../src/viz/centroids.js";

const near = (got: number, want: number, eps = 1e-12) => assert.ok(Math.abs(got - want) < eps, `${got} is not ${want}`);
const nearAll = (got: number[], want: number[], eps = 1e-12) => {
  assert.equal(got.length, want.length);
  got.forEach((g, i) => near(g, want[i], eps));
};

test("a labelled line splits at its first colon and trims both parts", () => {
  assert.deepEqual(labelled("sea: The steamer left Suez."), { label: "sea", text: "The steamer left Suez." });
  assert.deepEqual(labelled("  rail :  Fogg boards at Bombay  "), { label: "rail", text: "Fogg boards at Bombay" });
  // The sentence may hold a colon of its own.
  assert.deepEqual(labelled("time: Fogg left at 8:45."), { label: "time", text: "Fogg left at 8:45." });
});

test("a labelled line without a colon, a label or a sentence is refused, quoting the line", () => {
  assert.throws(() => labelled("The steamer left Suez."), /"The steamer left Suez\." has no colon/);
  assert.throws(() => labelled(" : The steamer left Suez."), /has no label/);
  assert.throws(() => labelled("sea:   "), /"sea:   " has no sentence/);
});

test("dot and length are the plain sums", () => {
  assert.equal(dot([1, 2, 3], [4, 5, 6]), 32);
  assert.equal(length([3, 4]), 5);
  assert.equal(length([0, 0]), 0);
});

test("the mean is taken position by position", () => {
  assert.deepEqual(mean([[1, 3, 5], [3, 5, 7]]), [2, 4, 6]);
  assert.deepEqual(mean([[1, 0], [0, 1], [2, 2]]), [1, 1]);
});

test("the mean of nothing, or of vectors of different lengths, is refused", () => {
  assert.throws(() => mean([]), /no vectors/);
  assert.throws(() => mean([[1, 2], [1, 2, 3]]), /different lengths: 2 and 3/);
});

test("a vector scaled to length 1 keeps its direction", () => {
  assert.deepEqual(unit([3, 4]), [0.6, 0.8]);
  near(length(unit([1, 2, 3, 4])), 1);
});

test("a vector of length 0 or of no finite length cannot be scaled", () => {
  assert.throws(() => unit([0, 0, 0]), /length 0/);
  assert.throws(() => unit([1, Infinity]), /length Infinity/);
  assert.throws(() => unit([1, NaN]), /length NaN/);
});

test("centroids come one per label in the order each label first appears", () => {
  const cs = centroids(["rail", "sea", "rail", "sea", "air"], [[1, 0], [0, 1], [3, 0], [0, 2], [1, 1]]);
  assert.deepEqual(cs.map((c) => c.label), ["rail", "sea", "air"]);
  assert.deepEqual(cs.map((c) => c.members), [[0, 2], [1, 3], [4]]);
  assert.deepEqual(cs[0].mean, [2, 0]);
  assert.equal(cs[0].length, 2);
  assert.deepEqual(cs[0].unit, [1, 0]);
  assert.deepEqual(cs[1].mean, [0, 1.5]);
});

test("a centroid's length is the average cosine of its unit members to the scaled centroid", () => {
  // Two unit vectors 90 degrees apart: the mean is (0.5, 0.5), of length
  // sqrt(0.5), and each member is at cosine sqrt(0.5) to the scaled mean.
  const members = [[1, 0, 0], [0, 1, 0]];
  const [c] = centroids(["x", "x"], members);
  near(c.length, Math.SQRT1_2);
  const avg = (dot(members[0], c.unit) + dot(members[1], c.unit)) / 2;
  near(c.length, avg);
  // Three unit vectors that agree more make a longer mean.
  const close = [unit([1, 0.1, 0]), unit([1, 0, 0.1]), unit([1, -0.1, 0])];
  const [d] = centroids(["y", "y", "y"], close);
  near(d.length, close.reduce((s, v) => s + dot(v, d.unit), 0) / 3);
  assert.ok(d.length > c.length && d.length < 1);
});

test("centroids refuse lists of different lengths and an empty list", () => {
  assert.throws(() => centroids(["a"], [[1], [2]]), /1 labels for 2 vectors/);
  assert.throws(() => centroids([], []), /no labelled vectors/);
});

test("softmax probabilities are positive and sum to 1", () => {
  const s = softmax([0.2, -0.4, 0.9, 0.1], 0.5);
  assert.ok(s.every((x) => x > 0));
  near(s.reduce((a, b) => a + b, 0), 1);
  assert.deepEqual(softmax([0.5, 0.5], 1), [0.5, 0.5]);
});

test("softmax gives the lesson's published numbers at temperature 1 and 0.1", () => {
  // The lesson prints cosines and probabilities to three decimals, and its
  // probabilities come from the unrounded cosines, so from the rounded ones each
  // lands within a thousandth (0.1103 here for the printed 0.111).
  const cosines = [0.319, 0.126, 0.142];
  nearAll(softmax(cosines, 1), [0.376, 0.31, 0.315], 1e-3);
  nearAll(softmax(cosines, 0.1), [0.76, 0.111, 0.129], 1e-3);
});

test("a tiny temperature gives all to the winner and never NaN", () => {
  assert.deepEqual(softmax([0.3, 0.31, 0.2], 1e-300), [0, 1, 0]);
  assert.deepEqual(softmax([0.3, 0.31, 0.2], Number.MIN_VALUE), [0, 1, 0]);
});

test("softmax refuses a temperature that is not finite and positive, and an empty list", () => {
  for (const t of [0, -1, Infinity, NaN]) assert.throws(() => softmax([0.1, 0.2], t), /temperature must be a finite number above 0/);
  assert.throws(() => softmax([], 1), /no cosines/);
});

test("classify picks the largest cosine and gives its probabilities", () => {
  const cs = centroids(["east", "north", "west"], [[1, 0], [0, 1], [-1, 0]]);
  const v = classify(unit([3, 4]), cs, 1, 0.5);
  nearAll(v.cosines, [0.6, 0.8, -0.6]);
  assert.equal(v.best, 1);
  nearAll(v.probabilities, softmax([0.6, 0.8, -0.6], 1));
  assert.equal(v.under, false);
});

test("classify takes the first of equal cosines", () => {
  const cs = centroids(["east", "north"], [[1, 0], [0, 1]]);
  assert.equal(classify(unit([1, 1]), cs, 0.1, 0).best, 0);
});

test("classify says when the best cosine is under the floor", () => {
  const cs = centroids(["east", "north"], [[1, 0, 0], [0, 1, 0]]);
  const v = classify(unit([1, 1, 4]), cs, 0.1, 0.3);
  assert.equal(v.under, true);
  assert.equal(classify([1, 0, 0], cs, 0.1, 1).under, false);
});
