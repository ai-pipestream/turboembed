// What `run recall` tells of a search by float32, int8 and binary
// vectors: which sentences each finds, the counts, and every sentence of
// the figure. The scores are made up, so each number can be checked by
// eye; the last test holds the scores themselves to a slow count.

import { test } from "node:test";
import assert from "node:assert/strict";
import { binaryRow, int8Row, vectorOf } from "./bookfixture.js";
import { nearestFirst, placesIn, rangesOf, valueOf } from "../src/viz/codes.js";
import { plain } from "../src/viz/sentence.js";
import { board, colouredAt, found, hitsAt, nearestRows, note, oneLine, orderAt, readsAt, recallRows, saysAt, saysLater, searchesOf, sizes, squareBytes, squaresOf, start, STEPS, topOf, type RecallDoc, type Search, type Step } from "../src/viz/recallstory.js";

/** A search by three lists of scores. */
function search(query: string, float32: number[], int8: number[], binary: number[]): Search {
  const scores = { float32: Float64Array.from(float32), int8: Float64Array.from(int8), binary: Uint16Array.from(binary) };
  const order = { float32: nearestFirst(scores.float32), int8: nearestFirst(scores.int8), binary: nearestFirst(scores.binary, true) };
  return { query, scores, order, place: { float32: placesIn(order.float32), int8: placesIn(order.int8), binary: placesIn(order.binary) } };
}

// Twelve sentences, nearer the earlier they are. int8 has sentences 9 and
// 10 the other way round. The bits have 10 and 11 far too near, and no
// number of bits that differ is also the sentence's place.
const falling = Array.from({ length: 12 }, (_, i) => 0.9 - i * 0.05);
const cats = search("cats", falling, falling.map((s, i) => (i === 9 ? falling[10] : i === 10 ? falling[9] : s)), [4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 10, 9]);
const exact = search("dogs", falling, falling, Array.from({ length: 12 }, (_, i) => i));
const doc: RecallDoc = { title: "A Book", sentences: Array.from({ length: 12 }, (_, i) => `Sentence ${i} of the book.`), dim: 16, calibrated: 5, searches: [cats, exact] };
const says = (s: Search, step: Step, candidates: number, of = doc): string => plain(saysAt(of, s, step, candidates));

test("each search is measured against the ten nearest by float32", () => {
  assert.equal(topOf(doc), 10);
  assert.deepEqual(STEPS.map((step) => found(doc, cats, step, 11)), [10, 9, 8, 9, 9]);
  assert.deepEqual(STEPS.map((step) => found(doc, cats, step, 12)), [10, 9, 8, 10, 10]);
  assert.deepEqual(orderAt(cats, "binary", 11), [0, 1, 2, 3, 4, 11, 10, 5, 6, 7, 8, 9]);
  assert.deepEqual(orderAt(cats, "rescored", 11), [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11], "the candidates, sorted by their cosine");
  const short = { ...doc, sentences: doc.sentences.slice(0, 3), searches: [search("cats", [0.1, 0.3, 0.2], [0, 1, 0], [3, 1, 2])] };
  assert.equal(topOf(short), 3, "a text with fewer sentences has them all found");
  assert.deepEqual(STEPS.map((step) => found(short, short.searches[0], step, 40)), [3, 3, 3, 3, 3]);
});

test("every frame says what its search reads and how many it finds", () => {
  assert.deepEqual(STEPS.map((step) => says(cats, step, 11)), [
    "The float32 vectors of 12 sentences take 768 bytes. The list has the 10 nearest to the query.",
    "As int8, each number takes one byte instead of four. The search finds 9 of the 10.",
    "As binary, each number takes one bit. Only the grin is left, and the search finds 8 of the 10.",
    "The search now takes 11 candidates instead of 10. 9 of the 10 are among them.",
    "Rescoring compares the 11 candidates again by their float32 vectors, and finds 9 of the 10.",
  ]);
  assert.deepEqual(STEPS.slice(1).map((step) => says(exact, step, 12)), [
    "As int8, each number takes one byte instead of four. The search still finds the same 10 sentences.",
    "As binary, each number takes one bit. Only the grin is left, and the search still finds the same 10 sentences.",
    "The search now takes 12 candidates instead of 10. All 10 are among them.",
    "Rescoring compares the 12 candidates again by their float32 vectors, and finds the same 10 sentences.",
  ]);
  assert.deepEqual(saysLater(doc, 100).map(plain), ["Rescoring compares the 100 candidates again by their float32 vectors, and finds the same 10 sentences."]);
  // The slider at its lowest: as many candidates as the search answers with.
  assert.equal(says(cats, "candidates", 10), "The search takes only the 10 candidates it answers with. 8 of the 10 are among them.");
});

test("a text of one or two sentences is told in the same frames", () => {
  const short = (n: number): string[] => {
    const scores = Array.from({ length: n }, (_, i) => 0.5 - i / 10);
    const few: RecallDoc = { ...doc, sentences: doc.sentences.slice(0, n), calibrated: n, searches: [search("cats", scores, scores, scores.map((_, i) => i))] };
    return STEPS.map((step) => plain(saysAt(few, few.searches[0], step, n)));
  };
  assert.deepEqual(short(2), [
    "The float32 vectors of 2 sentences take 128 bytes. The list has the 2 nearest to the query.",
    "As int8, each number takes one byte instead of four. The search still finds the same 2 sentences.",
    "As binary, each number takes one bit. Only the grin is left, and the search still finds the same 2 sentences.",
    "The search takes only the 2 candidates it answers with. Both are among them.",
    "Rescoring compares the 2 candidates again by their float32 vectors, and finds the same 2 sentences.",
  ]);
  assert.deepEqual(short(1), [
    "The float32 vector of 1 sentence takes 64 bytes. The list has nothing but that sentence.",
    "As int8, each number takes one byte instead of four. The search still finds the same sentence.",
    "As binary, each number takes one bit. Only the grin is left, and the search still finds the same sentence.",
    "The search takes only the candidate it answers with. It is the right one.",
    "Rescoring compares the 1 candidate again by its float32 vector, and finds the same sentence.",
  ]);
});

test("the list has a frame's ten, each with its place by float32 and the score the search gave it", () => {
  const rows = (step: Step) => hitsAt(doc, cats, step, 11).map((h) => [h.sentence, h.place, h.wanted, h.score]);
  assert.deepEqual(rows("float32").slice(0, 2), [[0, 1, true, "0.900"], [1, 2, true, "0.850"]]);
  assert.deepEqual(rows("int8").at(-1), [10, 11, false, "0.450"]);
  assert.deepEqual(rows("binary").slice(4, 7), [[4, 5, true, "8"], [11, 12, false, "9"], [10, 11, false, "10"]]);
  // The candidates' frame has the ten that are wanted, and where the bits put them.
  assert.deepEqual(rows("candidates").map((r) => r[0]), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
  assert.deepEqual(rows("candidates").map((r) => r[3]), ["1", "2", "3", "4", "5", "8", "9", "10", "11", "12"]);
  assert.deepEqual(rows("rescored").at(-1), [10, 11, false, "0.400"]);
  // Of the ten, the one that the bits put in place 12 is no candidate when there are 11. The other frames list what their search takes.
  const out = (step: Step, candidates: number) => hitsAt(doc, cats, step, candidates).flatMap((h) => (h.taken ? [] : [h.sentence]));
  assert.deepEqual(STEPS.map((step) => out(step, 11)), [[], [], [], [9], []]);
  assert.deepEqual(out("candidates", 10), [8, 9]);
  assert.deepEqual(out("candidates", 12), []);
});

test("the board has what each search reads and finds, and rescoring reads the candidates' float32 vectors as well", () => {
  assert.deepEqual(board(doc, cats, 11).map((r) => [r.name, r.bytes, r.found]), [
    ["float32", "768", "finds 10 of 10"],
    ["int8", "192", "finds 9 of 10"],
    ["binary", "24", "finds 8 of 10"],
    ["rescored", "+ 704", "finds 9 of 10"],
  ]);
  assert.equal(board(doc, cats, 40)[3].bytes, "+ 768", "no more than there are sentences");
});

test("recall is the share of the ten that is found, for each query and on average", () => {
  assert.deepEqual(recallRows(doc, 11), { rows: [["cats", "0.90", "0.80", "0.90"], ["dogs", "1.00", "1.00", "1.00"]], average: ["average", "0.95", "0.90", "0.95"] });
  assert.equal(recallRows({ ...doc, searches: [cats] }, 11).average, null, "one query has no average");
  // 39 of 40 is half way between two numbers of two decimals: it is rounded up, here and in the Rust program.
  assert.deepEqual(recallRows({ ...doc, searches: [cats, exact, exact, exact] }, 11).average, ["average", "0.98", "0.95", "0.98"]);
});

test("the table of the nearest sentences has their places by the smaller vectors", () => {
  const rows = nearestRows(doc, cats);
  assert.equal(rows.length, 10);
  assert.deepEqual(rows[0], ["1", "Sentence 0 of the book.", "0.900", "1", "4", "1"]);
  assert.deepEqual(rows[9], ["10", "Sentence 9 of the book.", "0.450", "11", "15", "12"]);
});

test("the reading line has a sentence's place and score in each search", () => {
  assert.equal(plain(readsAt(doc, cats, 10)), "Sentence 10 of the book. Its cosine is 0.400, place 11 by float32. By int8 it is 0.450, place 10. 10 of 16 bits differ, place 7 by binary.");
});

test("a long sentence is cut between two words, and its line breaks are spaces", () => {
  assert.equal(oneLine("  “All right,” said\n the   Cat; "), "“All right,” said the Cat;");
  const long = "and this time it vanished quite slowly, beginning with the end of the tail, and ending with the grin";
  const cut = start(long);
  assert.ok([...cut].length <= 72 && cut.endsWith("…") && long.startsWith(cut.slice(0, -1)) && long[cut.length - 1] === " ", cut);
  assert.equal(start("short"), "short");
  assert.equal(start("猫".repeat(100)), `${"猫".repeat(71)}…`, "a text with no spaces is cut where the room ends");
});

test("the line over the figure names the text, the model and the calibration", () => {
  assert.equal(note(doc, "small", "CPU"), "A Book and 2 queries, as vectors of 16 dimensions from small on CPU. The int8 ranges come from 5 sentences.");
  assert.equal(note({ ...doc, calibrated: 12, searches: [cats] }, "small", ""), "A Book and 1 query, as vectors of 16 dimensions from small. The int8 ranges come from all the sentences.");
  assert.equal(note({ ...doc, calibrated: 1 }, "small", "").split(". ")[1], "The int8 ranges come from 1 sentence.");
});

test("a query in which the model finds nothing to read is told as one, and its list is not called the nearest", () => {
  const none = search("🐱", falling.map(() => 0), falling.map(() => 0), falling.map(() => 8));
  const base = "A Book and 1 query, as vectors of 16 dimensions from small. The int8 ranges come from 5 sentences.";
  assert.equal(note({ ...doc, searches: [none] }, "small", ""), `${base} The model found nothing to read in the query “🐱”: its vector is all zeros, and so are its cosines.`);
  assert.ok(note({ ...doc, searches: [cats, none, none] }, "small", "").endsWith(" The model found nothing to read in 2 of the queries: their vectors are all zeros, and so are their cosines."));
  assert.equal(says(none, "float32", 11), "The float32 vectors of 12 sentences take 768 bytes. Every cosine with this query is 0, so the list has the first 10 sentences.");
  assert.deepEqual(hitsAt(doc, none, "float32", 11).map((h) => h.sentence), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
});

test("a square is a power of two of bytes, so that the largest index has at most 1,500 of them", () => {
  assert.deepEqual([24, 1500, 1501, 1_426_432, 4_797_440].map(squareBytes), [1, 1, 2, 1024, 4096]);
  // Alice's Adventures in Wonderland with vectors of 256 dimensions.
  const alice: RecallDoc = { ...doc, dim: 256, sentences: Array.from({ length: 1393 }, () => "") };
  assert.deepEqual(sizes(alice), { vector: { float32: 1024, int8: 256, binary: 32 }, index: { float32: 1_426_432, int8: 356_608, binary: 44_576 } });
  const s = squaresOf(alice);
  assert.deepEqual([s.unit, s.index, s.read(40)], [1024, { float32: 1393, int8: 349, binary: 44 }, 40]);
  assert.deepEqual(STEPS.map((step) => colouredAt(s, step, 40)), [1393, 349, 44, 44, 84]);
  // Two sentences: the bits and both of their vectors are more bytes than the float32 index, and the picture has no more squares than that.
  const short = squaresOf({ ...alice, sentences: ["", ""] });
  assert.deepEqual([short.unit, short.index, short.read(2)], [2, { float32: 1024, int8: 256, binary: 32 }, 1024]);
  assert.deepEqual(STEPS.map((step) => colouredAt(short, step, 2)), [1024, 256, 32, 32, 1024]);
});

test("the scores are the cosine of the float32 vectors, the cosine of the values the codes stand for, and the bits that differ", () => {
  const texts = ["tea with a cat", "who stole the tarts", "a cat may look at a king", "off with her head", "a cat may look at a king", "the queen of hearts", "down the rabbit hole"];
  const vectors = texts.map(vectorOf);
  const ranges = rangesOf(vectors.slice(1, 4));
  const forms = { float32: vectors, int8: vectors.map((v) => int8Row(v, ranges)), binary: vectors.map(binaryRow) };
  const [first, second] = searchesOf(texts.slice(0, 2), 5, forms, ranges);
  assert.deepEqual([first.query, second.query, first.scores.float32.length], [texts[0], texts[1], 5]);
  const cosine = (a: ArrayLike<number>, b: ArrayLike<number>): number => {
    const [ab, aa, bb] = [0, 1, 2].map((k) => Array.from(a, (x, d) => (k === 0 ? x * b[d] : k === 1 ? x * x : b[d] * b[d])).reduce((x, y) => x + y, 0));
    return ab / Math.sqrt(aa * bb);
  };
  const back = (row: number): number[] => [...forms.int8[row]].map((c, d) => valueOf(c, ranges.low[d], ranges.high[d]));
  for (let i = 0; i < 5; i++) {
    assert.ok(Math.abs(first.scores.float32[i] - cosine(vectors[0], vectors[2 + i])) < 1e-9);
    assert.ok(Math.abs(first.scores.int8[i] - cosine(back(0), back(2 + i))) < 1e-9);
    assert.equal(first.scores.binary[i], [...vectors[0]].filter((x, d) => x > 0 !== vectors[2 + i][d] > 0).length);
  }
  // The same sentence twice: the earlier one comes first in every search.
  for (const order of Object.values(first.order)) assert.ok(order.indexOf(0) + 1 === order.indexOf(2), `${order}`);
});
