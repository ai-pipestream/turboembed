// The ladder's arithmetic with no page: the cells of the `run offsets`
// sample with their bytes and units, where its lines may break, lines
// at several widths, a word longer than a line, and rows as data.

import { test } from "node:test";
import assert from "node:assert/strict";
import { counts } from "../src/viz/units.js";
import { bandRow, breaksOf, ladderCells, lineOf, lines, marksOf, onLine, unitRow, widthIn } from "../src/viz/ladder.js";

const SAMPLE = "Fogg paid £2,000 for Kiouni 🐘. フォッグ氏は象を買った。";
/** The words' cells: the common brief's code point spans. */
const WORDS: [number, number][] = [[0, 4], [5, 9], [11, 16], [17, 20], [21, 27], [28, 29], [31, 35], [35, 36], [36, 37], [37, 38], [38, 39], [39, 40], [40, 41], [41, 42]];

test("the sample's cells: bytes and UTF-16 units per character", () => {
  const cells = ladderCells(counts(SAMPLE));
  assert.equal(cells.length, 43);
  assert.equal(cells.map((c) => widthIn(c, "utf8")).join(""), "1111111111211111111111111111411333333333333");
  assert.equal(cells.map((c) => widthIn(c, "utf16")).join(""), "1111111111111111111111111111211111111111111");
  assert.ok(cells.every((c) => widthIn(c, "codePoint") === 1));
  assert.deepEqual(cells[28].start, { utf8: 29, utf16: 28, codePoint: 28 });
  assert.deepEqual(cells[28].end, { utf8: 33, utf16: 30, codePoint: 29 });
  assert.equal(cells[28].code, "U+1F418");
  assert.equal(cells[4].look, "space");
});

test("lines break after a space or between two words, never inside a word", () => {
  const cells = ladderCells(counts(SAMPLE));
  const breaks = breaksOf(cells, WORDS);
  assert.deepEqual(breaks.map((b, i) => (b ? i : -1)).filter((i) => i >= 0), [5, 10, 17, 21, 28, 31, 35, 36, 37, 38, 39, 40, 41]);
  const text = (ls: [number, number][]) => ls.map(([a, b]) => cells.slice(a, b).map((c) => c.ch).join(""));
  assert.deepEqual(text(lines(cells, breaks, 18)), ["Fogg paid £2,000 ", "for Kiouni 🐘. フォッグ", "氏は象を買った。"]);
  assert.deepEqual(text(lines(cells, breaks, 13)), ["Fogg paid ", "£2,000 for ", "Kiouni 🐘. ", "フォッグ氏は象を買った。"]);
  assert.deepEqual(text(lines(cells, breaks, 60)), [SAMPLE]);
  // Every cell is on exactly one line.
  for (const per of [3, 7, 11, 18, 25]) {
    const ls = lines(cells, breaks, per);
    assert.equal(ls[0][0], 0);
    assert.equal(ls.at(-1)![1], 43);
    for (let i = 1; i < ls.length; i++) assert.equal(ls[i][0], ls[i - 1][1]);
    assert.ok(ls.every(([a, b]) => b - a <= per && b > a));
  }
});

test("a word longer than a line is cut where the line is full, and a line break must end a line", () => {
  const cells = ladderCells(counts("a Passepartout b"));
  const breaks = breaksOf(cells, [[0, 1], [2, 14], [15, 16]]);
  assert.deepEqual(lines(cells, breaks, 5), [[0, 2], [2, 7], [7, 12], [12, 16]]);
  const two = ladderCells(counts("ab\ncd"));
  assert.deepEqual(lines(two, breaksOf(two, [[0, 2], [3, 5]]), 10), [[0, 3], [3, 5]]);
});

test("rows are data: marks numbered from 0, bands with labels, the row asked carries its note", () => {
  const cells = ladderCells(counts("£🐘a"));
  const bytes = unitRow(cells, "utf8");
  assert.deepEqual(bytes.items.map((i) => i.count), [2, 4, 1]);
  assert.deepEqual(marksOf(bytes).map((m) => `${m.item}:${m.k}/${m.of}#${m.n}`), ["0:0/2#0", "0:1/2#1", "1:0/4#2", "1:1/4#3", "1:2/4#4", "1:3/4#5", "2:0/1#6"]);
  assert.equal(unitRow(cells, "utf16", true).note, "the server counted in these");
  assert.equal(unitRow(cells, "codePoint").note, undefined);
  assert.deepEqual([bytes.shape, unitRow(cells, "utf16").shape, unitRow(cells, "codePoint").shape], ["square", "bar", "dot"]);
  const words = bandRow("words", "words", 3, [{ from: 0, to: 2, label: "x" }]);
  assert.deepEqual(words.items, [{ from: 0, to: 2, count: 1, label: "x" }]);
  assert.deepEqual(onLine(2, 9, [0, 5]), [2, 5]);
  assert.equal(onLine(5, 9, [0, 5]), null);
  assert.equal(lineOf([[0, 5], [5, 9]], 5), 1);
  assert.equal(lineOf([[0, 5], [5, 9]], 9), 1);
});
