// The frames of the `run offsets` figure with no page: the lesson's
// sample asked in each of the three units, word for word, a text of
// one-byte characters, a text with no word, and spans that do not fall
// between the text's characters.

import { test } from "node:test";
import assert from "node:assert/strict";
import { counts, type Unit } from "../src/viz/units.js";
import { readsAt, story, wordsOf, wordReads } from "../src/viz/offsetstory.js";

export const SAMPLE = "Fogg paid £2,000 for Kiouni 🐘. フォッグ氏は象を買った。";

/** The server's spans for the sample, as the common brief measured them: word, UTF-8 bytes, UTF-16 units, code points. */
export const SPANS: [string, [number, number], [number, number], [number, number]][] = [
  ["Fogg", [0, 4], [0, 4], [0, 4]],
  ["paid", [5, 9], [5, 9], [5, 9]],
  ["2,000", [12, 17], [11, 16], [11, 16]],
  ["for", [18, 21], [17, 20], [17, 20]],
  ["Kiouni", [22, 28], [21, 27], [21, 27]],
  ["🐘", [29, 33], [28, 30], [28, 29]],
  ["フォッグ", [35, 47], [32, 36], [31, 35]],
  ["氏", [47, 50], [36, 37], [35, 36]],
  ["は", [50, 53], [37, 38], [36, 37]],
  ["象", [53, 56], [38, 39], [37, 38]],
  ["を", [56, 59], [39, 40], [38, 39]],
  ["買", [59, 62], [40, 41], [39, 40]],
  ["っ", [62, 65], [41, 42], [40, 41]],
  ["た", [65, 68], [42, 43], [41, 42]],
];

export const spansIn = (unit: Unit) => SPANS.map((s) => ({ start: s[unit === "utf8" ? 1 : unit === "utf16" ? 2 : 3][0], end: s[unit === "utf8" ? 1 : unit === "utf16" ? 2 : 3][1] }));

const COMMON = [
  "An offset is a count from the start of the text. The server can count in three units, and for this text they do not agree.",
  "Up to here every character is one byte, one UTF-16 unit and one code point, so all three counters read 10.",
  '"£" takes 2 bytes and 1 UTF-16 unit. After it the counters read 12 bytes, 11 UTF-16 units and 11 code points.',
  '"🐘" takes 4 bytes and 2 UTF-16 units, and it is still 1 code point. After it the counters read 33, 30 and 29.',
  '"フ" takes 3 bytes and 1 UTF-16 unit. After it the counters read 38, 33 and 32.',
];
const LAST = "Choose another unit under Count in and run it again. The words stay where they are, and only their offsets change.";

test("the sample counts 71 bytes, 44 UTF-16 units and 43 code points, and every word the server gave falls between its characters", () => {
  const c = counts(SAMPLE);
  assert.deepEqual([c.utf8.at(-1), c.utf16.at(-1), c.codePoint.at(-1)], [71, 44, 43]);
  for (const unit of ["utf8", "utf16", "codePoint"] as Unit[]) {
    const words = wordsOf(c, unit, spansIn(unit));
    assert.ok(words);
    assert.deepEqual(words!.map((w) => w.text), SPANS.map((s) => s[0]));
  }
});

test("the sample's frames, word for word, for each unit asked", () => {
  const c = counts(SAMPLE);
  const gave: Record<Unit, string> = { utf16: "UTF-16 units and gave 36 to 37", utf8: "UTF-8 bytes and gave 47 to 50", codePoint: "code points and gave 35 to 36" };
  for (const unit of ["utf16", "utf8", "codePoint"] as Unit[]) {
    const frames = story(c, wordsOf(c, unit, spansIn(unit))!, unit);
    assert.deepEqual(frames.map((f) => f.says), [...COMMON, `The word "氏" starts at byte 47, at UTF-16 unit 36 and at code point 35. The server was asked for ${gave[unit]}.`, LAST]);
    assert.deepEqual(frames.map((f) => f.cursor), [0, 10, 11, 29, 32, 35, 35]);
    assert.deepEqual(frames.map((f) => f.focus), [null, null, null, null, null, 7, null]);
  }
});

test("a text of one-byte characters: three frames, and no word leaves the word frame out", () => {
  const text = "Fogg paid for Kiouni.";
  const c = counts(text);
  const words = wordsOf(c, "utf16", [{ start: 0, end: 4 }, { start: 5, end: 9 }, { start: 10, end: 13 }, { start: 14, end: 20 }])!;
  const frames = story(c, words, "utf16");
  assert.deepEqual(frames.map((f) => f.says), [
    "An offset is a count from the start of the text. Every character of this text is one byte, one UTF-16 unit and one code point, so the three counts never differ.",
    'The word "Kiouni" starts at byte 14, at UTF-16 unit 14 and at code point 14. The server was asked for UTF-16 units and gave 14 to 20.',
    LAST,
  ]);
  assert.deepEqual(story(counts("..."), [], "utf8").map((f) => f.says.slice(0, 20)), ["An offset is a count", "Choose another unit "]);
  // A text that starts with a wide character has no frame of one-byte characters before it.
  assert.equal(story(counts("£5"), [], "utf8")[1].says, '"£" takes 2 bytes and 1 UTF-16 unit. After it the counters read 2 bytes, 1 UTF-16 unit and 1 code point.');
});

test("spans that do not fall between the text's characters are refused", () => {
  const c = counts(SAMPLE);
  // The elephant asked in UTF-16 units but read as bytes: byte 29 is inside it... and 30 too.
  assert.equal(wordsOf(c, "utf8", [{ start: 30, end: 33 }]), null);
  assert.equal(wordsOf(c, "utf16", [{ start: 29, end: 30 }]), null);
  assert.equal(wordsOf(c, "codePoint", [{ start: 40, end: 99 }]), null);
});

test("what the line under the ladder reads", () => {
  const c = counts(SAMPLE);
  const words = wordsOf(c, "utf16", spansIn("utf16"))!;
  assert.equal(readsAt(c, words, 21), 'Before "K": byte 22, UTF-16 unit 21, code point 21. "Kiouni": bytes 22 to 28, UTF-16 units 21 to 27, code points 21 to 27.');
  assert.equal(readsAt(c, words, 4), "Before a space: byte 4, UTF-16 unit 4, code point 4.");
  assert.equal(readsAt(c, words, 43), "At the end of the text: byte 71, UTF-16 unit 44, code point 43.");
  assert.equal(wordReads(c, words[5]), '"🐘": bytes 29 to 33, UTF-16 units 28 to 30, code points 28 to 29.');
  assert.equal(readsAt(counts("a\u00adb"), [], 1), 'Before "\\u{AD}": byte 1, UTF-16 unit 1, code point 1.');
});
