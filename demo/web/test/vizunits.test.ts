// One text counted in UTF-8 bytes, UTF-16 units and code points
// (viz/units.ts): every word of the offsets lesson's sample in all three
// units, worked out from the text alone and held to what the server
// gave; conversion both ways; the refusals of an offset inside a
// character or outside the text; a lone surrogate; an empty text.

import { test } from "node:test";
import assert from "node:assert/strict";
import { UNITS, bytesOf, charAt, convert, counts, slice } from "../src/viz/units.js";

const TEXT = "Fogg paid \u00a32,000 for Kiouni \u{1F418}. フォッグ氏は象を買った。";

/** The server's spans of the sample's 14 words: UTF-8 bytes, UTF-16 units, code points. */
const ROWS: [string, [number, number], [number, number], [number, number]][] = [
  ["Fogg", [0, 4], [0, 4], [0, 4]],
  ["paid", [5, 9], [5, 9], [5, 9]],
  ["2,000", [12, 17], [11, 16], [11, 16]],
  ["for", [18, 21], [17, 20], [17, 20]],
  ["Kiouni", [22, 28], [21, 27], [21, 27]],
  ["\u{1F418}", [29, 33], [28, 30], [28, 29]],
  ["フォッグ", [35, 47], [32, 36], [31, 35]],
  ["氏", [47, 50], [36, 37], [35, 36]],
  ["は", [50, 53], [37, 38], [36, 37]],
  ["象", [53, 56], [38, 39], [37, 38]],
  ["を", [56, 59], [39, 40], [38, 39]],
  ["買", [59, 62], [40, 41], [39, 40]],
  ["っ", [62, 65], [41, 42], [40, 41]],
  ["た", [65, 68], [42, 43], [41, 42]],
];

test("every word of the sample in all three units, from the text alone", () => {
  const c = counts(TEXT);
  for (const [word, b, w, p] of ROWS) {
    // Where the word starts in the text, as a string index, and so in each unit.
    const at = TEXT.indexOf(word);
    const before = TEXT.slice(0, at);
    assert.deepEqual([new TextEncoder().encode(before).length, new TextEncoder().encode(before + word).length], b, `${word} in bytes`);
    assert.deepEqual([before.length, before.length + word.length], w, `${word} in UTF-16 units`);
    assert.deepEqual([[...before].length, [...before + word].length], p, `${word} in code points`);
    // The same numbers through units.ts.
    assert.equal(convert(c, "utf8", "utf16", b[0]), w[0]);
    assert.equal(convert(c, "utf8", "codePoint", b[1]), p[1]);
    assert.equal(convert(c, "codePoint", "utf8", p[0]), b[0]);
    assert.equal(convert(c, "utf16", "utf8", w[1]), b[1]);
    for (const [unit, s] of [
      ["utf8", b],
      ["utf16", w],
      ["codePoint", p],
    ] as const)
      assert.equal(slice(c, unit, s[0], s[1]), word, `${word} sliced in ${unit}`);
  }
});

test("the counts agree on ASCII and run apart after £ and the elephant", () => {
  const c = counts(TEXT);
  assert.deepEqual(UNITS, ["utf8", "utf16", "codePoint"]);
  assert.equal(c.utf8[c.utf8.length - 1], new TextEncoder().encode(TEXT).length);
  assert.equal(c.utf16[c.utf16.length - 1], TEXT.length);
  assert.equal(c.codePoint[c.codePoint.length - 1], [...TEXT].length);
  assert.deepEqual([bytesOf(0x41), bytesOf(0xa3), bytesOf(0x30d5), bytesOf(0x1f418)], [1, 2, 3, 4]);
});

test("an offset inside a character, or outside the text, is refused", () => {
  const c = counts(TEXT);
  assert.throws(() => charAt(c, "utf8", 11), /inside a character/);
  assert.throws(() => charAt(c, "utf16", 29), /inside a character/);
  assert.throws(() => charAt(c, "utf8", 1000), /outside the text/);
  assert.throws(() => charAt(c, "codePoint", -1), /outside the text/);
  assert.equal(charAt(c, "codePoint", [...TEXT].length), [...TEXT].length);
});

test("a lone surrogate counts as the three bytes it is sent as, and an empty text has one place", () => {
  const lone = counts("a\ud800b");
  assert.deepEqual(lone.utf8, [0, 1, 4, 5]);
  assert.deepEqual(lone.utf16, [0, 1, 2, 3]);
  assert.deepEqual(lone.codePoint, [0, 1, 2, 3]);
  const empty = counts("");
  assert.deepEqual([empty.chars, empty.utf8, empty.utf16, empty.codePoint], [[], [0], [0], [0]]);
  assert.equal(convert(empty, "utf8", "utf16", 0), 0);
});
