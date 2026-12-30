// The kinds of change between the text sent and the view
// (viz/changes.ts), the sentence each kind's frame says with its
// singular and plural, what a table says happened, the names of the
// characters (viz/charnames.ts), and the cutting of the two texts into
// pieces at every word and change.

import { test } from "node:test";
import assert from "node:assert/strict";
import { happened, hueOf, kindOf, kindSays, KINDS, list, pieces, sentName } from "../src/viz/changes.js";
import { codePoint, escaped, glyphOf, labelOf, labelled, named } from "../src/viz/charnames.js";
import { decode, marks, type View } from "../src/viz/views.js";

const SHY = "\u00ad";
const NBSP = "\u00a0";
const ZWSP = "\u200b";

test("each kind, tested in the order of the table", () => {
  assert.deepEqual([...KINDS], ["invisible", "space", "composed", "compatible", "case", "other"]);
  assert.equal(kindOf(SHY, "", false), "invisible");
  assert.equal(kindOf(SHY + ZWSP, "", false), "invisible");
  assert.equal(kindOf("\u2061", "", false), "invisible");
  assert.equal(kindOf(NBSP, " ", false), "space");
  assert.equal(kindOf("  ", " ", false), "space");
  assert.equal(kindOf("\u3000", " ", false), "space");
  assert.equal(kindOf(" ", "", false), "space");
  assert.equal(kindOf("e\u0301", "\u00e9", false), "composed");
  assert.equal(kindOf("\ufb01", "fi", false), "compatible");
  assert.equal(kindOf("\uff18\uff10", "80", false), "compatible");
  assert.equal(kindOf("P", "p", true), "case");
  assert.equal(kindOf("P", "p", false), "other");
  assert.equal(kindOf("x", "y", true), "other");
  // A mark two steps made is judged by its two ends: ﬁ to fi under both steps is still a compatibility character.
  assert.equal(kindOf("\ufb01", "fi", true), "compatible");
  // A full-width capital folded to a small letter fits no one kind: another change.
  assert.equal(kindOf("\uff30", "p", true), "other");
  // A deleted visible character is another change, not an invisible one.
  assert.equal(kindOf("a", "", false), "other");
  assert.deepEqual(KINDS.map(hueOf), [0, 1, 2, 3, 4, 5]);
});

test("the sentence of characters nobody sees, singular, plural, two kinds and more than three", () => {
  assert.equal(kindSays("invisible", [{ sent: SHY, view: "" }]), "1 soft hyphen (U+00AD), which a reader never sees, was deleted.");
  assert.equal(kindSays("invisible", [SHY, SHY, SHY].map((sent) => ({ sent, view: "" }))), "3 soft hyphens (U+00AD), which a reader never sees, were deleted.");
  assert.equal(
    kindSays("invisible", [SHY, ZWSP, SHY, SHY].map((sent) => ({ sent, view: "" }))),
    "3 soft hyphens (U+00AD) and 1 zero width space (U+200B), which a reader never sees, were deleted.",
  );
  assert.equal(
    kindSays("invisible", [SHY, SHY, ZWSP, ZWSP, "\u2060", "\ufeff", "\u200e"].map((sent) => ({ sent, view: "" }))),
    "7 characters a reader never sees were deleted: soft hyphens (U+00AD), zero width spaces (U+200B) and 3 other kinds.",
  );
});

test("the sentence of white space", () => {
  assert.equal(kindSays("space", [NBSP, NBSP, NBSP, NBSP].map((sent) => ({ sent, view: " " }))), "4 no-break spaces (U+00A0) became ordinary spaces.");
  assert.equal(kindSays("space", [{ sent: NBSP, view: " " }]), "1 no-break space (U+00A0) became an ordinary space.");
  assert.equal(kindSays("space", [{ sent: NBSP, view: " " }, { sent: "  ", view: " " }]), "1 no-break space (U+00A0) and 1 run of 2 spaces became ordinary spaces.");
  assert.equal(kindSays("space", [{ sent: " ", view: "" }]), "1 space (U+0020) was deleted.");
});

test("the sentences of composed letters, compatibility characters, capitals and other changes", () => {
  assert.equal(kindSays("composed", [{ sent: "e\u0301", view: "\u00e9" }]), "1 letter that was sent as two characters, a letter and its accent, became one: \"\u00e9\" (U+00E9).");
  assert.equal(
    kindSays("composed", [{ sent: "e\u0301", view: "\u00e9" }, { sent: "c\u0327", view: "\u00e7" }, { sent: "e\u0301", view: "\u00e9" }]),
    "3 letters that were sent as two characters, a letter and its accent, became one each: \"\u00e9\" (U+00E9) and \"\u00e7\" (U+00E7).",
  );
  assert.equal(kindSays("compatible", [{ sent: "\ufb01", view: "fi" }, { sent: "\uff18\uff10", view: "80" }]), '3 compatibility characters were replaced with plain characters: "\ufb01" (U+FB01) with "fi" and "\uff18\uff10" (U+FF18 U+FF10) with "80".');
  assert.equal(kindSays("compatible", [{ sent: "\u2460", view: "1" }]), '1 compatibility character was replaced with a plain character: "\u2460" (U+2460) with "1".');
  assert.equal(
    kindSays("compatible", ["\u2460", "\u2461", "\u2462", "\u2463"].map((sent, k) => ({ sent, view: String(k + 1) }))),
    '4 compatibility characters were replaced with plain characters: "\u2460" (U+2460) with "1", "\u2461" (U+2461) with "2" and 2 others.',
  );
  assert.equal(kindSays("case", "PMFLP".split("").map((c) => ({ sent: c, view: c.toLowerCase() }))), "5 capital letters became small letters.");
  assert.equal(kindSays("case", [{ sent: "P", view: "p" }]), "1 capital letter became a small letter.");
  assert.equal(kindSays("other", [{ sent: "x", view: "y" }]), '1 other change: "x" to "y".');
  assert.equal(kindSays("other", [{ sent: "x", view: "y" }, { sent: "a", view: "" }]), '2 other changes: "x" to "y" and "a" to nothing.');
});

test("what the table says happened", () => {
  assert.equal(happened("invisible", SHY, ""), "deleted");
  assert.equal(happened("space", NBSP, " "), "became a space");
  assert.equal(happened("space", "  ", " "), "2 spaces became 1");
  assert.equal(happened("composed", "e\u0301", "\u00e9"), "2 characters became 1");
  assert.equal(happened("compatible", "\ufb01", "fi"), "became fi");
  assert.equal(happened("case", "P", "p"), "became p");
  assert.equal(happened("other", "x", "y"), 'became "y"');
});

test("the names, labels and escapes of characters", () => {
  assert.equal(codePoint(SHY), "U+00AD");
  assert.equal(codePoint("\u{1F418}"), "U+1F418");
  assert.equal(labelOf(SHY), "SHY");
  assert.equal(labelOf(NBSP), "NBSP");
  assert.equal(labelOf("\u2061"), "U+2061");
  assert.equal(labelled(" "), false);
  assert.equal(labelled("\u3000"), true);
  assert.equal(glyphOf("\u0301"), "\u25cc\u0301");
  assert.equal(glyphOf("a"), "a");
  assert.equal(named(SHY), "soft hyphen (U+00AD)");
  assert.equal(named("\u2061"), "character (U+2061)");
  assert.equal(escaped(`Passe${SHY}par${SHY}tout`), "Passe\\u{AD}par\\u{AD}tout");
  assert.equal(escaped("s\u2019e\u0301cria"), "s\u2019e\\u{301}cria");
  assert.equal(sentName(SHY), "a soft hyphen (U+00AD)");
  assert.equal(sentName("\u3000"), "an ideographic space (U+3000)");
  assert.equal(list(["a", "b", "c"]), "a, b and c");
});

test("the two texts cut at every word and every change, covering both end to end", () => {
  // "ab\u00ADcd e\u00A0f": a soft hyphen inside a word, a no-break space between two words.
  const source = `ab${SHY}cd e${NBSP}f`;
  const views: View[] = [
    { view: 0, instance: "", len: 11, edits: [] },
    { view: 1, parent: 0, instance: "normalized", len: 8, edits: decode([{ parentStart: 2, parentWidth: 2, childStart: 2, childWidth: 0, count: 1 }, { parentStart: 8, parentWidth: 2, childStart: 6, childWidth: 1, count: 1 }]) },
  ];
  assert.equal(new TextEncoder().encode(source).length, 11);
  const ms = marks(views, 0, 1);
  // The view is "abcd e f": the words abcd 0..4, e 5..6 and f 7..8.
  const words = [
    { start: 0, end: 4 },
    { start: 5, end: 6 },
    { start: 7, end: 8 },
  ];
  const ps = pieces(ms, words);
  assert.deepEqual(
    ps.map((p) => [p.upper.start, p.upper.end, p.lower.start, p.lower.end, p.mark === null ? "-" : ms[p.mark].kind, p.word]),
    [
      [0, 2, 0, 2, "-", 0],
      [2, 4, 2, 2, "deleted", 0],
      [4, 6, 2, 4, "-", 0],
      [6, 7, 4, 5, "-", null],
      [7, 8, 5, 6, "-", 1],
      [8, 10, 6, 7, "replaced", null],
      [10, 11, 7, 8, "-", 2],
    ],
  );
  // The pieces follow on from each other on both sides.
  for (let k = 1; k < ps.length; k++) {
    assert.equal(ps[k].upper.start, ps[k - 1].upper.end);
    assert.equal(ps[k].lower.start, ps[k - 1].lower.end);
  }
});

test("a change at a word's edge is in no word, and one over a whole word is in it", () => {
  const views: View[] = [
    { view: 0, instance: "", len: 6, edits: [] },
    { view: 1, parent: 0, instance: "normalized", len: 4, edits: decode([{ parentStart: 0, parentWidth: 2, childStart: 0, childWidth: 0, count: 1 }, { parentStart: 4, parentWidth: 2, childStart: 2, childWidth: 2, count: 1 }]) },
  ];
  const ms = marks(views, 0, 1);
  const ps = pieces(ms, [
    { start: 0, end: 2 },
    { start: 2, end: 4 },
  ]);
  assert.deepEqual(
    ps.map((p) => [p.mark === null ? "-" : ms[p.mark].kind, p.word]),
    [
      ["deleted", null],
      ["-", 0],
      ["replaced", 1],
    ],
  );
});
