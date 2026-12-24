// A text followed character by character through its views, and the
// lines it is laid out in (viz/normtext.ts), on the lesson's telegram
// and on texts of other languages. No page.

import { test } from "node:test";
import assert from "node:assert/strict";
import { charsOf, facesOf, flow, rowsOf, stripsOf, type Box, type Made } from "../src/viz/normtext.js";
import { editsOf, SPACES_FIRST, TELEGRAM, type Answered } from "./normfixture.js";

const enc = new TextEncoder();
const made = (a: Answered): Made[] => a.texts.map((text, k) => ({ text, edits: k === 0 ? [] : editsOf(a.edits)[k - 1] }));
const edit = (a: number, b: number, c: number, d: number): Made["edits"][number] => ({ parent: { start: a, end: b }, child: { start: c, end: d } });

test("a letter and its own accent are two cells, and an emoji of several code points is one", () => {
  assert.deepEqual(charsOf("de\u0301t\u00e9"), ["d", "e", "\u0301", "t", "\u00e9"]);
  assert.deepEqual(charsOf("\u{1F468}\u200D\u{1F469}\u200D\u{1F467} a"), ["\u{1F468}\u200D\u{1F469}\u200D\u{1F467}", " ", "a"]);
  assert.deepEqual(charsOf("a\r\nb"), ["a", "\r", "\n", "b"]);
  assert.deepEqual(charsOf("\u1112\u1161\u11ab"), ["\u1112", "\u1161", "\u11ab"], "the letters of a Korean syllable");
  assert.deepEqual(charsOf("\u0928\u093f"), ["\u0928\u093f"], "a Hindi vowel sign stays with its letter");
});

test("every view of the telegram is its cells, end to end", () => {
  for (const answer of [TELEGRAM, SPACES_FIRST]) {
    const rows = rowsOf(made(answer));
    answer.texts.forEach((text, k) => {
      const cells = rows.flatMap((r) => (r[k] ? [r[k]] : []));
      assert.equal(cells.map((c) => c.text).join(""), text);
      let at = 0;
      for (const c of cells) {
        assert.equal(c.start, at);
        assert.equal(c.end, at + enc.encode(c.text).length);
        at = c.end;
      }
      assert.equal(at, enc.encode(text).length);
    });
    for (const r of rows) assert.equal(r.length, answer.texts.length);
  }
});

test("a character stays in its row, a deleted one leaves it, and a new one comes in beside the one it was made from", () => {
  const rows = rowsOf(made(TELEGRAM));
  const texts = (k: number, text: string): (string | null)[][] => rows.filter((r) => r[k]?.text === text).map((r) => r.map((c) => c?.text ?? null));
  assert.deepEqual(texts(0, "\u00ad"), [["\u00ad", null, null, null, null]], "the soft hyphen goes at the first step");
  assert.deepEqual(texts(0, "\ufb01"), [["\ufb01", "\ufb01", "f", "f", "f"]], "the one character for fi becomes the f");
  const after = rows.findIndex((r) => r[0]?.text === "\ufb01") + 1;
  assert.deepEqual(rows[after].map((c) => c?.text ?? null), [null, null, "i", "i", "i"], "and the i comes in after it");
  assert.deepEqual(texts(0, "\u0301"), [["\u0301", "\u0301", null, null, null]], "the accent of its own goes into its letter");
  const e = rows.findIndex((r) => r[0]?.text === "\u0301") - 1;
  assert.deepEqual(rows[e].map((c) => c?.text ?? null), ["e", "e", "\u00e9", "\u00e9", "\u00e9"]);
  assert.deepEqual(rows[0].map((c) => c?.text ?? null), ["S", "S", "S", "S", "s"]);
});

test("a cell knows the edit it came from, and one the step left alone has none", () => {
  const rows = rowsOf(made(TELEGRAM));
  const edited = (k: number): string => rows.flatMap((r) => (r[k] && r[k].edit !== null ? [r[k].text] : [])).join("|");
  assert.equal(edited(0), "");
  assert.equal(edited(1), "", "the first step only deleted");
  assert.equal(edited(2), "\u00e0|f|i| |\u00e0|\u00e9");
  assert.equal(edited(3), " | ");
  assert.equal(edited(4), "s|l|r|s|j|b|p|f|e|b|i|f");
});

test("an edit that starts inside a cell splits it, and edits that make another text are refused", () => {
  // An emoji of three people is one cell until a step takes one of them away.
  const family = "\u{1F468}\u200D\u{1F469}";
  const rows = rowsOf([{ text: family, edits: [] }, { text: "\u{1F468}", edits: [edit(4, 11, 4, 4)] }]);
  assert.deepEqual(rows.map((r) => r.map((c) => c?.text ?? null)), [["\u{1F468}", "\u{1F468}"], ["\u200D\u{1F469}", null]]);
  assert.throws(() => rowsOf([{ text: "ab", edits: [] }, { text: "b", edits: [] }]), /the edits of view 1 do not make its text/);
});

test("without labels a text is drawn as a screen shows it, and with labels nothing is hidden", () => {
  const rows = rowsOf(made(TELEGRAM));
  const drawn = (labels: boolean, k = 0): string => facesOf(rows, k, labels).map((f) => f.text).join("");
  assert.ok(drawn(false).startsWith("Suez a\u0300 Londres. Rowan, directeur police, administration centrale"), drawn(false));
  assert.ok(!/[\u00ad\u200b\u00a0\n]/.test(drawn(false)));
  assert.ok(drawn(true).includes("adminisSHYtration"), drawn(true));
  assert.ok(drawn(true).includes("PhileasNBSPFogg"));
  assert.ok(drawn(true).includes("mandat\u00b7ZWSPLFd'arrestation a\u25cc\u0300"), "a space beside a label is a dot");
  assert.ok(drawn(true).includes("de\u25cc\u0301tective"));
  // The whitespace step first leaves two spaces side by side, which show as two dots.
  const spaces = rowsOf(made(SPACES_FIRST));
  assert.ok(facesOf(spaces, 4, true).map((f) => f.text).join("").includes("mandat\u00b7\u00b7d'arrestation"));
});

test("a line ends at a space or a line break, a long word where the line is full, and Japanese anywhere", () => {
  const box = (text: string): Box[] => [...text].map((ch) => ({ width: ch === "\n" ? 0 : 10, joint: ch === " " ? "space" : ch === "\n" ? "line" : ch === "_" ? "none" : /[\u3040-\u30ff]/.test(ch) ? "free" : "glue" }));
  const lines = (text: string, room: number): string[] => {
    const { places, lines: count } = flow(box(text), room);
    const out: string[] = new Array(count).fill("");
    [...text].forEach((ch, i) => (out[places[i].line] += ch));
    return out;
  };
  assert.deepEqual(lines("one two three", 80), ["one two ", "three"]);
  assert.deepEqual(lines("one\ntwo", 200), ["one\n", "two"]);
  assert.deepEqual(lines("abcdefghij", 40), ["abcd", "efgh", "ij"]);
  assert.deepEqual(lines("\u30d5\u30a9\u30c3\u30b0", 20), ["\u30d5\u30a9", "\u30c3\u30b0"]);
  assert.deepEqual(flow([], 100), { places: [], lines: 1 });
  assert.deepEqual(flow(box("ab\n"), 100).lines, 1, "a line break at the end starts no line of its own");
});

test("one space may stand over the edge of a line, and a run of them goes on in the next one, as the label of a line break does", () => {
  const letters = (n: number): Box[] => Array.from({ length: n }, () => ({ width: 10, joint: "glue" }));
  const space: Box = { width: 10, joint: "space" };
  const linesOf = (...boxes: Box[]): number[] => flow(boxes, 50).places.map((p) => p.line);
  assert.deepEqual(linesOf(...letters(5), space, ...letters(1)), [0, 0, 0, 0, 0, 0, 1]);
  assert.deepEqual(linesOf(...letters(5), { width: 12, joint: "line" }, ...letters(1)), [0, 0, 0, 0, 0, 1, 2]);
  const { places } = flow([...letters(1), ...Array<Box>(8).fill(space), ...letters(1)], 50);
  assert.ok(places.every((p) => p.x <= 50), places.map((p) => p.x).join(" "));
  assert.equal(places.at(-1)!.line, 1);
});

test("a cell that is not there stands where it would come in", () => {
  const { places } = flow([{ width: 10, joint: "glue" }, { width: 0, joint: "none" }, { width: 10, joint: "glue" }], 100);
  assert.deepEqual(places, [{ x: 0, line: 0 }, { x: 10, line: 0 }, { x: 10, line: 0 }]);
});

test("a strip covers a span's cells, one strip a line, and a deleted place is a strip with no width", () => {
  const rows = rowsOf([{ text: "ab cd", edits: [] }, { text: "ab d", edits: [edit(3, 4, 3, 3)] }]);
  const widths = rows.map((r) => (r[0] ? 10 : 0));
  const wide = flow(facesOf(rows, 0, true).map((f, i) => ({ width: widths[i], joint: f.joint })), 100);
  assert.deepEqual(stripsOf(rows, 0, wide.places, widths, { start: 1, end: 4 }), [{ x: 10, width: 30, line: 0 }]);
  const narrow = flow(facesOf(rows, 0, true).map((f, i) => ({ width: widths[i], joint: f.joint })), 30);
  assert.deepEqual(stripsOf(rows, 0, narrow.places, widths, { start: 1, end: 5 }), [{ x: 10, width: 20, line: 0 }, { x: 0, width: 20, line: 1 }]);
  const now = rows.map((r) => (r[1] ? 10 : 0));
  const after = flow(facesOf(rows, 1, true).map((f, i) => ({ width: now[i], joint: f.joint })), 100);
  assert.deepEqual(stripsOf(rows, 1, after.places, now, { start: 3, end: 3 }), [{ x: 30, width: 0, line: 0 }]);
});
