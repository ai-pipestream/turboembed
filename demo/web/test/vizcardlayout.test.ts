// The zoom card's arithmetic with no page: the cells of a word in the
// text as sent and in the view, their context, the joins between twins
// and the wedge of each change, for the words of the lesson's sample
// that the normalization changes (the common table of `run views`), built
// here by hand from that table.

import { test } from "node:test";
import assert from "node:assert/strict";
import { CARD, cardLayout, changeOf, codeOf, drawnAs, sentOnly, type CardLayout } from "../src/viz/cardlayout.js";
import { unescaped } from "../src/learn/viewdoc.js";
import type { Mark, Span } from "../src/viz/views.js";

const SOURCE = [
  "Passe\\u{AD}par\\u{AD}tout packed the carpet bag, and Mr.\\u{A0}Fogg \\u{FB01}lled it with bank\\u{AD}notes.",
  "\\u{AB}\\u{A0}Le tour du monde en quatre-vingts jours\\u{A0}!\\u{A0}\\u{BB} s\\u{2019}e\\u{301}cria Passepartout.",
  "フォッグ氏は８０日間で世界を一周した。",
].map(unescaped).join("\n");

/** The ten changes of the lesson's table: bytes as sent, bytes in the view, and what the view holds. */
const CHANGES: [Span, Span, string][] = [
  [{ start: 5, end: 7 }, { start: 5, end: 5 }, ""],
  [{ start: 10, end: 12 }, { start: 8, end: 8 }, ""],
  [{ start: 47, end: 49 }, { start: 43, end: 44 }, " "],
  [{ start: 54, end: 57 }, { start: 49, end: 51 }, "fi"],
  [{ start: 74, end: 76 }, { start: 68, end: 68 }, ""],
  [{ start: 85, end: 87 }, { start: 77, end: 78 }, " "],
  [{ start: 126, end: 128 }, { start: 117, end: 118 }, " "],
  [{ start: 129, end: 131 }, { start: 119, end: 120 }, " "],
  [{ start: 138, end: 141 }, { start: 127, end: 129 }, "\u00e9"],
  [{ start: 178, end: 184 }, { start: 166, end: 168 }, "80"],
];

/** The view and the marks between the two texts, made from the table. */
function sample(): { text: string; marks: Mark[] } {
  const src = new TextEncoder().encode(SOURCE);
  const dec = new TextDecoder();
  const marks: Mark[] = [];
  let [u, l, text] = [0, 0, ""];
  for (const [up, low, holds] of CHANGES) {
    if (up.start > u) marks.push({ kind: "equal", upper: { start: u, end: up.start }, lower: { start: l, end: low.start }, by: [] });
    text += dec.decode(src.subarray(u, up.start)) + holds;
    marks.push({ kind: holds === "" ? "deleted" : "replaced", upper: up, lower: low, by: [1] });
    [u, l] = [up.end, low.end];
  }
  marks.push({ kind: "equal", upper: { start: u, end: src.length }, lower: { start: l, end: l + src.length - u }, by: [] });
  text += dec.decode(src.subarray(u));
  return { text, marks };
}

const { text: VIEW, marks: MARKS } = sample();
const card = (upper: Span, lower: Span, width = 700): CardLayout => cardLayout(SOURCE, VIEW, MARKS, upper, lower, width);
const labels = (c: CardLayout, row: 0 | 1): string => c.rows[row].cells.map((x) => (x.context ? `(${x.label || "·"})` : x.label || "·")).join(" ");

test("the sample's view is 201 bytes, as the server made it", () => {
  assert.equal(new TextEncoder().encode(SOURCE).length, 217);
  assert.equal(new TextEncoder().encode(VIEW).length, 201);
});

test("Passepartout: sixteen bytes sent, twelve in the view, two soft hyphens deleted", () => {
  const c = card({ start: 0, end: 16 }, { start: 0, end: 12 });
  assert.equal(labels(c, 0), "P a s s e SHY p a r SHY t o u t (·) (p)");
  assert.equal(labels(c, 1), "P a s s e p a r t o u t (·) (p)");
  assert.deepEqual(c.rows[0].cells.map((x) => x.end - x.start), [1, 1, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1]);
  assert.equal(c.rows[0].cells[5].look, "invisible");
  assert.equal(c.rows[0].cells[5].code, "U+00AD");
  assert.equal(c.rows[0].cells[14].look, "space");
  assert.deepEqual(c.rows[0].numbers.map((n) => n.text), ["0", "16"]);
  assert.deepEqual(c.rows[1].numbers.map((n) => n.text), ["0", "12"]);
  // A tick at every edge of the word's own cells: fourteen cells, fifteen edges.
  assert.equal(c.rows[0].ticks.length, 15);
  assert.equal(c.rows[1].ticks.length, 13);
  assert.deepEqual(c.wedges.map((w) => [w.kind, w.label, w.upper, w.lower]), [
    ["deleted", "deleted", [5, 6], [5, 5]],
    ["deleted", "deleted", [9, 10], [8, 8]],
  ]);
  // A deletion narrows to a point between two cells below.
  const [w] = c.wedges;
  assert.equal(w.bottom[0], w.bottom[1]);
  assert.equal(w.bottom[0], c.rows[1].cells[5].x - c.gap / 2);
  // Every other cell is joined to its twin: twelve in the word and the two after it.
  assert.equal(c.joins.length, 14);
  assert.deepEqual(c.joins.filter((j) => !j.context).map((j) => [j.from, j.to]), [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [6, 5], [7, 6], [8, 7], [10, 8], [11, 9], [12, 10], [13, 11]]);
  assert.ok(c.wedges.every((x) => !x.context));
});

test("filled: the ligature became two letters", () => {
  const c = card({ start: 54, end: 61 }, { start: 49, end: 55 });
  assert.equal(labels(c, 0), "(g) (·) \uFB01 l l e d (·) (i)");
  assert.equal(labels(c, 1), "(g) (·) f i l l e d (·) (i)");
  assert.deepEqual(c.rows[0].numbers.map((n) => n.text), ["54", "61"]);
  assert.deepEqual(c.rows[1].numbers.map((n) => n.text), ["49", "55"]);
  assert.deepEqual(c.wedges.map((w) => [w.kind, w.label, w.upper, w.lower]), [["replaced", "became fi", [2, 3], [2, 4]]]);
  assert.equal(c.joins.length, 8);
  assert.equal(c.joins.filter((j) => j.context).length, 4);
  // The ligature is three bytes and one cell; its wedge covers that cell above and two below.
  assert.equal(c.rows[0].cells[2].end - c.rows[0].cells[2].start, 3);
  const w = c.wedges[0];
  assert.deepEqual(w.top, [c.rows[0].cells[2].x, c.rows[0].cells[2].x + c.size]);
  assert.deepEqual(w.bottom, [c.rows[1].cells[2].x, c.rows[1].cells[3].x + c.size]);
});

test("s’écria: e and a combining accent became one character", () => {
  const c = card({ start: 134, end: 145 }, { start: 123, end: 133 });
  assert.equal(labels(c, 0), "(\u00BB) (·) s \u2019 e \u25CC\u0301 c r i a (·) (P)");
  assert.equal(labels(c, 1), "(\u00BB) (·) s \u2019 \u00E9 c r i a (·) (P)");
  assert.equal(c.rows[0].cells[5].look, "combining");
  assert.equal(c.rows[0].cells[5].code, "U+0301");
  assert.deepEqual(c.wedges.map((w) => [w.kind, w.label, w.upper, w.lower]), [["replaced", "became \u00E9", [4, 6], [4, 5]]]);
  // The no-break space before the quotation mark is outside the card, so it draws no wedge, and the two cells before the word are context.
  assert.equal(c.joins.length, 10);
  assert.equal(c.joins.filter((j) => j.context).length, 4);
});

test("80: two full-width digits became two digits", () => {
  const c = card({ start: 178, end: 184 }, { start: 166, end: 168 });
  assert.equal(labels(c, 0), "(\u6C0F) (\u306F) \uFF18 \uFF10 (\u65E5) (\u9593)");
  assert.equal(labels(c, 1), "(\u6C0F) (\u306F) 8 0 (\u65E5) (\u9593)");
  assert.deepEqual(c.wedges.map((w) => [w.kind, w.label, w.upper, w.lower]), [["replaced", "became 80", [2, 4], [2, 4]]]);
  assert.deepEqual(c.rows[0].cells.map((x) => x.end - x.start), [3, 3, 3, 3, 3, 3]);
  assert.equal(c.joins.length, 4);
  assert.ok(c.joins.every((j) => j.context));
});

test("context never crosses a line break", () => {
  // banknotes ends its line: one character of context after it, the full stop.
  const c = card({ start: 70, end: 81 }, { start: 64, end: 73 });
  assert.equal(labels(c, 0), "(h) (·) b a n k SHY n o t e s (.)");
  assert.equal(labels(c, 1), "(h) (·) b a n k n o t e s (.)");
  // The first word of the third line has no context before it.
  const f = new TextEncoder().encode(SOURCE.slice(0, SOURCE.lastIndexOf("\n") + 1)).length;
  const v = new TextEncoder().encode(VIEW.slice(0, VIEW.lastIndexOf("\n") + 1)).length;
  const d = card({ start: f, end: f + 12 }, { start: v, end: v + 12 });
  assert.equal(labels(d, 0), "\u30D5 \u30A9 \u30C3 \u30B0 (\u6C0F) (\u306F)");
  assert.equal(d.rows[0].numbers[0].text, String(f));
});

test("a change in focus: the mark's two spans with two characters on each side", () => {
  const c = card({ start: 5, end: 7 }, { start: 5, end: 5 });
  assert.equal(labels(c, 0), "(s) (e) SHY (p) (a)");
  assert.equal(labels(c, 1), "(s) (e) (p) (a)");
  // An empty span has one number on its ruler.
  assert.deepEqual(c.rows[1].numbers.map((n) => n.text), ["5"]);
  assert.deepEqual(c.wedges.map((w) => [w.label, w.upper, w.lower, w.context]), [["deleted", [2, 3], [2, 2], false]]);
  assert.equal(c.joins.length, 4);
});

test("a long word is wider than its card and the card scrolls; a narrow card has smaller cells and its names above", () => {
  const long = "x".repeat(40);
  const m: Mark[] = [{ kind: "equal", upper: { start: 0, end: 40 }, lower: { start: 0, end: 40 }, by: [] }];
  const c = cardLayout(long, long, m, { start: 0, end: 40 }, { start: 0, end: 40 }, 640);
  assert.equal(c.size, CARD.small);
  assert.ok(c.width > 640);
  const wide = card({ start: 54, end: 61 }, { start: 49, end: 55 }, 700);
  const narrow = card({ start: 54, end: 61 }, { start: 49, end: 55 }, 330);
  assert.equal(wide.size, CARD.big);
  assert.equal(wide.names, "left");
  assert.equal(narrow.names, "above");
  assert.ok(narrow.size < wide.size && narrow.size >= CARD.small);
  assert.equal(narrow.width, 330);
  // The code point drops to two lines when the cell is too narrow for it.
  assert.equal(wide.codeLines, 1);
  assert.equal(cardLayout(long, long, m, { start: 0, end: 40 }, { start: 0, end: 40 }, 640).codeLines, 2);
  // Both cards are as tall whatever the word, so the page does not jump.
  assert.equal(card({ start: 0, end: 16 }, { start: 0, end: 12 }).height, wide.height);
});

test("how a character is drawn and how a change reads", () => {
  assert.equal(codeOf(0xad), "U+00AD");
  assert.equal(codeOf(0x1f418), "U+1F418");
  assert.deepEqual(drawnAs("\u00a0"), { look: "invisible", label: "NBSP" });
  assert.deepEqual(drawnAs("\u2061"), { look: "invisible", label: "U+2061" });
  assert.deepEqual(drawnAs("\u0301"), { look: "combining", label: "\u25CC\u0301" });
  assert.deepEqual(drawnAs(" "), { look: "space", label: "" });
  assert.deepEqual(drawnAs("é"), { look: "plain", label: "é" });
  assert.deepEqual(changeOf("\u00ad", ""), { kind: "deleted", label: "deleted" });
  assert.deepEqual(changeOf("\u00a0", " "), { kind: "space", label: "became a space" });
  assert.deepEqual(changeOf("\ufb01", "fi"), { kind: "replaced", label: "became fi" });
  assert.deepEqual(changeOf("", " "), { kind: "inserted", label: "a space added" });
  assert.throws(() => card({ start: 6, end: 16 }, { start: 0, end: 12 }), /do not fall between/);
});

test("each wedge takes the kind, and so the hue, its change has in the panels", () => {
  const hues = (u: Span, l: Span) => card(u, l).wedges.map((w) => w.hue);
  assert.deepEqual(hues({ start: 0, end: 16 }, { start: 0, end: 12 }), ["invisible", "invisible"]);
  assert.deepEqual(hues({ start: 47, end: 49 }, { start: 43, end: 44 }), ["space"]);
  assert.deepEqual(hues({ start: 54, end: 61 }, { start: 49, end: 55 }), ["compatible"]);
  assert.deepEqual(hues({ start: 134, end: 145 }, { start: 123, end: 133 }), ["composed"]);
  // A capital made small is a change of case only where a case-folding view made it.
  const src = "Pa";
  const marks: Mark[] = [
    { kind: "replaced", upper: { start: 0, end: 1 }, lower: { start: 0, end: 1 }, by: [2] },
    { kind: "equal", upper: { start: 1, end: 2 }, lower: { start: 1, end: 2 }, by: [] },
  ];
  assert.deepEqual(cardLayout(src, "pa", marks, { start: 0, end: 2 }, { start: 0, end: 2 }, 700, new Set([2])).wedges.map((w) => w.hue), ["case"]);
  assert.deepEqual(cardLayout(src, "pa", marks, { start: 0, end: 2 }, { start: 0, end: 2 }, 700).wedges.map((w) => w.hue), ["other"]);
});

test("the card with the text as sent alone keeps the whole card's size and upper row, and draws nothing below", () => {
  for (const width of [700, 350]) {
    const whole = card({ start: 0, end: 16 }, { start: 0, end: 12 }, width);
    const sent = sentOnly(whole);
    assert.equal(sent.height, whole.height);
    assert.equal(sent.width, whole.width);
    assert.deepEqual(sent.top, whole.top);
    assert.deepEqual(sent.rows[0], whole.rows[0]);
    assert.deepEqual([sent.rows[1].cells, sent.rows[1].ticks, sent.rows[1].numbers, sent.joins, sent.wedges], [[], [], [], [], []]);
    // The whole card is unchanged.
    assert.equal(whole.wedges.length, 2);
  }
});

test("the band between the rows is about 44 pixels on a wide card, and every card of one width is as tall", () => {
  const word = card({ start: 0, end: 16 }, { start: 0, end: 12 }, 670);
  const mark = card({ start: 47, end: 49 }, { start: 43, end: 44 }, 670);
  for (const c of [word, mark]) {
    const band = c.bridge[1] - c.bridge[0];
    assert.ok(band >= 36 && band <= 52, `the band is ${band} pixels`);
  }
  assert.equal(mark.height, word.height);
  assert.ok(word.height <= 240, `the card is ${word.height} pixels tall`);
});
