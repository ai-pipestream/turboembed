// The tree of blocks and the layers a page is drawn in: numbers worked
// out by hand on a small page, and what holds for any page.

import assert from "node:assert/strict";
import { test } from "node:test";
import { aKind, childrenOf, countsOf, headingWords, kindWords, namerOf, pageOf, pathOf, short, textOf, titleOf, wordsOf, type BlockIn } from "../src/viz/blocktree.js";
import { CELL, EMPTY, LINE, extentOf, layersOf, matrixAt, project } from "../src/viz/pagelayers.js";

const TEXT = "# Bag\n\nTo pack:\n\n- two shirts\n  - red\n\n| a | b |\n|---|---|\n| 1 | 2 |";
const at = (words: string, from = 0): number => new TextEncoder().encode(TEXT.slice(0, TEXT.indexOf(words, from))).length;
const b = (kind: string, words: string, parent: number | undefined, depth = 0, from = 0): BlockIn => ({ kind, parent, depth, start: at(words, from), end: at(words, from) + new TextEncoder().encode(words).length });
const LIST = "- two shirts\n  - red";
const TABLE = "| a | b |\n|---|---|\n| 1 | 2 |";
const FOUND: BlockIn[] = [
  b("section", TEXT, undefined, 1),
  b("heading", "# Bag", 0, 1),
  b("paragraph", "To pack:", 0),
  b("list", LIST, 0, 1),
  b("list_item", LIST, 3, 1),
  b("paragraph", "two shirts", 4),
  b("list", "- red", 4, 2),
  b("list_item", "- red", 6, 2),
  b("paragraph", "red", 7),
  b("table", TABLE, 0),
  b("table_row", "| a | b |", 9),
  b("table_cell", "a", 10, 0, TEXT.indexOf("| a")),
  b("table_cell", "b", 10, 0, TEXT.indexOf("b |")),
  b("table_row", "| 1 | 2 |", 9),
  b("table_cell", "1", 13),
  b("table_cell", "2", 13),
];
const PAGE = pageOf(TEXT, FOUND);

test("a block's level counts the blocks it is inside of, and its path names them", () => {
  assert.equal(PAGE.levels, 6);
  assert.deepEqual(PAGE.blocks.map((x) => x.level), [1, 2, 2, 2, 3, 4, 4, 5, 6, 2, 3, 4, 4, 3, 4, 4]);
  assert.deepEqual(pathOf(PAGE, 8).map((x) => x.kind), ["section", "list", "list_item", "list", "list_item", "paragraph"]);
  assert.deepEqual(childrenOf(PAGE, 0).map((x) => x.i), [1, 2, 3, 9]);
  assert.deepEqual(childrenOf(PAGE, null).map((x) => x.i), [0]);
  assert.equal(textOf(PAGE, PAGE.blocks[8]), "red");
});

test("a character goes with the innermost block around it", () => {
  const { cells } = layersOf(PAGE);
  const on = (words: string): number | undefined => cells.find((c) => c.byte === at(words))?.block;
  assert.equal(on("red"), 8);
  assert.equal(on("- red"), 7, "the mark of an item belongs to the item");
  assert.equal(on("|---"), 9, "the line of dashes belongs to the table and to no row");
  assert.equal(on("| 1"), 13, "a bar belongs to its row");
  assert.equal(on("1 |"), 14);
  const rule = layersOf(pageOf("a\n***\nb", [{ kind: "paragraph", depth: 0, start: 0, end: 1 }, { kind: "paragraph", depth: 0, start: 6, end: 7 }]));
  assert.deepEqual(rule.cells.map((c) => c.block), [0, -1, -1, -1, 1], "a line between two blocks is in neither");
});

test("a section is named by its heading and an item by its first paragraph; a list and a table by nothing", () => {
  assert.deepEqual(PAGE.blocks.map((x) => namerOf(PAGE, x)?.i), [1, undefined, undefined, undefined, 5, undefined, undefined, 8, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined]);
});

test("a block whose parent does not come before it is no tree", () => {
  assert.throws(() => pageOf("a", [{ kind: "paragraph", parent: 0, depth: 0, start: 0, end: 1 }]), /block 0 is in block 0, which does not come before it/);
});

test("kinds are named and counted in words", () => {
  assert.equal(countsOf(PAGE.blocks), "1 section, 1 heading, 3 paragraphs, 2 lists, 2 list items, 1 table, 2 table rows and 4 table cells");
  assert.equal(countsOf([{ kind: "html" }, { kind: "poem" }, { kind: "poem" }]), "1 HTML block and 2 of kind poem");
  assert.equal(aKind("html"), "an HTML block");
  assert.equal(aKind("list_item"), "a list item");
  assert.equal(kindWords("poem"), "poem");
  assert.equal(countsOf([]), "");
});

test("a block goes by the words that stand for it", () => {
  assert.equal(titleOf(PAGE, PAGE.blocks[0]), "Bag");
  assert.equal(titleOf(PAGE, PAGE.blocks[4]), "two shirts");
  assert.equal(titleOf(PAGE, PAGE.blocks[7]), "red");
  for (const i of [1, 3, 9, 10, 14]) assert.equal(titleOf(PAGE, PAGE.blocks[i]), "", `block ${i}`);
  assert.equal(headingWords("## The route ##"), "The route");
  assert.equal(headingWords("##"), "");
  assert.equal(headingWords("## ##"), "", "marks alone are no words");
  assert.equal(headingWords("# #1 of 3"), "#1 of 3");
  assert.equal(headingWords("# C# and F#"), "C# and F#");
  assert.equal(headingWords("The route\n---"), "The route");
  assert.equal(headingWords("Two\nlines\n==="), "Two lines");
  assert.equal(short("three  pairs\nof stockings", 12), "three pairs\u2026");
  assert.equal(short("three pairs", 11), "three pairs");
});

test("the marks that a quote's lines start with are no words of what is in it, as many as there are quotes around it", () => {
  const text = "> one\n> > two\n> > > 3 is more\n>   > than 2\n\n> a\nb";
  const at = (words: string): { start: number; end: number } => ({ start: text.indexOf(words), end: text.indexOf(words) + words.length });
  const quoted = pageOf(text, [
    { kind: "quote", depth: 1, ...at("> one\n> > two\n> > > 3 is more\n>   > than 2") },
    { kind: "paragraph", parent: 0, depth: 0, ...at("one") },
    { kind: "quote", parent: 0, depth: 2, ...at("> two\n> > > 3 is more\n>   > than 2") },
    { kind: "paragraph", parent: 2, depth: 0, ...at("two\n> > > 3 is more\n>   > than 2") },
    { kind: "quote", depth: 1, ...at("> a\nb") },
    { kind: "paragraph", parent: 4, depth: 0, ...at("a\nb") },
  ]);
  assert.equal(wordsOf(quoted, quoted.blocks[3]), "two > 3 is more than 2", "a third mark is a character of the text");
  assert.equal(wordsOf(quoted, quoted.blocks[5]), "a b", "a line may leave its mark out");
  assert.equal(titleOf(quoted, quoted.blocks[2]), "two > 3 is more than 2");
  assert.equal(titleOf(quoted, quoted.blocks[0]), "one");
});

test("every character stands in its cell, on the line it has in the text", () => {
  const l = layersOf(PAGE);
  assert.equal(l.cells.map((c) => c.ch).join(""), TEXT.replace(/\n/g, ""));
  assert.deepEqual(l.tops, [0, LINE, LINE + EMPTY, 2 * LINE + EMPTY, 2 * LINE + 2 * EMPTY, 3 * LINE + 2 * EMPTY, 4 * LINE + 2 * EMPTY, 4 * LINE + 3 * EMPTY, 5 * LINE + 3 * EMPTY, 6 * LINE + 3 * EMPTY, 7 * LINE + 3 * EMPTY]);
  const red = l.cells.filter((c) => c.byte >= at("red") && c.byte < at("red") + 3);
  assert.deepEqual(red.map((c) => [c.ch, c.row, c.col, c.block]), [["r", 5, 4, 8], ["e", 5, 5, 8], ["d", 5, 6, 8]]);
  assert.deepEqual([l.whole, l.lines, l.levels], [true, 10, 6]);
});

test("a card is inside the card of the block it is in, and off its edge", () => {
  const l = layersOf(PAGE);
  for (const block of PAGE.blocks) {
    const card = l.cards[block.i];
    if (block.parent === undefined) continue;
    const outer = l.cards[block.parent];
    assert.ok(outer.left < card.left && card.right < outer.right && outer.top <= card.top && card.bottom <= outer.bottom, `block ${block.i} in ${block.parent}`);
  }
  // Cells of one row do not touch.
  assert.ok(l.cards[11].right < l.cards[12].left);
});

test("a long line wraps after a space, a word longer than a line where the line is full, and no character is lost", () => {
  const words = "Phileas Fogg bet £20,000 that he can go round the world in eighty days, and nobody believes him.";
  const long = pageOf(`${words}\n${"x".repeat(100)}\nend`, []);
  const l = layersOf(long);
  const rows = l.tops.slice(0, -1).map((_, r) => l.cells.filter((c) => c.row === r).map((c) => c.ch).join(""));
  assert.deepEqual(rows, ["Phileas Fogg bet £20,000 that he can go ", "round the world in eighty days, and nobody ", "believes him.", "x".repeat(44), "x".repeat(44), "x".repeat(12), "end"]);
  for (const row of rows) assert.ok(row.trimEnd().length <= 44);
  const end = l.cells[l.cells.length - 3];
  assert.equal(new TextDecoder().decode(long.bytes.subarray(end.byte)), "end", "the bytes go on after a wrapped line");
});

test("a flag and an emoji are two cells wide, whichever way they are written", () => {
  const l = layersOf(pageOf("\u{1f1eb}\u{1f1f7}a\u{1f9f3}b\u4e2dc", []));
  assert.deepEqual(l.cells.map((c) => [c.ch, c.col, c.wide]), [["\u{1f1eb}\u{1f1f7}", 0, 2], ["a", 2, 1], ["\u{1f9f3}", 3, 2], ["b", 5, 1], ["\u4e2d", 6, 2], ["c", 8, 1]]);
});

test("a table that is wider than a line sets the width, so that its columns stay", () => {
  const row = `| ${"a".repeat(30)} | ${"b".repeat(30)} |`;
  const l = layersOf(pageOf(`${row}\n|---|---|\n${row}`, []));
  assert.equal(l.width, row.length * CELL);
  assert.equal(l.tops.length, 4);
});

test("a tab goes to the next tab stop and is one byte, so the cards after it are where their words are", () => {
  const text = "- bag\n\t- two shirts\n1.\tred";
  const at = (words: string): { start: number; end: number } => ({ start: text.indexOf(words), end: text.indexOf(words) + words.length });
  const l = layersOf(pageOf(text, [{ kind: "paragraph", depth: 0, ...at("two shirts") }, { kind: "paragraph", depth: 0, ...at("red") }]));
  const on = (i: number) => l.cells.filter((c) => c.block === i);
  assert.equal(on(0).map((c) => c.ch).join(""), "two shirts");
  assert.deepEqual([on(0)[0].col, on(1)[0].col], [6, 4], "four columns for the tab before the item, two for the one after its number");
  assert.equal(on(1).map((c) => c.ch).join(""), "red");
});

test("tabs, carriage returns, wide characters and joined emoji keep their bytes and their cells", () => {
  const l = layersOf(pageOf("\ta\r\n日本 b\r\n👩‍🚀c", []));
  const find = (ch: string): [number, number, number] => {
    const c = l.cells.find((x) => x.ch === ch);
    if (!c) throw new Error(`no ${ch}`);
    return [c.byte, c.row, c.col];
  };
  assert.deepEqual(find("b"), [4 + 7, 1, 5]);
  assert.deepEqual(find("c"), [4 + 10 + 11, 2, 2]);
  assert.equal(l.cells.filter((c) => c.row === 2).length, 2, "an astronaut is one character");
});

test("seen from the front a card is where its text is; turned, it moves to the right by its level", () => {
  const front = { turn: 0, apart: 40 };
  assert.deepEqual(project(front, 10, 20, 0), [10, 20]);
  assert.deepEqual(matrixAt(front, 200).map((x) => +x.toFixed(9)), [1, 0, 0, 1, 0, 0]);
  const side = { turn: 40, apart: 40 };
  const [a, , , d, e, f] = matrixAt(side, 40);
  assert.ok(Math.abs(a - Math.cos((40 * Math.PI) / 180)) < 1e-12);
  assert.equal(d, 1, "a page keeps its height");
  assert.ok(e > 25 && e < 26 && f < 0, `${e}, ${f}`);
  // A card goes along its line, and above it by less than a fifth of the line for each level.
  const along = project(side, e / a, 0, 0);
  assert.ok(Math.abs(along[0] - e) < 1e-9 && along[1] - f > 0 && along[1] - f < LINE / 5, `${along[1] - f}`);
  // The map of a card and the projection of its points are one thing.
  const m = matrixAt(side, 120);
  const [x, y] = [33, 44];
  const [px, py] = project(side, x, y, 120);
  assert.ok(Math.abs(m[0] * x + m[2] * y + m[4] - px) < 1e-9 && Math.abs(m[1] * x + m[3] * y + m[5] - py) < 1e-9);
});

test("the extent holds every corner of every card up to its level, and grows with the level", () => {
  const l = layersOf(PAGE);
  const look = { turn: 40, apart: 40 };
  let last = extentOf(l, look, 0);
  for (let level = 1; level <= l.levels; level++) {
    const e = extentOf(l, look, level);
    assert.ok(e.right >= last.right && e.left <= last.left && e.top <= last.top && e.bottom >= last.bottom, `level ${level}`);
    last = e;
  }
  for (const c of l.cards) {
    const [x, y] = project(look, c.right, c.top, c.level * look.apart);
    assert.ok(x <= last.right && y >= last.top);
  }
});

test("a page longer than the picture is drawn from its start, and a block below it has no card", () => {
  const text = Array.from({ length: 60 }, (_, i) => `line ${i}`).join("\n\n");
  const starts = Array.from({ length: 60 }, (_, i) => text.indexOf(`line ${i}`));
  const l = layersOf(pageOf(text, starts.map((start, i) => ({ kind: "paragraph", depth: 0, start, end: start + `line ${i}`.length }))));
  assert.deepEqual([l.whole, l.lines, l.tops.length - 1], [false, 119, 40]);
  assert.ok(l.cards[19] && !l.cards[20], "the 40 lines hold 20 paragraphs");
  assert.equal(l.cells.at(-1)?.row, 38, "the 40th line is empty");
});

test("a line of the page that wraps takes several of the picture's 40, and the picture can end inside it", () => {
  // 88 characters in lines of 44: two lines of the picture each.
  const line = (i: number): string => `${String(i).padStart(2, "0")}${"x".repeat(86)}`;
  const text = Array.from({ length: 21 }, (_, i) => line(i)).join("\n");
  const page = pageOf(text, Array.from({ length: 21 }, (_, i) => ({ kind: "paragraph", depth: 0, start: i * 89, end: i * 89 + 88 })));
  const l = layersOf(page);
  assert.deepEqual([l.whole, l.lines, l.tops.length - 1, l.height], [false, 21, 40, 40 * LINE]);
  assert.deepEqual([l.cards.length, Math.max(...l.cells.map((c) => c.block))], [20, 19]);
  // One line more over them, and the last paragraph that is drawn is cut in half.
  const cut = layersOf(pageOf(`a\n${text}`, page.blocks.map((b) => ({ ...b, start: b.start + 2, end: b.end + 2 }))));
  assert.equal(cut.cells.filter((c) => c.block === 19).length, 44);
  assert.equal(cut.cards[19].bottom, cut.height - 1);
  // One long line is a page of its own.
  const long = layersOf(pageOf("y".repeat(44 * 50), [{ kind: "paragraph", depth: 0, start: 0, end: 44 * 50 }]));
  assert.deepEqual([long.whole, long.lines, long.cells.length], [false, 1, 44 * 40]);
  assert.equal(layersOf(pageOf("y".repeat(44 * 40), [])).whole, true);
});

test("a page with thousands of blocks is laid out at once", () => {
  const item = (i: number): string => `- item ${i}\n`;
  let start = 0;
  const found: BlockIn[] = [{ kind: "list", depth: 1, start: 0, end: 0 }];
  let text = "";
  for (let i = 0; i < 6000; i++) {
    found.push({ kind: "list_item", parent: 0, depth: 1, start, end: start + item(i).length - 1 });
    text += item(i);
    start += item(i).length;
  }
  found[0].end = start - 1;
  const before = performance.now();
  const l = layersOf(pageOf(text, found));
  assert.ok(performance.now() - before < 500, "in well under a second");
  assert.deepEqual([l.cards.length, l.whole], [41, false]);
});
