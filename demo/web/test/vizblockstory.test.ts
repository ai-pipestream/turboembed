// What `run blocks` tells of a page: the sentences and frames of the
// lesson's own page, held word for word, and of pages with other shapes.

import assert from "node:assert/strict";
import { test } from "node:test";
import { pageOf, textAt, type BlockIn } from "../src/viz/blocktree.js";
import { blockReads, blockRow, blockStory, HEADINGS, innermost, pageNote, tableSays } from "../src/viz/blockstory.js";
import { layersOf } from "../src/viz/pagelayers.js";
import { code, plain } from "../src/viz/sentence.js";
import { PAGE } from "./pagefixture.js";

/** A page of one-byte blocks: only the tree they form counts. */
const tree = (...blocks: [kind: string, parent?: number][]) => pageOf("a", blocks.map(([kind, parent]): BlockIn => ({ kind, parent, depth: 0, start: 0, end: 1 })));
const story = (page: Parameters<typeof blockStory>[0]) => blockStory(page, layersOf(page));
const told = (page: Parameters<typeof blockStory>[0]): string[] => story(page).map((f) => plain(f.says));

test("the lesson's page comes apart level by level, and the last frame says what its innermost block is part of", () => {
  assert.deepEqual(told(PAGE), [
    "The page is a text of 24 lines and 645 bytes. So far that is all a program knows about it.",
    "The heading Around the World in Eighty Days opens a section: the heading and everything under it. Here that is the whole page.",
    "Inside it are 2 sections, 1 heading and 1 paragraph.",
    "Inside those are 2 headings, 1 list and 1 table.",
    "Inside those are 1 list item and 9 table rows.",
    "Inside those are 1 paragraph, 1 list and 27 table cells. The list is part of the item Mr. Fogg's carpet bag.",
    "Inside those are 4 list items.",
    "Inside those are 4 paragraphs.",
    "two shirts is part of Mr. Fogg's carpet bag, The luggage and Around the World in Eighty Days.",
  ]);
  const frames = story(PAGE);
  assert.deepEqual(frames.map((f) => f.level), [0, 1, 2, 3, 4, 5, 6, 7, 7]);
  assert.deepEqual(frames.map((f) => f.lit), [null, null, null, null, null, null, null, null, 49]);
  assert.equal(innermost(PAGE, layersOf(PAGE))?.i, 49, "the first block on the highest level");
});

test("the words of the page stand in the sentences as code", () => {
  const last = story(PAGE).at(-1)!.says;
  assert.deepEqual(last.filter((part) => typeof part !== "string"), ["two shirts", "Mr. Fogg's carpet bag", "The luggage", "Around the World in Eighty Days"].map((words) => code(words)));
});

test("a page with no heading over it all says which blocks are in no other", () => {
  assert.deepEqual(told(tree(["paragraph"], ["paragraph"], ["code"])), ["The page is a text of 1 line and 1 byte. So far that is all a program knows about it.", "3 blocks are in no other: 2 paragraphs and 1 code block."]);
  assert.deepEqual(told(tree(["list"], ["list_item", 0], ["list_item", 0]))[1], "One block is in no other: 1 list.");
  assert.deepEqual(told(tree(["paragraph"], ["quote"], ["paragraph", 1]))[2], "Inside them is 1 paragraph.");
});

test("a page longer than the picture is told as deep as the picture goes", () => {
  // The innermost block is on line 61, and the picture ends with line 40.
  const lines = [...Array.from({ length: 30 }, (_, i) => [`line ${i}`, ""]).flat(), "- a", "  - b"];
  const text = lines.join("\n");
  const at = (words: string): { start: number; end: number } => ({ start: text.indexOf(words), end: text.indexOf(words) + words.length });
  const page = pageOf(text, [
    ...Array.from({ length: 30 }, (_, i): BlockIn => ({ kind: "paragraph", depth: 0, ...at(`line ${i}\n`) })),
    { kind: "list", depth: 1, ...at("- a\n  - b") },
    { kind: "list_item", parent: 30, depth: 1, ...at("- a\n  - b") },
    { kind: "paragraph", parent: 31, depth: 0, ...at("a\n") },
    { kind: "list", parent: 31, depth: 2, ...at("- b") },
  ]);
  assert.equal(page.levels, 3);
  assert.deepEqual(told(page), [
    `The page is a text of 62 lines and ${text.length} bytes. So far that is all a program knows about it. The picture shows the start of it, and the counts are for the whole page.`,
    "31 blocks are in no other: 30 paragraphs and 1 list.",
  ]);
  assert.deepEqual(story(page).map((f) => [f.level, f.lit]), [[0, null], [1, null]]);
});

test("a cell with no text has no card, so it is never the block that the last frame is about", () => {
  const page = pageOf("| a | |\n|---|---|\n| | b |", [
    { kind: "table", depth: 0, start: 0, end: 25 },
    { kind: "table_row", parent: 0, depth: 0, start: 0, end: 7 },
    { kind: "table_cell", parent: 1, depth: 0, start: 6, end: 6 },
    { kind: "table_cell", parent: 1, depth: 0, start: 2, end: 3 },
  ]);
  assert.equal(innermost(page, layersOf(page))?.i, 3);
  assert.equal(told(page).at(-1), "On top is a, a table cell. Behind it are 2 blocks.");
});

test("an innermost block with no title around it counts the blocks behind", () => {
  // A cell of a table that is under no heading: nothing around it has words of its own.
  assert.equal(told(tree(["table"], ["table_row", 0], ["table_cell", 1])).at(-1), "On top is a, a table cell. Behind it are 2 blocks.");
  assert.equal(told(tree(["list"], ["list_item", 0])).at(-1), "On top is a, a list item. Behind it is 1 block.");
});

test("a title is not part of the section it names", () => {
  const page = pageOf("# Tea", [
    { kind: "section", depth: 1, start: 0, end: 5 },
    { kind: "heading", parent: 0, depth: 1, start: 0, end: 5 },
  ]);
  assert.equal(told(page).at(-1), "On top is Tea, a heading. Behind it is 1 block.");
});

test("a page with nothing inside its blocks ends with them", () => {
  assert.deepEqual(story(tree(["paragraph"])).map((f) => [f.level, f.lit]), [[0, null], [1, null]], "a block that is in no other is part of nothing");
});

test("a section that is not the whole page is not said to be", () => {
  const section = (text: string): string => {
    const at = { start: text.indexOf("# Tea"), end: text.indexOf("# Tea") + 5 };
    return told(pageOf(text, [{ kind: "section", depth: 1, ...at }, { kind: "heading", parent: 0, depth: 1, ...at }]))[1];
  };
  assert.equal(section("# Tea"), "The heading Tea opens a section: the heading and everything under it. Here that is the whole page.");
  assert.equal(section("\n# Tea\n\n"), "The heading Tea opens a section: the heading and everything under it. Here that is the whole page.", "empty lines are no part that is missing");
  assert.equal(section("---\ntitle: Tea time\n---\n\n# Tea"), "The heading Tea opens a section: the heading and everything under it. The lines outside it are in no block.", "front matter");
  assert.equal(section("# Tea\n\n***"), "The heading Tea opens a section: the heading and everything under it. The lines outside it are in no block.", "a rule after the last block");
});

test("the marks of a quote are no words of what is in it", () => {
  const quote = pageOf("> one\n> two", [
    { kind: "quote", depth: 1, start: 0, end: 11 },
    { kind: "paragraph", parent: 0, depth: 0, start: 2, end: 11 },
  ]);
  assert.equal(told(quote).at(-1), "On top is one two, a paragraph. Behind it is 1 block.");
  assert.equal(plain(blockReads(quote, 1)), "quote \u203a paragraph one two: bytes 2 to 11.");
});

test("two lists inside items are counted and not told, and one of several is told as one of them", () => {
  const says = told(tree(["list"], ["list_item", 0], ["paragraph", 1], ["list", 1], ["list_item", 0], ["paragraph", 4], ["list", 4]))[3];
  assert.equal(says, "Inside those are 2 paragraphs and 2 lists.");
  // A list in an item, and one in a quote on the same level.
  const both = told(tree(["list"], ["list_item", 0], ["paragraph", 1], ["list", 1], ["quote"], ["quote", 4], ["list", 5]))[3];
  assert.equal(both, "Inside those are 1 paragraph and 2 lists. One of the lists is part of the item a.");
});

test("the reading line gives the way to a block from the whole page, and its bytes", () => {
  assert.equal(plain(blockReads(PAGE, 49)), "section Around the World in Eighty Days › section The luggage › list › list item Mr. Fogg's carpet bag › list › list item › paragraph two shirts: bytes 550 to 560.");
  assert.equal(plain(blockReads(PAGE, 33)), "section Around the World in Eighty Days › section The route › table › table row | Yokohama | San Francisco | 22 | › table cell 22: bytes 418 to 420.");
  assert.equal(plain(blockReads(PAGE, 38)), "section Around the World in Eighty Days › section The route › table › table row | New York | London | 9 |: bytes 464 to 504.");
  assert.equal(plain(blockReads(PAGE, 4)), "section Around the World in Eighty Days \u203a section The route \u203a heading ## The route: bytes 81 to 93.", "a heading is as the page has it");
  // An item is named by its first paragraph, unless that comes next on the way.
  assert.equal(plain(blockReads(PAGE, 46)), "section Around the World in Eighty Days › section The luggage › list › list item › paragraph Mr. Fogg's carpet bag: bytes 524 to 545.");
  assert.equal(plain(blockReads(PAGE, 0)), "section Around the World in Eighty Days: bytes 0 to 645.");
  assert.equal(plain(blockReads(PAGE, 5)), "section Around the World in Eighty Days › section The route › table: bytes 95 to 504.");
});

test("a row of the table has what came over the wire for a block, and the first line of its text", () => {
  const row = (i: number) => blockRow(PAGE, PAGE.blocks[i]);
  assert.deepEqual(row(0), ["0", "section", "", "1", "0..645", "# Around the World in Eighty Days"]);
  assert.deepEqual(row(49), ["49", "paragraph", "48", "0", "550..560", "two shirts"]);
  assert.deepEqual(row(47), ["47", "list", "45", "2", "548..645", "- two shirts"]);
  assert.ok(PAGE.blocks.every((b) => blockRow(PAGE, b).length === HEADINGS.length));
  assert.equal(tableSays(PAGE), "The 56 blocks, one per row, in the order of the text: 3 sections, 3 headings, 6 paragraphs, 2 lists, 5 list items, 1 table, 9 table rows and 27 table cells");
});

test("the line over the figure has the sizes", () => {
  assert.equal(pageNote(PAGE, 3260), "645 bytes of Markdown, 56 blocks nested 7 deep, and a document graph of 3,260 bytes.");
  assert.equal(pageNote(tree(["paragraph"], ["paragraph"]), 90), "1 byte of Markdown, 2 blocks, and a document graph of 90 bytes.");
});

test("a block that starts with U+FEFF keeps it", () => {
  assert.equal(textAt(pageOf("\ufeffFogg", []), 0, 7), "\ufeffFogg");
});
