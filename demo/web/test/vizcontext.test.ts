// The passages of a page and the context of each (viz/context.ts), and
// what `run context` tells of two rankings (viz/contextstory.ts).

import assert from "node:assert/strict";
import { test } from "node:test";
import { pageOf, type BlockIn, type Page } from "../src/viz/blocktree.js";
import { inContext, kindOf, pageOfStretches, partsOf, passagesOf, ranked, type Passage } from "../src/viz/context.js";
import { climber, contextNote, contextRows, contextStory, f3, passageReads, rowsOf, ROWS, tableSays, type ContextDoc } from "../src/viz/contextstory.js";
import { plain } from "../src/viz/sentence.js";
import { PAGE, stretches, TEXT } from "./pagefixture.js";

const PASSAGES = passagesOf(PAGE);
const byText = (text: string): number => PASSAGES.findIndex((p) => p.alone === text);

/** A page of `parts`, one after another, each a kind with its parent and its words. */
function page(...parts: [kind: string, parent: number | undefined, words: string][]): Page {
  let text = "";
  const blocks: BlockIn[] = parts.map(([kind, parent, words]) => {
    const start = text.length;
    text += words;
    return { kind, parent, depth: 0, start, end: text.length };
  });
  // A block reaches to the end of the last one in it.
  for (let i = blocks.length - 1; i > 0; i--) {
    const up = blocks[i].parent;
    if (up !== undefined) blocks[up].end = Math.max(blocks[up].end, blocks[i].end);
  }
  return pageOf(text, blocks);
}

test("the stretches of a window give back every block of the page, its kind, its parent and its bytes", () => {
  const back = pageOfStretches(TEXT, stretches(PAGE));
  const shape = (p: Page) => p.blocks.map(({ kind, parent, start, end, level }) => ({ kind, parent, start, end, level }));
  assert.deepEqual(shape(back), shape(PAGE));
  // A page that comes in several windows has a stretch cut in two where one ends.
  assert.deepEqual(shape(pageOfStretches(TEXT, stretches(PAGE, [100, 200, 300, 400, 500, 600]))), shape(PAGE));
  assert.deepEqual(["Section", "TableRow", "LooseList", "Html"].map(kindOf), ["section", "table_row", "loose_list", "html"]);
});

test("an empty cell is in no stretch, and keeps its place in the row", () => {
  const cells = page(
    ["table", undefined, ""],
    ["table_row", 0, "| "],
    ["table_cell", 1, "a"],
    ["table_cell", 1, "b"],
    ["table_cell", 1, "c"],
    ["table_row", 0, "| "],
    ["table_cell", 5, "1"],
    ["table_cell", 5, ""],
    ["table_cell", 5, "3"],
    ["table_row", 0, "| "],
    ["table_cell", 9, ""],
    ["table_cell", 9, "5"],
    ["table_cell", 9, ""],
    ["paragraph", undefined, "end"],
  );
  const back = pageOfStretches(cells.text, stretches(cells));
  assert.deepEqual(back.blocks.map((b) => [b.kind, b.parent]), cells.blocks.map((b) => [b.kind, b.parent]));
  assert.deepEqual(passagesOf(back).map(inContext), ["a: 1, c: 3", "b: 5", "end"]);
  // Without a row before it, a missing number is no empty cell.
  assert.throws(() => pageOfStretches("ab", [{ start: 0, end: 1, around: [{ label: "Paragraph", item: 0 }] }, { start: 1, end: 2, around: [{ label: "Paragraph", item: 2 }] }]), { message: "the window has no text of block 1" });
});

test("the passages are the paragraphs, the code and the rows of a table under its first", () => {
  assert.equal(PASSAGES.length, 14, "6 paragraphs and 8 legs");
  assert.deepEqual(PASSAGES.map((p) => p.block), [2, 10, 14, 18, 22, 26, 30, 34, 38, 46, 49, 51, 53, 55]);
  const kinds = page(["heading", undefined, "# T "], ["paragraph", undefined, "one\n two"], ["code", undefined, "run it"], ["html", undefined, "<b>"], ["paragraph", undefined, "  "]);
  assert.deepEqual(passagesOf(kinds).map((p) => p.alone), ["one two", "run it"], "on one line, and nothing for a paragraph with no words");
});

test("a passage has its headings and the items it is in in front, and a row the names of its columns", () => {
  const sent = (text: string) => inContext(PASSAGES[byText(text)]);
  assert.equal(sent("two shirts"), "Around the World in Eighty Days > The luggage > Mr. Fogg's carpet bag > two shirts");
  // The first paragraph of an item is what the item is called: it does not go in front of itself.
  assert.equal(sent("Mr. Fogg's carpet bag"), "Around the World in Eighty Days > The luggage > Mr. Fogg's carpet bag");
  assert.equal(sent("| Yokohama | San Francisco | 22 |"), "Around the World in Eighty Days > The route > From: Yokohama, To: San Francisco, Days: 22");
  assert.equal(sent("Phileas Fogg bet £20,000 that he can do it."), "Around the World in Eighty Days > Phileas Fogg bet £20,000 that he can do it.");
  // A row with more cells than the first has no name for the last of them.
  const wide = page(["table", undefined, ""], ["table_row", 0, ""], ["table_cell", 1, "a"], ["table_row", 0, ""], ["table_cell", 3, "1"], ["table_cell", 3, "2"]);
  assert.deepEqual(passagesOf(wide).map(inContext), ["a: 1, 2"]);
});

test("the names of a row's columns are context, and the words of its cells are not", () => {
  const row = PASSAGES[byText("| Yokohama | San Francisco | 22 |")];
  assert.deepEqual(partsOf(row).map((p) => [p.context ? "context" : "own", p.text]), [["context", "From: "], ["own", "Yokohama, "], ["context", "To: "], ["own", "San Francisco, "], ["context", "Days: "], ["own", "22"]]);
  assert.deepEqual(partsOf(PASSAGES[byText("two shirts")]), [{ context: false, text: "two shirts" }]);
  // A header cell with no text gives its column no name.
  const legs = page(["table", undefined, ""], ["table_row", 0, "| "], ["table_cell", 1, ""], ["table_cell", 1, "Days"], ["table_row", 0, "| "], ["table_cell", 4, "Suez"], ["table_cell", 4, "7"]);
  assert.deepEqual(passagesOf(legs).map(inContext), ["Suez, Days: 7"]);
});

test("a row whose cells are all empty is no passage", () => {
  const rows = page(["table", undefined, ""], ["table_row", 0, "| "], ["table_cell", 1, "a"], ["table_row", 0, "| | |"], ["table_cell", 3, ""], ["table_row", 0, "| "], ["table_cell", 5, "1"]);
  assert.deepEqual(passagesOf(rows).map(inContext), ["a: 1"]);
});

test("the marks of a quote are no words of a passage in it", () => {
  const text = "> The bag\n> > is ready\n> > to go";
  const at = (words: string): { start: number; end: number } => ({ start: text.indexOf(words), end: text.indexOf(words) + words.length });
  const quote = pageOf(text, [
    { kind: "quote", depth: 1, start: 0, end: text.length },
    { kind: "paragraph", parent: 0, depth: 0, ...at("The bag") },
    { kind: "quote", parent: 0, depth: 2, ...at("> is ready\n> > to go") },
    { kind: "paragraph", parent: 2, depth: 0, ...at("is ready\n> > to go") },
  ]);
  assert.deepEqual(passagesOf(quote).map(inContext), ["The bag", "The bag > is ready to go"]);
});

test("a ranking goes from the highest cosine down, and equal ones keep their order", () => {
  assert.deepEqual(ranked([0.2, 0.9, 0.2, -0.1]), [
    { place: 2, cosine: 0.2 },
    { place: 1, cosine: 0.9 },
    { place: 3, cosine: 0.2 },
    { place: 4, cosine: -0.1 },
  ]);
});

// What the lesson's model gives for the lesson's question, in the order of the page.
const ALONE = [0.384, 0.079, 0.081, 0.113, 0.042, 0.127, 0.128, 0.0811, 0.091, 0.923, 0.023, 0.032, -0.051, -0.011];
const WITHIN = [0.304, -0.025, -0.015, 0.013, -0.038, 0.0271, 0.0272, -0.022, -0.0221, 0.732, 0.677, 0.645, 0.58, 0.532];
const doc = (alone: number[] = ALONE, within: number[] = WITHIN, passages: Passage[] = PASSAGES): ContextDoc => ({ query: "What is in Fogg's carpet bag?", passages, alone: ranked(alone), within: ranked(within) });

test("the story follows the passage that comes up the most, to one of the first three", () => {
  const d = doc();
  assert.equal(climber(d), byText("two shirts"));
  assert.deepEqual(contextStory(d).map((f) => plain(f.says)), [
    "Each passage is embedded by itself. Mr. Fogg's carpet bag comes first, and two shirts comes 12th of 14, with a cosine of 0.023.",
    "Now every passage gets its context in front: the headings of its sections, the list items and quotes it is in, and for a row of a table the names of its columns.",
    "With its context in front, two shirts comes 2nd, with a cosine of 0.677.",
  ]);
  // the same for Passepartout comes up more places, from the 14th to the 4th, which is not near enough to the top.
  const pack = byText("the same for Passepartout");
  assert.deepEqual([d.alone[pack].place, d.within[pack].place], [14, 4]);
  assert.deepEqual(contextStory(d).map((f) => [f.context, f.scored]), [[false, true], [true, false], [true, true]]);
});

test("a passage from further down is shown among the rows around it, under a gap", () => {
  const rows = rowsOf(doc().alone, byText("two shirts"));
  assert.equal(rows.length, ROWS);
  assert.deepEqual(rows.map((r) => (r === "gap" ? r : r.place)), [1, 2, 3, "gap", 11, 12, 13, 14], "the four things in the bag are the last four");
  const placed = (n: number) => ranked(Array.from({ length: n }, (_, i) => 1 - i / 40));
  const places = (seen: number, n = 20) => rowsOf(placed(n), seen).map((r) => (r === "gap" ? r : r.place));
  assert.deepEqual(places(7), [1, 2, 3, 4, 5, 6, 7, 8], "the last row that is shown without a gap");
  assert.deepEqual(places(8), [1, 2, 3, "gap", 8, 9, 10, 11]);
  assert.deepEqual(places(8, 9), [1, 2, 3, "gap", 6, 7, 8, 9], "at the end of the ranking the rows are over it");
  assert.deepEqual(places(19), [1, 2, 3, "gap", 17, 18, 19, 20]);
  assert.deepEqual(places(-1), [1, 2, 3, 4, 5, 6, 7, 8]);
  assert.deepEqual(rowsOf(ranked([0.1, 0.2]), -1).length, 2);
});

test("with no passage that comes up far, the story tells which one is first", () => {
  const few = PASSAGES.slice(0, 3);
  const third = (alone: number[], within: number[]) => plain(contextStory(doc(alone, within, few)).at(-1)!.says);
  assert.equal(third([0.5, 0.2, 0.1], [0.6, 0.3, 0.1]), "With its context in front, Phileas Fogg bet £20,000 that he can do it. still comes first. Its cosine goes from 0.500 to 0.600.");
  assert.equal(third([0.5, 0.2, 0.1], [0.3, 0.6, 0.1]), "With its context in front, | London | Suez | 7 | comes first, with a cosine of 0.600. Phileas Fogg bet £20,000 that he can do it. is now 2nd.");
  // A passage from the fourth place that comes first has climbed far enough to be the one the story follows.
  assert.equal(plain(contextStory(doc([0.5, 0.4, 0.3, 0.2], [0.1, 0.2, 0.3, 0.4], PASSAGES.slice(0, 4))).at(-1)!.says), "With its context in front, | Bombay | Calcutta | 3 | comes first, with a cosine of 0.400.");
});

test("a passage that was first and falls far is still in the last frame", () => {
  // The first of 14 falls to the last place, and every other one comes up by one.
  const alone = PASSAGES.map((_, i) => 1 - i / 20);
  const within = alone.map((v, i) => (i ? v : -1));
  const last = contextStory(doc(alone, within)).at(-1)!;
  assert.equal(plain(last.says), "With its context in front, | London | Suez | 7 | comes first, with a cosine of 0.950. Phileas Fogg bet £20,000 that he can do it. is now 14th.");
  assert.deepEqual(last.rows.map((r) => (r === "gap" ? r : r.place)), [1, 2, 3, "gap", 11, 12, 13, 14]);
  assert.equal((last.rows.at(-1) as { passage: number }).passage, 0);
});

test("a page with nothing to put in front of its passages is told in one frame", () => {
  const plainPage = passagesOf(page(["paragraph", undefined, "one"], ["paragraph", undefined, "two"]));
  const frames = contextStory(doc([0.1, 0.4], [0.1, 0.4], plainPage));
  assert.deepEqual(frames.map((f) => plain(f.says)), ["Each passage is embedded by itself. two comes first. Nothing on this page goes in front of a passage, so there is only one ranking. Put a heading over the text and run both blocks again to see the second."]);
  assert.equal(frames[0].context, false);
});

test("the reading line has the text that is sent, its cosine and its place", () => {
  const i = byText("two shirts");
  assert.equal(plain(passageReads(doc(), i, false)), "Sent to the model: two shirts. Its cosine to the question is 0.023, and it comes 12th of 14.");
  assert.equal(
    plain(passageReads(doc(), i, true)),
    "Sent to the model: Around the World in Eighty Days > The luggage > Mr. Fogg's carpet bag > two shirts. Its cosine is 0.677, and it comes 2nd of 14. By itself it came 12th, with 0.023.",
  );
  // The frame between the two rankings has the context, and still the first ranking's scores.
  assert.equal(
    plain(passageReads(doc(), i, true, false)),
    "Sent to the model: Around the World in Eighty Days > The luggage > Mr. Fogg's carpet bag > two shirts. By itself it came 12th of 14, with a cosine of 0.023.",
  );
});

test("a long passage is cut in the reading line, which keeps room for the longest of them", () => {
  const long = passagesOf(page(["paragraph", undefined, "word ".repeat(200)]));
  const says = plain(passageReads(doc([0.5], [0.5], long), 0, true));
  assert.match(says, /^Sent to the model: (word )+word… Its cosine is 0\.500/);
  assert.ok(says.length < 320, String(says.length));
});

test("the table has every passage, in the order of the ranking in context", () => {
  const rows = contextRows(doc());
  assert.equal(rows.length, 14);
  assert.deepEqual(rows.slice(0, 2).map((r) => r.cells), [
    ["Mr. Fogg's carpet bag", "Around the World in Eighty Days > The luggage", "1", "0.923", "1", "0.732"],
    ["two shirts", "Around the World in Eighty Days > The luggage > Mr. Fogg's carpet bag", "12", "0.023", "2", "0.677"],
  ]);
  assert.equal(contextNote(doc(), "potion-base-8M", "CPU"), "14 passages from the graph, embedded by potion-base-8M on CPU.");
  assert.equal(contextNote({ ...doc(), passages: PASSAGES.slice(0, 1) }, "m", ""), "1 passage from the graph, embedded by m.");
  assert.equal(tableSays(doc()), "The 14 passages, in the order of the ranking in context");
  assert.equal(tableSays({ ...doc(), passages: PASSAGES.slice(0, 1) }), "The one passage of the page");
});

test("a cosine that rounds to nothing has no minus sign", () => {
  assert.deepEqual([0.12345, -0.0004, -0.0006, 1].map(f3), ["0.123", "0.000", "-0.001", "1.000"]);
});
