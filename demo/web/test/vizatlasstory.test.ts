// The walk of `run atlas`: sections in reading order, the closest match of
// each with what came before, and then every section as one dot.
import assert from "node:assert/strict";
import { test } from "node:test";
import { begins, closest, dotReads, dotRows, heading, sectionsOf, walkStory, type AtlasDoc } from "../src/viz/atlasstory.js";
import { plain } from "../src/viz/sentence.js";

const LINES = ["# The railway\nThe morning train was late.", "We waited.", "# The harbour\nA boat came in.", "The tide had turned.", "# The return\nOur train was waiting."];
const TEXT = LINES.join("\n");
const starts = LINES.map((_, i) => LINES.slice(0, i).reduce((n, l) => n + l.length + 1, 0));
const dot = (from: number, to: number) => ({ start: starts[from], end: starts[to] + LINES[to].length, x: from, y: to });
/** The cosines of five chunks, row by row: 1-2, 1-3, 1-4, 1-5, 2-3, 2-4, 2-5, 3-4, 3-5, 4-5. */
const UPPER = [0.5, 0.34, 0.2, 0.779, 0.1, 0.15, 0.3, 0.6, 0.25, 0.4];
const DOC: AtlasDoc = { text: TEXT, chunks: [0, 1, 2, 3, 4].map((i) => dot(i, i)), upper: UPPER, sections: { dots: [dot(0, 1), dot(2, 3), dot(4, 4)], upper: [0.4, 0.876, 0.5] } };
const says = (doc: AtlasDoc): string[] => walkStory(doc).map((f) => plain(f.says));

test("each section meets what came before it, and the return is the closest yet", () => {
  const frames = walkStory(DOC);
  assert.deepEqual(frames.map((f) => [f.section, f.reached, f.pair]), [[null, 0, null], [0, 2, null], [1, 4, [2, 0]], [2, 5, [4, 0]], [null, 5, null]]);
  assert.equal(says(DOC)[2], "Then “The harbour”, chunks 3 to 4. The best match with anything before is 3 with 1, at 0.340.");
  assert.equal(says(DOC)[3], "Last comes “The return”, chunk 5. The best match with anything before is 5 with 1, at 0.779. That's the highest yet. Have we been here before?");
  assert.equal(says(DOC)[4], "Now take each section as one chunk. 5 dots become 3. The closest two are “The railway” and “The return”, at 0.876.");
  assert.ok(frames.at(-1)!.gathered);
});

test("a last section that is further away gets no question", () => {
  const upper = [...UPPER];
  upper[3] = 0.3;
  upper[9] = 0.2;
  assert.ok(!says({ ...DOC, upper })[3].includes("before?"), says({ ...DOC, upper })[3]);
});

test("without sections, or when they leave a chunk out, the walk is one frame", () => {
  for (const sections of [null, { dots: [dot(0, 1), dot(2, 3)], upper: [0.4] }]) {
    const doc = { ...DOC, sections };
    assert.deepEqual(sectionsOf(doc), []);
    assert.equal(says(doc).length, 2);
    // 1 and 2 follow one another, so their match is no news.
    assert.ok(says(doc)[1].endsWith("The closest two that don't follow one another are 1 and 5, with 0.779."), says(doc)[1]);
  }
  const two = { ...DOC, chunks: DOC.chunks.slice(0, 2), upper: [0.5], sections: null };
  assert.equal(says(two)[1], "The line joins the chunks in the order you read them.");
});

test("a chunk is named by the words under its heading, a section by its heading or its number", () => {
  assert.equal(begins(TEXT, DOC.chunks[0]), "The morning train was…");
  assert.equal(begins(TEXT, DOC.chunks[1]), "We waited.");
  assert.deepEqual([heading(DOC, 0), heading({ ...DOC, sections: { dots: [dot(1, 1)], upper: [] } }, 0)], ["“The railway”", "section 1"]);
});

test("the closest of each chunk, in the line and in the table", () => {
  assert.deepEqual(closest(DOC, 3), { at: 2, cosine: 0.6 });
  assert.equal(plain(dotReads(DOC, 4)), "Chunk 5, “Our train was waiting.” Its closest is chunk 1, at 0.779.");
  assert.deepEqual(dotRows(DOC)[1], ["2", "We waited.", "1", "0.500"]);
});
