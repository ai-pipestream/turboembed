// The frames of `run relations`: arrows one at a time, equal names in one
// row, and the walk that no sentence has.
import assert from "node:assert/strict";
import { test } from "node:test";
import type { Mention, Relation } from "../src/viz/entities.js";
import { apart, arrowReads, arrowRows, homes, relationStory, walk, type RelationDoc } from "../src/viz/relationstory.js";
import { plain } from "../src/viz/sentence.js";

const TEXT = "Maya Chen founded Birch Labs in London. Birch Labs is based in Paris.";
const NAMES: [string, string][] = [["Maya Chen", "person"], ["Birch Labs", "organization"], ["London", "location"], ["Birch Labs", "organization"], ["Paris", "location"]];
function mentions(): Mention[] {
  let from = 0;
  return NAMES.map(([text, kind]) => {
    const start = TEXT.indexOf(text, from);
    from = start + text.length;
    return { start, end: from, text, kind, canonical: "" };
  });
}
const arrow = (subject: number, kind: string, object: number, score?: number): Relation => ({ subject, kind, object, score }) as Relation;
const DOC: RelationDoc = { mentions: mentions(), sentences: [0, 0, 0, 1, 1], arrows: [arrow(0, "founded", 1, 1), arrow(3, "based in", 4, 1)] };
const says = (doc: RelationDoc): string[] => relationStory(doc).map((f) => plain(f.says));

test("names, one arrow at a time, one row for Birch Labs, and then the walk", () => {
  const frames = relationStory(DOC);
  assert.deepEqual(frames.map((f) => [f.arrows, f.now, f.joined]), [[0, null, false], [1, 0, false], [2, 1, false], [2, null, true], [2, null, true]]);
  assert.deepEqual(frames[4].walk, [0, 1]);
  assert.equal(says(DOC)[2], "[3] Birch Labs, based in, [4] Paris. It scores 1.000.");
  assert.ok(says(DOC)[3].startsWith("[1] and [3] are both “Birch Labs”."), says(DOC)[3]);
  assert.equal(says(DOC)[4], "Now you can walk: Maya Chen, founded, Birch Labs, based in, Paris. No sentence says that in one go. “London” has no arrow at all.");
});

test("the two mentions of one name have one home, and London is apart", () => {
  assert.deepEqual(homes(DOC), [0, 1, 2, 1, 4]);
  assert.deepEqual(walk(DOC), [0, 1]);
  assert.deepEqual(apart(DOC), ["London"]);
});

test("two arrows of one mention are no discovery, and neither is the way back", () => {
  assert.equal(walk({ ...DOC, arrows: [arrow(0, "founded", 1), arrow(1, "based in", 2)] }), null);
  assert.equal(walk({ ...DOC, arrows: [arrow(0, "founded", 1), arrow(3, "founded by", 0)] }), null);
});

test("no names, no arrows and too many arrows for a frame each", () => {
  assert.deepEqual(says({ mentions: [], sentences: [], arrows: [] }), ["The first model finds no names here, so there is nothing to join."]);
  assert.equal(says({ ...DOC, arrows: [] })[1], "The second model tries your labels on every two names of a sentence, and none of them scores 0.5.");
  const five = { ...DOC, arrows: [0, 1, 2, 3, 4].map((i) => arrow(i, "near", (i + 1) % 5, 0.6)) };
  assert.ok(says(five)[1].endsWith("draws 5 arrows."), says(five)[1]);
});

test("the reading line and the table, also for an arrow without a score", () => {
  assert.equal(plain(arrowReads(DOC, 1)), "[3] Birch Labs, based in, [4] Paris. Score 1.000, both in sentence 2.");
  assert.deepEqual(arrowRows({ ...DOC, arrows: [arrow(0, "founded", 1)] }), [["[0] Maya Chen", "founded", "[1] Birch Labs", "no score"]]);
});
