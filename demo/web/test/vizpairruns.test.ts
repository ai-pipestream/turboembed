// The pairs of a `run embed` block: the first one stays for comparison.
import assert from "node:assert/strict";
import { test } from "node:test";
import { added, along, compared, type PairRun } from "../src/viz/pairruns.js";
import { plain } from "../src/viz/sentence.js";

const run = (a: string, b: string, cosine: number, model = "potion"): PairRun => ({ model, texts: [a, b], cosine });
const FIRST = run("The train left at noon.", "The express departed at midday.", 0.4);
const OTHER = run("The train left at noon.", "The cat slept on the mat.", -0.033);

test("the first pair stays first, a repeated one moves to the end, and six are kept", () => {
  let runs = added([], FIRST);
  runs = added(runs, OTHER);
  assert.deepEqual(runs, [FIRST, OTHER]);
  assert.deepEqual(added(runs, FIRST), [FIRST, OTHER], "the first pair again adds no row");
  for (let i = 0; i < 8; i++) runs = added(runs, run("a", String(i), i / 10));
  assert.equal(runs.length, 6);
  assert.equal(runs[0], FIRST);
  assert.equal(runs.at(-1)!.texts[1], "7");
  const again = added(runs, runs[2]);
  assert.equal(again.length, 6);
  assert.equal(again.at(-1), runs[2]);
});

test("what changed is said, and a new model makes two scores incomparable", () => {
  assert.equal(plain(compared(FIRST, OTHER)), "You changed the second sentence. The score went from 0.400 to -0.033.");
  assert.equal(plain(compared(FIRST, FIRST)), "This is your first pair again, with the same 0.400.");
  assert.ok(plain(compared(FIRST, { ...FIRST, model: "minilm", cosine: 0.7 })).startsWith("The sentences are the same and the model is another one."));
  assert.ok(plain(compared(FIRST, run("a", "b", 0.1))).startsWith("You changed both sentences."));
  assert.ok(plain(compared(FIRST, { ...OTHER, model: "minilm" })).endsWith("You changed the model too, so the two scores don't compare."));
});

test("a score stands on the scale from -0.2 to 1 and never beside it", () => {
  assert.deepEqual([along(-0.9), along(-0.2), Math.round(along(0.4)), along(1), along(1.0000001)], [0, 0, 50, 100, 100]);
});
