import assert from "node:assert/strict";
import { test } from "node:test";
import { learned } from "../src/learn/runs/drift.js";

test("only complete learned word lists can supply a fixed baseline", () => {
  const tsv = "# turbo-vocabulary 1\n# language=en\nterm\tkind\ttf\nkite\tterm\t2\n";
  assert.deepEqual(learned(tsv, 1n), ["kite"]);
  assert.throws(() => learned(tsv, 2n));
  assert.throws(() => learned("", 0n));
});
