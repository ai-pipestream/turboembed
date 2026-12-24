// The licence text in the scroll box of `run models` is the repository's
// own copy, byte for byte, so the two cannot drift apart.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { TEXTS } from "../src/learn/licencetexts.js";

// build-web.sh runs the tests from the repository root.
const FILE = "analysis/depparse/tests/data/UD-English-LICENSE.txt";

test("the page carries CC BY-SA 4.0 and no other licence text", () => {
  assert.deepEqual(Object.keys(TEXTS), ["CC-BY-SA-4.0"]);
});

test("the CC BY-SA 4.0 text is the repository's file, byte for byte", () => {
  const want = readFileSync(FILE);
  const got = new TextEncoder().encode(TEXTS["CC-BY-SA-4.0"]);
  assert.equal(got.length, want.length);
  assert.equal(got.length, 20012);
  assert.ok(got.every((b, i) => b === want[i]), "the text differs from the file");
});
