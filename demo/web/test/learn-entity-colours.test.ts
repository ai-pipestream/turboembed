import { test } from "node:test";
import assert from "node:assert/strict";
import { entitySlots, stretches } from "../src/learn/runs/entities.js";

test("a ninth entity label wraps with the marks, in reading order", () => {
  const text = "ABCDEFGHIJ";
  const kinds = ["person", "place", "work", "org", "tool", "star", "river", "animal", "ship", "person"];
  const mentions = kinds.map((kind, i) => ({ start: i, end: i + 1, text: text[i], kind, canonical: "" }));
  const slots = entitySlots(stretches(text, mentions.reverse()));
  assert.equal(slots.size, 9);
  assert.equal(slots.get("person"), 0);
  assert.equal(slots.get("animal"), 7);
  assert.equal(slots.get("ship"), 0);
});
