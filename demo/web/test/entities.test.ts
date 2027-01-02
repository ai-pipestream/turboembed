import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { PLACE_SCORE, finest, gather, isDoubtful, kindSlots, layout, link, loops, sentenceAt, together, within, type Mention } from "../src/viz/entities.js";

const m = (text: string, kind: string, start: number, canonical = ""): Mention => ({ start, end: start + text.length, kind, canonical, text });

test("mentions of one name and kind are one entity, whatever the case or composition", () => {
  const all = [m("Köln", "location", 0), m("London", "location", 10), m("KÖLN", "location", 20), m("London", "person", 30), m("köln", "location", 40)];
  const { entities, of } = gather(all);
  assert.deepEqual(entities.map((e) => [e.name, e.kind, e.mentions.length]), [["Köln", "location", 3], ["London", "location", 1], ["London", "person", 1]]);
  assert.deepEqual(of, [0, 1, 0, 2, 0]);
});

test("a canonical name gathers different spellings and names the entity", () => {
  const { entities } = gather([m("Lovelace", "person", 0, "Ada Lovelace"), m("Ada Lovelace", "person", 20, "Ada Lovelace")]);
  assert.deepEqual(entities.map((e) => [e.name, e.mentions]), [["Ada Lovelace", [0, 1]]]);
});

test("relations between mentions become edges between entities, counted once per pair and kind", () => {
  const of = [0, 1, 0, 2];
  const edges = link([{ subject: 0, object: 1, kind: "works for", score: 0.6 }, { subject: 2, object: 1, kind: "works for", score: 0.9 }, { subject: 0, object: 2, kind: "is", score: 0.6 }, { subject: 2, object: 0, kind: "is", score: 0.8 }, { subject: 2, object: 2, kind: "invalid" }, { subject: 3, object: 9, kind: "lost" }], of);
  assert.deepEqual(edges, [{ from: 0, to: 1, kind: "works for", support: 2, score: 0.9 }, { from: 0, to: 0, kind: "is", support: 2, score: 0.8 }]);
});

test("relations between two mentions of one entity are listed one by one, in their own direction", () => {
  const of = [0, 1, 0, -1, -1];
  const there = { subject: 0, object: 2, kind: "knows", score: 0.6 };
  const back = { subject: 2, object: 0, kind: "knows" };
  const other = { subject: 0, object: 1, kind: "works for" };
  const all = [there, other, back, { subject: 2, object: 2, kind: "invalid" }, { subject: 3, object: 4, kind: "doubted" }, { subject: 7, object: 9, kind: "lost" }, { subject: 0, object: 9, kind: "lost" }];
  assert.deepEqual(within(all, of), [there, back]);
  assert.deepEqual(link(all, of).map((e) => [e.from, e.to, e.support]), [[0, 0, 2], [0, 1, 1]]);
  assert.deepEqual(link(all, of, false).map((e) => [e.from, e.to, e.support]), [[0, 1, 1]]);
});

test("loops leave a node's rim, come back to it and stay inside the box, clear of the node's name", () => {
  const [w, h, r] = [640, 320, 20];
  const middle = (c: [number, number][], i: 0 | 1): number => (c[0][i] + 3 * c[1][i] + 3 * c[2][i] + c[3][i]) / 8;
  for (const x of [46, 200, 320, 594]) {
    for (const y of [46, 160, 274]) {
      for (const below of [true, false]) {
        const all = loops([x, y], r, ["knows", "teaches"], [], w, h, below);
        const far = all.map(({ curve, label }) => {
          assert.ok(Math.abs(Math.hypot(curve[0][0] - x, curve[0][1] - y) - (r + 2)) < 1e-6);
          assert.ok(Math.abs(Math.hypot(curve[3][0] - x, curve[3][1] - y) - (r + 4)) < 1e-6);
          const [mx, my] = [middle(curve, 0), middle(curve, 1)];
          for (const [px, py] of [[mx, my], label]) assert.ok(px >= 0 && px <= w && py >= 0 && py <= h, `${px}, ${py}`);
          // The node's name is on the other side.
          assert.ok(below ? my <= y + 1 : my >= y - 1);
          return Math.hypot(mx - x, my - y);
        });
        assert.ok(far[1] > far[0]);
        assert.ok(all[1].label[1] - all[0].label[1] >= 12);
      }
    }
  }
  assert.deepEqual(loops([100, 100], r, [], [], w, h), []);
});

test("a loop turns away from the arrows that leave its node", () => {
  const [free] = loops([200, 160], 10, ["knows"], [], 640, 320);
  assert.equal(free.anchor, "start");
  const [turned] = loops([200, 160], 10, ["knows"], [[400, 160]], 640, 320);
  assert.ok(turned.label[0] < free.label[0]);
  assert.ok(turned.label[1] < free.label[1] || turned.anchor === "end");
  const [beside] = loops([200, 160], 10, ["knows"], [], 640, 320, true, [[260, 160]]);
  assert.ok(beside.label[1] < free.label[1]);
});

test("the layout is the same each time, inside its box, with linked nodes nearer than unlinked ones", () => {
  const edges = [{ from: 0, to: 1 }];
  const a = layout(4, edges, 600, 300);
  assert.deepEqual(a, layout(4, edges, 600, 300));
  assert.equal(a.every(([x, y]) => x >= 40 && x <= 560 && y >= 40 && y <= 260), true);
  const d = (i: number, j: number): number => Math.hypot(a[i][0] - a[j][0], a[i][1] - a[j][1]);
  assert.equal(d(0, 1) < d(2, 3), true);
  assert.deepEqual(layout(1, [], 600, 300), [[300, 150]]);
  assert.deepEqual(layout(0, [], 600, 300), []);
});

test("the finest spans are those that hold no other", () => {
  const got = finest([{ start: 0, end: 100 }, { start: 0, end: 40 }, { start: 40, end: 100 }, { start: 40, end: 100 }, { start: 5, end: 5 }]);
  assert.deepEqual(got, [{ start: 0, end: 40 }, { start: 40, end: 100 }]);
  assert.deepEqual(finest([{ start: 0, end: 9 }]), [{ start: 0, end: 9 }]);
});

test("a mention shows its sentence, or the text around it when no sentence holds it", () => {
  const text = "One here. Two there.";
  assert.equal(sentenceAt(text, [{ start: 0, end: 9 }, { start: 10, end: 20 }], 14), "Two there.");
  assert.equal(sentenceAt(text, [], 14), text);
});

test("kinds keep the slot of their first appearance, and past the cap share the last", () => {
  const s = kindSlots(["person", "location", "person", "work", "org"], 3);
  assert.deepEqual([...s], [["person", 0], ["location", 1], ["work", 2], ["org", 2]]);
});

test("entities in one sentence go together, counted by sentence", () => {
  const all = [m("Paris", "location", 0), m("Berlin", "location", 10), m("Paris", "location", 30), m("Berlin", "location", 40), m("Rome", "location", 45), m("Rome", "location", 70)];
  const { of } = gather(all);
  const pairs = together(all, of, [{ start: 0, end: 20 }, { start: 25, end: 60 }, { start: 60, end: 80 }]);
  const named = pairs.map((p) => `${p.from}-${p.to}:${p.count}`).sort();
  assert.deepEqual(named, ["0-1:2", "0-2:1", "1-2:1"]);
  assert.deepEqual(together(all, of, []), []);
});

test("an entity named twice in one sentence is counted once for that sentence", () => {
  // Paris twice and Berlin once in the first sentence, Paris twice alone in the second.
  const all = [m("Paris", "location", 0), m("Paris", "location", 8), m("Berlin", "location", 16), m("Paris", "location", 30), m("Paris", "location", 40)];
  const { of } = gather(all);
  const pairs = together(all, of, [{ start: 0, end: 25 }, { start: 25, end: 50 }]);
  assert.deepEqual(pairs, [{ from: 0, to: 1, count: 1 }]);
});

test("an unrelated node stays clear of the arrow and its label in the chapter graph", () => {
  const edges = [{ from: 1, to: 4 }, { from: 10, to: 9 }, { from: 2, to: 11 }, { from: 2, to: 12 }];
  const at = layout(13, edges, 640, 420, 46);
  const [x, y] = at[3];
  const [a, b] = at[1];
  const dx = at[4][0] - a, dy = at[4][1] - b;
  const t = Math.max(0, Math.min(1, ((x - a) * dx + (y - b) * dy) / (dx * dx + dy * dy)));
  assert.ok(Math.hypot(x - a - t * dx, y - b - t * dy) > 40);
});

test("a name that the place-name step doubts is of no entity, and the other mentions keep their positions", () => {
  const all = [{ ...m("Paris", "location", 0), doubtful: true }, m("Paris", "location", 10), m("Oslo", "location", 20)];
  const { entities, of } = gather(all);
  assert.deepEqual(entities.map((e) => [e.name, e.mentions]), [["Paris", [1]], ["Oslo", [2]]]);
  assert.deepEqual(of, [-1, 0, 1]);
  assert.deepEqual(link([{ subject: 0, object: 2, kind: "near" }, { subject: 1, object: 2, kind: "near" }], of), [{ from: 0, to: 1, kind: "near", support: 1, score: undefined }]);
  assert.deepEqual(together(all, of, [{ start: 0, end: 8 }, { start: 0, end: 30 }]), [{ from: 0, to: 1, count: 1 }]);
});

test("only a score of the place-name step below a place's is doubtful", () => {
  const got = [0.01, 0.79, 0.8, 0.94, 0, undefined].map((p) => isDoubtful("turbo-geo:names", p));
  assert.deepEqual(got, [true, true, false, false, false, false]);
  assert.equal(isDoubtful("turbo:gliner", 0.3), false);
  const crate = new TextDecoder().decode(readFileSync("analysis/layers/src/place_names.rs"));
  assert.equal(Number(/const PLACE_SCORE: f64 = ([0-9.]+);/.exec(crate)?.[1]), PLACE_SCORE);
});
