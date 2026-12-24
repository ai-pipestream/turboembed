// The mapping between views (viz/views.ts), held to the library's rules
// in analysis/core/src/text.rs (`map_at`, `span_to_parent`,
// `span_to_child`): every offset around a deletion, an insertion and a
// replacement on both sides, empty spans at deleted bytes, a span walked
// up two views and across a fork, the marks of the lesson's sample and
// of the folded sample, and the refusals.

import { test } from "node:test";
import assert from "node:assert/strict";
import { decode, mapSpan, marks, spanToChild, spanToParent, toChild, toParent, type Edit, type View } from "../src/viz/views.js";

const edit = (ps: number, pe: number, cs: number, ce: number): Edit => ({ parent: { start: ps, end: pe }, child: { start: cs, end: ce } });

/** The edits of `turbo:normalize` on the lesson's sample: (parent start, parent width, child start, child width). */
const CLEAN: [number, number, number, number][] = [
  [5, 2, 5, 0],
  [10, 2, 8, 0],
  [47, 2, 43, 1],
  [54, 3, 49, 2],
  [74, 2, 68, 0],
  [85, 2, 77, 1],
  [126, 2, 117, 1],
  [129, 2, 119, 1],
  [138, 3, 127, 2],
  [178, 6, 166, 2],
];
const runs = (rs: [number, number, number, number][]) => rs.map(([parentStart, parentWidth, childStart, childWidth]) => ({ parentStart, parentWidth, childStart, childWidth, count: 1 }));

test("decode unpacks a run of equal edits, each where the one before ends", () => {
  assert.deepEqual(decode([{ parentStart: 31, parentWidth: 3, childStart: 31, childWidth: 1, count: 3 }]), [edit(31, 34, 31, 32), edit(34, 37, 32, 33), edit(37, 40, 33, 34)]);
  assert.throws(() => decode([{ parentStart: 0, parentWidth: 1, childStart: 0, childWidth: 1, count: 0 }]), /holds no edit/);
  assert.throws(() => decode([{ parentStart: 0, parentWidth: 0, childStart: 0, childWidth: 0, count: 1 }]), /changes nothing/);
});

test("around a deletion (parent 5..7 became child 5..5), both ways and both sides", () => {
  const es = [edit(5, 7, 5, 5)];
  // [x, start, end] in child bytes for each parent offset.
  for (const [x, s, e] of [
    [4, 4, 4],
    [5, 5, 5],
    [6, 5, 5],
    [7, 5, 5],
    [8, 6, 6],
  ]) {
    assert.equal(toChild(es, x, "start"), s, `toChild ${x} start`);
    assert.equal(toChild(es, x, "end"), e, `toChild ${x} end`);
  }
  // At the deleted place a start goes after the deleted bytes and an end before them.
  for (const [x, s, e] of [
    [4, 4, 4],
    [5, 7, 5],
    [6, 8, 8],
  ]) {
    assert.equal(toParent(es, x, "start"), s, `toParent ${x} start`);
    assert.equal(toParent(es, x, "end"), e, `toParent ${x} end`);
  }
  // An empty span at the deleted bytes stays empty, before them.
  assert.deepEqual(spanToParent(es, { start: 5, end: 5 }), { start: 5, end: 5 });
  assert.deepEqual(spanToParent(es, { start: 0, end: 6 }), { start: 0, end: 8 });
  assert.deepEqual(spanToChild(es, { start: 6, end: 6 }), { start: 5, end: 5 });
  assert.deepEqual(spanToChild(es, { start: 0, end: 7 }), { start: 0, end: 5 });
});

test("around an insertion (parent 3..3 became child 3..5), both ways and both sides", () => {
  const es = [edit(3, 3, 3, 5)];
  for (const [x, s, e] of [
    [2, 2, 2],
    [3, 5, 3],
    [4, 6, 6],
  ]) {
    assert.equal(toChild(es, x, "start"), s, `toChild ${x} start`);
    assert.equal(toChild(es, x, "end"), e, `toChild ${x} end`);
  }
  for (const [x, s, e] of [
    [3, 3, 3],
    [4, 3, 3],
    [5, 3, 3],
    [6, 4, 4],
  ]) {
    assert.equal(toParent(es, x, "start"), s, `toParent ${x} start`);
    assert.equal(toParent(es, x, "end"), e, `toParent ${x} end`);
  }
  assert.deepEqual(spanToChild(es, { start: 3, end: 3 }), { start: 3, end: 3 });
  assert.deepEqual(spanToParent(es, { start: 4, end: 5 }), { start: 3, end: 3 });
});

test("around a replacement (parent 2..4 became child 2..5), both ways and both sides", () => {
  const es = [edit(2, 4, 2, 5)];
  for (const [x, s, e] of [
    [2, 2, 2],
    [3, 2, 5],
    [4, 5, 5],
    [5, 6, 6],
  ]) {
    assert.equal(toChild(es, x, "start"), s, `toChild ${x} start`);
    assert.equal(toChild(es, x, "end"), e, `toChild ${x} end`);
  }
  for (const [x, s, e] of [
    [2, 2, 2],
    [3, 2, 4],
    [5, 4, 4],
    [6, 5, 5],
  ]) {
    assert.equal(toParent(es, x, "start"), s, `toParent ${x} start`);
    assert.equal(toParent(es, x, "end"), e, `toParent ${x} end`);
  }
  // A span inside the edit widens to the whole edit.
  assert.deepEqual(spanToParent(es, { start: 3, end: 4 }), { start: 2, end: 4 });
  assert.deepEqual(spanToChild(es, { start: 3, end: 3 }), { start: 2, end: 5 });
});

/** The lesson's sample: the source, the normalized view, and the folded view on it. */
function sampleViews(fold: boolean): View[] {
  const out: View[] = [
    { view: 0, instance: "", len: 217, edits: [] },
    { view: 1, parent: 0, instance: fold ? "norm_1" : "normalized", len: 201, edits: decode(runs(CLEAN)) },
  ];
  if (fold) out.push({ view: 2, parent: 1, instance: "normalized", len: 201, edits: [0, 40, 44, 78, 134].map((x) => edit(x, x + 1, x, x + 1)) });
  return out;
}

test("a span walked up two views, and across a fork", () => {
  const vs = sampleViews(true);
  // The folded "passepartout" is bytes 0 to 12; in the text sent it is bytes 0 to 16, and the second one 146 to 158.
  assert.deepEqual(mapSpan(vs, 2, 0, { start: 0, end: 12 }), { start: 0, end: 16 });
  assert.deepEqual(mapSpan(vs, 2, 0, { start: 134, end: 146 }), { start: 146, end: 158 });
  assert.deepEqual(mapSpan(vs, 0, 2, { start: 49, end: 53 }), { start: 44, end: 48 });
  assert.deepEqual(mapSpan(vs, 2, 2, { start: 3, end: 7 }), { start: 3, end: 7 });
  // Two views made from the source apart: a span goes up to the source, then down the other one.
  const fork: View[] = [...sampleViews(false), { view: 2, parent: 0, instance: "other", len: 216, edits: [edit(0, 1, 0, 0)] }];
  assert.deepEqual(mapSpan(fork, 1, 2, { start: 13, end: 19 }), { start: 16, end: 22 });
  assert.deepEqual(mapSpan(fork, 2, 1, { start: 16, end: 22 }), { start: 13, end: 19 });
});

test("the marks of the lesson's sample: its ten changes, and unchanged stretches that add up to 217 and 201", () => {
  const ms = marks(sampleViews(false), 0, 1);
  const changed = ms.filter((m) => m.kind !== "equal");
  assert.deepEqual(
    changed.map((m) => [m.kind, m.upper.start, m.upper.end, m.lower.start, m.lower.end]),
    [
      ["deleted", 5, 7, 5, 5],
      ["deleted", 10, 12, 8, 8],
      ["replaced", 47, 49, 43, 44],
      ["replaced", 54, 57, 49, 51],
      ["deleted", 74, 76, 68, 68],
      ["replaced", 85, 87, 77, 78],
      ["replaced", 126, 128, 117, 118],
      ["replaced", 129, 131, 119, 120],
      ["replaced", 138, 141, 127, 129],
      ["replaced", 178, 184, 166, 168],
    ],
  );
  assert.ok(changed.every((m) => m.by.length === 1 && m.by[0] === 1));
  const sum = (side: "upper" | "lower") => ms.reduce((s, m) => s + m[side].end - m[side].start, 0);
  assert.equal(sum("upper"), 217);
  assert.equal(sum("lower"), 201);
  for (let k = 1; k < ms.length; k++) assert.equal(ms[k].upper.start, ms[k - 1].upper.end);
});

test("the marks of the folded sample: fifteen places, each naming the view that made it", () => {
  const ms = marks(sampleViews(true), 0, 2).filter((m) => m.kind !== "equal");
  assert.equal(ms.length, 15);
  const capitals = ms.filter((m) => m.by[0] === 2);
  assert.deepEqual(
    capitals.map((m) => [m.upper.start, m.upper.end, m.lower.start, m.lower.end]),
    [
      [0, 1, 0, 1],
      [44, 45, 40, 41],
      [49, 50, 44, 45],
      [87, 88, 78, 79],
      [146, 147, 134, 135],
    ],
  );
  assert.equal(ms.filter((m) => m.by.length === 1 && m.by[0] === 1).length, 10);
});

test("refusals: a span outside its view, an unknown view, a lower view not made from the upper", () => {
  const vs = sampleViews(false);
  assert.throws(() => mapSpan(vs, 1, 0, { start: 0, end: 202 }), /not a span of view 1/);
  assert.throws(() => mapSpan(vs, 1, 0, { start: 5, end: 4 }), /not a span of view 1/);
  assert.throws(() => mapSpan(vs, 7, 0, { start: 0, end: 1 }), /no view 7/);
  const fork: View[] = [...vs, { view: 2, parent: 0, instance: "other", len: 217, edits: [] }];
  assert.throws(() => marks(fork, 1, 2), /not made from view 1/);
});
