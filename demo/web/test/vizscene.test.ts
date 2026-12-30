// The frames of a globe figure and the motion between them, with no
// page: the easings, the share of a move a mark sees, and the stage
// part of the way from one scene to the next.

import { test } from "node:test";
import assert from "node:assert/strict";
import { DROP, EMPTY, arrived, bounce, inTurn, mix, settle, smooth, spring, within, type Dot, type Link, type Pin, type Ring, type Scene, type Stage } from "../src/viz/scene.js";
import type { Vec3 } from "../src/viz/sphere.js";

const near = (got: number, want: number, eps: number, what = "") => assert.ok(Math.abs(got - want) <= eps, `${what} ${got} is not ${want} within ${eps}`);

/** Every number in a stage, scene or anything else made of objects, arrays and maps. */
function numbers(x: unknown, out: number[] = []): number[] {
  if (typeof x === "number") out.push(x);
  else if (x instanceof Map) for (const v of x.values()) numbers(v, out);
  else if (Array.isArray(x)) for (const v of x) numbers(v, out);
  else if (x && typeof x === "object") for (const v of Object.values(x)) numbers(v, out);
  return out;
}

const dot = (id: string, at: Vec3, over: Partial<Dot> = {}): Dot => ({ id, at, hue: 0, size: 5, fill: 1, halo: 0, opacity: 1, lift: 0, tag: "", reads: id, ...over });
const pin = (id: string, at: Vec3, over: Partial<Pin> = {}): Pin => ({ id, at, reach: 1, hue: 0, opacity: 1, spoke: 0, label: id, reads: id, ...over });
const link = (id: string, d: string, p: string, over: Partial<Link> = {}): Link => ({ id, dot: d, pin: p, hue: 0, opacity: 0.8, drawn: 1, kind: "arc", ...over });
const S = Math.SQRT1_2;

const before: Scene = {
  face: [0, 0, 1],
  up: [0, 1, 0],
  dots: [dot("stay", [1, 0, 0], { hue: 1, opacity: 0.6, size: 4 }), dot("gone", [0, 1, 0], { opacity: 0.9, halo: 1 })],
  pins: [pin("p", [0, 0, 1], { reach: 0.6 }), pin("old", [0, 1, 0])],
  links: [link("l", "stay", "p"), link("lost", "gone", "old")],
  flash: [],
  wash: { sites: [{ at: [1, 0, 0], hue: 0 }], sharp: 2, opacity: 0.5, spread: 0.5 },
  says: "before",
};
const after: Scene = {
  face: [1, 0, 0],
  up: [0, 1, 0],
  dots: [
    dot("stay", [0, 0, -1], { hue: 2, opacity: 1, size: 6 }),
    dot("new", [S, S, 0]),
    dot("late", [0, -1, 0], { when: [0.5, 1] }),
    dot("falls", [-S, 0, S], { drops: true, lift: 0 }),
  ],
  pins: [pin("p", [0, S, S], { reach: 1, hue: 3 }), pin("fresh", [S, 0, -S], { from: 0.4, reach: 1, spoke: 0.5 })],
  links: [link("l", "stay", "p", { opacity: 0.4 }), link("added", "new", "fresh")],
  flash: [link("flash", "new", "p")],
  wash: { sites: [{ at: [0, 1, 0], hue: 1 }], sharp: 6, opacity: 1, spread: 1 },
  says: "after",
};
const from: Stage = arrived(before);
const ids = (xs: { id: string }[]) => xs.map((x) => x.id).sort();
const find = <T extends { id: string }>(xs: T[], id: string): T | undefined => xs.find((x) => x.id === id);

test("each easing maps 0 to 0 and 1 to 1, and clamps outside", () => {
  for (const ease of [smooth, settle, spring, bounce]) {
    near(ease(0), 0, 1e-12, `${ease.name}(0)`);
    near(ease(1), 1, 1e-12, `${ease.name}(1)`);
    near(ease(-1), 0, 1e-12, `${ease.name}(-1)`);
    near(ease(2), 1, 1e-12, `${ease.name}(2)`);
  }
  for (let i = 1; i <= 1000; i++) assert.ok(smooth(i / 1000) >= smooth((i - 1) / 1000), `smooth falls at ${i / 1000}`);
  near(smooth(0.5), 0.5, 1e-12, "smooth is even about its middle");
  // The spring overshoots, and the bounce dips once and comes back.
  assert.ok(Math.max(...Array.from({ length: 99 }, (_, i) => spring((i + 1) / 100))) > 1.05);
  const tail = Array.from({ length: 27 }, (_, i) => bounce(0.73 + i / 100));
  assert.ok(Math.min(...tail) < 0.95 && Math.min(...tail) > 0.85);
});

test("within reads a move through a window", () => {
  near(within(0.3), 0.3, 0);
  assert.equal(within(1.5), 1);
  assert.equal(within(0.1, [0.2, 0.6]), 0);
  near(within(0.4, [0.2, 0.6]), 0.5, 1e-12);
  assert.equal(within(0.7, [0.2, 0.6]), 1);
  // A window of no length is a switch at its time.
  assert.equal(within(0.49, [0.5, 0.5]), 0);
  assert.equal(within(0.5, [0.5, 0.5]), 1);
});

test("at 0 the mix shows the stage it starts from", () => {
  const s = mix(from, after, 0);
  assert.deepEqual(ids(s.dots), ids(before.dots));
  assert.deepEqual(ids(s.pins), ids(before.pins));
  assert.deepEqual(ids(s.links), ids(before.links));
  for (const d of before.dots) {
    const got = find(s.dots, d.id)!;
    assert.deepEqual(got.at, d.at);
    near(got.opacity, d.opacity, 1e-12, `opacity of ${d.id}`);
    near(got.size, d.size, 1e-12, `size of ${d.id}`);
  }
  for (const p of before.pins) {
    const got = find(s.pins, p.id)!;
    assert.deepEqual(got.at, p.at);
    near(got.reach, p.reach, 1e-12, `reach of ${p.id}`);
  }
  // A dot changing colour is drawn in its old one: none of the change has come.
  assert.deepEqual(s.turning.get("stay"), { was: 1, share: 0 });
  assert.deepEqual(s.turning.get("p"), { was: 0, share: 0 });
  // The wash's sites, sharpness, opacity and spread are the old ones. (Its
  // sites' hues are not compared: the mix takes the new hues at once.)
  assert.deepEqual(s.wash.sites.map((x) => x.at), before.wash.sites.map((x) => x.at));
  assert.deepEqual([s.wash.sharp, s.wash.opacity, s.wash.spread], [before.wash.sharp, before.wash.opacity, before.wash.spread]);
});

test("at 1 the mix is the scene it goes to, and nothing else", () => {
  const s = mix(from, after, 1);
  assert.deepEqual(s.dots, after.dots);
  assert.deepEqual(s.pins, after.pins);
  assert.deepEqual(s.links, after.links);
  assert.deepEqual(s.wash, after.wash);
  assert.equal(s.turning.size, 0);
  assert.deepEqual(mix(EMPTY, after, 1), arrived(after));
  assert.equal(mix(EMPTY, after, 0).dots.length, 0);
});

test("a mark that leaves fades and is gone by the end; one that arrives is absent at first and whole at the end", () => {
  const opacities = [0, 0.25, 0.5, 0.75, 0.99].map((t) => find(mix(from, after, t).dots, "gone")?.opacity ?? 0);
  near(opacities[0], 0.9, 1e-12, "a leaving dot at 0");
  for (let i = 1; i < opacities.length; i++) assert.ok(opacities[i] < opacities[i - 1], `leaving opacities ${opacities}`);
  assert.ok(opacities[4] < 0.01);
  for (const id of ["new", "late", "falls"]) assert.equal(find(mix(from, after, 0).dots, id), undefined, `${id} at 0`);
  assert.equal(find(mix(from, after, 0).pins, "fresh"), undefined);
  assert.equal(find(mix(from, after, 0).links, "added"), undefined);
  const grown = find(mix(from, after, 0.5).dots, "new")!;
  assert.ok(grown.opacity > 0 && grown.opacity <= 1);
});

test("a dot that moves stays on the globe all the way", () => {
  for (let i = 0; i <= 20; i++) {
    const d = find(mix(from, after, i / 20).dots, "stay")!;
    near(Math.hypot(...d.at), 1, 1e-9, `length at ${i / 20}`);
  }
  const p = find(mix(from, after, 0.5).pins, "p")!;
  near(Math.hypot(...p.at), 1, 1e-9, "a moving pin's direction");
});

test("a mark with a window does not start before it", () => {
  for (const t of [0.1, 0.3, 0.5]) assert.equal(find(mix(from, after, t).dots, "late"), undefined, `late dot at ${t}`);
  for (const t of [0.6, 0.9]) assert.ok(find(mix(from, after, t).dots, "late"), `late dot at ${t}`);
  const inside = mix(from, after, 0.75);
  const late = find(inside.dots, "late")!;
  assert.ok(late.opacity > 0 && late.opacity <= 1);
});

test("a dropping dot starts above the surface and lands", () => {
  const early = find(mix(from, after, 0.1).dots, "falls")!;
  assert.ok(early.lift > 0 && early.lift <= DROP, `lift ${early.lift}`);
  const late = find(mix(from, after, 0.72).dots, "falls")!;
  near(late.lift, 0, 1e-9, "lift on landing");
});

test("a new pin shows where its average is, then moves out to its reach", () => {
  const reach = [0.05, 0.3, 0.6, 0.9].map((t) => find(mix(from, after, t).pins, "fresh")!.reach);
  near(reach[0], 0.4, 1e-12, "first shown at from");
  for (let i = 1; i < reach.length; i++) assert.ok(reach[i] >= reach[i - 1]);
  assert.ok(reach[3] > 0.9);
});

test("a flash line is seen only on the way", () => {
  assert.equal(find(mix(from, after, 0).links, "flash"), undefined);
  assert.ok(find(mix(from, after, 0.3).links, "flash"));
  assert.equal(find(mix(from, after, 1).links, "flash"), undefined);
});

test("no number in a mix is NaN or infinite", () => {
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    for (const [a, b] of [[from, after], [EMPTY, after], [arrived(after), before]] as [Stage, Scene][]) {
      const bad = numbers(mix(a, b, t)).filter((x) => !Number.isFinite(x));
      assert.deepEqual(bad, [], `at ${t}`);
    }
  }
});

test("a colour change cut short carries on from where it was", () => {
  const halfway = mix(from, after, 0.5);
  const was = halfway.turning.get("stay")!;
  assert.ok(was.share > 0 && was.share < 1);
  const resumed = mix(halfway, after, 0.25).turning.get("stay")!;
  assert.equal(resumed.was, 1);
  assert.ok(resumed.share > was.share && resumed.share < 1);
});

test("inTurn gives count windows in order, all inside the range", () => {
  assert.deepEqual(inTurn(0), []);
  assert.deepEqual(inTurn(1), [[0, 1]]);
  for (const [count, lo, hi] of [[2, 0, 1], [5, 0, 0.6], [12, 0.2, 0.9]]) {
    const ws = inTurn(count, lo, hi);
    assert.equal(ws.length, count);
    near(ws[0][0], lo, 1e-12, "first start");
    near(ws[count - 1][1], hi, 1e-12, "last end");
    ws.forEach(([a, b], i) => {
      assert.ok(a >= lo - 1e-12 && b <= hi + 1e-12 && a < b, `window ${i}: ${a}, ${b}`);
      if (i) assert.ok(a > ws[i - 1][0] && b > ws[i - 1][1], `window ${i} is not after the one before`);
    });
  }
});

const ring = (id: string, cosine: number, over: Partial<Ring> = {}): Ring => ({ id, at: [0, 1, 0], cosine, opacity: 0.8, label: String(cosine), ...over });

test("a circle arrives in its window, stays, and fades out when it leaves", () => {
  const bare: Scene = { ...after, rings: undefined };
  const ringed: Scene = { ...after, rings: [ring("a", 0.5, { when: [0.5, 1] }), ring("b", 0, { opacity: 1 })] };
  // Arriving: not before its window, part way inside it, whole at the end.
  assert.equal(find(mix(from, ringed, 0.3).rings!, "a"), undefined);
  const part = find(mix(from, ringed, 0.75).rings!, "a")!;
  assert.ok(part.opacity > 0 && part.opacity < 0.8, `opacity ${part.opacity}`);
  assert.deepEqual(mix(from, ringed, 1).rings, ringed.rings);
  // Kept: its opacity goes from one frame's to the next's.
  const there = arrived(ringed);
  const dimmer: Scene = { ...after, rings: [ring("a", 0.5, { opacity: 0.2 }), ring("b", 0, { opacity: 1 })] };
  const half = find(mix(there, dimmer, 0.5).rings!, "a")!;
  near(half.opacity, 0.5, 1e-12, "half way from 0.8 to 0.2");
  near(find(mix(there, dimmer, 0.5).rings!, "b")!.opacity, 1, 1e-12);
  // Leaving: it fades, and is gone at the end.
  const leaving = [0.2, 0.5, 0.9].map((t) => find(mix(there, bare, t).rings ?? [], "b")?.opacity ?? 0);
  for (let i = 1; i < leaving.length; i++) assert.ok(leaving[i] < leaving[i - 1], `leaving ${leaving}`);
  assert.equal(mix(there, bare, 1).rings, undefined);
  const gone = mix(there, { ...after, rings: [ring("a", 0.5)] }, 0.999).rings!;
  assert.ok((find(gone, "b")?.opacity ?? 0) < 0.01);
});

test("a scene with no circles mixes as it did before circles were added", () => {
  for (const t of [0, 0.3, 0.7, 1]) {
    const s = mix(from, after, t);
    assert.ok(!("rings" in s), `a stage at ${t} has no circles`);
  }
  assert.ok(!("rings" in arrived(after)));
  assert.ok(!("rings" in EMPTY));
});
