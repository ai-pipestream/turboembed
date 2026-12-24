// Where each dot's tag stands, with no page: the usual place when nothing
// is in the way, and otherwise a place that covers no tag and no dot.

import { test } from "node:test";
import assert from "node:assert/strict";
import { GAP, placeTags, usual, type Tagged, type TagPlace } from "../src/viz/tags.js";

const dot = (x: number, y: number, over: Partial<Tagged> = {}): Tagged => ({ x, y, r: 6.6, w: 9.4, h: 11, ...over });
const box = (d: Tagged, p: TagPlace) => ({ x0: d.x + p.dx - d.w / 2, y0: d.y + p.dy - d.h / 2, x1: d.x + p.dx + d.w / 2, y1: d.y + p.dy + d.h / 2 });

/** No two tags overlap, and no tag covers a dot other than its own. */
function clear(dots: Tagged[], places: (TagPlace | null)[]): void {
  const boxes = places.map((p, i) => (p ? box(dots[i], p) : null));
  boxes.forEach((a, i) => {
    if (!a) return;
    boxes.forEach((b, j) => {
      if (j <= i || !b) return;
      assert.ok(!(a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1), `tags ${i} and ${j} overlap`);
    });
    dots.forEach((d, j) => {
      if (j === i) return;
      const [cx, cy] = [Math.min(Math.max(d.x, a.x0), a.x1), Math.min(Math.max(d.y, a.y0), a.y1)];
      assert.ok((cx - d.x) ** 2 + (cy - d.y) ** 2 >= d.r * d.r, `tag ${i} covers dot ${j}`);
    });
  });
}

test("with nothing in the way, every tag stands in its usual place above its dot", () => {
  const dots = [dot(100, 100), dot(200, 100), dot(100, 220, { r: 9.4 }), dot(300, 300, { w: 17 })];
  const places = placeTags(dots);
  places.forEach((p, i) => assert.deepEqual(p, usual(dots[i])));
  assert.deepEqual(usual(dots[0]), { dx: 0, dy: -(6.6 + GAP + 5.5), far: false });
  // A dot with no tag has no place, and is still a dot the others keep off.
  assert.deepEqual(placeTags([dot(10, 10, { w: 0 })]), [null]);
});

test("two dots at the same place get two tags that do not overlap", () => {
  const dots = [dot(150, 150), dot(150, 150)];
  const places = placeTags(dots);
  assert.deepEqual(places[0], usual(dots[0]));
  assert.ok(places[1]!.dx !== usual(dots[1]).dx || places[1]!.dy !== usual(dots[1]).dy);
  // Two tags over the same point cannot both cover nothing: each covers the other's dot, but not each other.
  const [a, b] = places.map((p, i) => box(dots[i], p!));
  assert.ok(!(a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1));
});

test("the lesson's crowded pair and three dots in a row each get a clear place", () => {
  // Sentences 3 and 4 of the lesson, as the globe draws them: nearly on top of each other.
  const pair = [dot(196, 245), dot(199, 250)];
  clear(pair, placeTags(pair));
  for (const gap of [4, 8, 12]) {
    const row = [dot(200, 200), dot(200 + gap, 200), dot(200 + 2 * gap, 200)];
    const places = placeTags(row);
    clear(row, places);
    assert.deepEqual(places[0], usual(row[0]));
  }
  const column = [dot(200, 200), dot(200, 210), dot(200, 220)];
  clear(column, placeTags(column));
});

test("a tag keeps off a name that is already there, and says where it went instead", () => {
  // The French train of the lesson's multilingual block: the name of its centroid stands where the tag usually would.
  const train = dot(239, 231);
  const name = { x0: 218, y0: 201, x1: 251, y1: 217 };
  const usually = box(train, usual(train));
  assert.ok(usually.y0 < name.y1 && usually.x0 < name.x1, "the usual place is taken");
  const place = placeTags([train], undefined, [name])[0]!;
  const b = box(train, place);
  assert.ok(!(b.x0 < name.x1 && name.x0 < b.x1 && b.y0 < name.y1 && name.y0 < b.y1), `the tag at ${b.x0}, ${b.y0} covers the name`);
  // A name somewhere else changes nothing, and a name is not a dot: it gets no place of its own.
  assert.deepEqual(placeTags([train], undefined, [{ x0: 0, y0: 0, x1: 30, y1: 12 }]), [usual(train)]);
  assert.equal(placeTags([train, dot(300, 300)], undefined, [name]).length, 2);
});

test("a tag that must stand further out says so", () => {
  // A dot boxed in on every side at the usual distance.
  const middle = dot(200, 200);
  const ring = [[0, -16], [17, 0], [-17, 0], [0, 16], [13, -13], [-13, -13], [13, 13], [-13, 13]].map(([x, y]) => dot(200 + x, 200 + y, { w: 0, r: 5 }));
  const [place] = placeTags([middle, ...ring]);
  assert.ok(place!.far, "the tag went further out");
  assert.ok(Math.hypot(place!.dx, place!.dy) > Math.hypot(usual(middle).dx, usual(middle).dy));
  clear([middle, ...ring], [place, ...ring.map(() => null)]);
});

test("a dot at the rim of the drawing keeps its tag inside it", () => {
  const bounds = { x0: 0, y0: 0, x1: 420, y1: 420 };
  const top = dot(210, 8);
  const p = placeTags([top], bounds)[0]!;
  const b = box(top, p);
  assert.ok(b.y0 >= 0 && b.x0 >= 0 && b.x1 <= 420, `tag at ${b.x0}, ${b.y0}`);
  const side = dot(415, 210);
  const q = box(side, placeTags([side], bounds)[0]!);
  assert.ok(q.x1 <= 420, `tag ends at ${q.x1}`);
});

test("the same dots always give the same places", () => {
  const dots = Array.from({ length: 12 }, (_, i) => dot(200 + ((i * 37) % 23), 200 + ((i * 53) % 19), { w: i > 8 ? 17 : 9.4 }));
  assert.deepEqual(placeTags(dots), placeTags(dots.map((d) => ({ ...d }))));
});

test("a tag stands nearer its own dot than any other, so it is clear whose it is", () => {
  // The multilingual block's crowd of three: sentences 3, 4 and 7 as the globe draws them.
  const dots = [dot(194, 351), dot(199, 361), dot(202, 390)];
  const places = placeTags(dots);
  clear(dots, places);
  places.forEach((p, i) => {
    const [x, y] = [dots[i].x + p!.dx, dots[i].y + p!.dy];
    const own = Math.hypot(p!.dx, p!.dy);
    dots.forEach((o, j) => assert.ok(j === i || Math.hypot(x - o.x, y - o.y) >= own, `tag ${i} is nearer dot ${j}`));
  });
});
