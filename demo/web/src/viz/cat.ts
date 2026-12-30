// A cat made of a given number of small squares, for a picture in which
// every square is a number of bytes: the size of an index is its count
// of squares (docs/manual.md). The squares come in the order in which
// they are kept when the index shrinks: the grin first, then the eyes,
// the face, the head, the body and, last, the tip of the tail. So the
// first quarter of the squares is a head, and the first 32nd is a grin.

/** What a square belongs to, for its colour. */
export type Part = "grin" | "eye" | "pupil" | "nose" | "fur" | "stripe";

/** One square: its column and row on the grid, both from 0, and its part. */
export interface Square {
  col: number;
  row: number;
  part: Part;
}

export interface Cat {
  /** The squares, the one that is kept longest first. */
  squares: Square[];
  /** The size of the grid. */
  cols: number;
  rows: number;
}

type Point = readonly [number, number];

// The drawing, in units of about half a head: x to the right from the middle of the face, y down.
const HEAD: Point = [0.92, 0.78];
/** The right ear; the left one is its mirror image. */
const EAR: readonly Point[] = [
  [0.88, -0.14],
  [0.84, -1.06],
  [0.3, -0.72],
];
const EYE = { x: 0.39, y: -0.17, narrow: 0.74, r: 0.247 };
const MOUTH = { low: 0.48, bend: 0.33, half: 0.62, thick: 0.2 };
const TORSO = { x: 2.05, y: 0.2, rx: 2.0, ry: 0.88 };
const HAUNCH = { x: 3.3, y: 0.22, r: 0.98 };
const PAWS: readonly { x: number; y: number; rx: number; ry: number }[] = [
  { x: 1.15, y: 0.99, rx: 0.55, ry: 0.2 },
  { x: 3.1, y: 1.04, rx: 0.75, ry: 0.2 },
];
/** How thick the tail is on either side of its middle line. */
const TAIL_R = 0.25;
/** The line down the middle of the tail, from the body to its tip. */
const TAIL: readonly Point[] = [...curve([3.85, 0.82], [5.0, 1.0], [5.55, 0.1], [5.05, -0.55]), ...curve([5.05, -0.55], [4.7, -1.04], [3.95, -1.14], [3.82, -0.9]).slice(1)];
/** The size of the drawing, in square units, to within a few in a hundred: where to start looking for the width of a square. */
const AREA = 9.6;

/** Points along a cubic curve. */
function curve(a: Point, b: Point, c: Point, d: Point): Point[] {
  return Array.from({ length: 25 }, (_, i) => {
    const t = i / 24;
    const u = 1 - t;
    const at = (k: 0 | 1): number => u * u * u * a[k] + 3 * u * u * t * b[k] + 3 * u * t * t * c[k] + t * t * t * d[k];
    return [at(0), at(1)] as const;
  });
}

const inEllipse = (x: number, y: number, cx: number, cy: number, rx: number, ry: number): boolean => ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1;

function inTriangle(x: number, y: number, [a, b, c]: readonly Point[]): boolean {
  const side = (p: Point, q: Point): number => (q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0]);
  const s = [side(a, b), side(b, c), side(c, a)];
  return s.every((v) => v >= 0) || s.every((v) => v <= 0);
}

/** How far along the tail the nearest point of its middle line is, and how far off it `x`, `y` lies. */
function onTail(x: number, y: number): { along: number; off: number } {
  let best = { along: 0, off: Infinity };
  let walked = 0;
  for (let i = 1; i < TAIL.length; i++) {
    const [ax, ay] = TAIL[i - 1];
    const [dx, dy] = [TAIL[i][0] - ax, TAIL[i][1] - ay];
    const long = Math.hypot(dx, dy);
    const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / (long * long)));
    const off = Math.hypot(x - ax - t * dx, y - ay - t * dy);
    if (off < best.off) best = { along: walked + t * long, off };
    walked += long;
  }
  return best;
}

/** How far `x`, `y` is from the line of the smile, in the mouth's own thickness there: 0 on the line, more than 1 outside the mouth. */
function offSmile(x: number, y: number): number {
  const u = Math.abs(x) / MOUTH.half;
  if (u >= 1) return Infinity;
  return Math.abs(y - (MOUTH.low - MOUTH.bend * u * u)) / (MOUTH.thick * Math.sqrt(1 - u * u));
}

const BODY = 10;
const TAIL_FROM = BODY + HAUNCH.x + HAUNCH.r;
const TAIL_LEFT = Math.min(...TAIL.map((p) => p[0])) - TAIL_R;

/** The part of the square with its middle at `x`, `y`, and its place in the order, a smaller number for one that is kept longer; null outside the cat. */
function at(x: number, y: number): { part: Part; order: number } | null {
  const ax = Math.abs(x);
  if (inEllipse(x, y, 0, 0, HEAD[0], HEAD[1]) || inTriangle(ax, y, EAR)) {
    const eye = Math.hypot((ax - EYE.x) / EYE.narrow, y - EYE.y);
    if (eye < EYE.r) {
      // The iris before the pupil: a pupil is as dark as the page of the dark scheme, and is seen only inside its eye.
      const pupil = Math.abs(ax - EYE.x) < 0.075 && eye < 0.19;
      return { part: pupil ? "pupil" : "eye", order: (pupil ? 1.5 : 1) + eye };
    }
    if (ax < 0.12 && y > 0.08 && y < 0.18) return { part: "nose", order: 2 + ax };
    // Three stripes on the forehead and two on each cheek.
    const forehead = y < -0.42 && y > -0.79 && (ax < 0.08 || (ax > 0.21 && ax < 0.36));
    const cheek = ax > 0.7 && ((y > 0 && y < 0.13) || (y > 0.26 && y < 0.39));
    return { part: forehead || cheek ? "stripe" : "fur", order: 3 + Math.hypot(x, y) };
  }
  if (inEllipse(x, y, TORSO.x, TORSO.y, TORSO.rx, TORSO.ry) || Math.hypot(x - HAUNCH.x, y - HAUNCH.y) <= HAUNCH.r || PAWS.some((p) => inEllipse(x, y, p.x, p.y, p.rx, p.ry))) {
    return { part: y < 0.6 && Math.floor((x + 0.2 * y) / 0.29) % 2 === 0 ? "stripe" : "fur", order: BODY + x };
  }
  if (x < TAIL_LEFT) return null;
  const tail = onTail(x, y);
  return tail.off <= TAIL_R ? { part: Math.floor(tail.along / 0.32) % 2 === 1 ? "stripe" : "fur", order: TAIL_FROM + tail.along } : null;
}

interface Filled {
  i: number;
  j: number;
  x: number;
  y: number;
  part: Part;
  order: number;
}

/** Every square of a grid with squares `pitch` wide that is inside the cat. */
function filled(pitch: number): Filled[] {
  const out: Filled[] = [];
  for (let i = Math.floor(-1.3 / pitch); i * pitch < 5.8; i++) {
    for (let j = Math.floor(-1.4 / pitch); j * pitch < 1.4; j++) {
      // The grid is even about the middle of the face, so the face is.
      const [x, y] = [(i + 0.5) * pitch, (j + 0.5) * pitch];
      const a = at(x, y);
      if (a) out.push({ i, j, x, y, ...a });
    }
  }
  return out;
}

const sooner = (a: Filled, b: Filled): number => a.order - b.order || Math.abs(a.x) - Math.abs(b.x) || a.j - b.j || a.i - b.i;

/** The cat of exactly `count` squares, `grin` of them in its grin. */
export function cat(count: number, grin: number): Cat {
  if (count < 1) return { squares: [], cols: 0, rows: 0 };
  // The widest squares with which at least `count` fit into the drawing; those left over are at the tip of the tail.
  const about = Math.sqrt(AREA / count);
  let [low, high] = [about / 2, about * 2];
  while (filled(low).length < count) low /= 2;
  for (let k = 0; k < 16; k++) {
    const middle = (low + high) / 2;
    if (filled(middle).length >= count) low = middle;
    else high = middle;
  }
  const all = filled(low);
  // The grin is the squares nearest to the line of the smile, whatever else they would be.
  const smile = all
    .map((s) => ({ ...s, order: offSmile(s.x, s.y) }))
    .sort(sooner)
    .slice(0, Math.min(grin, count));
  const taken = new Set(smile.map((s) => `${s.i} ${s.j}`));
  const rest = all.filter((s) => !taken.has(`${s.i} ${s.j}`)).sort(sooner);
  const kept = [...smile.map((s) => ({ ...s, part: "grin" as const })), ...rest].slice(0, count);
  const [left, top] = [Math.min(...kept.map((s) => s.i)), Math.min(...kept.map((s) => s.j))];
  return {
    squares: kept.map((s) => ({ col: s.i - left, row: s.j - top, part: s.part })),
    cols: Math.max(...kept.map((s) => s.i)) - left + 1,
    rows: Math.max(...kept.map((s) => s.j)) - top + 1,
  };
}
