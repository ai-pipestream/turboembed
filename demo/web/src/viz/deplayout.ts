// Where the words, the arcs and the labels of a dependency tree stand,
// twice over: with the words in a line and the arcs over them, and as a
// tree in which every word hangs under its head. A word keeps its place
// along the sentence in both, so the way from one picture to the other
// is only up and down, and no branch crosses another when no arc does.
//
// On a page that is wide enough the sentence goes from left to right and
// the tree hangs down. On a narrow one it goes from top to bottom, one
// word on a line, and the tree goes from left to right. No DOM here: the
// page measures the words and draws what this gives.

import { depths, levels, subtree, type DepWord } from "./deptree.js";

export interface Point {
  readonly x: number;
  readonly y: number;
}

/** A curve from a word's head to the word: its start, its two handles and its end. */
export type Curve = readonly [Point, Point, Point, Point];

/** One of the two pictures: the top left corner of each word and of each label, and the arc to each word. The root's comes from outside. */
export interface View {
  words: Point[];
  labels: Point[];
  arcs: Curve[];
}

export interface Layout {
  /** Whether the sentence goes from left to right. */
  row: boolean;
  /** The least there is between two words, and two labels, that stand side by side. */
  gap: number;
  width: number;
  height: number;
  line: View;
  tree: View;
}

/** How wide each word and each label is on the page, in pixels. */
export interface Widths {
  words: readonly number[];
  labels: readonly number[];
}

/** The heights of a word, of the tag under it and of a label, which the stylesheet has too. */
export const WORD = 26;
export const TAG = 15;
export const LABEL = 16;

/** Between two words of a row, and when they are close; between an arc's ends, more than its label is wide; between two lines of a column. */
const GAP = [14, 5] as const;
const LEGS = 18;
const LINE = 32;
/** How much higher an arc goes than the ones under it, in a row and in a column. */
const RISE = 23;
const REACH = 13;
/** Between two levels of the tree in a row, at most and at least, and the height a deep tree is kept to. */
const DROP = [54, 70] as const;
const DEEP = 330;
/** How far a level of the tree is moved in on a column, at most. */
const INDENT = 26;
/** The length of the arrow to the root. */
const HOOK = 22;
/** Room for the name of a phrase, under a row and beside a column. */
const NAME = [14, 62] as const;
/** Between the ends of two arcs at one word. */
const PORT = 5;

const at = (x: number, y: number): Point => ({ x, y });
const most = (all: readonly number[]): number => Math.max(0, ...all);

/** The share of the lift by which a word sets off after its head, and the least of it that the deepest word has for its own way. */
const LAG = 0.1;
const LEAST = 0.4;

/** How much of its way from the line to the tree a word at each of `depths` has done when `lift` of the lift is over: the root sets off first, and the deepest word arrives as the lift ends. */
export function climbed(depths: readonly number[], lift: number): number[] {
  const deepest = most(depths);
  const lag = Math.min(LAG, (1 - LEAST) / Math.max(1, deepest));
  return depths.map((d) => Math.min(1, Math.max(0, (lift - d * lag) / (1 - deepest * lag))));
}

/** The curve between two others, its start `s` of the way and its end `e` of the way from the first to the second. */
export function between(a: Curve, b: Curve, s: number, e: number): Curve {
  const mix = (p: Point, q: Point, t: number): Point => at(p.x + (q.x - p.x) * t, p.y + (q.y - p.y) * t);
  return [mix(a[0], b[0], s), mix(a[1], b[1], s), mix(a[2], b[2], e), mix(a[3], b[3], e)];
}

/**
 * How far from the middle of its words each arc begins and ends, so that
 * arcs at one word do not touch: those to words before it at its left,
 * the nearest outermost, those to words after it at its right, and its
 * own arc between them.
 */
function ports(words: readonly DepWord[]): { from: number[]; to: number[] } {
  const [from, to] = [words.map(() => 0), words.map(() => 0)];
  words.forEach((w, i) => {
    const before: number[] = [];
    const after: number[] = [];
    words.forEach((o, k) => o.head === i && (k < i ? before : after).push(k));
    // Nearest first at the left, farthest first at the right.
    const ends: (number | null)[] = [...before.reverse(), ...(w.head === null ? [] : [null]), ...after.reverse()];
    ends.forEach((end, k) => {
      const off = (k - (ends.length - 1) / 2) * PORT;
      if (end === null) to[i] = off;
      else from[end] = off;
    });
  });
  return { from, to };
}

/** The middles of the words of a row, from its left edge, and how wide it is: no two words or labels touch, and every arc is wider than its label. */
function middles(words: readonly DepWord[], { words: own, labels }: Widths, gap: number): { x: number[]; width: number } {
  const cell = words.map((_, i) => Math.max(own[i], labels[i]));
  const x: number[] = [];
  words.forEach((w, i) => {
    let here = i === 0 ? cell[0] / 2 : x[i - 1] + (cell[i - 1] + cell[i]) / 2 + gap;
    if (w.head !== null && w.head < i) here = Math.max(here, x[w.head] + labels[i] + LEGS);
    for (let k = 0; k < i; k++) if (words[k].head === i) here = Math.max(here, x[k] + labels[k] + LEGS);
    x.push(here);
  });
  return { x, width: words.length ? x[words.length - 1] + cell[words.length - 1] / 2 : 0 };
}

/** Where a sentence that is a tree stands in a row of `room` pixels, or null when it is too long for one. `tagged` keeps room for a tag under each word, and `close` puts the words closer together. */
export function rowOf(words: readonly DepWord[], widths: Widths, room: number, tagged: boolean, close = false): Layout | null {
  const gap = GAP[close ? 1 : 0];
  const { x, width } = middles(words, widths, gap);
  return width <= room ? row(words, widths, x.map((v) => v + (room - width) / 2), room, tagged, gap) : null;
}

function row(words: readonly DepWord[], widths: Widths, x: readonly number[], room: number, tagged: boolean, gap: number): Layout {
  const [deep, high, port] = [depths(words), levels(words), ports(words)];
  const word = WORD + (tagged ? TAG : 0);
  // The name of the arrow to the root stands higher than the names of all the arcs, so that it is over none of them.
  const hook = Math.max(HOOK, most(high) * RISE + LABEL / 2 + 2);
  const over = hook + LABEL + 2;
  const drop = Math.min(DROP[1], Math.max(DROP[0], DEEP / Math.max(1, most(deep))) + (tagged ? TAG : 0));
  const top = LABEL + HOOK;
  const height = Math.max(over + word, top + most(deep) * drop + word) + NAME[0];
  const y = over + (height - NAME[0] - over - word) / 2;

  const line: View = { words: [], labels: [], arcs: [] };
  const tree: View = { words: [], labels: [], arcs: [] };
  words.forEach((w, i) => {
    const label = widths.labels[i];
    const down = top + deep[i] * drop;
    line.words.push(at(x[i] - widths.words[i] / 2, y));
    tree.words.push(at(x[i] - widths.words[i] / 2, down));
    tree.labels.push(at(x[i] - label / 2, w.head === null ? 0 : down - LABEL));
    if (w.head === null) {
      line.labels.push(at(x[i] - label / 2, y - hook - LABEL));
      line.arcs.push(straight(at(x[i], y - hook), at(x[i], y)));
      tree.arcs.push(straight(at(x[i], LABEL), at(x[i], top)));
      return;
    }
    const [a, b] = [x[w.head] + port.from[i], x[i] + port.to[i]];
    // The middle of the curve is three quarters of the way to its handles.
    const up = y - (high[i] * RISE) / 0.75;
    line.arcs.push([at(a, y), at(a, up), at(b, up), at(b, y)]);
    line.labels.push(at((a + b) / 2 - label / 2, y - high[i] * RISE - LABEL / 2));
    const [from, to] = [top + deep[w.head] * drop + word, down - LABEL];
    tree.arcs.push([at(x[w.head], from), at(x[w.head], (from + to) / 2), at(x[i], (from + to) / 2), at(x[i], to)]);
  });
  return { row: true, gap, width: room, height, line, tree };
}

/** Where it stands with one word on a line. */
export function columnOf(words: readonly DepWord[], widths: Widths, room: number, tagged: boolean): Layout {
  const [deep, high, port] = [depths(words), levels(words), ports(words)];
  const left = most(high) * REACH + 20;
  // A deep tree is moved in less, so that its last word and label still fit, with the name of a phrase beside them.
  const long = words.map((_, i) => widths.words[i] + 8 + widths.labels[i]);
  const indent = Math.max(8, Math.min(INDENT, ...words.map((_, i) => (deep[i] ? (room - 12 - NAME[1] - long[i]) / deep[i] : INDENT))));
  const step = LINE + (tagged ? TAG : 0);

  const line: View = { words: [], labels: [], arcs: [] };
  const tree: View = { words: [], labels: [], arcs: [] };
  words.forEach((w, i) => {
    const y = i * step + (LINE - WORD) / 2;
    const middle = y + WORD / 2;
    const [flat, moved] = [left, 12 + deep[i] * indent];
    line.words.push(at(flat, y));
    tree.words.push(at(moved, y));
    const beside = widths.words[i] + 8;
    line.labels.push(at(flat + beside, y + (WORD - LABEL) / 2 + 1));
    tree.labels.push(at(moved + beside, y + (WORD - LABEL) / 2 + 1));
    if (w.head === null) {
      line.arcs.push(straight(at(0, middle), at(flat - 5, middle)));
      tree.arcs.push(straight(at(0, middle), at(moved - 4, middle)));
      return;
    }
    const top = w.head * step + (LINE - WORD) / 2;
    const [a, b] = [top + WORD / 2 + port.from[i], middle + port.to[i]];
    const out = flat - 4 - (high[i] * REACH) / 0.75;
    line.arcs.push([at(flat - 4, a), at(out, a), at(out, b), at(flat - 5, b)]);
    const stem = 12 + deep[w.head] * indent + 7;
    tree.arcs.push([at(stem, i > w.head ? top + WORD : top), at(stem, middle), at(stem, middle), at(moved - 4, middle)]);
  });
  return { row: false, gap: GAP[0], width: room, height: words.length * step, line, tree };
}

/** A straight line as a curve. */
function straight(a: Point, b: Point): Curve {
  const part = (t: number): Point => at(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t);
  return [a, part(1 / 3), part(2 / 3), b];
}

export interface Box {
  x: number;
  y: number;
  width: number;
  height: number;
}

/**
 * The box round the phrase of word `head` in one of the two pictures: its
 * words, and in the tree their labels too. Null when a word that is not
 * in the phrase, or its label, would stand in the box as well.
 */
export function phraseBox(words: readonly DepWord[], { words: own, labels }: Widths, layout: Layout, view: "line" | "tree", head: number, tagged: boolean): Box | null {
  const { words: places, labels: beside } = layout[view];
  /** What word `i` has in the picture. Over a row of words the labels belong to the arcs. */
  const parts = (i: number): Box[] => [{ ...places[i], width: own[i], height: WORD + (tagged ? TAG : 0) }, ...(view === "line" && layout.row ? [] : [{ ...beside[i], width: labels[i], height: LABEL }])];
  const all = new Set(subtree(words, head));
  const its = [...all].flatMap(parts);
  const [left, top] = [Math.min(...its.map((b) => b.x)), Math.min(...its.map((b) => b.y))];
  const [right, bottom] = [Math.max(...its.map((b) => b.x + b.width)), Math.max(...its.map((b) => b.y + b.height))];
  const inside = (b: Box): boolean => b.x < right && left < b.x + b.width && b.y < bottom && top < b.y + b.height;
  if (words.some((_, i) => !all.has(i) && parts(i).some(inside))) return null;
  // It keeps clear of the word beside it. Under a row, its name stands on the lower edge and has to clear the words.
  const aside = Math.min(5, layout.gap / 2);
  return { x: left - aside, y: top - 2, width: right - left + 2 * aside, height: bottom - top + 2 + (layout.row ? 7 : 3) };
}
