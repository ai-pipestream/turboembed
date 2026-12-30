// The arithmetic of a ladder (learn/ladder.ts): a text as a row of
// character cells that wraps into lines, each line carrying the same
// rows under its cells. A row is data: a name, a shape, a hue, and for
// each cell or run of cells how many marks to draw there. `run offsets`
// gives it a row per unit and one of words; a later lesson gives it
// rows of its own. Nothing here touches a page.

import { drawnAs, codeOf, type Look } from "./cardlayout.js";
import type { Counts, Unit } from "./units.js";

/** One character of the text, with its place in each unit. */
export interface LadderCell {
  ch: string;
  look: Look;
  /** What stands in its cell. */
  label: string;
  code: string;
  /** Where it starts and ends in each unit. */
  start: Record<Unit, number>;
  end: Record<Unit, number>;
}

/** The cells of a text, from its counts. */
export function ladderCells(c: Counts): LadderCell[] {
  return c.chars.map((ch, i) => {
    const d = drawnAs(ch);
    return {
      ch,
      look: d.look,
      label: d.label,
      code: codeOf(ch.codePointAt(0) as number),
      start: { utf8: c.utf8[i], utf16: c.utf16[i], codePoint: c.codePoint[i] },
      end: { utf8: c.utf8[i + 1], utf16: c.utf16[i + 1], codePoint: c.codePoint[i + 1] },
    };
  });
}

/** How many of a unit a cell takes. */
export function widthIn(cell: LadderCell, unit: Unit): number {
  return cell.end[unit] - cell.start[unit];
}

/** Whether a line may start at a place (between two cells): `must` after a line break, `may` after a space or between two words. */
export type Break = "must" | "may" | null;

const isSpace = (ch: string): boolean => /\s/u.test(ch) && ch !== "\n";

/**
 * Where a line may start, for each place from 0 to the number of cells:
 * after a line break it must, after a space or where one word ends and
 * the next begins it may, and anywhere else it may not. `words` are
 * cell ranges `[from, to)`.
 */
export function breaksOf(cells: readonly LadderCell[], words: readonly [number, number][]): Break[] {
  const out: Break[] = new Array(cells.length + 1).fill(null);
  const ends = new Set(words.map((w) => w[1]));
  const starts = new Set(words.map((w) => w[0]));
  for (let i = 1; i < cells.length; i++) {
    if (cells[i - 1].ch === "\n") out[i] = "must";
    else if (isSpace(cells[i - 1].ch) && !isSpace(cells[i].ch)) out[i] = "may";
    else if (ends.has(i) && starts.has(i)) out[i] = "may";
  }
  return out;
}

/**
 * The text's cells in lines of at most `perLine`, as ranges `[from, to)`.
 * A line ends at the last place it may within its length; a run of cells
 * longer than a line with no such place is cut where the line is full.
 */
export function lines(cells: readonly unknown[], breaks: readonly Break[], perLine: number): [number, number][] {
  const n = cells.length;
  const per = Math.max(1, Math.floor(perLine));
  const out: [number, number][] = [];
  let from = 0;
  while (from < n) {
    let to = -1;
    for (let i = from + 1; i <= Math.min(n, from + per); i++) {
      if (breaks[i] === "must") {
        to = i;
        break;
      }
      if (i === n || breaks[i] === "may") to = i;
    }
    if (to < 0) to = Math.min(n, from + per);
    out.push([from, to]);
    from = to;
  }
  return out;
}

/** How a row draws its marks. */
export type Shape = "square" | "bar" | "dot" | "band";

/** What a row draws over a run of cells: `count` marks side by side, or one band with a label. */
export interface RowItem {
  from: number;
  to: number;
  count: number;
  label?: string;
}

/** One row under the cells. */
export interface LadderRow {
  key: string;
  name: string;
  shape: Shape;
  /** Its colour, as a number of the page's palette (`--hue-N`). */
  hue: number;
  items: RowItem[];
  /** Whether every tenth mark carries its number, like a ruler. */
  numbered: boolean;
  /** A note the row carries by its name, such as which row the server counted in. */
  note?: string;
}

/** The names of the units, as rows and sentences use them. */
export const UNIT_NAME: Record<Unit, { row: string; one: string; many: string; long: string }> = {
  utf8: { row: "bytes", one: "byte", many: "bytes", long: "UTF-8 bytes" },
  utf16: { row: "UTF-16 units", one: "UTF-16 unit", many: "UTF-16 units", long: "UTF-16 units" },
  codePoint: { row: "code points", one: "code point", many: "code points", long: "code points" },
};

const SHAPES: Record<Unit, Shape> = { utf8: "square", utf16: "bar", codePoint: "dot" };
const HUES: Record<Unit, number> = { utf8: 0, utf16: 1, codePoint: 2 };

/** A row of one unit: as many marks under each cell as the cell takes of it. */
export function unitRow(cells: readonly LadderCell[], unit: Unit, asked = false): LadderRow {
  return {
    key: unit,
    name: UNIT_NAME[unit].row,
    shape: SHAPES[unit],
    hue: HUES[unit],
    items: cells.map((c, i) => ({ from: i, to: i + 1, count: widthIn(c, unit) })),
    numbered: true,
    note: asked ? "the server counted in these" : undefined,
  };
}

/** A row of bands, one under each run of cells, with its label. */
export function bandRow(key: string, name: string, hue: number, runs: readonly { from: number; to: number; label: string }[]): LadderRow {
  return { key, name, shape: "band", hue, items: runs.map((r) => ({ from: r.from, to: r.to, count: 1, label: r.label })), numbered: false };
}

/** One mark of a row: the cell it is under, its share of that cell, and its number in the row's count from 0. */
export interface RowMark {
  item: number;
  from: number;
  to: number;
  /** Its place among the item's marks, and how many the item has. */
  k: number;
  of: number;
  n: number;
}

/** Every mark of a row in order, numbered from 0. */
export function marksOf(row: LadderRow): RowMark[] {
  const out: RowMark[] = [];
  let n = 0;
  row.items.forEach((it, item) => {
    for (let k = 0; k < it.count; k++) out.push({ item, from: it.from, to: it.to, k, of: it.count, n: n++ });
  });
  return out;
}

/** The part of a run of cells `[from, to)` that lies on the line `[a, b)`, or null. */
export function onLine(from: number, to: number, [a, b]: [number, number]): [number, number] | null {
  const [x, y] = [Math.max(from, a), Math.min(to, b)];
  return y > x ? [x, y] : null;
}

/** The line a cursor at place `at` stands on: the line that starts there, else the one it ends, so the end of the text is on the last. */
export function lineOf(ls: readonly [number, number][], at: number): number {
  const i = ls.findIndex(([a, b]) => at >= a && at < b);
  return i >= 0 ? i : Math.max(0, ls.length - 1);
}
