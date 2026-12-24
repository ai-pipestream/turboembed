// A page drawn in layers: every character in a cell of its own, every
// block as a card around its characters, and each card as far in front of
// the page as the block is deep in the tree. Seen from the front the
// cards are frames inside frames. As the page turns they come apart, and
// the characters go with the innermost block they are in, so the marks
// of a list or a table stay behind on the card they belong to. Lengths
// are in CSS pixels of the page seen from the front; `view` turns them
// into the picture. learn/pageview.ts draws it.

import type { Block, Page } from "./blocktree.js";

/** One character of the page, as a reader counts them, in its cell. A tab is a space as wide as it is far to the next tab stop. */
export interface Cell {
  ch: string;
  /** Its first byte in the text. */
  byte: number;
  /** Its line in the picture, its first column and how many columns it takes. */
  row: number;
  col: number;
  wide: number;
  /** The number of the innermost block it is in, or -1. */
  block: number;
}

/** The card of a block: the smallest box around its characters. */
export interface Card {
  i: number;
  level: number;
  left: number;
  top: number;
  right: number;
  bottom: number;
}

export interface Layers {
  cells: Cell[];
  /** The card of every block that is in the picture, by the block's number. */
  cards: Card[];
  /** The top of each line of the picture, and the bottom of the last. */
  tops: number[];
  width: number;
  height: number;
  /** How many levels the cards have. */
  levels: number;
  /** How many lines the page has, and whether the picture has all of them. */
  lines: number;
  whole: boolean;
}

/** How wide a character's cell is, how tall a line and an empty line, and how far a card stands out around its characters. */
export const CELL = 7.8;
export const LINE = 21;
export const EMPTY = 10;
const ROUND = 4;

/** The fewest and the most characters in a line of the picture; a longer one wraps. */
const NARROW = 44;
const WIDE = 90;

/** The most lines the picture has. A line of the page that wraps takes several, and of a longer page the picture has the start. */
export const MOST_LINES = 40;

/** How many columns are between two tab stops, as in Markdown. */
const TAB = 4;

let graphemes: Intl.Segmenter | undefined;
/** A line in the characters a reader counts, where the browser can tell. */
function characters(line: string): string[] {
  if (typeof Intl === "undefined" || !("Segmenter" in Intl)) return [...line];
  graphemes ??= new Intl.Segmenter("und", { granularity: "grapheme" });
  return Array.from(graphemes.segment(line), (s) => s.segment);
}

/** How many cells a character takes: two for one that is as wide as a Chinese character. */
const columnsOf = (ch: string): number => (/^[\u1100-\u115f\u2e80-\u303e\u3041-\ua4cf\uac00-\ud7a3\uf900-\ufaff\ufe30-\ufe6f\uff00-\uff60\uffe0-\uffe6\u{1f1e6}-\u{1f1ff}\u{1f300}-\u{1faff}\u{20000}-\u{3fffd}]/u.test(ch) ? 2 : 1);

/** Lays a page out. Lines longer than its longest table row, or than 44 characters, wrap after a space. */
export function layersOf(page: Page): Layers {
  const encoder = new TextEncoder();
  const source = page.text.split("\n");
  const lines = source.slice(0, MOST_LINES).map((line) => characters(line.replace(/\r$/, "")));
  const wide = lines.filter((line) => line[0] === "|").map((line) => line.reduce((n, ch) => n + columnsOf(ch), 0));
  const most = Math.min(WIDE, Math.max(NARROW, ...wide));
  const cells: Cell[] = [];
  const tops = [0];
  let byte = 0;
  let row = -1;
  for (const [n, line] of lines.entries()) {
    const at = byte;
    row += 1;
    tops.push(tops[row] + (line.some((ch) => ch.trim()) ? LINE : EMPTY));
    let col = 0;
    let from = cells.length;
    for (const ch of line) {
      const size = ch === "\t" ? TAB - (col % TAB) : columnsOf(ch);
      if (col + size > most && ch.trim()) {
        // The word that does not fit goes on to a new line, with the characters of it that are already placed.
        let cut = cells.length;
        while (cut > from && cells[cut - 1].ch.trim()) cut -= 1;
        if (cut === from) cut = cells.length;
        row += 1;
        tops.push(tops[row] + LINE);
        col = 0;
        for (const moved of cells.slice(cut)) {
          moved.row = row;
          moved.col = col;
          col += moved.wide;
        }
        from = cut;
      }
      cells.push({ ch: ch === "\t" ? " " : ch, byte, row, col, wide: size, block: -1 });
      col += size;
      byte += encoder.encode(ch).length;
    }
    // The bytes of the line as it is in the text, with its carriage return and its line break.
    byte = at + encoder.encode(source[n]).length + 1;
  }
  // Its last line can be in the middle of a line of the page.
  const rows = Math.min(row + 1, MOST_LINES);
  const seen = cells.filter((c) => c.row < rows);
  tops.length = rows + 1;
  const end = seen.length ? seen[seen.length - 1].byte : -1;
  const cards: Card[] = [];
  for (const b of page.blocks) {
    // The blocks are in text order, so all that come after this one are under the picture too.
    if (b.start > end) break;
    const card = cardOf(b, seen, tops);
    if (!card) continue;
    cards[b.i] = card;
    // They come outer before inner, so the last one around a character is its innermost.
    for (const c of seen) if (c.byte >= b.start && c.byte < b.end) c.block = b.i;
  }
  return { cells: seen, cards, tops, width: most * CELL, height: tops[rows], levels: cards.reduce((n, c) => Math.max(n, c.level), 0), lines: source.length, whole: rows === row + 1 && lines.length === source.length };
}

function cardOf(b: Block, cells: readonly Cell[], tops: readonly number[]): Card | undefined {
  let [left, right, first, last] = [Infinity, -Infinity, Infinity, -Infinity];
  for (const c of cells) {
    if (c.byte < b.start || c.byte >= b.end || !c.ch.trim()) continue;
    left = Math.min(left, c.col);
    right = Math.max(right, c.col + c.wide);
    first = Math.min(first, c.row);
    last = Math.max(last, c.row);
  }
  if (first === Infinity) return undefined;
  // To the sides an outer card stands out a little further than the cards on it, as long as there is room for that.
  const out = Math.max(1, ROUND + 3 - b.level);
  return { i: b.i, level: b.level, left: left * CELL - out, right: right * CELL + out, top: tops[first] + 1, bottom: tops[last + 1] - 1 };
}

/** How a page is looked at: turned about its left edge by `turn` degrees, with `apart` pixels between two levels. */
export interface Look {
  turn: number;
  apart: number;
}

/** How steeply the lines of a turned page fall to the right, and how far a card rises above its line for each pixel it is in front, both as shares that grow with the turn. */
const FALL = 0.16;
const RISE = 0.14;

/**
 * Where a point of the page is in the picture, `z` pixels in front of
 * it. It is an oblique projection: there is no perspective, so a card
 * keeps its size however near it is, and every card is the same affine
 * map moved a little further. A card that comes off the page goes along
 * its own line of text and rises above it only a little, so that it
 * covers no other line.
 */
export function project(look: Look, x: number, y: number, z: number): [number, number] {
  const turn = (look.turn * Math.PI) / 180;
  const [cos, sin] = [Math.cos(turn), Math.sin(turn)];
  const right = x * cos + z * sin;
  return [right, y + right * FALL * sin - z * RISE * sin * cos];
}

/** The map of a card `z` pixels in front of the page, as the six numbers of an SVG `matrix`. */
export function matrixAt(look: Look, z: number): [number, number, number, number, number, number] {
  const [ex, ey] = project(look, 1, 0, 0);
  const [fx, fy] = project(look, 0, 1, 0);
  return [ex, ey, fx, fy, ...project(look, 0, 0, z)];
}

/** The box in the picture around the page and the cards of the levels up to `level`. With a `level` between two whole ones, the cards of the higher one are on their way to it. */
export function extentOf(layers: Layers, look: Look, level = layers.levels): { left: number; top: number; right: number; bottom: number } {
  let [left, top, right, bottom] = [Infinity, Infinity, -Infinity, -Infinity];
  const take = (x: number, y: number, z: number): void => {
    const [px, py] = project(look, x, y, z);
    left = Math.min(left, px);
    right = Math.max(right, px);
    top = Math.min(top, py);
    bottom = Math.max(bottom, py);
  };
  const corners = (l: number, t: number, r: number, b: number, z: number): void => {
    take(l, t, z);
    take(r, t, z);
    take(l, b, z);
    take(r, b, z);
  };
  corners(-SHEET, -SHEET, layers.width + SHEET, layers.height + SHEET, 0);
  for (const c of layers.cards) if (c && c.level < level + 1) corners(c.left, c.top, c.right, c.bottom, Math.min(c.level, level) * look.apart);
  return { left, top, right, bottom };
}

/** How far the sheet of paper stands out around the text. */
export const SHEET = 8;

/** How far the page is turned when its blocks have come off it, and the most a reader can turn it. */
export const TURN = 40;
export const MOST_TURN = 58;

/** How far apart two levels are at the most and at the least. */
const APART = [46, 20];

/** How a page is put on a stage `width` pixels wide: how far apart its levels are, how much it is scaled, and the room it takes. */
export interface Fit {
  apart: number;
  scale: number;
  /** How far down the page's own top is, and how high the stage is, before the scale. */
  top: number;
  height: number;
}

/** The fit for a stage. The levels go apart as far as the width lets them; on a narrow one the page gets smaller too. */
export function fitOf(layers: Layers, width: number): Fit {
  const room = Math.max(1, width - 4);
  const flat = extentOf(layers, { turn: TURN, apart: 0 });
  const gaps = Math.max(1, layers.levels) * Math.sin((TURN * Math.PI) / 180);
  const apart = Math.min(APART[0], Math.max(APART[1], (room - (flat.right - flat.left)) / gaps));
  // Every turn the reader can give the page has its place on the stage.
  let [wide, up, down] = [0, 0, 0];
  for (let turn = 0; turn <= MOST_TURN; turn += 2) {
    const e = extentOf(layers, { turn, apart });
    if (turn <= TURN) wide = Math.max(wide, e.right - e.left);
    up = Math.max(up, -e.top);
    down = Math.max(down, e.bottom);
  }
  return { apart, scale: Math.min(1.12, room / wide), top: up + 1, height: up + down + 2 };
}
