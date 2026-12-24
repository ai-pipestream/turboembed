// The arithmetic of the zoom card (learn/wordcard.ts): one word, or one
// change, of a text drawn large as two rows of character cells, the text
// as sent above the view the server read. Which characters are cells,
// where each stands, which cells are joined to their twins below, and
// the wedge each change makes between the rows. Offsets are UTF-8
// bytes, as in viz/views.ts; nothing here touches a page.

import { spanDecoder } from "./units.js";
import type { Mark, Span } from "./views.js";
import { bytesOf } from "./units.js";
import { codePoint, combining, DOTTED, labelOf, labelled } from "./charnames.js";
import { kindOf, type Kind } from "./changes.js";

/** How a character is drawn in a cell: itself, a label on a dashed cell, a mark on a dotted circle, or a faint dot for a space. */
export type Look = "plain" | "invisible" | "combining" | "space";

/** A code point as it is written: `U+00AD`, four hex digits at least. */
export function codeOf(cp: number): string {
  return codePoint(String.fromCodePoint(cp));
}

/** How a character is drawn, and the text that stands in its cell (the names and labels are viz/charnames.ts). */
export function drawnAs(ch: string): { look: Look; label: string } {
  if (ch === " ") return { look: "space", label: "" };
  if (labelled(ch)) return { look: "invisible", label: labelOf(ch) };
  if (combining(ch)) return { look: "combining", label: DOTTED + ch };
  return { look: "plain", label: ch };
}

/** A text as a reader reads it in a label: an invisible character as its short label, a lone space as "a space". */
export function readable(text: string): string {
  if (text === " ") return "a space";
  return [...text].map((ch) => {
    const d = drawnAs(ch);
    return d.look === "invisible" ? d.label : d.look === "combining" ? d.label : ch;
  }).join("");
}

/** A text as running text writes it: a character nobody can see, or a combining mark, as its escape. */
export function written(text: string): string {
  return [...text].map((ch) => (drawnAs(ch).look === "invisible" || drawnAs(ch).look === "combining" ? `\\u{${(ch.codePointAt(0) as number).toString(16).toUpperCase()}}` : ch)).join("");
}

/** One character of a row. */
export interface CardCell {
  ch: string;
  /** Its code point, as written (`U+00AD`). */
  code: string;
  /** Its bytes in its own text. */
  start: number;
  end: number;
  look: Look;
  /** What stands in the cell. */
  label: string;
  /** Outside the word or change: drawn dimmed. */
  context: boolean;
  /** Its left edge. */
  x: number;
}

/** One row: the text as sent (upper) or the view (lower). */
export interface CardRow {
  cells: CardCell[];
  /** The word's or change's own bytes in this row's text. */
  span: Span;
  /** The x of every edge between and around the cells of the span. */
  ticks: number[];
  /** The numbers under the ruler: the span's first byte at its left edge and the byte after its last at its right edge. */
  numbers: { x: number; text: string }[];
}

/** A cell above joined to its twin below: the same bytes in both texts. */
export interface Join {
  from: number;
  to: number;
  context: boolean;
}

/** What happened at one place where the two texts differ. */
export type ChangeKind = "deleted" | "space" | "replaced" | "inserted";

/** One change between the rows: a filled shape from the cells it covers above to those it covers below. */
export interface Wedge {
  kind: ChangeKind;
  /** The kind of change it is, as the panels and the key name it (viz/changes.ts), which gives its hue. */
  hue: Kind;
  /** Two or three words: `deleted`, `became a space`, `became fi`. */
  label: string;
  /** The covered cells above and below, as index ranges; an empty range is a point between two cells. */
  upper: [number, number];
  lower: [number, number];
  /** The x range it covers on each row; equal ends are a point. */
  top: [number, number];
  bottom: [number, number];
  /** Where its label stands, and which of two lanes it took so labels do not overlap. */
  labelX: number;
  lane: 0 | 1;
  context: boolean;
}

export interface CardLayout {
  width: number;
  height: number;
  /** The side of a cell, and the room between two cells. */
  size: number;
  gap: number;
  /** Where the row names stand: at the left, or above each row on a narrow card. */
  names: "left" | "above";
  /** Whether a code point is written on two lines (`U+` over `00AD`) because the cell is narrow. */
  codeLines: 1 | 2;
  rows: [CardRow, CardRow];
  /** The tops of the two rows' cells, and the band between them where joins and wedges are drawn. */
  top: [number, number];
  bridge: [number, number];
  joins: Join[];
  wedges: Wedge[];
}

/** The card's measures, in CSS pixels. */
export const CARD = {
  /** The widest and narrowest cell, and the room between cells. */
  big: 40,
  small: 22,
  gap: 4,
  /** The row names' column, and the card's room at its right. */
  names: 44,
  right: 8,
  /** Below this width the row names stand above the rows. */
  narrow: 420,
  /** How many characters of context stand on each side. */
  context: 2,
  /** The band between the rows. */
  bridge: 46,
};

/** The characters of `text` with their byte offsets. */
function charsOf(text: string): { ch: string; start: number; end: number }[] {
  const out: { ch: string; start: number; end: number }[] = [];
  let b = 0;
  for (const ch of text) {
    const cp = ch.codePointAt(0) as number;
    const n = ch.length === 1 && cp >= 0xd800 && cp <= 0xdfff ? 3 : bytesOf(cp);
    out.push({ ch, start: b, end: b + n });
    b += n;
  }
  return out;
}

/** The characters of a span with up to `CARD.context` characters on each side, never across a line break. */
function cellsOf(text: string, span: Span): Omit<CardCell, "x">[] {
  const all = charsOf(text);
  let first = all.findIndex((c) => c.start >= span.start);
  if (first < 0) first = all.length;
  let last = first;
  while (last < all.length && all[last].end <= span.end) last++;
  const edges = new Set([...all.map((c) => c.start), all.length ? all[all.length - 1].end : 0]);
  if (!edges.has(span.start) || !edges.has(span.end) || span.end < span.start) throw new Error(`bytes ${span.start} to ${span.end} do not fall between this text's characters`);
  let from = first;
  while (from > 0 && first - from < CARD.context && all[from - 1].ch !== "\n") from--;
  let to = last;
  while (to < all.length && to - last < CARD.context && all[to].ch !== "\n") to++;
  return all.slice(from, to).map((c, k) => {
    const d = drawnAs(c.ch);
    const i = from + k;
    return { ch: c.ch, code: codeOf(c.ch.codePointAt(0) as number), start: c.start, end: c.end, look: d.look, label: d.label, context: i < first || i >= last };
  });
}

const within = (inner: Span, outer: Span): boolean => inner.start >= outer.start && inner.end <= outer.end;

/** Whether span `a` shares a byte with `b`, or, when empty, stands strictly inside it or is `b`'s own empty place. */
function overlaps(a: Span, b: Span): boolean {
  if (a.start === a.end) return (a.start > b.start && a.start < b.end) || (b.start === b.end && a.start === b.start);
  if (b.start === b.end) return b.start > a.start && b.start < a.end;
  return a.start < b.end && b.start < a.end;
}

/** How the change from `sent` to `view` reads, in two or three words. */
export function changeOf(sent: string, view: string): { kind: ChangeKind; label: string } {
  if (view === "") return { kind: "deleted", label: "deleted" };
  if (sent === "") return { kind: "inserted", label: view === " " ? "a space added" : `${readable(view)} added` };
  if (view === " ") return { kind: "space", label: "became a space" };
  return { kind: "replaced", label: `became ${readable(view)}` };
}

/**
 * The card for the bytes `upper` of `source` (the text as sent) and
 * `lower` of `text` (the view), with the marks between the two texts,
 * laid out for a card `width` wide. `folds` are the views made by a
 * case-folding step, which decide whether a change is of kind `case`.
 */
export function cardLayout(source: string, text: string, marks: readonly Mark[], upper: Span, lower: Span, width: number, folds: ReadonlySet<number> = new Set()): CardLayout {
  const enc = new TextEncoder();
  const [srcBytes, viewBytes] = [enc.encode(source), enc.encode(text)];
  const raw = [cellsOf(source, upper), cellsOf(text, lower)];
  const most = Math.max(1, raw[0].length, raw[1].length);
  const names = width < CARD.narrow ? "above" : "left";
  const left = names === "left" ? CARD.names : 4;
  const gap = width < CARD.narrow ? 3 : CARD.gap;
  const room = width - left - CARD.right;
  const size = Math.max(CARD.small, Math.min(CARD.big, Math.floor(room / most - gap)));
  const span = (n: number): number => n * (size + gap) - gap;
  const W = Math.max(width, left + span(most) + CARD.right);
  // The longest code point decides: at about 5.6 pixels a character in the card's small type it fits on one line, or it takes two.
  const longest = Math.max(4, ...raw.flat().map((c) => c.code.length));
  const codeLines: 1 | 2 = longest * 5.7 + 6 <= size + gap ? 1 : 2;

  const rows = raw.map((cells, r): CardRow => {
    const x0 = left + (W - left - CARD.right - span(cells.length)) / 2;
    const placed: CardCell[] = cells.map((c, i) => ({ ...c, x: x0 + i * (size + gap) }));
    const own = placed.filter((c) => !c.context);
    const s = r === 0 ? upper : lower;
    // The edges of the span: between two cells an edge stands in the middle of the gap.
    const edgeAt = (byte: number): number => {
      const at = placed.findIndex((c) => c.start === byte);
      if (at >= 0) return placed[at].x - (at > 0 ? gap / 2 : 0);
      const before = placed.findIndex((c) => c.end === byte);
      if (before >= 0) return placed[before].x + size + (before < placed.length - 1 ? gap / 2 : 0);
      return x0 - gap / 2;
    };
    const ticks = own.length ? [edgeAt(own[0].start), ...own.map((c) => edgeAt(c.end))] : [edgeAt(s.start)];
    const numbers = s.start === s.end ? [{ x: edgeAt(s.start), text: String(s.start) }] : [{ x: edgeAt(s.start), text: String(s.start) }, { x: edgeAt(s.end), text: String(s.end) }];
    return { cells: placed, span: s, ticks, numbers };
  }) as [CardRow, CardRow];

  // Vertical measures: the row name above (narrow), the cell, its code point, its byte pips, the ruler and its numbers.
  const nameRoom = names === "above" ? 16 : 0;
  // A row is as tall as its cells need; what a smaller cell leaves goes to the band between the rows, so every card of one width is as tall.
  const rowOf = (side: number, lines: number): number => side + 12 + (lines === 2 ? 10 : 0) + 10 + 22;
  const rowH = rowOf(size, codeLines);
  // The tallest row a card of this width can have is that of the shortest card: one character and its context.
  const tallest = Math.max(CARD.small, Math.min(CARD.big, Math.floor(room / (1 + 2 * CARD.context) - gap)));
  // Its code points take one line when a four-digit one fits its cell, as they do on the widest cards.
  const tallestLines = 6 * 5.7 + 6 <= tallest + gap ? 1 : 2;
  const spare = 2 * (rowOf(tallest, tallestLines) - rowH);
  const top: [number, number] = [6 + nameRoom, 6 + nameRoom + rowH + 6 + CARD.bridge + spare + nameRoom];
  const bridge: [number, number] = [top[0] + rowH + 4, top[1] - 4 - nameRoom];
  const height = top[1] + rowH + 2;

  // The two rows' extents, context included: a join or a wedge is drawn only when all of it is in the card.
  const extent = (r: CardRow): Span => (r.cells.length ? { start: r.cells[0].start, end: r.cells[r.cells.length - 1].end } : r.span);
  const [extUp, extLow] = [extent(rows[0]), extent(rows[1])];
  const joins: Join[] = [];
  const wedges: Wedge[] = [];
  const indexRange = (row: CardRow, s: Span): [number, number] => {
    const inside = row.cells.map((c, i) => (c.start >= s.start && c.end <= s.end && c.end > c.start ? i : -1)).filter((i) => i >= 0);
    if (inside.length) return [inside[0], inside[inside.length - 1] + 1];
    // An empty range stands before the first cell that starts at or after the span.
    const after = row.cells.findIndex((c) => c.start >= s.start);
    const at = after < 0 ? row.cells.length : after;
    return [at, at];
  };
  const xRange = (row: CardRow, [a, b]: [number, number]): [number, number] => {
    if (b > a) return [row.cells[a].x, row.cells[b - 1].x + size];
    const cells = row.cells;
    const x = a < cells.length ? cells[a].x - (a > 0 ? gap / 2 : 0) : cells.length ? cells[cells.length - 1].x + size : W / 2;
    return [x, x];
  };
  for (const m of marks) {
    if (m.kind === "equal") {
      rows[0].cells.forEach((c, i) => {
        if (c.start < m.upper.start || c.end > m.upper.end) return;
        const twin = m.lower.start + (c.start - m.upper.start);
        const j = rows[1].cells.findIndex((d) => d.start === twin);
        if (j >= 0) joins.push({ from: i, to: j, context: c.context || rows[1].cells[j].context });
      });
      continue;
    }
    // A change is drawn only when the card holds all of it on both rows.
    if (!within(m.upper, extUp) || !within(m.lower, extLow)) continue;
    const context = !overlaps(m.upper, upper) && !overlaps(m.lower, lower);
    const u = indexRange(rows[0], m.upper);
    const l = indexRange(rows[1], m.lower);
    const [sent, view] = [spanDecoder.decode(srcBytes.subarray(m.upper.start, m.upper.end)), spanDecoder.decode(viewBytes.subarray(m.lower.start, m.lower.end))];
    const { kind, label } = changeOf(sent, view);
    const hue = kindOf(sent, view, m.by.some((v) => folds.has(v)));
    const [t, b] = [xRange(rows[0], u), xRange(rows[1], l)];
    wedges.push({ kind, hue, label, upper: u, lower: l, top: t, bottom: b, labelX: (t[0] + t[1] + b[0] + b[1]) / 4, lane: 0, context });
  }
  // Two labels closer than their widths take different lanes.
  const wide = (w: Wedge): number => w.label.length * 6.4 + 8;
  wedges.sort((a, b) => a.labelX - b.labelX);
  for (let i = 1; i < wedges.length; i++) {
    const [p, w] = [wedges[i - 1], wedges[i]];
    if (w.labelX - p.labelX < (wide(p) + wide(w)) / 2 && p.lane === 0) w.lane = 1;
  }
  return { width: W, height, size, gap, names, codeLines, rows, top, bridge, joins, wedges };
}

/**
 * The card with the text as sent alone, for a frame before the reader
 * has seen the view: the upper row as it is, the lower row with no
 * cells, no ruler numbers and nothing joining the two. Its size and
 * the place of every cell above are those of the whole card, so the
 * card does not move when the view's row arrives.
 */
export function sentOnly(c: CardLayout): CardLayout {
  const [up, low] = c.rows;
  return { ...c, rows: [up, { cells: [], span: low.span, ticks: [], numbers: [] }], joins: [], wedges: [] };
}
