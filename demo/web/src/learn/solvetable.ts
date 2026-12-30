// The picture of the `run solve` figure: the posts and the row of
// sentences as `run cuts` draws them (learn/cutstrip.ts), the candidate
// chunks from one start sentence as brackets stacked under the text, and
// the table of lowest costs as a row of cells, one under each sentence.
// A frame (viz/solvestory.ts) says which entry is worked out and how
// much of the table is filled; the picture moves to it with
// learn/tween.ts: each candidate slides out from its start sentence, a
// thin line drops from it to the cell its rest was read from, and the
// lowest total settles into its own cell. The last frames lay the chosen
// chunks across the text and hop along the cells they start at. The
// picture is drawn at the width of its box, one unit a pixel, so its
// type stays readable on a phone; it is laid out again when the box
// changes width.

import { el } from "../dom.js";
import { lane as laneOf, type Lane } from "../viz/cutlane.js";
import type { Solved, Try } from "../viz/cuts.js";
import { cellSays, sumOf, trySays, type SolveFrame } from "../viz/solvestory.js";
import { n as r2, s as svg } from "../viz/svg.js";
import type { CutDoc } from "./cutdoc.js";
import { drawBand, drawMark, drawPosts, drawSentences, laneFloor, placeBand, placeMark } from "./cutstrip.js";
import { pointIn } from "./pointing.js";
import { move, type Move } from "./tween.js";

/** The picture's margins and rows, in pixels. */
const PAD = 8;
const POST_TOP = 24;
const POST_H = 40;
const TEXT_Y = POST_TOP + POST_H + 6;
const TEXT_H = 22;
const TRY_TOP = TEXT_Y + TEXT_H + 30;
const CELL_H = 40;
const HOP = 22;
/** The narrowest a cell is drawn: room for its number turned upward. A text whose cells would be narrower is drawn wider and scrolls in its box. */
const MIN_CELL = 14;
/** How wide the picture may grow for its cells, a sentence. */
const MOST_A_SENTENCE = 60;

/** How wide a line of text is at `size` pixels, near enough to keep labels apart. */
const textWidth = (text: string, size: number): number => text.length * size * 0.62;

const clamp = (v: number, lo = 0, hi = 1): number => Math.min(hi, Math.max(lo, v));
/** Fast, then slow. */
const settle = (t: number): number => 1 - (1 - clamp(t)) ** 3;
/** Slow, fast, slow. */
const smooth = (t: number): number => {
  const c = clamp(t);
  return c < 0.5 ? 4 * c * c * c : 1 - (-2 * c + 2) ** 3 / 2;
};
/** The share `t` of a move as a part from `a` to `b` of it sees it. */
const part = (t: number, a: number, b: number): number => (b > a ? clamp((t - a) / (b - a)) : t >= b ? 1 : 0);

/** Whether the gap after sentence i is drawn wide: a paragraph or anything stronger, or after a heading. */
export function wideGaps(doc: CutDoc): boolean[] {
  return doc.reasons.map((r, i) => r !== "sentence" || doc.heading[i]);
}

/** One chunk as a band across the text: its sentences `[start, end)`, its tokens and its cost. */
export interface Band {
  start: number;
  end: number;
  tokens: number;
  cost: number;
  over: boolean;
}

/** The layout of one width: where every row is. */
interface Layout {
  w: number;
  lane: Lane;
  rowH: number;
  bandH: number;
  cellY: number;
  h: number;
}

/** The width the picture is drawn at for a box `width` wide: the box's, or more where a cell would have no room for its number (the strip of `run cuts` keeps the same least width a token). */
export function solveWidth(tokens: number[], wide: boolean[], width: number): number {
  let w = Math.max(300, Math.round(width), Math.ceil(laneFloor(tokens, wide)) + 2 * PAD);
  const cap = Math.max(w, MOST_A_SENTENCE * tokens.length);
  const narrowest = (at: number): number => Math.min(...laneOf(tokens, wide, at - 2 * PAD).w);
  while (w < cap && narrowest(w) < MIN_CELL) w = Math.min(cap, Math.ceil(w * 1.1));
  return w;
}

function layout(doc: CutDoc, width: number, most: number): Layout {
  const wide = wideGaps(doc);
  const w = solveWidth(doc.tokens, wide, width);
  const lane = laneOf(doc.tokens, wide, w - 2 * PAD);
  const rowH = most <= 6 ? 26 : clamp(Math.floor(210 / most), 9, 26);
  const bandH = Math.max(5, Math.min(16, rowH - 8));
  const zone = Math.max(most * rowH, 46);
  const cellY = TRY_TOP + zone + 26;
  return { w, lane, rowH, bandH, cellY, h: cellY + CELL_H + HOP + 6 };
}

/** The right end of the chunk `[start, end)` on the lane. */
const rightOf = (lane: Lane, end: number): number => lane.x[end - 1] + lane.w[end - 1];

/** The posts and the text row, drawn into `g` at the lane's place. */
function drawText(g: SVGGElement, doc: CutDoc, lane: Lane): SVGGElement[] {
  const posts = svg("g", { class: "posts" });
  drawPosts(posts, lane, doc.units.cut, doc.reasons, doc.heading, TEXT_Y - 2, POST_H);
  const text = svg("g", { class: "text" });
  const blocks = drawSentences(text, lane, doc.tokens, doc.heading, { y: TEXT_Y, h: TEXT_H });
  // The shared function may hand the blocks back without placing them.
  for (const b of blocks) if (!b.parentNode) text.append(b);
  g.append(posts, text);
  return blocks;
}

/** The chosen chunks as bands under the text, with tokens inside and cost under, and a mark through each post where the text is split. */
function drawChunks(g: SVGGElement, lane: Lane, chunks: Band[], y: number, bottom = y + 22): { bands: SVGGElement[]; marks: SVGPathElement[] } {
  const n = lane.x.length;
  const bands = chunks.map((c, k) => {
    const one = svg("g", { class: `solve-chunk${k % 2 ? " alt" : ""}${c.over ? " over" : ""}` });
    const x = lane.x[c.start];
    const w = rightOf(lane, c.end) - x;
    const band = drawBand(one, `solve-chunk-band${k % 2 ? " alt" : ""}${c.over ? " over" : ""}`);
    placeBand(band, x, w, y, 20);
    const tokens = String(c.tokens);
    if (w >= textWidth(tokens, 11) + 6) one.append(svg("text", { class: "chunk-tokens", x: r2(x + w / 2), y: r2(y + 14), "text-anchor": "middle" }, tokens));
    const cost = String(c.cost);
    if (w >= textWidth(cost, 11) + 4) one.append(svg("text", { class: "chunk-cost", x: r2(x + w / 2), y: r2(y + 34), "text-anchor": "middle" }, cost));
    one.append(svg("title", {}, `Sentences ${c.start + 1} to ${c.end}, ${c.tokens} tokens${c.over ? ", over the budget" : ""}: ${c.cost}`));
    g.append(one);
    return one;
  });
  const marks = chunks
    .filter((c) => c.end < n)
    .map((c) => {
      const mark = drawMark(g, "solve-cut");
      placeMark(mark, lane.gap[c.end - 1], [[POST_TOP - 4, bottom]]);
      return mark;
    });
  return { bands, marks };
}

/** What the figure's cursor stands on: a cell of the table, or candidate k of the entry the frame works out. */
export type Aim = { kind: "cell"; i: number } | { kind: "try"; k: number };

/** The reading line's prompt. */
export const IDLE = "Point at an entry of the table or a candidate chunk, or focus the table and use the arrow keys, to read about it.";

const sameAim = (a: Aim | null, b: Aim | null): boolean => (a === null || b === null ? a === b : a.kind === "cell" ? b.kind === "cell" && a.i === b.i : b.kind === "try" && a.k === b.k);

/**
 * Where `key` takes the cursor among `n` cells and then the `tried`
 * candidates of the frame: the arrow keys one stop on or back (Up as Right,
 * Down as Left), never past either end; Home the first cell, End the
 * last. `undefined` for a key the figure does not take.
 */
export function solveKey(n: number, tried: number, at: Aim | null, key: string): Aim | null | undefined {
  const all = n + tried;
  if (all === 0) return undefined;
  const now = at === null ? -1 : at.kind === "cell" ? at.i : n + Math.min(at.k, tried - 1);
  const back = at === null ? 0 : now - 1;
  const to: Record<string, number> = { ArrowRight: now + 1, ArrowUp: now + 1, ArrowLeft: back, ArrowDown: back, Home: 0, End: n - 1 };
  if (!(key in to)) return undefined;
  const j = clamp(to[key], 0, all - 1);
  return j < n ? { kind: "cell", i: j } : { kind: "try", k: j - n };
}

export interface SolveFigure {
  /** The picture in its box, inside a frame that holds the focus ring. */
  root: HTMLElement;
  /** Moves to `frame` over `ms`; 0 draws it at once. */
  show(frame: SolveFrame, ms: number): void;
  /** Puts the cursor on the cell of sentence `i` (from 0), or takes it away. */
  point(i: number | null): void;
  /** Called with the line under the figure whenever the cursor or the frame changes. */
  onRead(tell: (line: string, cell: number | null) => void): void;
}

/** The figure of the table being filled, for a text whose chunks `solve` gives as the server does. */
export function solveFigure(doc: CutDoc, s: Solved): SolveFigure {
  const n = doc.tokens.length;
  const most = Math.max(1, ...s.rows.map((r) => r.tries.length));
  const box = el("div", { class: "turbo-solve-box" });
  const wrap = el("div", { class: "turbo-solve-wrap" }, box);
  const chosen: Band[] = s.pieces.map((p) => ({ start: p.start, end: p.end, tokens: p.tokens, cost: p.cost, over: p.over }));

  let lay: Layout | null = null;
  let root: SVGSVGElement | null = null;
  let frame: SolveFrame | null = null;
  /** What the reader points at or the keys stand on: a cell of the table, or candidate k of the frame on the clock. */
  let cursor: Aim | null = null;
  /** A row of the table under the figure points at that, not the figure. */
  let fromTable = false;
  let moving: Move | null = null;
  let tell: (line: string, cell: number | null) => void = () => {};
  // The parts of the picture that change from frame to frame, made again at every layout.
  let cells: { g: SVGGElement; rect: SVGRectElement; lift: SVGGElement; value: SVGTextElement | null; to: SVGTextElement | null }[] = [];
  let blocks: SVGGElement[] = [];
  let tries: SVGGElement;
  let final: SVGGElement;
  let ring: SVGRectElement;
  let column: SVGRectElement;
  let rowName: SVGTextElement;
  let row: SVGGElement;

  /** How many candidates the frame on the clock shows: none outside the frames that work out an entry. */
  const tried = (): number => (frame?.kind === "start" ? s.rows[frame.start].tries.length : 0);
  const reading = (): string => {
    if (cursor === null) return IDLE;
    if (cursor.kind === "try" && frame?.kind === "start") {
      const r = s.rows[frame.start];
      const t = r.tries[cursor.k];
      if (t) return trySays(frame.start, t, n, cursor.k === r.kept);
    }
    return cellSays(s, cursor.kind === "cell" ? cursor.i : 0, n, frame ? frame.filled : n);
  };
  const read = (): void => {
    const line = reading();
    row?.setAttribute("aria-valuetext", line);
    // A candidate comes after the last cell: the value stays at the end there, and the value text says which.
    row?.setAttribute("aria-valuenow", String(cursor === null ? 1 : cursor.kind === "cell" ? cursor.i + 1 : n));
    tell(line, cursor?.kind === "cell" ? cursor.i : null);
  };

  /** Draws everything that stays put at this width: the posts, the text, the empty cells. */
  function build(width: number): void {
    lay = layout(doc, width, most);
    const { lane, cellY, h, w } = lay;
    const svgRoot = svg("svg", { viewBox: `0 0 ${w} ${h}`, width: w, height: h, class: "turbo-solve-svg", role: "group", "aria-label": "The table of lowest costs, filled from the last sentence back" });
    const g = svg("g", { transform: `translate(${PAD} 0)` });
    column = svg("rect", { class: "column", y: TEXT_Y - 3, height: r2(cellY + CELL_H - TEXT_Y + 6), rx: 6 });
    g.append(column);
    blocks = drawText(g, doc, lane);
    rowName = svg("text", { class: "row-name", x: 0, y: TRY_TOP - 12 }, "");
    tries = svg("g", { class: "tries" });
    final = svg("g", { class: "final" });
    // The rows' names stand over the cut marks, on a halo of the page's colour.
    g.append(tries, final, rowName);
    g.append(svg("text", { class: "row-name", x: 0, y: cellY - 9 }, "lowest cost from here"));
    row = svg("g", { class: "cells", tabindex: 0, role: "slider", "aria-label": "The table: the lowest cost of splitting the text from each sentence on", "aria-valuemin": 1, "aria-valuemax": n, "aria-orientation": "horizontal" });
    ring = svg("rect", { class: "ring", x: -4, y: cellY - 4, width: r2(lane.gap[n - 1] + 8), height: CELL_H + 8, rx: 8 });
    row.append(ring);
    cells = doc.tokens.map((_, i) => {
      const cg = svg("g", { class: "cell", "data-i": i });
      const x = lane.x[i];
      const cw = lane.w[i];
      const rect = svg("rect", { x: r2(x), y: cellY, width: r2(cw), height: CELL_H, rx: Math.min(5, cw / 2) });
      cg.append(rect);
      const best = String(s.rows[i].best);
      const kept = s.rows[i].tries[s.rows[i].kept];
      const toWord = kept.end === n ? "end" : `to ${kept.end}`;
      let value: SVGTextElement | null = null;
      let to: SVGTextElement | null = null;
      const cx = x + cw / 2;
      if (cw >= textWidth(best, 12) + 6) {
        value = svg("text", { class: "value", x: r2(cx), y: cellY + 18, "text-anchor": "middle" }, best);
        if (cw >= textWidth(toWord, 9.5) + 4) to = svg("text", { class: "to", x: r2(cx), y: cellY + 32, "text-anchor": "middle" }, toWord);
      } else if (cw >= 11) {
        // Turned, reading upward, when the cell is too narrow for the number across it.
        const cy = cellY + CELL_H / 2;
        value = svg("text", { class: "value turned", x: r2(cx), y: r2(cy), "text-anchor": "middle", "dominant-baseline": "central", transform: `rotate(-90 ${r2(cx)} ${r2(cy)})` }, best);
      }
      // The number and its end ride in one group, which lifts as the number settles into its cell.
      const lift = svg("g", { class: "lift" });
      if (value) lift.append(value);
      if (to) lift.append(to);
      cg.append(lift);
      row.append(cg);
      return { g: cg, rect, lift, value, to };
    });
    g.append(row);
    svgRoot.append(g);
    root = svgRoot;
    box.replaceChildren(svgRoot);
    wire(svgRoot);
  }

  function wire(svgRoot: SVGSVGElement): void {
    const at = (clientX: number): number | null => {
      if (!lay) return null;
      const r = svgRoot.getBoundingClientRect();
      if (!(r.width > 0)) return null;
      const x = ((clientX - r.left) / r.width) * lay.w - PAD;
      let best = 0;
      for (let i = 0; i < n; i++) if (Math.abs(lay.lane.x[i] + lay.lane.w[i] / 2 - x) < Math.abs(lay.lane.x[best] + lay.lane.w[best] / 2 - x)) best = i;
      return best;
    };
    const over = (e: PointerEvent): void => {
      // Over a candidate chunk, the pointer reads that candidate; anywhere else, the cell of the column under it.
      const hit = (e.target as Element | null)?.closest?.("g.try");
      const k = hit ? Number(hit.getAttribute("data-k")) : NaN;
      if (Number.isInteger(k) && k < tried()) setCursor({ kind: "try", k });
      else {
        const i = at(e.clientX);
        setCursor(i === null ? null : { kind: "cell", i });
      }
    };
    pointIn(svgRoot, over, () => document.activeElement !== row && setCursor(null));
    // The figure is one Tab stop: a press anywhere in it puts the focus on the row of entries, and the arrow keys go on from what was pressed.
    svgRoot.addEventListener("mousedown", (e) => {
      e.preventDefault();
      row.focus({ preventScroll: true });
    });
    // A mouse over a row of the table points at its entry, and a press there takes the focus from here: that entry stays pointed at.
    row.addEventListener("blur", () => fromTable || setCursor(null));
    row.addEventListener("keydown", (e) => {
      const next = solveKey(n, tried(), cursor, e.key);
      if (next === undefined) return;
      e.preventDefault();
      setCursor(next);
      keepInSight();
    });
  }

  function setCursor(next: Aim | null, byTable = false): void {
    fromTable = byTable;
    if (sameAim(next, cursor)) return;
    cursor = next;
    drawCursor();
    read();
  }

  /** Scrolls the box so that the cell or candidate the keys stand on is in sight. */
  function keepInSight(): void {
    if (!lay || cursor === null) return;
    if (cursor.kind === "cell") show(lay.lane.x[cursor.i], lay.lane.w[cursor.i]);
    else if (frame?.kind === "start") {
      const t = s.rows[frame.start].tries[cursor.k];
      if (t) show(lay.lane.x[frame.start], rightOf(lay.lane, t.end) - lay.lane.x[frame.start]);
    }
  }
  /** Scrolls the box, when the picture is wider than it, to show `[x, x + w)` of the lane. */
  function show(x: number, w: number): void {
    const left = PAD + x;
    if (left < box.scrollLeft + 16 || left + w > box.scrollLeft + box.clientWidth - 16) box.scrollLeft = Math.max(0, left + w / 2 - box.clientWidth / 2);
  }

  function drawCursor(): void {
    if (!lay) return;
    const i = cursor?.kind === "cell" ? cursor.i : null;
    cells.forEach((c, j) => c.g.classList.toggle("cursor", j === i));
    blocks.forEach((b, j) => b.classList.toggle("lit", j === i));
    tries.querySelectorAll("g.try").forEach((g, k) => g.classList.toggle("aimed", cursor?.kind === "try" && cursor.k === k));
    if (i === null) column.style.opacity = "0";
    else {
      column.setAttribute("x", r2(lay.lane.x[i] - 3));
      column.setAttribute("width", r2(lay.lane.w[i] + 6));
      column.style.opacity = "1";
    }
  }

  /** Shows the cells filled by `f`; the one worked out in `f` comes in on `grow` (0 to 1). */
  function fillCells(f: SolveFrame, grow: number, walk: number): void {
    const starts = new Set(f.kind === "walk" || f.kind === "count" ? s.pieces.map((p) => p.start) : []);
    cells.forEach((c, i) => {
      const filled = i >= f.filled;
      const fresh = f.kind === "start" && i === f.start;
      const shown = filled ? (fresh ? grow : 1) : 0;
      c.g.classList.toggle("filled", filled);
      c.g.classList.toggle("now", fresh);
      c.g.classList.toggle("walk", starts.has(i) && walk > 0);
      for (const t of [c.value, c.to]) if (t) t.style.opacity = r2(shown);
      c.lift.setAttribute("transform", fresh ? `translate(0 ${r2(-(1 - settle(grow)) * 8)})` : "");
    });
  }

  /** The candidates of start `i`, made fresh: each with what moves it. */
  function drawTries(i: number): ((t: number) => void)[] {
    if (!lay) return [];
    const { lane, rowH, bandH, cellY, w } = lay;
    const r = s.rows[i];
    const count = r.tries.length;
    const steps: ((t: number) => void)[] = [];
    const lines = svg("g", { class: "lines" });
    const bands = svg("g", { class: "bands" });
    tries.replaceChildren(lines, bands);
    const x0 = lane.x[i];
    const room = w - 2 * PAD;
    const each = Math.min(0.13, 0.42 / count);
    const lit = new Map<number, boolean>();
    r.tries.forEach((t: Try, k) => {
      const kept = k === r.kept;
      const y = TRY_TOP + k * rowH + (rowH - bandH) / 2;
      const x1 = rightOf(lane, t.end);
      const g = svg("g", { class: kept ? "try kept" : "try", "data-k": k });
      const band = svg("rect", { class: "bracket", x: r2(x0), y: r2(y), height: bandH, rx: Math.min(5, bandH / 2) });
      const tick = svg("path", { class: "tick", d: `M${r2(x1)} ${r2(y - 2)}V${r2(y + bandH + 2)}` });
      g.append(band, tick);
      // The sum at the band's right end, or at its left when the right has no room; the total alone where neither has.
      const full = sumOf(t);
      const size = bandH >= 12 ? 11.5 : 10;
      let label: SVGTextElement | null = null;
      const fits = (text: string): "right" | "left" | null => (x1 + 9 + textWidth(text, size) <= room ? "right" : x0 - 9 - textWidth(text, size) >= 0 ? "left" : null);
      if (kept || rowH >= 14) {
        let text = full;
        let side = fits(full);
        if (!side) {
          text = String(t.total);
          side = fits(text) ?? "right";
        }
        label = svg("text", { class: "sum", x: r2(side === "right" ? x1 + 9 : x0 - 9), y: r2(y + bandH / 2), "dominant-baseline": "central", "text-anchor": side === "right" ? "start" : "end" }, text);
        g.append(label);
      }
      bands.append(g);
      // The line from the band's right end down to the cell its rest was read from.
      let line: SVGPathElement | null = null;
      if (t.end < n) {
        const cx = lane.x[t.end] + Math.min(6, lane.w[t.end] / 2);
        line = svg("path", { class: kept ? "rest kept" : "rest", d: `M${r2(x1)} ${r2(y + bandH / 2)}H${r2(cx)}V${r2(cellY)}`, pathLength: 1 });
        lines.append(line);
        lit.set(t.end, (lit.get(t.end) ?? false) || kept);
      }
      const a = 0.08 + k * each;
      steps.push((tt) => {
        const u = part(tt, a, a + 0.3);
        band.setAttribute("width", r2(Math.max(0, (x1 - x0) * settle(u))));
        g.style.opacity = r2(settle(u * 2));
        tick.style.opacity = r2(part(u, 0.8, 1));
        if (label) label.style.opacity = r2(part(tt, a + 0.22, a + 0.36));
        if (line) {
          const d = part(tt, a + 0.25, a + 0.45);
          line.style.strokeDashoffset = r2(1 - smooth(d));
          line.style.opacity = d > 0 ? "1" : "0";
        }
        // The one with the lowest total stands out once every candidate is in.
        g.classList.toggle("chosen", kept && tt >= 0.72);
        g.classList.toggle("passed", !kept && tt >= 0.72);
      });
    });
    // The cells the rests were read from light while their lines are down.
    cells.forEach((c, j) => {
      c.g.classList.remove("source", "source-kept");
      if (lit.has(j)) c.g.classList.add(lit.get(j) ? "source-kept" : "source");
    });
    rowName.textContent = `candidate chunks from sentence ${i + 1}`;
    return steps;
  }

  /** The chosen chunks and the hops along their cells, made fresh: each with what moves it. */
  function drawFinal(): ((t: number) => void)[] {
    if (!lay) return [];
    const { lane, cellY } = lay;
    final.replaceChildren();
    // The marks run on down to the table, where the hops land.
    const { bands, marks } = drawChunks(final, lane, chosen, TRY_TOP, cellY - 3);
    const steps: ((t: number) => void)[] = [];
    const each = Math.min(0.16, 0.6 / chosen.length);
    bands.forEach((b, k) => {
      const a = 0.05 + k * each;
      steps.push((t) => {
        const u = part(t, a, a + 0.3);
        b.style.opacity = r2(settle(u));
        b.style.transform = `translateY(${r2((1 - settle(u)) * -10)}px)`;
      });
    });
    marks.forEach((m, k) => {
      m.setAttribute("pathLength", "1");
      const a = 0.05 + (k + 1) * each;
      steps.push((t) => {
        const u = part(t, a, a + 0.25);
        m.style.strokeDashoffset = r2(1 - smooth(u));
        m.style.opacity = u > 0 ? "1" : "0";
      });
    });
    // Hops along the table, under the cells: from each chosen chunk's start to the next one's.
    const hops = svg("g", { class: "hops" });
    final.append(hops);
    const base = cellY + CELL_H + 2;
    chosen.forEach((c, k) => {
      const a = lane.x[c.start] + lane.w[c.start] / 2;
      const end = c.end < n ? lane.x[c.end] + lane.w[c.end] / 2 : lane.gap[n - 1];
      const d = `M${r2(a)} ${r2(base)}Q${r2((a + end) / 2)} ${r2(base + HOP * 1.4)} ${r2(end)} ${r2(base)}`;
      const hop = svg("path", { class: c.end < n ? "hop" : "hop last", d, pathLength: 1 });
      hops.append(hop);
      const at = 0.05 + k * each;
      steps.push((t) => {
        const u = part(t, at + 0.1, at + 0.35);
        hop.style.strokeDashoffset = r2(1 - smooth(u));
        hop.style.opacity = u > 0 ? "1" : "0";
      });
    });
    rowName.textContent = "the chosen chunks";
    return steps;
  }

  function draw(f: SolveFrame, ms: number, from: SolveFrame | null): void {
    moving?.stop();
    if (!root) build(box.clientWidth || 660);
    const steps: ((t: number) => void)[] = [];
    const ended = f.kind === "walk" || f.kind === "count";
    const wasEnded = from !== null && (from.kind === "walk" || from.kind === "count");
    // A candidate belongs to its frame: the cursor lets go of it when the frame changes.
    if (cursor?.kind === "try" && (from === null || from !== f)) cursor = null;
    if (f.kind === "start") {
      final.replaceChildren();
      steps.push(...drawTries(f.start));
      // The cell this frame fills comes into sight when the picture is wider than its box.
      if (lay) show(lay.lane.x[f.start], lay.lane.w[f.start]);
    } else {
      tries.replaceChildren();
      cells.forEach((c) => c.g.classList.remove("source", "source-kept"));
      if (ended) {
        const fresh = drawFinal();
        // From the walk to the count, nothing new arrives.
        if (!wasEnded) steps.push(...fresh);
        else fresh.forEach((step) => step(1));
      } else {
        final.replaceChildren();
        rowName.textContent = "";
      }
    }
    const grow = (t: number): void => fillCells(f, part(t, 0.72, 1), ended ? part(t, 0.3, 0.6) : 0);
    steps.push(grow);
    moving = move(ms, (t) => steps.forEach((step) => step(t)), () => box.isConnected);
    drawCursor();
    read();
  }

  // A new width lays the picture out again and draws the frame it is on, at once.
  let width = 0;
  new ResizeObserver(() => {
    const now = box.clientWidth;
    if (!now || Math.abs(now - width) < 2) return;
    width = now;
    build(now);
    if (frame) draw(frame, 0, null);
  }).observe(box);

  return {
    root: wrap,
    show(next, ms) {
      const from = frame;
      frame = next;
      draw(next, ms, from);
    },
    point(i) {
      setCursor(i === null ? null : { kind: "cell", i }, i !== null);
    },
    onRead(f) {
      tell = f;
    },
  };
}

/** The picture of the server's own chunks, for a text the page's calculation does not cover: posts, text, and the chunks as bands. Nothing moves. */
export function serverFigure(doc: CutDoc): HTMLElement {
  const box = el("div", { class: "turbo-solve-box" });
  const draw = (width: number): void => {
    const w = Math.max(300, Math.round(width));
    const lane = laneOf(doc.tokens, wideGaps(doc), w - 2 * PAD);
    const h = TRY_TOP + 44;
    const root = svg("svg", { viewBox: `0 0 ${w} ${h}`, width: w, height: h, class: "turbo-solve-svg", role: "img", "aria-label": "The server's chunks across the text" });
    const g = svg("g", { transform: `translate(${PAD} 0)` });
    drawText(g, doc, lane);
    drawChunks(g, lane, doc.chunks, TRY_TOP);
    g.append(svg("text", { class: "row-name", x: 0, y: TRY_TOP - 12 }, "the server's chunks"));
    root.append(g);
    box.replaceChildren(root);
  };
  let width = 0;
  new ResizeObserver(() => {
    const now = box.clientWidth;
    if (!now || Math.abs(now - width) < 2) return;
    width = now;
    draw(now);
  }).observe(box);
  draw(660);
  return el("div", { class: "turbo-solve-wrap" }, box);
}
