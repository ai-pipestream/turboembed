// The strip of the chunking figures. The shared marks first, which
// `run cuts` and `run solve` both draw so the two pictures are one
// family; then the strip of `run cuts` itself (budget bar, the posts
// that show the boundary costs, text row and the rows of chunks), which
// moves from frame to frame.
//
// The shared marks, each drawn into a group the caller places (its x 0
// is the lane's left edge):
//
//   drawSentences(g: SVGGElement, lane: Lane, tokens: number[], heading: boolean[], row: Row): SVGGElement[]
//     One `g.turbo-cut-sentence` per sentence (`.heading` for a heading), each a rounded rect and its number when it fits.
//   drawPosts(g: SVGGElement, lane: Lane, prices: number[], reasons: string[], heading: boolean[], base: number, height: number): SVGGElement[]
//     One `g.turbo-cut-post.reason-paragraph|reason-sentence|reason-other` per boundary (sentences - 1), rising from `base`.
//     `.towers` marks a post after a heading drawn at full height with a break mark and its number above it.
//   postsFull(prices: number[], heading: boolean[]): number
//     The cost drawn at full height: the highest of a boundary that is not after a heading.
//   postHeight(price: number, full: number, height: number): number
//   reasonClass(reason: string, afterHeading: boolean): "reason-paragraph" | "reason-sentence" | "reason-other"
//   drawBand(g: SVGGElement, cls: string): SVGRectElement            a `rect.turbo-cut-band` (place it with placeBand)
//   placeBand(band: SVGRectElement, x: number, w: number, y: number, h: number): void
//   drawMark(g: SVGGElement, cls: string): SVGPathElement            a `path.turbo-cut-mark` (place it with placeMark)
//   placeMark(mark: SVGPathElement, x: number, spans: [number, number][]): void   vertical strokes at x over each span

import { el } from "../dom.js";
import { GAP, WIDE_GAP, lane, tokensToX, type Lane } from "../viz/cutlane.js";
import { pointAt, pointIn } from "./pointing.js";
import { move, type Move } from "./tween.js";
import { n, s as svg } from "../viz/svg.js";

/** A row's top and height. */
export interface Row {
  y: number;
  h: number;
}

/** The class of a post: its hue and its top shape. The boundary after a heading is always "other", whatever its word. */
export function reasonClass(reason: string, afterHeading: boolean): "reason-paragraph" | "reason-sentence" | "reason-other" {
  if (afterHeading) return "reason-other";
  if (reason === "paragraph") return "reason-paragraph";
  if (reason === "sentence") return "reason-sentence";
  return "reason-other";
}

/** The sentences as rounded blocks on the row, a number inside each block wide enough for it. */
export function drawSentences(g: SVGGElement, lane: Lane, tokens: number[], heading: boolean[], row: Row): SVGGElement[] {
  return tokens.map((t, i) => {
    const one = svg("g", { class: heading[i] ? "turbo-cut-sentence heading" : "turbo-cut-sentence", "data-i": i });
    const w = lane.w[i];
    one.append(svg("rect", { x: n(lane.x[i]), y: row.y, width: n(w), height: row.h, rx: Math.min(4, w / 2) }));
    const label = String(i + 1);
    // About 6.6 units a digit at the row's type size, with a little air.
    if (w >= label.length * 6.6 + 4) one.append(svg("text", { x: n(lane.x[i] + w / 2), y: n(row.y + row.h / 2 + 4), "text-anchor": "middle" }, label));
    one.append(svg("title", {}, `Sentence ${i + 1}, ${t} tokens`));
    g.append(one);
    return one;
  });
}

/** A post's stem is this wide, centred between its two sentences. */
const STEM = 2.5;

/** The cost drawn at full height: the highest of a boundary that is not after a heading, so ordinary costs stay readable. */
export function postsFull(prices: number[], heading: boolean[]): number {
  let full = 0;
  let any = 0;
  for (let i = 0; i < prices.length - 1; i++) {
    any = Math.max(any, prices[i]);
    if (!heading[i]) full = Math.max(full, prices[i]);
  }
  return full > 0 ? full : any;
}

/** A post's height: proportional to its cost, never past `height`, and never so short it cannot be seen. */
export function postHeight(price: number, full: number, height: number): number {
  if (!(full > 0)) return 3;
  return Math.max(3, Math.min(height, (price / full) * height));
}

/** The posts, one at every boundary between two sentences, rising from `base` (the text row's top) at most `height`. */
export function drawPosts(g: SVGGElement, lane: Lane, prices: number[], reasons: string[], heading: boolean[], base: number, height: number): SVGGElement[] {
  const full = postsFull(prices, heading);
  const posts: SVGGElement[] = [];
  for (let i = 0; i < prices.length - 1; i++) {
    const cls = reasonClass(reasons[i] ?? "", heading[i]);
    const towers = heading[i] && prices[i] > full;
    const h = postHeight(prices[i], full, height);
    const x = lane.gap[i];
    const top = base - h;
    const post = svg("g", { class: `turbo-cut-post ${cls}${towers ? " towers" : ""}`, "data-i": i });
    post.append(svg("rect", { class: "stem", x: n(x - STEM / 2), y: n(top), width: STEM, height: n(h), rx: STEM / 2 }));
    if (cls === "reason-paragraph") post.append(svg("circle", { class: "cap", cx: n(x), cy: n(top), r: 4 }));
    else if (cls === "reason-sentence") post.append(svg("rect", { class: "cap", x: n(x - 4.5), y: n(top - 1.75), width: 9, height: 3.5, rx: 1 }));
    else post.append(svg("path", { class: "cap", d: `M${n(x)} ${n(top - 5)}L${n(x + 5)} ${n(top)}L${n(x)} ${n(top + 5)}L${n(x - 5)} ${n(top)}Z` }));
    if (towers) {
      // The post is cut short: two slanted strokes across its middle, and its own number above it.
      const mid = base - h / 2;
      post.append(svg("path", { class: "break", d: `M${n(x - 4)} ${n(mid + 1)}L${n(x + 4)} ${n(mid - 3)}M${n(x - 4)} ${n(mid + 5)}L${n(x + 4)} ${n(mid + 1)}` }));
      post.append(svg("text", { class: "tower-price", x: n(x), y: n(top - 8), "text-anchor": "middle" }, String(prices[i])));
    }
    posts.push(post);
    g.append(post);
  }
  return posts;
}

/**
 * The key to the posts, for both chunking figures: a paragraph's end and a
 * boundary between two sentences always, and any other kind (after a
 * heading, at a section's end) where the text has one.
 */
export function postKeys(reasons: string[], heading: boolean[]): HTMLElement[] {
  const other = reasons.some((r, i) => i < reasons.length - 1 && (heading[i] || (r !== "paragraph" && r !== "sentence")));
  const key = (cls: string, words: string): HTMLElement => el("span", {}, el("i", { class: `turbo-cut-key ${cls}` }), words);
  return [key("paragraph", "end of a paragraph"), key("sentence", "between two sentences"), ...(other ? [key("other", "another kind of boundary")] : [])];
}

/** A band of one chunk; `placeBand` puts it where its chunk is. */
export function drawBand(g: SVGGElement, cls: string): SVGRectElement {
  const band = svg("rect", { class: `turbo-cut-band ${cls}`.trim(), rx: 5 });
  g.append(band);
  return band;
}

export function placeBand(band: SVGRectElement, x: number, w: number, y: number, h: number): void {
  band.setAttribute("x", n(x));
  band.setAttribute("width", n(Math.max(0, w)));
  band.setAttribute("y", n(y));
  band.setAttribute("height", n(h));
}

/** A mark where the text is split; `placeMark` draws it at `x` over each `[top, bottom]` span. */
export function drawMark(g: SVGGElement, cls: string): SVGPathElement {
  const mark = svg("path", { class: `turbo-cut-mark ${cls}`.trim() });
  g.append(mark);
  return mark;
}

export function placeMark(mark: SVGPathElement, x: number, spans: [number, number][]): void {
  mark.setAttribute("d", spans.map(([a, b]) => `M${n(x)} ${n(a)}V${n(b)}`).join(""));
}

// ---------------------------------------------------------------------
// The strip of `run cuts`.

/** One chunk as a row draws it. */
export interface Chunk {
  start: number;
  end: number;
  tokens: number;
  cost: number;
  over: boolean;
}

/** A row of chunks: the plan's chunks and its total. */
export interface Chunks {
  chunks: Chunk[];
  total: number;
}

/** What the reader points at: a sentence, or a chunk of one row. */
export type Pointed = { kind: "sentence"; i: number } | { kind: "chunk"; row: RowName; k: number };
export type RowName = "fill" | "best";

/** Which parts show; a story's frame carries these and more. */
export interface Shown {
  bar: boolean;
  posts: boolean;
  fill: boolean;
  costs: boolean;
  best: boolean;
  server: boolean;
}

/** The text the strip draws: what `CutDoc` holds, by the parts the strip reads. */
export interface Text {
  tokens: number[];
  prices: number[];
  reasons: string[];
  heading: boolean[];
}

export interface CutStrip {
  /** The strip in its scroll box, inside a frame that holds its focus ring. */
  root: HTMLElement;
  /** Moves to the parts `shown`, over about `ms` (0 at once). */
  show(shown: Shown, ms: number): void;
  /** Puts these plans on their rows and the budget on its bar; chunks glide to their new places over `ms`. */
  plans(max: number, target: number, fill: Chunks | null, best: Chunks, ms: number): void;
  /** Lights what a table row points at, or nothing. */
  light(p: Pointed | null): void;
  /** Called with what is under the pointer or the cursor. */
  onPoint(tell: (p: Pointed | null) => void): void;
}

/** The strip's measures, in CSS pixels. */
const TOP = 6;
const BAR_Y = 22;
const BAR_H = 9;
const TEXT_Y = 152;
const TEXT_H = 24;
const POST_H = 74;
const ROW_GAP = 30;
const BAND_H = 26;
const COST_GAP = 16;
/** The least a token is drawn, where the text is too long for its box: it then scrolls inside the box. */
export const FLOOR = 1.2;
/** Texts up to this many tokens always fit their box, whatever its width. */
export const FITS = 256;

let figures = 0;

const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;

/** A move's share eased in and out. */
function ease(t: number): number {
  const u = Math.min(1, Math.max(0, t));
  return u < 0.5 ? 4 * u * u * u : 1 - (-2 * u + 2) ** 3 / 2;
}

interface BandAt {
  x: number;
  w: number;
  o: number;
}
interface MarkAt {
  x: number;
  top: number;
  o: number;
}

/** The width the lane needs for `text`: none for a text that always fits; else 1.2 units a token and its gaps. */
export function laneFloor(tokens: number[], wide: boolean[]): number {
  const all = tokens.reduce((s, t) => s + Math.max(t, 0), 0);
  if (all <= FITS) return 0;
  let gaps = 0;
  for (let i = 0; i < tokens.length - 1; i++) gaps += wide[i] ? WIDE_GAP : GAP;
  return all * FLOOR + gaps;
}

/**
 * The sentence a point `x` across the lane reads: each sentence's block,
 * and the gap after it up to the right edge of the post standing in that
 * gap, read that sentence, so pointing at a post reads the sentence it
 * follows and what the boundary there costs.
 */
export function sentenceAt(L: Lane, x: number): number {
  const n = L.x.length;
  for (let i = 0; i < n - 1; i++) if (x <= L.gap[i] + STEM / 2) return i;
  return Math.max(0, n - 1);
}

/** The stops of the strip's keys in order: the sentences, then the chunks of the first row, then those of the second. */
export function stops(sentences: number, fill: number, best: number): Pointed[] {
  const out: Pointed[] = [];
  for (let i = 0; i < sentences; i++) out.push({ kind: "sentence", i });
  for (let k = 0; k < fill; k++) out.push({ kind: "chunk", row: "fill", k });
  for (let k = 0; k < best; k++) out.push({ kind: "chunk", row: "best", k });
  return out;
}

const same = (a: Pointed, b: Pointed): boolean => (a.kind === "sentence" ? b.kind === "sentence" && a.i === b.i : b.kind === "chunk" && a.row === b.row && a.k === b.k);

/**
 * Where `key` takes the cursor from `at` across `all`: the arrow keys one
 * stop on or back (Up as Right and Down as Left, as on any slider),
 * never past either end; Home the first sentence; End
 * the last sentence, the slider's highest value (the right arrow key goes
 * on from there to the chunks). `undefined` for a key the strip does not take.
 */
export function stepStop(all: Pointed[], at: Pointed | null, key: string): Pointed | undefined {
  if (all.length === 0) return undefined;
  const sentences = all.filter((p) => p.kind === "sentence").length;
  let now = at === null ? -1 : all.findIndex((p) => same(p, at));
  // A band that is gone (a new plan has fewer) counts as the last stop.
  if (at !== null && now < 0) now = all.length - 1;
  const back = at === null ? 0 : now - 1;
  const to: Record<string, number> = { ArrowRight: now + 1, ArrowUp: now + 1, ArrowLeft: back, ArrowDown: back, Home: 0, End: Math.max(0, sentences - 1) };
  if (!(key in to)) return undefined;
  return all[Math.min(all.length - 1, Math.max(0, to[key]))];
}

/** The strip for `text`. `labels` names the two rows of chunks, or the server's alone (`fill` null). */
export function strip(text: Text, labels: { fill: string | null; best: string }): CutStrip {
  const id = `turbo-cut-${++figures}`;
  const n = text.tokens.length;
  const wide = text.reasons.map((r, i) => i < n - 1 && (r !== "sentence" || text.heading[i]));
  const rowY: Record<RowName, number> = { fill: 0, best: 0 };
  const one = labels.fill === null;
  rowY.fill = TEXT_Y + TEXT_H + ROW_GAP;
  rowY.best = one ? rowY.fill : rowY.fill + BAND_H + COST_GAP + ROW_GAP;
  const H = rowY.best + BAND_H + COST_GAP + 8;
  const full = postsFull(text.prices, text.heading);

  const root = svg("svg", { class: "turbo-cut-strip", tabindex: "0", role: "slider", "aria-label": "The sentences of the text, then the chunks under them", "aria-valuemin": 1, "aria-valuemax": n, "aria-orientation": "horizontal" });
  const box = el("div", { class: "turbo-scroll turbo-cut-box" }, root);
  const wrap = el("div", { class: "turbo-cut-wrap" }, box);

  // The state the drawing follows.
  let width = 0;
  let L: Lane = lane(text.tokens, wide, 100);
  let left = 0;
  let shown: Shown = { bar: false, posts: false, fill: false, costs: false, best: false, server: false };
  let max = 0;
  let target = 0;
  const plansOf: Record<RowName, Chunks | null> = { fill: null, best: null };
  const at: Record<RowName, { bands: BandAt[]; marks: MarkAt[] }> = { fill: { bands: [], marks: [] }, best: { bands: [], marks: [] } };
  const moving: Record<RowName, Move | null> = { fill: null, best: null };
  let cursor: Pointed | null = null;
  let lit: Pointed | null = null;
  /** A row of a table points at what is lit, not the strip. */
  let fromTable = false;
  let tell: (p: Pointed | null) => void = () => {};

  // The groups, built again whenever the box changes width.
  let parts: {
    bar: SVGGElement;
    barRect: SVGRectElement;
    barHead: SVGPathElement;
    barLabel: SVGTextElement;
    tick: SVGLineElement;
    tickLabel: SVGTextElement;
    posts: SVGGElement;
    postEls: SVGGElement[];
    sentences: SVGGElement[];
    rows: Record<RowName, { g: SVGGElement; costs: SVGGElement; bands: SVGRectElement[]; hatch: SVGRectElement[]; inside: SVGTextElement[]; under: SVGTextElement[]; marks: SVGPathElement[]; total: SVGTextElement; marksG: SVGGElement; bandsG: SVGGElement; textG: SVGGElement }>;
  } | null = null;

  const postTop = (i: number): number => TEXT_Y - postHeight(text.prices[i] ?? 0, full, POST_H);

  const build = (): void => {
    const avail = Math.max(240, Math.floor(box.clientWidth || 640));
    const labelW = Math.max(18, ...distinct().map((p) => String(p).length * 6.4)) + 10;
    const floor = laneFloor(text.tokens, wide);
    const laneW = Math.max(avail - labelW - 8, floor);
    width = laneW + labelW + 8;
    left = labelW;
    L = lane(text.tokens, wide, laneW);
    root.setAttribute("viewBox", `0 0 ${n2(width)} ${H}`);
    root.setAttribute("width", n2(width));
    root.setAttribute("height", String(H));
    root.replaceChildren();

    const defs = svg("defs", {});
    const grad = svg("linearGradient", { id: `${id}-bar`, x1: 0, x2: 1, y1: 0, y2: 0 }, svg("stop", { offset: "0", class: "bar-from" }), svg("stop", { offset: "1", class: "bar-to" }));
    const hatch = svg("pattern", { id: `${id}-hatch`, width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, svg("rect", { width: 6, height: 6, class: "hatch-ground" }), svg("line", { x1: 0, y1: 0, x2: 0, y2: 6, class: "hatch-line" }));
    defs.append(grad, hatch);
    root.append(defs);

    // The scale of the posts: each distinct ordinary cost once, at the left, with a hairline across.
    const scale = svg("g", { class: "turbo-cut-scale" });
    for (const p of distinct().filter((p) => p > 0)) {
      const y = TEXT_Y - postHeight(p, full, POST_H);
      scale.append(svg("line", { class: "hair", x1: left - 4, x2: n2(width - 4), y1: n2(y), y2: n2(y) }), svg("text", { class: "scale-num", x: left - 7, y: n2(y + 4), "text-anchor": "end" }, String(p)));
    }

    const g = svg("g", { transform: `translate(${n2(left)} 0)` });
    // The budget bar.
    const bar = svg("g", { class: "turbo-cut-budget" });
    const barRect = svg("rect", { class: "bar", y: BAR_Y, height: BAR_H, rx: BAR_H / 2, fill: `url(#${id}-bar)` });
    const barHead = svg("path", { class: "bar-head" });
    const barLabel = svg("text", { class: "bar-label", x: 0, y: BAR_Y - 7 });
    const tick = svg("line", { class: "tick", y1: BAR_Y - 4, y2: BAR_Y + BAR_H + 5 });
    const tickLabel = svg("text", { class: "tick-label", y: BAR_Y + BAR_H + 18, "text-anchor": "middle" });
    bar.append(barRect, barHead, tick, barLabel, tickLabel);
    // The posts, then the text.
    const posts = svg("g", { class: "turbo-cut-posts" });
    const postEls = drawPosts(posts, L, text.prices, text.reasons, text.heading, TEXT_Y, POST_H);
    postEls.forEach((p, i) => (p.style.transitionDelay = `${Math.round((i * 900) / Math.max(1, postEls.length))}ms`));
    const textG = svg("g", { class: "turbo-cut-text" });
    const sentences = drawSentences(textG, L, text.tokens, text.heading, { y: TEXT_Y, h: TEXT_H });

    const rows = {} as NonNullable<typeof parts>["rows"];
    for (const name of ["fill", "best"] as RowName[]) {
      const label = name === "fill" ? labels.fill : labels.best;
      const rg = svg("g", { class: `turbo-cut-row row-${name}` });
      if (label === null) {
        rg.style.display = "none";
      }
      const y = rowY[name];
      const marksG = svg("g", { class: "marks" });
      const bandsG = svg("g", { class: "bands" });
      const inG = svg("g", { class: "inside" });
      const costs = svg("g", { class: "costs" });
      const total = svg("text", { class: "row-total", x: n2(L.gap[n - 1] ?? 0), y: y - 8, "text-anchor": "end" });
      costs.append(total);
      rg.append(svg("text", { class: "row-name", x: 0, y: y - 8 }, label ?? ""), bandsG, inG, costs);
      rows[name] = { g: rg, costs, bands: [], hatch: [], inside: [], under: [], marks: [], total, marksG, bandsG, textG: inG };
    }
    // Marks go over the text and the rows, under nothing but the cursor.
    g.append(bar, posts, textG, rows.fill.g, rows.best.g, rows.fill.marksG, rows.best.marksG);
    root.append(scale, g);
    parts = { bar, barRect, barHead, barLabel, tick, tickLabel, posts, postEls, sentences, rows };
    for (const name of ["fill", "best"] as RowName[]) {
      at[name] = { bands: [], marks: [] };
      if (plansOf[name]) place(name, plansOf[name]!, 0);
    }
    drawBar();
    apply(true);
    drawCursor();
    edges();
  };

  function distinct(): number[] {
    const out = new Set<number>();
    for (let i = 0; i < n - 1; i++) if (!(text.heading[i] && text.prices[i] > full)) out.add(text.prices[i]);
    return [...out].sort((a, b) => a - b);
  }

  function drawBar(): void {
    if (!parts || !max) return;
    const end = L.gap[n - 1] ?? 0;
    const x = tokensToX(L, max);
    const cut = x > end;
    const len = Math.min(x, end) - (cut ? 7 : 0);
    parts.barRect.setAttribute("x", "0");
    parts.barRect.setAttribute("width", n2(Math.max(len, 2)));
    // A budget longer than the text: the bar stops at the text's end with an open arrow head.
    parts.barHead.setAttribute("d", cut ? `M${n2(len - 1)} ${BAR_Y - 3}L${n2(end)} ${BAR_Y + BAR_H / 2}L${n2(len - 1)} ${BAR_Y + BAR_H + 3}` : "");
    parts.barLabel.textContent = `budget ${max} tokens`;
    const tx = Math.min(tokensToX(L, target), end);
    parts.tick.setAttribute("x1", n2(tx));
    parts.tick.setAttribute("x2", n2(tx));
    parts.tickLabel.textContent = `target ${target}`;
    // Centred under its tick, and kept inside the picture at either end.
    const half = parts.tickLabel.textContent.length * 3.2;
    parts.tickLabel.setAttribute("x", n2(Math.max(half - left + 2, Math.min(end + 6 - half, tx))));
  }

  /** The bands and marks a plan stands at. */
  function geometry(name: RowName, c: Chunks): { bands: BandAt[]; marks: MarkAt[] } {
    const pad = 1.5;
    const bands = c.chunks.map((k) => {
      const x0 = L.x[k.start] - pad;
      const x1 = L.x[k.end - 1] + L.w[k.end - 1] + pad;
      return { x: x0, w: x1 - x0, o: 1 };
    });
    const marks = c.chunks.slice(0, -1).map((k) => ({ x: L.gap[k.end - 1], top: postTop(k.end - 1), o: 1 }));
    void name;
    return { bands, marks };
  }

  /** Puts a row's plan in place: the shapes glide from where they stand. */
  function place(name: RowName, c: Chunks, ms: number): void {
    if (!parts) return;
    const row = parts.rows[name];
    const to = geometry(name, c);
    const from = at[name];
    const nb = Math.max(to.bands.length, from.bands.length);
    const nm = Math.max(to.marks.length, from.marks.length);
    // A shape with no partner arrives from, or leaves to, the last one of the other side.
    const pad = <T extends { o: number }>(xs: T[], k: number, fallback: T): T[] => {
      const out = [...xs];
      const last = xs.length ? xs[xs.length - 1] : fallback;
      while (out.length < k) out.push({ ...last, o: 0 });
      return out;
    };
    const endX = L.gap[n - 1] ?? 0;
    const fb: BandAt = { x: endX, w: 0, o: 0 };
    const fm: MarkAt = { x: endX, top: TEXT_Y, o: 0 };
    const A = { bands: pad(from.bands, nb, fb), marks: pad(from.marks, nm, fm) };
    const B = { bands: pad(to.bands, nb, fb), marks: pad(to.marks, nm, fm) };
    while (row.bands.length < nb) {
      const k = row.bands.length;
      const band = drawBand(row.bandsG, k % 2 ? "odd" : "even");
      const hatch = svg("rect", { class: "hatch", rx: 5, fill: `url(#${id}-hatch)` });
      row.bandsG.append(hatch);
      pointAt(band, () => setPoint({ kind: "chunk", row: name, k }), leave);
      row.bands.push(band);
      row.hatch.push(hatch);
      row.inside.push(svg("text", { class: "band-tokens", "text-anchor": "middle" }));
      row.under.push(svg("text", { class: "band-cost", "text-anchor": "middle" }));
      row.textG.append(row.inside[k]);
      row.costs.append(row.under[k]);
    }
    while (row.marks.length < nm) row.marks.push(drawMark(row.marksG, name));
    // The numbers are the new plan's from the start; they ride with their bands.
    for (let k = 0; k < nb; k++) {
      const chunk = c.chunks[k];
      row.inside[k].textContent = chunk ? String(chunk.tokens) : "";
      row.under[k].textContent = chunk ? String(chunk.cost) : "";
      row.hatch[k].style.display = chunk?.over ? "" : "none";
      row.bands[k].classList.toggle("over", !!chunk?.over);
    }
    row.total.textContent = `total ${c.total}`;
    const y = rowY[name];
    const drawAt = (t: number): void => {
      const cur = { bands: A.bands.map((a, k) => mixBand(a, B.bands[k], t)), marks: A.marks.map((a, k) => mixMark(a, B.marks[k], t)) };
      at[name] = cur;
      cur.bands.forEach((b, k) => {
        placeBand(row.bands[k], b.x, b.w, y, BAND_H);
        placeBand(row.hatch[k], b.x, b.w, y, BAND_H);
        row.bands[k].style.opacity = n2(b.o);
        row.hatch[k].style.opacity = n2(b.o);
        // A number shows only where its band has room for it.
        const fits = b.w >= row.inside[k].textContent!.length * 7 + 4;
        row.inside[k].setAttribute("x", n2(b.x + b.w / 2));
        row.inside[k].setAttribute("y", n2(y + BAND_H / 2 + 4.5));
        row.inside[k].style.opacity = fits ? n2(b.o) : "0";
        row.under[k].setAttribute("x", n2(b.x + b.w / 2));
        row.under[k].setAttribute("y", n2(y + BAND_H + 14));
        row.under[k].style.opacity = b.w >= row.under[k].textContent!.length * 6.2 ? n2(b.o) : "0";
      });
      cur.marks.forEach((m, k) => {
        // From the post's top down through the text, then through its own row only, clear of the row names between.
        const spans: [number, number][] = [
          [m.top - 2, TEXT_Y + TEXT_H + 4],
          [y - 4, y + BAND_H + 4],
        ];
        placeMark(row.marks[k], m.x, spans);
        row.marks[k].style.opacity = n2(m.o);
      });
    };
    moving[name]?.stop();
    moving[name] = move(
      ms,
      (t) => drawAt(ease(t)),
      () => root.isConnected,
      () => {
        // The shapes that left are taken away.
        const keepB = c.chunks.length;
        const keepM = Math.max(0, c.chunks.length - 1);
        row.bands.splice(keepB).forEach((e) => e.remove());
        row.hatch.splice(keepB).forEach((e) => e.remove());
        row.inside.splice(keepB).forEach((e) => e.remove());
        row.under.splice(keepB).forEach((e) => e.remove());
        row.marks.splice(keepM).forEach((e) => e.remove());
        at[name] = geometry(name, c);
        drawLit();
      },
    );
  }

  const mixBand = (a: BandAt, b: BandAt, t: number): BandAt => ({ x: lerp(a.x, b.x, t), w: lerp(a.w, b.w, t), o: lerp(a.o, b.o, t) });
  const mixMark = (a: MarkAt, b: MarkAt, t: number): MarkAt => ({ x: lerp(a.x, b.x, t), top: lerp(a.top, b.top, t), o: lerp(a.o, b.o, t) });

  /** Shows and hides the parts by class; the stylesheet moves them, at once under reduced motion. */
  function apply(still: boolean): void {
    if (!parts) return;
    root.classList.toggle("still", still);
    parts.bar.classList.toggle("off", !shown.bar);
    parts.posts.classList.toggle("off", !shown.posts);
    const fillOn = shown.fill && labels.fill !== null;
    const bestOn = labels.fill === null ? shown.server : shown.best;
    parts.rows.fill.g.classList.toggle("off", !fillOn);
    parts.rows.fill.marksG.classList.toggle("off", !fillOn);
    parts.rows.fill.costs.classList.toggle("off", !(fillOn && shown.costs));
    parts.rows.best.g.classList.toggle("off", !bestOn);
    parts.rows.best.marksG.classList.toggle("off", !bestOn);
    parts.rows.best.costs.classList.toggle("off", !bestOn);
    // The lower total is the stronger one, once both are there to compare.
    const [f, b] = [plansOf.fill?.total, plansOf.best?.total];
    const both = fillOn && shown.costs && bestOn && f !== undefined && b !== undefined;
    parts.rows.fill.total.classList.toggle("lower", both && f! < b!);
    parts.rows.best.total.classList.toggle("lower", both && b! < f!);
    if (still) {
      // Read the layout so the next change of class is a transition again.
      void root.getBoundingClientRect();
      requestAnimationFrame(() => root.classList.remove("still"));
    }
  }

  // The cursor: one Tab stop; the arrow keys walk the sentences, then the bands of each row shown.
  function drawCursor(): void {
    if (!parts) return;
    const at = cursor?.kind === "sentence" ? cursor.i : null;
    parts.sentences.forEach((s, i) => s.classList.toggle("on", i === at || (lit?.kind === "sentence" && lit.i === i)));
    // Before any key the value is the first sentence; a band is past the last one, so the value stays
    // at the end there, and the value text says which band.
    root.setAttribute("aria-valuenow", String(cursor === null ? 1 : at === null ? n : at + 1));
  }
  function drawLit(): void {
    if (!parts) return;
    for (const name of ["fill", "best"] as RowName[]) parts.rows[name].bands.forEach((b, k) => b.classList.toggle("lit", lit?.kind === "chunk" && lit.row === name && lit.k === k));
    drawCursor();
  }
  /** The line under the strip that the figure writes for what is pointed at. */
  const readingLine = (): string | null => root.closest(".turbo-stage")?.querySelector(":scope > p.turbo-pointed")?.textContent ?? null;
  function setPoint(p: Pointed | null): void {
    lit = p;
    fromTable = false;
    drawLit();
    tell(p);
    // A screen reader reads what the line under the strip says.
    const line = cursor === null ? null : readingLine();
    if (line === null) root.removeAttribute("aria-valuetext");
    else root.setAttribute("aria-valuetext", line);
  }
  /** The rows whose bands the keys reach: those on the screen. */
  const rowOn = (name: RowName): boolean => (name === "fill" ? shown.fill && labels.fill !== null : labels.fill === null ? shown.server : shown.best);
  const bandsOf = (name: RowName): number => (rowOn(name) ? (plansOf[name]?.chunks.length ?? 0) : 0);
  const setCursor = (p: Pointed | null): void => {
    cursor = p;
    setPoint(p);
    if (p === null) return;
    // Keep the cursor in sight when the strip scrolls inside its box.
    const [x0, w] = p.kind === "sentence" ? [L.x[p.i], L.w[p.i]] : [at[p.row].bands[p.k]?.x ?? 0, at[p.row].bands[p.k]?.w ?? 0];
    const x = left + x0;
    if (x < box.scrollLeft + 24 || x + w > box.scrollLeft + box.clientWidth - 24) box.scrollLeft = x - box.clientWidth / 2;
  };
  const over = (e: PointerEvent): void => {
    const r = root.getBoundingClientRect();
    if (!(r.width > 0)) return;
    const y = ((e.clientY - r.top) / r.height) * H;
    // Over the bar, the posts and the text, the pointer reads a sentence; the bands read themselves.
    if (y > TEXT_Y + TEXT_H + 6) return;
    const x = ((e.clientX - r.left) / r.width) * width - left;
    const i = sentenceAt(L, x);
    if (!(lit?.kind === "sentence" && lit.i === i)) setPoint({ kind: "sentence", i });
  };
  /** The mouse leaves a part: back to the keyboard's cursor while there is one, else to nothing. */
  function leave(): void {
    setPoint(cursor);
  }
  pointIn(root, over, leave);
  root.addEventListener("blur", () => {
    cursor = null;
    // A mouse over a row of a table has lit the row's chunk, and a press there takes the focus from here: that chunk stays lit.
    if (fromTable) drawCursor();
    else setPoint(null);
  });
  root.addEventListener("keydown", (e) => {
    const next = stepStop(stops(n, bandsOf("fill"), bandsOf("best")), cursor, e.key);
    if (next === undefined) return;
    e.preventDefault();
    setCursor(next);
  });

  // The fade at an edge where the strip goes on past its box.
  const edges = (): void => {
    const room = box.scrollWidth - box.clientWidth;
    box.classList.toggle("more-left", room > 1 && box.scrollLeft > 1);
    box.classList.toggle("more-right", room > 1 && box.scrollLeft < room - 1);
  };
  box.addEventListener("scroll", edges, { passive: true });
  let seen = 0;
  new ResizeObserver(() => {
    const w = Math.floor(box.clientWidth);
    if (w > 0 && Math.abs(w - seen) >= 1) {
      seen = w;
      moving.fill?.stop();
      moving.best?.stop();
      build();
    }
  }).observe(box);
  build();

  return {
    root: wrap,
    show(next, ms) {
      shown = next;
      apply(!(ms > 0));
    },
    plans(m, t, fill, best, ms) {
      max = m;
      target = t;
      plansOf.fill = fill;
      plansOf.best = best;
      drawBar();
      if (fill) place("fill", fill, ms);
      place("best", best, ms);
      apply(!(ms > 0));
    },
    light(p) {
      lit = p;
      fromTable = p !== null;
      drawLit();
    },
    onPoint(f) {
      tell = f;
    },
  };
}

const n2 = n;
