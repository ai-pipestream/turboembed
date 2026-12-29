// The strip of the `run cosine` figure: four rows on one axis, a column
// per dimension. The two vectors as bars about a middle line, the product
// in each dimension, and the total so far as a line that grows from 0 to the
// cosine. A frame (viz/sumstory.ts) says what shows; the strip moves to
// it with learn/tween.ts: the band slides to the next group, the line
// extends, and in the sorted frame every column slides to its place in
// the order. A thin cursor reads one dimension, from the pointer or
// the arrow keys.

import { el } from "../dom.js";
import { ranks, running, type Sum } from "../viz/sum.js";
import { f3, type SumFrame } from "../viz/sumstory.js";
import { s as svg } from "../viz/svg.js";
import { pointIn } from "./pointing.js";
import { move, type Move } from "./tween.js";

/** The strip's units: its width, and the plot's left and right edges (room on the right for the total's number). */
export const W = 660;
export const LEFT = 6;
export const RIGHT = W - 50;

/** The rows' tops and heights: a label above each, then its plot. */
const LABEL = 17;
const ROWS = [
  { top: 2, h: 66 },
  { top: 96, h: 66 },
  { top: 190, h: 62 },
  { top: 282, h: 132 },
];
export const H = 414;
/** The line's room above its highest point, for the dot. */
const PAD = 20;
/** How far under its line the cosine's name stands (its baseline), and the room kept for it under the line's lowest point. */
const NAME_UNDER = 16;
const FOOT = NAME_UNDER + 4;
/** Where the tick that marks a negative product stands: under the products' row, below the deepest bar. */
const TICK_Y = ROWS[2].top + LABEL + ROWS[2].h + 1;

/** Where the plot of the total's row starts: under its name. */
export const TOTAL_TOP = ROWS[3].top + LABEL;

/** The row of the total, for the totals it draws and the cosine they end at. */
export interface TotalRow {
  /** Where a total stands: the highest total (or 0) at the top of the row's plot, the lowest (or 0) at its foot. */
  y(v: number): number;
  /** The zero line. */
  zero: number;
  /** The dashed line at the cosine, and the baseline of its name under it. */
  cosine: number;
  name: number;
}

/**
 * The total's row for any range: its highest point under the row's
 * name with room for the dot, and its lowest far enough above the
 * strip's foot for the cosine's name to stand under the cosine's line
 * even where the cosine is the lowest total.
 */
export function totalRow(totals: number[], cosine: number): TotalRow {
  let [lo, hi] = [Math.min(0, cosine), Math.max(1e-9, cosine)];
  for (const v of totals) [lo, hi] = [Math.min(lo, v), Math.max(hi, v)];
  const top = TOTAL_TOP + PAD;
  const foot = H - FOOT;
  const span = hi - lo > 0 ? hi - lo : 1;
  const y = (v: number): number => foot - Math.min(1, Math.max(0, (v - lo) / span)) * (foot - top);
  const at = y(cosine);
  return { y, zero: y(0), cosine: at, name: at + NAME_UNDER };
}

/** A move's share eased in and out, so a move starts and ends at rest. */
export function ease(t: number): number {
  const u = Math.min(1, Math.max(0, t));
  return u < 0.5 ? 4 * u * u * u : 1 - (-2 * u + 2) ** 3 / 2;
}

/** Where a column stands, in columns from the left, when the sort is `share` done: its place moves to its rank. */
export function slotAt(place: number, rank: number, share: number): number {
  return place + (rank - place) * share;
}

/** The column under `x`, for `d` columns between `left` and `right`; clamped to the strip. */
export function columnAt(x: number, d: number, left = LEFT, right = RIGHT): number {
  if (d <= 0) return 0;
  const c = Math.floor(((x - left) / (right - left)) * d);
  return Math.min(d - 1, Math.max(0, c));
}

/** The running total up to and including `place`, in the order the frame stands in. */
export function totalAt(s: Sum, place: number, sorted: boolean): number {
  const order = sorted ? s.order : null;
  const upto = sorted ? ranks(s.order)[place] : place;
  let t = 0;
  for (let k = 0; k <= upto; k++) t += s.products[order ? order[k] : k];
  return t;
}

/** What the cursor reads at `place` (0-based), or the line that says how to point. */
export function reads(s: Sum, place: number | null, sorted: boolean): string {
  if (place === null) return "Point at a bar, or focus the strip and use the arrow keys, to read one dimension.";
  return `Dimension ${place + 1}: ${f3(s.a[place])} × ${f3(s.b[place])} = ${f3(s.products[place])}. The total up to here is ${f3(totalAt(s, place, sorted))}.`;
}

/** Where the strip is between two frames: the sort's share, places summed, the band, and how far the rows have come in. */
interface View {
  sort: number;
  upto: number;
  band: { x: number; w: number; o: number };
  grow: number;
  products: number;
  done: number;
}

const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;
const mixView = (a: View, b: View, t: number): View => ({
  sort: lerp(a.sort, b.sort, t),
  upto: lerp(a.upto, b.upto, t),
  band: { x: lerp(a.band.x, b.band.x, t), w: lerp(a.band.w, b.band.w, t), o: lerp(a.band.o, b.band.o, t) },
  grow: lerp(a.grow, b.grow, t),
  products: lerp(a.products, b.products, t),
  done: lerp(a.done, b.done, t),
});
const r2 = (v: number): string => String(Math.round(v * 100) / 100);

export interface Strip {
  /** The strip in its scroll box, inside a frame that holds its focus ring. */
  root: HTMLElement;
  /** Moves to `frame` over `ms`; 0 draws it at once. */
  show(frame: SumFrame, ms: number): void;
  /** Puts the cursor on `place` (0-based), or takes it away. */
  point(place: number | null): void;
  /** Called with the place under the cursor whenever it or the frame's order changes. */
  onPoint(tell: (place: number | null) => void): void;
}

export function strip(s: Sum): Strip {
  const d = s.products.length;
  const col = (RIGHT - LEFT) / d;
  const bar = Math.max(0.8, col * 0.74);
  const rank = ranks(s.order);
  const totals = [running(s.products), running(s.products, s.order)];
  const big = Math.max(1e-9, ...s.a.map(Math.abs), ...s.b.map(Math.abs));
  // The products' row stands on its own scale, its zero line placed so the larger side gets the room it needs.
  const up = Math.max(0, ...s.products);
  const down = Math.max(0, ...s.products.map((p) => -p));
  const [upRoom, downRoom] = [Math.max(up, 0.22 * down, 1e-9), Math.max(down, 0.22 * up, 1e-9)];
  const perProduct = (ROWS[2].h - 4) / (upRoom + downRoom);
  const row = totalRow([...totals[0], ...totals[1]], s.cosine);
  const yTotal = row.y;
  const mid = (row: number): number => (row === 2 ? ROWS[2].top + LABEL + 2 + upRoom * perProduct : ROWS[row].top + LABEL + ROWS[row].h / 2);
  const half = (ROWS[0].h - 4) / 2;

  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "turbo-sum-strip", tabindex: "0", role: "slider", "aria-label": "The dimensions of the two vectors", "aria-valuemin": 1, "aria-valuemax": d, "aria-orientation": "horizontal" });
  const band = svg("rect", { class: "band", y: 0, height: H, rx: 5 });
  root.append(band);
  const names = ["sentence 1", "sentence 2", "products", "total so far"];
  // The rows' names stand over everything else, the cursor included, on a halo of the page's colour.
  const labels = ROWS.map((r, i) => svg("text", { class: "row-name", x: LEFT + 1, y: r.top + 12 }, names[i]));
  for (const row of [0, 1, 2]) root.append(svg("line", { class: "axis", x1: LEFT, x2: RIGHT, y1: mid(row), y2: mid(row) }));
  root.append(svg("line", { class: "axis zero", x1: LEFT, x2: RIGHT, y1: yTotal(0), y2: yTotal(0) }));

  // The bars: one row of rects per vector and one of products, each row a group that scales about its middle line.
  const rowGroups = [0, 1, 2].map((row) => svg("g", { class: ["a", "b", "products"][row] }));
  const rectOf = (v: number, per: number, row: number, cls?: string): SVGRectElement => {
    const h = Math.max(0.6, Math.abs(v) * per);
    return svg("rect", { class: cls, width: r2(bar), y: r2(v >= 0 ? mid(row) - h : mid(row)), height: r2(h) });
  };
  const columns = s.products.map((p, i) => {
    const three = [rectOf(s.a[i], half / big, 0), rectOf(s.b[i], half / big, 1), rectOf(p, perProduct, 2, p >= 0 ? "pos" : "neg")];
    three.forEach((r, row) => rowGroups[row].append(r));
    return three;
  });
  // A negative product is a hair at true scale, so a tick under the row marks its place; the bar keeps its height.
  const ticks = new Map<number, SVGPathElement>();
  s.products.forEach((p, i) => {
    if (!(p < 0)) return;
    const tick = svg("path", { class: "neg-tick", d: `M0 ${TICK_Y}l2.4 4.4h-4.8Z`, style: "fill: var(--hue-3)" });
    ticks.set(i, tick);
    rowGroups[2].append(tick);
  });
  root.append(...rowGroups);

  const fill = svg("path", { class: "area" });
  const path = svg("path", { class: "total" });
  const cosineLine = svg("line", { class: "cosine", x1: LEFT, x2: RIGHT, y1: row.cosine, y2: row.cosine });
  const cosineName = svg("text", { class: "cosine-name", x: LEFT + 4, y: row.name }, `cosine ${f3(s.cosine)}`);
  const end = svg("circle", { class: "end", r: 4 });
  const endSays = svg("text", { class: "end-says" });
  const cursor = svg("line", { class: "cursor", y1: 0, y2: H });
  const cursorDot = svg("circle", { class: "cursor-dot", r: 3.2 });
  root.append(cosineLine, cosineName, fill, path, end, endSays, cursor, cursorDot, ...labels);

  // The strip scrolls in its own box on a narrow screen; the frame around it holds the focus ring, which the box would clip.
  const box = el("div", { class: "turbo-scroll turbo-sum-box" });
  box.append(root);
  const wrap = el("div", { class: "turbo-sum-wrap" }, box);

  let view: View = { sort: 0, upto: 0, band: { x: LEFT, w: 0, o: 0 }, grow: 0, products: 0, done: 0 };
  let sorted = false;
  let place: number | null = null;
  let moving: Move | null = null;
  let tell: (place: number | null) => void = () => {};

  const slotX = (slot: number): number => LEFT + (slot + 0.5) * col;
  const xOf = (i: number, v: View): number => slotX(slotAt(i, rank[i], v.sort));
  const totalIn = (k: number, v: View): number => lerp(totals[0][k], totals[1][k], v.sort);
  const scaled = (row: number, by: number): string => `translate(0 ${r2(mid(row))}) scale(1 ${Math.max(0.001, by).toFixed(4)}) translate(0 ${r2(-mid(row))})`;

  const draw = (v: View): void => {
    const moved = v.sort !== view.sort || !columns[0][0].hasAttribute("x");
    view = v;
    // A column's three bars stand at one x, so it slides as one.
    if (moved) {
      columns.forEach((three, i) => {
        const x = r2(xOf(i, v) - bar / 2);
        for (const r of three) r.setAttribute("x", x);
      });
      for (const [i, tick] of ticks) tick.setAttribute("transform", `translate(${r2(xOf(i, v))} 0)`);
    }
    rowGroups[0].setAttribute("transform", scaled(0, v.grow));
    rowGroups[1].setAttribute("transform", scaled(1, v.grow));
    rowGroups[2].setAttribute("transform", scaled(2, v.products));
    rowGroups[2].style.opacity = r2(Math.min(1, v.products * 1.4));
    band.setAttribute("x", r2(v.band.x));
    band.setAttribute("width", r2(Math.max(0, v.band.w)));
    band.style.opacity = r2(v.band.o);
    // The line: from 0 at the left, through the total after each place, up to `upto` places.
    const whole = Math.min(d, Math.floor(v.upto + 1e-9));
    let line = `M${r2(LEFT)} ${r2(yTotal(0))}`;
    for (let k = 0; k < whole; k++) line += `L${r2(LEFT + (k + 1) * col)} ${r2(yTotal(totalIn(k, v)))}`;
    let last = whole > 0 ? totalIn(whole - 1, v) : 0;
    let endX = LEFT + whole * col;
    if (whole < d && v.upto > whole) {
      last = lerp(last, totalIn(whole, v), v.upto - whole);
      endX = LEFT + v.upto * col;
      line += `L${r2(endX)} ${r2(yTotal(last))}`;
    }
    path.setAttribute("d", line);
    fill.setAttribute("d", `${line}L${r2(endX)} ${r2(yTotal(0))}Z`);
    const shown = r2(Math.min(1, v.upto * 4));
    for (const e of [path, fill, end, endSays]) e.style.opacity = shown;
    end.setAttribute("cx", r2(endX));
    end.setAttribute("cy", r2(yTotal(last)));
    endSays.setAttribute("x", r2(endX + 8));
    endSays.setAttribute("y", r2(yTotal(last) + 4));
    endSays.textContent = f3(last);
    cosineLine.style.opacity = r2(v.done);
    cosineName.style.opacity = r2(v.done);
    drawCursor();
  };

  function drawCursor(): void {
    const on = place !== null;
    cursor.style.opacity = on ? "1" : "0";
    if (place === null) {
      cursorDot.style.opacity = "0";
      root.removeAttribute("aria-valuenow");
    } else {
      const x = xOf(place, view);
      cursor.setAttribute("x1", r2(x));
      cursor.setAttribute("x2", r2(x));
      // The dot marks the total up to the cursor's column, once the line has reached it.
      const slot = Math.round(slotAt(place, rank[place], view.sort));
      cursorDot.style.opacity = slot < view.upto - 0.01 ? "1" : "0";
      cursorDot.setAttribute("cx", r2(LEFT + (slot + 1) * col));
      cursorDot.setAttribute("cy", r2(yTotal(totalIn(slot, view))));
      root.setAttribute("aria-valuenow", String((sorted ? rank[place] : place) + 1));
    }
    root.setAttribute("aria-valuetext", reads(s, place, sorted));
  }

  const target = (f: SumFrame): View => {
    const g = s.groups[f.group];
    return {
      sort: f.sorted ? 1 : 0,
      upto: f.upto,
      // Between groups the band slides; with no group it fades where it stands.
      band: g ? { x: LEFT + (g.from - 1) * col, w: (g.to - g.from + 1) * col, o: 1 } : { ...view.band, o: 0 },
      grow: 1,
      products: f.products ? 1 : 0,
      done: f.done ? 1 : 0,
    };
  };

  const setPlace = (next: number | null): void => {
    if (next === place) return;
    place = next;
    drawCursor();
    tell(place);
  };
  /** The place standing in column `slot` in the frame's order, and the column a place stands in. */
  const placeIn = (slot: number): number => (sorted ? s.order[slot] : slot);
  const slotOf = (p: number): number => (sorted ? rank[p] : p);

  pointIn(
    root,
    (e) => {
      hold();
      const r = root.getBoundingClientRect();
      if (r.width > 0) setPlace(placeIn(columnAt(((e.clientX - r.left) / r.width) * W, d)));
    },
    () => document.activeElement !== root && setPlace(null),
  );
  root.addEventListener("blur", () => setPlace(null));
  const page = Math.max(1, s.groups[0] ? s.groups[0].to - s.groups[0].from + 1 : 1);
  root.addEventListener("keydown", (e) => {
    const now = place === null ? -1 : slotOf(place);
    const none = place === null;
    const keys: Record<string, number> = {
      ArrowRight: now + 1,
      ArrowUp: now + 1,
      ArrowLeft: none ? 0 : now - 1,
      ArrowDown: none ? 0 : now - 1,
      Home: 0,
      End: d - 1,
      PageUp: none ? 0 : now + page,
      PageDown: none ? 0 : now - page,
    };
    if (!(e.key in keys)) return;
    e.preventDefault();
    hold();
    const slot = Math.min(d - 1, Math.max(0, keys[e.key]));
    setPlace(placeIn(slot));
    // Keep the cursor in sight when the strip scrolls inside its box.
    const px = (slotX(slot) / W) * root.getBoundingClientRect().width;
    if (px < box.scrollLeft + 24 || px > box.scrollLeft + box.clientWidth - 24) box.scrollLeft = px - box.clientWidth / 2;
  });

  // Following the sum on a narrow screen: each frame scrolls the box, never the page, to where that frame's point is,
  // until the reader scrolls the box or moves the cursor; then the box stays where they put it until the next frame.
  let aim: "start" | "end" | number = "start";
  let held = false;
  const room = (): number => box.scrollWidth - box.clientWidth;
  const edges = (): void => {
    const more = room() > 1;
    const left = more && box.scrollLeft > 1;
    box.classList.toggle("more-left", left);
    box.classList.toggle("more-right", more && box.scrollLeft < room() - 1);
    // The rows' names and the cosine's stay at the left of what is in view, clear of the fade there.
    const width = root.getBoundingClientRect().width;
    const shift = left && width > 0 ? ((box.scrollLeft + 36) / width) * W : 0;
    for (const label of labels) label.setAttribute("x", r2(LEFT + 1 + shift));
    cosineName.setAttribute("x", r2(LEFT + 4 + shift));
  };
  const follow = (smooth: boolean): void => {
    if (held || room() <= 1) return edges();
    const width = root.getBoundingClientRect().width;
    const left = aim === "start" ? 0 : aim === "end" ? room() : Math.min(room(), Math.max(0, (aim / W) * width - box.clientWidth / 2));
    if (Math.abs(left - box.scrollLeft) > 0.5) box.scrollTo({ left, behavior: smooth ? "smooth" : "auto" });
    edges();
  };
  const hold = (): void => {
    if (held) return;
    held = true;
    // A smooth scroll under way stops where it is.
    box.scrollTo({ left: box.scrollLeft, behavior: "auto" });
  };
  for (const type of ["wheel", "touchstart", "pointerdown"]) box.addEventListener(type, hold, { passive: true });
  box.addEventListener("scroll", edges, { passive: true });
  // The box has its width only once it is on the page, and a reader who turns the phone changes it.
  new ResizeObserver(() => follow(false)).observe(box);

  return {
    root: wrap,
    show(frame, ms) {
      moving?.stop();
      const g = s.groups[frame.group];
      // The sorted frame starts at the left, where the largest products stand; the frame before it ends at the right, with the line.
      aim = g ? LEFT + ((g.from - 1 + g.to) / 2) * col : frame.done && !frame.sorted ? "end" : "start";
      held = false;
      follow(ms > 0);
      const [from, to] = [view, target(frame)];
      const turned = sorted !== frame.sorted;
      sorted = frame.sorted;
      moving = move(ms, (t) => draw(mixView(from, to, ease(t))), () => root.isConnected);
      if (turned) tell(place);
    },
    point(next) {
      if (next !== null) hold();
      setPlace(next);
    },
    onPoint(f) {
      tell = f;
    },
  };
}
