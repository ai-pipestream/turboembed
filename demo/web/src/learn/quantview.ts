// The picture of `run quantize`: the vector as three strips, a column
// per dimension, and under them the ruler of one dimension, on a card
// that points at its column. The strips are the float32 values, the
// int8 codes read back, and the bits. The ruler has the values of the
// calibration sentences as dots, the range they span, the value itself,
// and a close-up of the steps around it (viz/rulermap.ts).
//
// It is drawn in CSS pixels at the width it has, so its numbers are as
// large on a phone as on a wide page. The strips are one stop of the Tab
// key: a pointer or the arrow keys choose a dimension, and the ruler
// follows.

import { el } from "../dom.js";
import { PARTS, STEPS, f4, type Dimension, type Part, type QuantDoc, type QuantFrame } from "../viz/quantstory.js";
import { dotSize, labels, piles, rulerMap, type RulerMap } from "../viz/rulermap.js";
import { n as px, s as svg } from "../viz/svg.js";
import { grouped } from "../viz/scorestory.js";
import { pointIn } from "./pointing.js";
import type { By } from "./rowwalk.js";
import { move, type Move } from "./tween.js";

/** The strips: where each one's name stands, and where its plot is. */
const ROWS = [
  { name: 11, top: 16, h: 60 },
  { name: 92, top: 97, h: 60 },
  { name: 176, top: 181, h: 26 },
];
const STRIPS = 207;
/** The card of the ruler: its top, and the heights inside it. */
const CARD = STRIPS + 10;
const PIN = CARD + 36;
const LINE = CARD + 107;
const ENDS = LINE + 21;
const CLOSE_TOP = LINE + 33;
const CLOSE_H = 50;
const HEIGHT = CLOSE_TOP + CLOSE_H + 1;

/** How far each part of the picture has come, from 0 to 1. */
interface Shown {
  rain: number;
  range: number;
  code: number;
  back: number;
  codes: number;
  outside: number;
  bits: number;
  /** How far the ruler has gone from the last frame's dimension to this one's. */
  slide: number;
}

/** When in a move each part has its turn. */
const TURN: Record<keyof Shown, [number, number]> = {
  slide: [0, 0.55],
  rain: [0, 0.72],
  range: [0.62, 1],
  code: [0, 1],
  back: [0, 0.8],
  codes: [0, 1],
  outside: [0.5, 1],
  bits: [0, 1],
};

const clamp = (v: number): number => Math.min(1, Math.max(0, v));
const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;
const smooth = (t: number): number => (t < 0.5 ? 4 * t * t * t : 1 - (2 - 2 * t) ** 3 / 2);
/** The share of `t` between `from` and `to`. */
const part = (t: number, from: number, to: number): number => clamp((t - from) / (to - from));
/** A fall that ends with one small bounce. */
const fall = (t: number): number => (t < 0.7 ? (t / 0.7) ** 2 : 1 - 0.1 * Math.sin(((t - 0.7) / 0.3) * Math.PI));

export interface QuantView {
  root: HTMLElement;
  /** Shows a frame; the move into it takes `ms`. */
  show(frame: QuantFrame, ms: number): void;
  /** Puts the ruler on the dimension the reader chose, or back on the frame's. Returns the one that is shown. */
  point(dim: number | null): number;
  /** Called with the dimension the reader points at or walks to, or null. */
  onPoint(tell: (dim: number | null, by: By) => void): void;
}

/** What a frame shows of each part. */
function shownIn(name: Part): Omit<Shown, "slide"> {
  const at = PARTS.indexOf(name);
  const from = (p: Part): number => (at >= PARTS.indexOf(p) ? 1 : 0);
  return { rain: from("range"), range: from("range"), code: from("code"), back: from("back"), codes: from("codes"), outside: from("outside"), bits: from("bits") };
}

/** The view of `doc`. `reads` says a dimension in words, for a screen reader. */
export function quantView(doc: QuantDoc, dims: readonly Dimension[], reads: (dim: number) => string): QuantView {
  const n = dims.length;
  // The strips reach as far as the largest value, and as far as 19 in 20 of the ranges.
  const reach = dims.map((d) => Math.max(Math.abs(d.low), Math.abs(d.high))).sort((a, b) => a - b);
  const largest = Math.max(1e-9, reach[Math.floor(0.95 * (n - 1))], ...dims.map((d) => Math.max(Math.abs(d.value), d.side === "inside" ? 0 : Math.abs(d.back))));
  const text = (cls: string, words = ""): SVGTextElement => svg("text", { class: cls }, words);

  // The strips.
  const bytes = [n * 4, n, Math.ceil(n / 8)];
  const names = ["float32", "int8, read back", "binary"].map((name, k) => svg("text", { class: k ? "qz-name" : "qz-name on", x: 1, y: ROWS[k].name }, svg("tspan", { class: "qz-form" }, name), svg("tspan", { class: "qz-size", dx: 8 }, `${grouped(bytes[k])} bytes`)));
  // The two marks in the strips that need a name: at the other end of their strip's line.
  const bandKey = svg("g", { class: "qz-key" }, svg("rect", { class: "qz-is-band", x: 0, y: -8.5, width: 11, height: 9 }), svg("text", { x: 16 }, "a dimension's range"));
  const outKey = svg("g", { class: "qz-key" }, svg("path", { class: "qz-is-out", d: "M0 0h7l-3.5 -6z" }), svg("text", { x: 12 }, "outside its range"));
  const middles = ROWS.map((r) => svg("line", { class: "qz-middle", x1: 0, y1: r.top + r.h / 2, y2: r.top + r.h / 2 }));
  const bands = dims.map(() => svg("rect", { class: "qz-band" }));
  const bars = [0, 1, 2].map((row) => dims.map((d) => svg("rect", { class: row === 2 && d.bit === 0 ? "qz-bar qz-zero" : "qz-bar" })));
  const marks = dims.filter((d) => d.side !== "inside").map((d) => ({ d, el: svg("path", { class: "qz-out" }) }));
  const cursor = svg("path", { class: "qz-cursor" });
  const strips = svg("g", { class: "qz-strips" }, svg("rect", { class: "qz-area", x: 0, y: 0, height: STRIPS }), ...bands, ...middles, ...bars.flat(), ...marks.map((m) => m.el), cursor, ...names, bandKey, outKey);
  const area = strips.firstElementChild as SVGRectElement;

  // The ruler's card.
  const card = svg("path", { class: "qz-card" });
  const title = text("qz-title");
  const key = svg("g", { class: "qz-key" }, svg("circle", { class: "qz-dot", cx: 4, cy: -4, r: 3 }), svg("text", { x: 11 }, "a calibration sentence"));
  const sides = [svg("rect", { class: "qz-side" }), svg("rect", { class: "qz-side qz-one" })];
  const sideSays = [text("qz-bit", "bit 0"), text("qz-bit", "bit 1")];
  const line = svg("line", { class: "qz-line", y1: LINE, y2: LINE });
  const ruled = svg("line", { class: "qz-steps", y1: LINE + 4.5, y2: LINE + 4.5 });
  const range = svg("rect", { class: "qz-range", y: PIN + 6, height: LINE - PIN - 6 });
  const walls = [0, 1].map(() => svg("line", { class: "qz-wall", y1: PIN + 6, y2: LINE + 9 }));
  const ends = [text("qz-end"), text("qz-end")];
  const zero = svg("g", { class: "qz-nought" }, svg("line", { y1: LINE - 4, y2: LINE + 9 }), svg("text", { y: ENDS }, "0"));
  const dots = doc.samples.map(() => svg("circle", { class: "qz-dot" }));
  const pin = svg("g", { class: "qz-pin" }, svg("line", { y1: PIN + 3, y2: LINE }), svg("circle", { cy: LINE, r: 4.2 }));
  const pinSays = text("qz-value");
  const back = svg("path", { class: "qz-pushed" });
  const fan = svg("path", { class: "qz-fan" });
  const close = svg("g", { class: "qz-close" });
  const runner = svg("circle", { class: "qz-runner", r: 4.2 });
  const ring = svg("circle", { class: "qz-ring", r: 5.2 });
  const ringSays = text("qz-back");
  const ruler = svg("g", { class: "qz-ruler", "aria-hidden": "true" }, card, ...sides, range, ...dots, line, ruled, ...walls, zero, ...sideSays, ...ends, fan, close, back, pin, pinSays, runner, ring, ringSays, title, key);

  const root = svg("svg", { class: "qz-view", height: HEIGHT, tabindex: "0", role: "slider", "aria-label": "The dimensions of the vector", "aria-valuemin": 1, "aria-valuemax": n, "aria-orientation": "horizontal" }, strips, ruler);
  const box = el("div", { class: "qz-box" });
  box.append(root);

  let width = 0;
  let at: Shown = { ...shownIn("vector"), slide: 1 };
  /** The dimension of the last frame, of this one, and the reader's own. */
  let [before, now, chosen] = [0, 0, null as number | null];
  let moving: Move | null = null;
  let tell: (dim: number | null, by: By) => void = () => {};

  const column = (d: number): number => ((d + 0.5) * width) / n;
  const set = (e: SVGElement, attrs: Record<string, number>): void => {
    for (const [k, v] of Object.entries(attrs)) {
      const text = px(v);
      if (e.getAttribute(k) !== text) e.setAttribute(k, text);
    }
  };
  const fade = (e: SVGElement, share: number): void => void (e.style.opacity = px(share));

  /** Puts the strips' columns where the width has them. */
  const layStrips = (): void => {
    const w = Math.max(0.7, (width / n) * 0.78);
    area.setAttribute("width", px(width));
    // Each key ends at the right edge, however wide its words are in the reader's font.
    for (const [k, e] of [bandKey, outKey].entries()) {
      const words = e.lastElementChild as SVGTextElement;
      e.setAttribute("transform", `translate(${px(width - 1 - Number(words.getAttribute("x")) - words.getComputedTextLength())} ${ROWS[k].name})`);
    }
    for (const m of middles) set(m, { x2: width });
    dims.forEach((d, i) => {
      const x = column(i) - w / 2;
      for (const row of bars) set(row[i], { x, width: w });
      const [y, h] = [ROWS[0].top + ROWS[0].h / 2, ROWS[0].h / 2];
      const [top, foot] = [d.high, d.low].map((v) => y - Math.max(-1, Math.min(1, v / largest)) * h);
      set(bands[i], { x: (i * width) / n, width: width / n, y: top, height: Math.max(0.6, foot - top) });
    });
    // A mark stands at the end of a bar that the range cut short.
    for (const { d, el: mark } of marks) {
      const [x, middle, up] = [column(d.at), ROWS[1].top + ROWS[1].h / 2, d.side === "above"];
      const tip = middle - (d.back / largest) * (ROWS[1].h / 2);
      const y = up ? Math.min(middle, tip) - 2 : Math.max(middle, tip) + 2;
      mark.setAttribute("d", `M${px(x - 3.5)} ${px(y)}h7l-3.5 ${up ? -6 : 6}z`);
    }
  };

  /** One bar about its strip's middle line, `share` of its height. */
  const bar = (row: number, i: number, value: number, share: number): void => {
    const half = (ROWS[row].h / 2) * share;
    const h = Math.max(share > 0 ? 0.6 : 0, Math.min(1, Math.abs(value)) * half);
    const y = ROWS[row].top + ROWS[row].h / 2;
    set(bars[row][i], { y: value >= 0 ? y - h : y, height: h });
  };
  /** How far column `i` has come when `share` of a sweep from left to right is done. */
  const swept = (i: number, share: number): number => smooth(clamp(share * 1.25 - (i / n) * 0.95) / 0.3 > 1 ? 1 : clamp(share * 1.25 - (i / n) * 0.95) / 0.3);
  const drawStrips = (): void => {
    dims.forEach((d, i) => {
      bar(0, i, d.value / largest, 1);
      bar(1, i, d.back / largest, swept(i, at.codes));
      bar(2, i, d.bit ? 1 : -1, swept(i, at.bits));
      fade(bands[i], swept(i, at.codes));
    });
    for (const m of marks) fade(m.el, at.outside);
    // A strip that is still empty has its name in soft colour.
    names[1].classList.toggle("on", at.codes > 0);
    names[2].classList.toggle("on", at.bits > 0);
    fade(bandKey, part(at.codes, 0, 0.3));
    fade(outKey, marks.length ? at.outside : 0);
  };

  /** The ruler of the shown dimension, or on its way from one dimension to another. */
  const drawRuler = (): void => {
    const shown = dims[chosen ?? now];
    const from = chosen === null && at.slide < 1 ? dims[before] : shown;
    const slide = chosen === null ? smooth(at.slide) : 1;
    const [a, b] = [rulerMap(from, width), rulerMap(shown, width)];
    const mix = (of: (m: RulerMap) => number): number => lerp(of(a), of(b), slide);
    const d = slide < 0.5 ? from : shown;
    const m = slide < 0.5 ? a : b;
    const col = lerp(column(from.at), column(shown.at), slide);

    // The line through the column leaves the strips' names free.
    cursor.setAttribute("d", ROWS.map((row, k) => `M${px(col)} ${row.top - 2}V${k === 2 ? CARD - 4 : row.top + row.h + 2}`).join(""));
    // The card points at the column. At an end of the strips its corner there is square, so that the point still fits.
    const [left, right] = [Math.max(0.5, col - 7), Math.min(width - 0.5, col + 7)];
    const corners = [left < 9 ? `M0.5 ${CARD + 1}` : `M0.5 ${CARD + 9}q0 -8 8 -8`, right > width - 9 ? `H${px(width - 0.5)}` : `H${px(width - 8.5)}q8 0 8 8`];
    card.setAttribute("d", `${corners[0]}H${px(left)}L${px(col)} ${CARD - 6}L${px(right)} ${CARD + 1}${corners[1]}V${HEIGHT - 8}q0 7.5 -8 7.5H8.5q-8 0 -8 -7.5Z`);
    title.textContent = `Dimension ${d.at + 1}`;
    set(title, { x: 12, y: CARD + 19 });
    key.setAttribute("transform", `translate(${px(width - 146)} ${CARD + 18})`);
    fade(key, part(at.rain, 0, 0.3));

    // The dots fall one after another, and each goes to its next place when the dimension changes.
    const room = LINE - PIN - 10;
    const r = dotSize(doc.samples.length, width, room);
    const places = [from, shown].map((dim, k) => {
      const map = k ? b : a;
      const xs = doc.samples.map((v) => map.x(v[dim.at]));
      return { xs, ups: piles(xs, r, room) };
    });
    dots.forEach((dot, i) => {
      const own = clamp((at.rain * 1.6 - (i / dots.length) * 0.6) / 1);
      const y = LINE - lerp(places[0].ups[i], places[1].ups[i], slide);
      set(dot, { r, cx: lerp(places[0].xs[i], places[1].xs[i], slide), cy: lerp(CARD + 6, y, fall(own)) });
      fade(dot, part(own, 0, 0.35));
    });

    // The two ends close in on the dots.
    const closing = smooth(at.range);
    const [low, high] = [lerp(4, mix((q) => q.low), closing), lerp(width - 4, mix((q) => q.high), closing)];
    set(line, { x1: 6, x2: width - 6 });
    set(range, { x: low, width: Math.max(0, high - low) });
    set(walls[0], { x1: low, x2: low });
    set(walls[1], { x1: high, x2: high });
    for (const e of [range, ...walls]) fade(e, at.range > 0 ? 1 : 0);
    const says = [`lowest ${f4(d.low)}`, `highest ${f4(d.high)}`];
    const lefts = labels(low, high, says[0].length * 6.3, says[1].length * 6.3, width - 12);
    ends.forEach((e, k) => {
      e.textContent = says[k];
      set(e, { x: lefts[k] + 6, y: ENDS });
      fade(e, part(at.range, 0.5, 1));
    });
    // Zero has its tick where no end's label is in the way.
    const nought = m.zero ?? -99;
    const clear = ends.every((_, k) => at.range === 0 || nought < lefts[k] - 4 || nought > lefts[k] + 6 + says[k].length * 6.3 + 8);
    zero.setAttribute("transform", `translate(${px(nought)} 0)`);
    zero.classList.toggle("near", !clear);

    // The value.
    const x = mix((q) => q.value);
    pin.setAttribute("transform", `translate(${px(x)} 0)`);
    pinSays.textContent = f4(d.value);
    set(pinSays, { x: Math.min(width - 26, Math.max(26, x)), y: PIN - 1 });

    // The steps, and the close-up of those around the value.
    const comb = (high - low) / STEPS;
    set(ruled, { x1: low, x2: high });
    ruled.style.strokeDasharray = `${px(Math.max(0.3, comb * 0.42))} ${Math.max(0.01, comb - Math.max(0.3, comb * 0.42)).toFixed(4)}`;
    fade(ruled, comb > 0 ? part(at.code, 0, 0.3) : 0);
    const open = m.cells.length ? smooth(part(at.code, 0.15, 0.7)) * (slide < 1 ? Math.abs(2 * slide - 1) : 1) : 0;
    const foot = lerp(CLOSE_TOP, CLOSE_TOP + CLOSE_H, open);
    fan.setAttribute("d", `M${px(m.window.from)} ${LINE + 9}H${px(Math.max(m.window.from + 1, m.window.to))}L${px(lerp(m.window.to, width - 6, open))} ${CLOSE_TOP}H${px(lerp(m.window.from, 6, open))}Z`);
    fade(fan, open);
    drawClose(m, d, foot, open);
    const inner = (v: number): number => 6 + (v * (width - 12)) / width;
    const spot = CLOSE_TOP + 17;
    // The value goes from the ruler into its step.
    const into = smooth(part(at.code, 0.55, 1));
    if (m.dot === null) fade(runner, 0);
    else {
      set(runner, { cx: lerp(x, inner(m.dot), into), cy: lerp(LINE, spot, into) });
      fade(runner, into > 0 && slide === 1 ? 1 : 0);
    }
    // Read back: the middle of the step, or the end of the range.
    const read = smooth(at.back);
    if (m.ring !== null) {
      const to = inner(m.ring);
      set(ring, { cx: lerp(m.dot === null ? to : inner(m.dot), to, read), cy: spot });
      ringSays.textContent = f4(d.back);
      // Its number stands on the side where the value is not.
      const after = m.dot === null ? to + 62 < width : m.ring >= m.dot;
      set(ringSays, { x: to + (after ? 10 : -10), y: spot + 4 });
      ringSays.setAttribute("text-anchor", after ? "start" : "end");
    }
    for (const e of [ring, ringSays]) fade(e, slide === 1 && m.ring !== null ? part(at.back, 0.1, 0.6) : 0);
    // A value past an end goes back to it.
    const past = d.side !== "inside" && at.back > 0 && slide === 1;
    const end = d.side === "above" ? high : low;
    const way = end < x ? 1 : -1;
    back.setAttribute("d", past ? `M${px(x)} ${LINE - 26}H${px(end + way * 3)}m${way * 5} -4l${way * -5} 4l${way * 5} 4` : "");

    // The bit: on which side of zero the value is.
    const cut = Math.min(width - 2, Math.max(2, m.zero ?? (d.value > 0 ? 2 : width - 2)));
    const half = [
      { x: 2, w: cut - 2 },
      { x: cut, w: width - 2 - cut },
    ];
    sides.forEach((e, k) => {
      set(e, { x: half[k].x, width: Math.max(0, half[k].w), y: PIN + 6, height: LINE - PIN - 6 });
      fade(e, at.bits);
      e.classList.toggle("own", d.bit === k);
      set(sideSays[k], { x: k ? width - 8 : 8, y: LINE - 7 });
      sideSays[k].setAttribute("text-anchor", k ? "end" : "start");
      sideSays[k].classList.toggle("own", d.bit === k);
      fade(sideSays[k], half[k].w > 34 ? at.bits : 0);
    });
    root.setAttribute("aria-valuenow", String((chosen ?? now) + 1));
    root.setAttribute("aria-valuetext", reads(chosen ?? now));
  };

  let closeOf = "";
  /** The close-up's cells; they are made again only for another dimension or width. */
  const drawClose = (m: RulerMap, d: Dimension, foot: number, open: number): void => {
    const own = `${d.at} ${width}`;
    if (own !== closeOf) {
      closeOf = own;
      const scale = (width - 12) / width;
      close.replaceChildren(
        ...m.cells.map((c) => {
          const mine = c.code === d.code && !(c.kind === "below" && d.side === "inside");
          return svg(
            "g",
            { class: `qz-cell${mine ? " own" : ""}${c.kind === "step" ? "" : " past"}`, transform: `translate(${px(6 + c.x * scale)} 0)` },
            svg("rect", { y: CLOSE_TOP, width: px(c.w * scale), height: CLOSE_H }),
            svg("text", { x: px((c.w * scale) / 2), y: CLOSE_TOP + CLOSE_H - 8 }, String(c.code)),
          );
        }),
      );
    }
    fade(close, open);
    close.style.clipPath = `inset(0 0 ${px(CLOSE_TOP + CLOSE_H - foot)}px 0)`;
  };

  const draw = (): void => {
    if (!width) return;
    drawStrips();
    drawRuler();
  };
  const size = (): void => {
    const w = Math.floor(box.clientWidth);
    if (!w || w === width) return;
    width = w;
    root.setAttribute("width", String(w));
    layStrips();
    draw();
  };
  new ResizeObserver(size).observe(box);

  /** The dimension whose column is under the pointer. */
  const under = (e: PointerEvent): number | null => {
    const place = root.getBoundingClientRect();
    if (e.clientY - place.top > STRIPS + 4) return null;
    return Math.min(n - 1, Math.max(0, Math.floor(((e.clientX - place.left) / Math.max(1, place.width)) * n)));
  };
  pointIn(root, (e) => tell(under(e), "over"), () => tell(null, "over"), (e) => tell(under(e), "tap"));
  let walked: number | null = null;
  root.addEventListener("keydown", (e) => {
    // Alt+Left and its like are the browser's own.
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    const from = walked ?? chosen ?? now;
    const keys: Record<string, number> = { ArrowRight: from + 1, ArrowUp: from + 1, ArrowLeft: from - 1, ArrowDown: from - 1, PageUp: from + 16, PageDown: from - 16, Home: 0, End: n - 1 };
    if (e.key === "Escape" && walked !== null) {
      walked = null;
      return tell(null, "tap");
    }
    if (!(e.key in keys)) return;
    e.preventDefault();
    walked = Math.min(n - 1, Math.max(0, keys[e.key]));
    // A key's choice stays, as a click's does.
    tell(walked, "tap");
  });
  root.addEventListener("blur", () => {
    if (walked === null) return;
    walked = null;
    tell(null, "tap");
  });

  return {
    root: box,
    show(frame, ms) {
      moving?.stop();
      const to: Shown = { ...shownIn(frame.part), slide: 1 };
      // A figure with no value outside its range has no frame for it, and no mark.
      const from = { ...at, slide: frame.dim === now ? 1 : 0 };
      before = now;
      now = frame.dim;
      moving = move(
        ms,
        (t) => {
          for (const k of Object.keys(TURN) as (keyof Shown)[]) at[k] = lerp(from[k], to[k], part(t, ...TURN[k]));
          draw();
        },
        () => box.isConnected,
      );
    },
    point(dim) {
      if (dim !== chosen) {
        chosen = dim;
        if (width) drawRuler();
      }
      return chosen ?? now;
    },
    onPoint(f) {
      tell = f;
    },
  };
}
