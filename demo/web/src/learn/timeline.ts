// Draws the `run stream` figure: one row for every event the plan
// promises, on a time axis of milliseconds since the page sent the call.
// While the call runs a playhead crosses the lanes in real time and each
// event's mark lands the moment it arrives; once the call is over the
// shared clock replays it one event at a time. The rows, the sentences
// and the table come from viz/streamstory.ts; this file only draws.

import { el } from "../dom.js";
import { n, s } from "../viz/svg.js";
import { axisOf, captionOf, counted, framesOf, legendOf, ms, reservedSays, rowsOf, rowSays, stagesOf, tableOf, wroteOf, type Arrival, type Axis, type Frame, type Kind, type LegendItem, type Row, type Run } from "../viz/streamstory.js";
import { clock, readingTimes } from "./clock.js";
import { pointIn } from "./pointing.js";
import { rowWalk } from "./rowwalk.js";
import { readIn } from "./readbar.js";

/** How long a frame stays while the figure replays, at least. */
const FRAME_MS = 1600;
/** How long a mark takes to land, the axis to grow, and the playhead to move to a frame's time. */
const LAND_MS = 320;
const GROW_MS = 380;
const HEAD_MS = 520;
/** The rows the figure keeps room for before the plan arrives, so the page does not jump. */
const ROOM = 12;

const MONO = 'ui-monospace, "SF Mono", Menlo, Consolas, monospace';
const SANS = "system-ui, -apple-system, \"Segoe UI\", Roboto, sans-serif";

/** What the block's code does with the figure. */
export interface Timeline {
  root: HTMLElement;
  /** The call was sent at `t0`, a `performance.now()`: the playhead starts. */
  start(t0: number): void;
  /** An event was added to the run: its row fills now. */
  arrived(): void;
  /** The run has its end: the end is drawn and the clock takes over. */
  ended(): void;
  /** The call failed in a way the block does not show: nothing moves any more. */
  halt(): void;
}

/** How wide a text is drawn, near enough to place it. */
let ruler: CanvasRenderingContext2D | null = null;
function widthOf(text: string, px: number, family: string): number {
  ruler ??= document.createElement("canvas").getContext("2d");
  if (!ruler) return text.length * px * 0.62;
  ruler.font = `${px}px ${family}`;
  return ruler.measureText(text).width;
}

const ease = (t: number): number => 1 - (1 - t) ** 3;

/** The shape of an event's mark, by its kind, centred on 0, 0. */
function shape(kind: Kind, r: number): SVGElement {
  if (kind === "started") return s("polygon", { class: "tl-shape", points: `0,${-r * 1.25} ${r * 1.25},0 0,${r * 1.25} ${-r * 1.25},0` });
  if (kind === "layers_ready") return s("circle", { class: "tl-shape", r });
  if (kind === "step_failed") {
    const c = r * 0.5;
    return s("g", {}, s("circle", { class: "tl-shape tl-ring", r }), s("path", { class: "tl-cross", d: `M${-c},${-c}L${c},${c}M${c},${-c}L${-c},${c}` }));
  }
  const box = s("rect", { class: "tl-shape", x: -r, y: -r, width: 2 * r, height: 2 * r, rx: 2.5 });
  if (kind === "complete") return box;
  return s("g", {}, box, s("path", { class: "tl-tick", d: `M${-r * 0.5},${r * 0.05}L${-r * 0.12},${r * 0.45}L${r * 0.55},${-r * 0.45}` }));
}

/** Whether a mark carries its number inside, or beside it. */
const inside = (kind: Kind): boolean => kind === "started" || kind === "layers_ready" || kind === "complete";

/** A small picture of a mark for the legend. */
function swatch(kind: Kind | "empty"): SVGSVGElement {
  const svg = s("svg", { class: `tl-swatch tl-${kind}`, viewBox: "-9 -9 18 18", width: 16, height: 16, "aria-hidden": "true" });
  svg.append(kind === "empty" ? s("circle", { class: "tl-hollow", r: 6 }) : shape(kind, 6));
  return svg;
}

/** The words beside a row's mark. */
function labelOf(a: Arrival): string {
  if (a.kind === "started") return counted(a.plan?.length ?? 0, "step");
  if (a.kind === "complete") return counted(a.layers?.length ?? 0, "layer");
  if (a.kind === "receipt") return a.status ?? "";
  return wroteOf(a);
}

/** Where everything goes at a width. */
interface Layout {
  w: number;
  h: number;
  narrow: boolean;
  stageW: number;
  nameX: number;
  x0: number;
  x1: number;
  top: number;
  rowH: number;
  lanesEnd: number;
  axisY: number;
  laneY(r: number): number;
  nameY(r: number): number;
}

function layoutOf(width: number, rows: number): Layout {
  const w = Math.max(300, Math.round(width));
  const narrow = w < 560;
  const stageW = narrow ? 50 : 62;
  const nameW = narrow ? 0 : Math.min(240, Math.round(w * 0.34));
  const x0 = stageW + nameW + 16;
  const x1 = w - 22;
  const top = 34;
  const rowH = narrow ? 42 : 30;
  const lanesEnd = top + Math.max(ROOM, rows) * rowH;
  const axisY = lanesEnd + 20;
  return {
    w,
    h: axisY + 46,
    narrow,
    stageW,
    nameX: narrow ? stageW + 4 : stageW + nameW,
    x0,
    x1,
    top,
    rowH,
    lanesEnd,
    axisY,
    laneY: (r) => top + r * rowH + (narrow ? 29 : rowH / 2),
    nameY: (r) => top + r * rowH + (narrow ? 13 : rowH / 2 + 4),
  };
}

/** The figure for `run`, empty until its events arrive. */
export function timeline(run: Run, reduced: boolean): Timeline {
  const svg = s("svg", { class: "tl-svg", tabindex: "0", role: "group", "aria-label": "The events of the call on a time axis, one row each. The arrow keys move from row to row and the line under the picture reads the row." });
  const wrap = el("div", { class: "tl-wrap" });
  wrap.append(svg);
  const says = el("p", { class: "turbo-says tl-says", role: "status" });
  const idle = "Point at a row, or choose the picture and use the arrow keys, to read it.";
  const reads = el("p", { class: "turbo-pointed tl-reads", "aria-live": "polite", text: idle });
  // The narration and the reading line keep the room of the longest thing they can say, so nothing under them moves.
  const longest = [...reservedSays(run.sent), idle];
  const held = (line: HTMLElement, texts: string[]): HTMLElement =>
    el("div", { class: "tl-hold" }, line, texts.map((text) => el("p", { class: `${line.className} tl-sizer`, "aria-hidden": "true", text })));
  const names: Record<LegendItem, string> = {
    started: "started: the plan",
    layers_ready: "layers_ready: a finished step",
    step_failed: "step_failed: a step failed",
    complete: "complete: the document",
    receipt: "receipt",
    empty: "not arrived",
  };
  const items = (Object.keys(names) as LegendItem[]).map((item) => ({ item, span: el("span", { "data-item": item }, swatch(item), names[item]) }));
  const legend = el("p", { class: "turbo-legend tl-legend" }, items.map((i) => i.span));
  // The legend's room is that of every item, so a kind that arrives does not push the clock down.
  const legendRoom = el("p", { class: "turbo-legend tl-legend tl-sizer", "aria-hidden": "true" }, items.map((i) => el("span", {}, swatch(i.item), names[i.item])));
  const legendHold = el("div", { class: "tl-hold" }, legend, legendRoom);
  const shownItems = (): void => {
    const on = new Set(legendOf(run, k));
    for (const i of items) i.span.hidden = !on.has(i.item);
  };
  // The clock's room is kept while the call runs; its controls come when there is a run to replay.
  const waiting = el(
    "div",
    { class: "turbo-clock tl-waiting", "aria-hidden": "true" },
    ["Play", "Back", "Step"].map((t) => {
      const b = el("button", { type: "button", text: t });
      b.disabled = true;
      return b;
    }),
    el("input", { type: "range", disabled: "" }),
    el("span", { class: "turbo-frame", text: "The call is running" }),
  );
  let ticker: HTMLElement = waiting;
  const caption = el("p", { class: "turbo-note tl-caption" });
  const table = el("table", { class: "turbo-matrix tl-table" });
  const scroll = el("div", { class: "turbo-scroll tl-scroll", tabindex: "0", role: "group", "aria-label": "Every event of the call" }, table);
  // The table is one stop: the arrow keys on its box walk the events, as pointing at a row does.
  // A tap chooses the event, as the keys on the picture do.
  const walk = rowWalk(scroll, [], (i, by) => {
    const key = i === null ? undefined : table.querySelectorAll<HTMLElement>("tr[data-key]")[i]?.dataset.key;
    const at = key === undefined ? -1 : rows.findIndex((x) => x.key === key);
    (by === "tap" ? choose : point)(at >= 0 ? at : null);
  });
  const stage = el("div", { class: "turbo-stage tl-stage" }, held(says, longest), wrap, legendHold, ticker, held(reads, longest));
  const root = el("div", { class: "turbo-stream" }, stage, caption, scroll);

  // What is shown: the first `k` arrivals, whether it is the end frame, and where the playhead is.
  let k = 0;
  let atEnd = false;
  let live = false;
  let halted = false;
  let t0 = 0;
  let head: number | null = reduced ? null : 0;
  let headFrom = 0;
  let headTo = 0;
  let headStart = -1;
  // The axis: its target and the right end drawn, which slides to a new target.
  let axis: Axis = axisOf(run.sent.deadline ?? 0);
  let shownEnd = axis.end;
  let endFrom = shownEnd;
  let endStart = -1;
  const landed = new Map<number, number>();
  let chosen: number | null = null;
  let pointed: number | null = null;
  let rows: Row[] = rowsOf(run, 0);
  let animate = !reduced;

  const now = (): number => performance.now();
  // The figure's width, read when the frame is drawn and whenever its box changes size, never on every paint.
  let width = 0;
  const widthNow = (): number => width || (width = wrap.clientWidth) || 640;
  const elapsed = (): number => now() - t0;

  /** Sets the axis to hold `max`; the drawn end slides there. */
  const hold = (max: number, t: number): void => {
    const next = axisOf(Math.max(max, run.sent.deadline ?? 0));
    if (next.end === axis.end) return;
    axis = next;
    if (reduced || !animate) {
      shownEnd = next.end;
      endStart = -1;
    } else {
      endFrom = shownEnd;
      endStart = t;
    }
  };

  const paint = (): void => {
    const t = now();
    // The axis's slide and the playhead's move, where they are now.
    if (endStart >= 0) {
      const p = Math.min(1, (t - endStart) / GROW_MS);
      shownEnd = endFrom + (axis.end - endFrom) * ease(p);
      if (p >= 1) endStart = -1;
    }
    if (live && !reduced) head = elapsed();
    else if (headStart >= 0) {
      const p = Math.min(1, (t - headStart) / HEAD_MS);
      head = headFrom + (headTo - headFrom) * ease(p);
      if (p >= 1) headStart = -1;
    }
    const L = layoutOf(widthNow(), rows.length);
    const x = (ms: number): number => L.x0 + (Math.max(0, ms) / shownEnd) * (L.x1 - L.x0);
    svg.setAttribute("width", String(L.w));
    svg.setAttribute("height", String(L.h));
    svg.setAttribute("viewBox", `0 0 ${L.w} ${L.h}`);
    const out: SVGElement[] = [];
    const lit = pointed ?? chosen;
    if (lit !== null && lit < rows.length) out.push(s("rect", { class: "tl-lit", x: 2, y: L.top + lit * L.rowH, width: L.w - 4, height: L.rowH, rx: 6 }));
    // The grid at the axis's ticks.
    for (const tick of axis.ticks) {
      const gx = x(tick);
      if (gx > L.x1 + 0.5) continue;
      out.push(s("line", { class: "tl-grid", x1: n(gx), x2: n(gx), y1: L.top - 2, y2: L.lanesEnd }));
    }
    const ended = atEnd && run.end !== null;
    const marks: { r: number; x: number }[] = [];
    const labels: { r: number; x: number; y: number; side: string; text: string; name: string }[] = [];
    // The deadline's line and the end's line go in here, under the rows, so that neither strikes through a mark's number.
    const under = out.length;
    // The rows.
    rows.forEach((row, r) => {
      const y = L.laneY(r);
      const g = s("g", { class: `tl-row tl-${row.kind}${row.arrival === undefined ? " tl-empty" : ""}${row.promised ? "" : " tl-unpromised"}${r === lit ? " tl-read" : ""}` });
      g.append(s("line", { class: "tl-lane", x1: L.x0, x2: L.x1, y1: y, y2: y }));
      g.append(s("text", { class: L.narrow ? "tl-name tl-crossed" : "tl-name", x: L.nameX, y: L.nameY(r), "text-anchor": L.narrow ? "start" : "end" }, row.name));
      if (row.arrival === undefined || row.arrival >= k) {
        g.append(s("circle", { class: "tl-hollow", cx: L.x0, cy: y, r: 7 }));
        if (row.skipped) g.append(s("text", { class: "tl-never", x: L.x0 + 16, y: y + 4 }, "will not run"));
        else if (ended) g.append(s("text", { class: "tl-never", x: L.x0 + 16, y: y + 4 }, "never arrived"));
        out.push(g);
        return;
      }
      const a = run.arrivals[row.arrival];
      const kind = a.kind === "layers_ready" || a.kind === "step_failed" || a.kind === "started" || a.kind === "complete" || a.kind === "receipt" ? a.kind : "layers_ready";
      g.classList.add(`tl-${kind}`);
      const mx = Math.min(x(a.at), L.x1);
      g.append(s("line", { class: "tl-travel", x1: L.x0, x2: n(mx), y1: y, y2: y }));
      // A mark lands: it drops in large and settles.
      const since = landed.has(row.arrival) ? t - (landed.get(row.arrival) ?? 0) : LAND_MS;
      const p = reduced ? 1 : Math.min(1, Math.max(0, since / LAND_MS));
      const scale = 1 + 0.8 * (1 - ease(p));
      const r0 = 9.5;
      const m = s("g", { class: "tl-mark", transform: `translate(${n(mx)} ${n(y)}) scale(${n(scale)})`, opacity: n(0.25 + 0.75 * ease(p)) });
      m.append(shape(kind, r0));
      const num = String(a.seq);
      if (inside(kind)) m.append(s("text", { class: "tl-num", x: 0, y: 3.6, "text-anchor": "middle" }, num));
      g.append(m);
      marks.push({ r, x: mx });
      // The number beside a mark that has no room for it, then what it wrote: placed once every mark is known.
      if (p > 0.5) labels.push({ r, x: mx, y, side: inside(kind) ? "" : num, text: labelOf(a), name: row.name });
      out.push(g);
    });
    // The labels: right of the mark, else left of it, else above its lane. Each hides the lane behind it, and none
    // crosses the deadline's line or the end's line, which carry labels of their own, or covers another mark.
    const end0 = run.end;
    const walls = [run.sent.deadline !== undefined ? x(run.sent.deadline) : null, ended && end0 && end0.how !== "complete" ? x(end0.at) : null].filter((v): v is number => v !== null && v <= L.x1 + 0.5);
    // Labels go over the playhead, which they never avoid: it moves on, and at rest it passes behind them.
    const over: SVGElement[] = [];
    const taken: { left: number; right: number; top: number; bottom: number }[] = [];
    for (const lab of labels) {
      const sw = lab.side ? widthOf(lab.side, 11, SANS) + (lab.text ? 5 : 0) : 0;
      const lw = sw + (lab.text ? widthOf(lab.text, 11, MONO) : 0);
      if (!lw) continue;
      const r0 = 9.5;
      const nameEnd = L.narrow ? L.nameX + widthOf(lab.name, 12, MONO) + 10 : L.x0;
      // A box clear of the walls, of every mark but its own beside it, and of every label placed before it.
      const clear = (left: number, top: number, bottom: number, beside: boolean): boolean =>
        left >= L.x0 + 10 &&
        left + lw <= L.w - 4 &&
        walls.every((w) => w < left - 4 || w > left + lw + 4) &&
        marks.every((m) => {
          if (beside && m.r === lab.r) return true;
          const my = L.laneY(m.r);
          return my + r0 < top || my - r0 > bottom || m.x + r0 < left - 2 || m.x - r0 > left + lw + 2;
        }) &&
        taken.every((o) => o.bottom < top || o.top > bottom || o.right < left - 3 || o.left > left + lw + 3);
      const leftOf = lab.x - r0 - 6 - lw;
      // Beside the mark on its lane, then above the lane and below it, ending before the mark.
      // On a narrow page the next row's name stands below the lane, so no label goes there.
      const spots = [
        { left: lab.x + r0 + 5, base: lab.y + 4, beside: true },
        { left: leftOf, base: lab.y + 4, beside: true },
        { left: Math.max(leftOf + 2, nameEnd), base: lab.y - 13, beside: false },
        ...(L.narrow ? [] : [{ left: leftOf + 2, base: lab.y + 17, beside: false }]),
      ];
      const spot = spots.find((sp) => clear(sp.left, sp.base - 11, sp.base + 4, sp.beside) && (sp.beside || sp.left + lw <= lab.x - r0 - 2));
      if (!spot) continue;
      taken.push({ left: spot.left - 3, right: spot.left + lw + 3, top: spot.base - 11, bottom: spot.base + 4 });
      over.push(s("rect", { class: "tl-label-bg", x: n(spot.left - 3), y: n(spot.base - 11), width: n(lw + 6), height: 15, rx: 3 }));
      const t = s("text", { class: "tl-label", x: n(spot.left), y: n(spot.base) });
      if (lab.side) t.append(s("tspan", { class: "tl-side" }, lab.side));
      if (lab.text) t.append(s("tspan", { dx: lab.side ? 5 : undefined }, lab.text));
      over.push(t);
    }
    // The brackets of the stages the steps have reported.
    for (const st of stagesOf(rows)) {
      if (rows.slice(st.first, st.last + 1).every((r) => r.arrival === undefined || r.arrival >= k)) continue;
      const shown = rows.map((r, i) => ({ r, i })).filter(({ r, i }) => i >= st.first && i <= st.last && r.arrival !== undefined && r.arrival < k && r.stage === st.stage);
      if (!shown.length) continue;
      const y1 = L.laneY(shown[0].i) - 9;
      const y2 = L.laneY(shown[shown.length - 1].i) + 9;
      const bx = L.stageW - 8;
      out.push(
        s("path", { class: "tl-bracket", d: `M${bx + 5},${n(y1)}H${bx}V${n(y2)}H${bx + 5}` }),
        s("text", { class: "tl-stage", x: bx - 5, y: n((y1 + y2) / 2 + 4), "text-anchor": "end" }, `stage ${st.stage}`),
      );
    }
    // The deadline, from the start.
    if (run.sent.deadline !== undefined) {
      const dx = x(run.sent.deadline);
      if (dx <= L.x1 + 0.5) {
        out.splice(under, 0, s("line", { class: "tl-deadline", x1: n(dx), x2: n(dx), y1: L.top - 6, y2: L.lanesEnd + 4 }));
        const text = `deadline ${ms(run.sent.deadline)}`;
        const tw = widthOf(text, 11, SANS);
        const leftSide = dx + 5 + tw > L.w - 4;
        out.push(s("text", { class: "tl-deadline-label", x: n(leftSide ? dx - 5 : dx + 5), y: L.lanesEnd + 14, "text-anchor": leftSide ? "end" : "start" }, text));
      }
    }
    // The playhead while the call runs and while the figure replays; at an end that is not the stream's own, the line where it ended.
    const chip = (cx: number, text: string, cls: string, note = ""): void => {
      const tw = widthOf(text, 11, SANS) + 14;
      const left = Math.min(Math.max(2, cx - tw / 2), L.w - tw - 2);
      out.push(s("rect", { class: `tl-chip ${cls}`, x: n(left), y: 5, width: n(tw), height: 19, rx: 9.5 }));
      out.push(s("text", { class: `tl-chip-text ${cls}`, x: n(left + tw / 2), y: 18.5, "text-anchor": "middle" }, text));
      if (note) {
        const nw = widthOf(note, 11, SANS);
        const toRight = left + tw + 6 + nw <= L.w - 2;
        out.push(s("text", { class: "tl-end-label", x: n(toRight ? left + tw + 6 : left - 6), y: 18.5, "text-anchor": toRight ? "start" : "end" }, note));
      }
    };
    const end = run.end;
    if (ended && end && end.how !== "complete") {
      const ex = x(end.at);
      out.splice(under, 0, s("line", { class: "tl-end", x1: n(ex), x2: n(ex), y1: 22, y2: L.lanesEnd }));
      chip(ex, ms(end.at), "tl-end-chip", end.how === "cancelled" ? "cancelled by the page" : end.how === "stopped" ? "you pressed Stop" : "the call ended");
    } else if (head !== null) {
      const hx = Math.min(x(head), L.x1 + 12);
      out.push(s("line", { class: "tl-head", x1: n(hx), x2: n(hx), y1: 22, y2: L.lanesEnd }));
      chip(hx, ms(head), "tl-head-chip");
    }
    // The axis.
    out.push(s("line", { class: "tl-axis", x1: L.x0, x2: L.x1, y1: L.axisY, y2: L.axisY }));
    for (const tick of axis.ticks) {
      const tx = x(tick);
      if (tx > L.x1 + 0.5) continue;
      out.push(s("line", { class: "tl-axis", x1: n(tx), x2: n(tx), y1: L.axisY, y2: L.axisY + 5 }));
      out.push(s("text", { class: "tl-tick", x: n(tx), y: L.axisY + 18, "text-anchor": "middle" }, ms(tick).replace(" ms", "")));
    }
    const title = "arrived in this browser, ms after the call was sent";
    const tw = widthOf(title, 11.5, SANS);
    const cx = Math.min(Math.max((L.x0 + L.x1) / 2, tw / 2 + 4), L.w - tw / 2 - 4);
    out.push(s("text", { class: "tl-title", x: n(cx), y: L.axisY + 36, "text-anchor": "middle" }, title));
    svg.replaceChildren(...out, ...over);
    shownItems();
  };

  /** Whether anything is still moving. */
  const moving = (): boolean => {
    if (halted || !root.isConnected) return false;
    if (live && !reduced) return true;
    if (endStart >= 0 || headStart >= 0) return true;
    const t = now();
    for (const at of landed.values()) if (t - at < LAND_MS) return true;
    return false;
  };
  let frameAsked = false;
  const kick = (): void => {
    if (frameAsked) return;
    frameAsked = true;
    requestAnimationFrame(() => {
      frameAsked = false;
      if (halted) return;
      if (live && !reduced) hold(Math.max(elapsed() * 1.1, lastAt()), now());
      paint();
      if (moving()) kick();
    });
  };
  const lastAt = (): number => run.arrivals.reduce((m, a) => Math.max(m, a.at), 0);

  /** The words under the picture, for the row pointed at or chosen. */
  const read = (): void => {
    const r = pointed ?? chosen;
    readIn(reads, r !== null && r < rows.length ? rowSays(run, rows, r, atEnd && run.end !== null) : idle, idle);
    const key = r !== null ? rows[r]?.key : undefined;
    for (const tr of table.querySelectorAll<HTMLElement>("tr[data-key]")) tr.classList.toggle("lit", tr.dataset.key === key);
  };
  /** Reads what the mouse or the walk of the table is on, over what was chosen. */
  const point = (r: number | null): void => {
    if (r === pointed) return;
    pointed = r;
    read();
    paint();
  };
  const choose = (r: number | null): void => {
    chosen = r;
    pointed = null;
    read();
    paint();
  };

  svg.addEventListener("keydown", (e) => {
    const last = rows.length - 1;
    let to: number | null | undefined;
    if (e.key === "ArrowDown" || e.key === "ArrowRight") to = Math.min(last, (chosen ?? -1) + 1);
    else if (e.key === "ArrowUp" || e.key === "ArrowLeft") to = Math.max(0, (chosen ?? rows.length) - 1);
    else if (e.key === "Home") to = 0;
    else if (e.key === "End") to = last;
    else if (e.key === "Escape") to = null;
    if (to === undefined) return;
    e.preventDefault();
    choose(to);
  });
  /** The row of the picture at an event's place, or null above and below them. */
  const rowAt = (e: PointerEvent): number | null => {
    const box = svg.getBoundingClientRect();
    const L = layoutOf(widthNow(), rows.length);
    const y = ((e.clientY - box.top) * L.h) / Math.max(1, box.height);
    const r = Math.floor((y - L.top) / L.rowH);
    return r >= 0 && r < rows.length ? r : null;
  };
  pointIn(svg, (e) => point(rowAt(e)), () => point(null), (press) => choose(rowAt(press)));

  const fillTable = (): void => {
    caption.textContent = captionOf(run);
    const heads = ["#", "arrived", "event", "stage", "wrote", "run time", "document so far"];
    const head = el(
      "tr",
      {},
      heads.map((h) => el("th", { scope: "col", class: `tl-h-${heads.indexOf(h)}`, title: h === "run time" ? "How long the step ran on the server, from duration_us" : undefined, text: h })),
    );
    const body = tableOf(run).map((r) => {
      // The kind of event, and under it the step a step's event names.
      const event = el("td", { class: r.step ? "tl-event tl-has-step" : "tl-event" }, el("span", { class: "tl-kind", text: r.event }), r.step ? el("span", { class: "tl-step", text: r.step }) : null);
      // What a step wrote may break, after a comma or a space, and inside a layer id after its `<`.
      const wrote = el("td", { class: "tl-wrote" }, r.wrote.split("<").flatMap((part, i, all) => (i < all.length - 1 ? [`${part}<`, document.createElement("wbr")] : [part])));
      return el(
        "tr",
        { class: r.missing ? "tl-missing" : "", "data-key": r.key },
        el("td", { class: "cell", text: r.seq }),
        el("td", { class: "cell", text: r.arrived }),
        event,
        el("td", { class: "cell", text: r.stage }),
        wrote,
        el("td", { class: "cell", text: r.ran }),
        el("td", { class: "cell", text: r.doc }),
      );
    });
    table.replaceChildren(el("thead", {}, head), el("tbody", {}, body));
    walk.rows(body);
  };

  /** Shows frame `f` of the replay. */
  let frames: Frame[] = [];
  const show = (f: number): void => {
    const frame = frames[f];
    if (!frame) return;
    const t = now();
    if (animate) for (let i = k; i < frame.filled; i++) landed.set(i, t);
    k = frame.filled;
    atEnd = frame.kind === "end";
    rows = rowsOf(run, k);
    says.textContent = frame.says;
    if (!reduced) {
      if (animate) {
        headFrom = head ?? 0;
        headTo = frame.at;
        headStart = t;
      } else {
        head = frame.at;
        headStart = -1;
      }
    }
    read();
    paint();
    kick();
  };

  if (typeof ResizeObserver === "function") {
    new ResizeObserver(() => {
      width = wrap.clientWidth;
      paint();
    }).observe(wrap);
  }
  says.textContent = framesOf(run)[0].says;
  fillTable();
  // The frame is drawn now, at its full height, before the call is made.
  queueMicrotask(paint);

  return {
    root,
    start(at) {
      t0 = at;
      // While the call runs the narration changes on every event, a dozen times a second: a screen reader hears the end only.
      says.setAttribute("aria-live", "off");
      width = wrap.clientWidth;
      live = true;
      paint();
      kick();
    },
    arrived() {
      const t = now();
      const i = run.arrivals.length - 1;
      if (!reduced) landed.set(i, t);
      k = run.arrivals.length;
      rows = rowsOf(run, k);
      hold(Math.max(lastAt(), live && !reduced ? elapsed() : 0), t);
      says.textContent = framesOf(run)[k].says;
      fillTable();
      read();
      paint();
      kick();
    },
    ended() {
      live = false;
      // One announcement for the end, and the replay's frames are read as every figure's are.
      says.setAttribute("aria-live", "polite");
      frames = framesOf(run);
      const end = run.end;
      if (end) {
        hold(Math.max(end.at, lastAt()), now());
        if (!reduced) head = end.at;
      }
      k = run.arrivals.length;
      atEnd = true;
      rows = rowsOf(run, k);
      fillTable();
      // The reader has just watched it happen: the clock rests on the last frame, and Play replays from the first.
      animate = false;
      const times = readingTimes(frames.map((f) => f.says), FRAME_MS, 0);
      const next = clock(frames.length, show, { times, label: "The events of the call", reduced, autoplay: false });
      const scrub = next.querySelector<HTMLInputElement>('input[type="range"]');
      if (scrub && scrub.value !== String(frames.length - 1)) {
        scrub.value = String(frames.length - 1);
        scrub.dispatchEvent(new Event("input"));
      }
      ticker.replaceWith(next);
      ticker = next;
      animate = !reduced;
      show(frames.length - 1);
    },
    halt() {
      halted = true;
      live = false;
    },
  };
}
