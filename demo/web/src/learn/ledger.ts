// The stage of `run values`, "the ledger": the notice as it was sent,
// every mention in it marked by the kind of its value, and beside it a
// column of rows, one per mention, each with its value. A mark is an
// underline in the kind's hue and the kind's own pattern, drawn in an
// SVG laid over the text from the mentions' real boxes, so it can draw
// from left to right across a line break. A row that arrives starts on
// top of its mention and travels to its place; the column keeps its
// full height from the first frame, so nothing below it moves. The
// document's date is a postmark on the notice's corner.

import { el } from "../dom.js";
import { s as svg, n } from "../viz/svg.js";
import { spanDecoder } from "../viz/units.js";
import { ledgerValue, movesForward, type Kind, type Mention, type ValueDoc, type ValueFrame } from "../viz/valuestory.js";
import { pointIn } from "./pointing.js";
import { move, type Move } from "./tween.js";

/** How a mention was chosen: by pointing (it lasts while the pointer stays) or by a click or a key (it stays). */
export type How = "hover" | "pick";

export interface Ledger {
  root: HTMLElement;
  /** Shows a frame; `ms` 0 puts everything in place at once. */
  show(frame: ValueFrame, ms: number): void;
  /** Lights these mentions, by index, in the notice and the ledger. */
  light(lit: number[]): void;
  /** Called with the mention the reader points at, clicks or moves to with the keys; null when the pointer leaves or Escape is pressed. */
  onPoint(tell: (mention: number | null, how: How) => void): void;
}

/** How long one row's journey and one mark's drawing take, and how far apart the rows of one frame start. */
export const TRAVEL_MS = 600;
export const STAGGER_MS = 60;
/** How long the stamp takes to drop in. */
export const STAMP_MS = 250;

const enc = new TextEncoder();

/** The ease of a journey: slow out, quick across, slow in. */
const ease = (t: number): number => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

/**
 * The strokes of one underline from `x0` to `x1` on the line `y`, in the
 * kind's pattern: dotted for a number, solid for money, dashed for a
 * quantity, double for a date, wavy for a time. A pattern starts at
 * `x0`, so a line that grows does not crawl.
 */
export function strokes(kind: Kind, x0: number, x1: number, y: number): string[] {
  if (!(x1 > x0)) return [];
  const line = (at: number): string => `M${n(x0)} ${n(at)}H${n(x1)}`;
  if (kind === "date") return [line(y - 1.6), line(y + 1.6)];
  if (kind !== "time") return [line(y)];
  // A wave of 6 px, 1.6 px up and down, in half-waves of quadratic curves.
  const half = 3;
  const amp = 1.6;
  let d = `M${n(x0)} ${n(y)}`;
  let x = x0;
  let up = true;
  while (x < x1 - 0.01) {
    const w = Math.min(half, x1 - x);
    const k = w / half;
    d += `Q${n(x + w / 2)} ${n(y + (up ? -2 : 2) * amp * k)} ${n(x + w)} ${n(y + (up ? -amp : amp) * (1 - k))}`;
    x += w;
    up = !up;
  }
  return [d];
}

/** A short sample of a kind's underline, for the legend. */
export function sample(kind: Kind): SVGSVGElement {
  const root = svg("svg", { class: `vl-sample vl-k-${kind}`, viewBox: "0 0 28 10", width: 28, height: 10, "aria-hidden": "true" });
  for (const d of strokes(kind, 1, 27, 5)) root.append(svg("path", { d, class: `vl-stroke vl-s-${kind}` }));
  return root;
}

/** The postmark: two rings, DOCUMENT DATE round the top and the date across the middle. */
function stamp(iso: string, id: string): SVGSVGElement {
  const arc = `${id}-arc`;
  return svg(
    "svg",
    { class: "vl-stamp", viewBox: "0 0 100 100", "aria-hidden": "true" },
    svg("defs", {}, svg("path", { id: arc, d: "M16 50A34 34 0 0 1 84 50" })),
    svg("circle", { class: "vl-stamp-disc", cx: 50, cy: 50, r: 48 }),
    svg("circle", { class: "vl-stamp-ring", cx: 50, cy: 50, r: 46.5 }),
    svg("circle", { class: "vl-stamp-ring thin", cx: 50, cy: 50, r: 42.5 }),
    svg("text", { class: "vl-stamp-words" }, svg("textPath", { href: `#${arc}`, startOffset: "50%", "text-anchor": "middle" }, "DOCUMENT DATE")),
    svg("path", { class: "vl-stamp-rule", d: "M19 45.5H81M19 65.5H81" }),
    svg("text", { class: "vl-stamp-date", x: 50, y: 60, "text-anchor": "middle" }, iso),
    svg("text", { class: "vl-stamp-star", x: 50, y: 80, "text-anchor": "middle" }, "\u2605"),
  );
}

let figures = 0;

/** The stage for one answer: the notice, its marks, the ledger and the stamp. */
export function ledger(doc: ValueDoc, mentions: Mention[]): Ledger {
  const id = `vl-${++figures}`;
  const bytes = enc.encode(doc.text);
  const cut = (a: number, b: number): string => spanDecoder.decode(bytes.subarray(a, b));

  // The notice: each line of the text a paragraph, each mention one element (or one per line it runs over).
  const pieces = new Map<number, HTMLElement[]>();
  const numberEls: { el: HTMLElement; mention: number; order: number }[] = [];
  const text = el("div", { class: "vl-text" });
  if (doc.date) text.append(el("span", { class: "vl-stamp-room", "aria-hidden": "true" }));
  const lines: [number, number][] = [];
  for (let at = 0, k = 0; k <= bytes.length; k++) {
    if (k === bytes.length || bytes[k] === 0x0a) {
      lines.push([at, k]);
      at = k + 1;
    }
  }
  for (const [a, b] of lines) {
    const p = el("p", { class: "vl-line" });
    let at = a;
    for (let k = 0; k < mentions.length; k++) {
      const m = mentions[k];
      if (m.end <= a || m.start >= b) continue;
      const [s, e] = [Math.max(a, m.start), Math.min(b, m.end)];
      if (s > at) p.append(cut(at, s));
      const piece = el("span", { class: `vl-m vl-k-${m.kind}`, "data-m": String(k) });
      // The numbers inside a mention of another kind have their own marks.
      let inner = s;
      if (m.kind !== "number") {
        for (const r of m.annotations) {
          if (r.value.case !== "number" || r.end <= s || r.start >= e) continue;
          const [ns, ne] = [Math.max(s, r.start), Math.min(e, r.end)];
          if (ns < inner) continue;
          if (ns > inner) piece.append(cut(inner, ns));
          const num = el("span", { class: "vl-num" }, cut(ns, ne));
          numberEls.push({ el: num, mention: k, order: numberEls.length });
          piece.append(num);
          inner = ne;
        }
      }
      if (e > inner) piece.append(cut(inner, e));
      pieces.set(k, [...(pieces.get(k) ?? []), piece]);
      p.append(piece);
      at = e;
    }
    if (b > at) p.append(cut(at, b));
    if (!p.childNodes.length) p.append("\u200b");
    text.append(p);
  }
  const overlay = svg("svg", { class: "vl-marks", "aria-hidden": "true" });
  const sheet = el("div", { class: "vl-sheet" }, text, overlay);
  const notice = el(
    "section",
    {
      class: "vl-notice",
      tabindex: "0",
      role: "group",
      "aria-label": `The text as it was sent, with ${mentions.length === 1 ? "1 mention" : `${mentions.length} mentions`} of a value marked. The arrow keys move from one mention to the next.`,
    },
    sheet,
  );
  let stampEl: SVGSVGElement | null = null;
  if (doc.date) {
    stampEl = stamp(doc.date.iso, id);
    notice.append(stampEl);
  }

  // The ledger: one row per mention, in text order, each in its place from the start.
  const rows = mentions.map((m, k) => {
    const tag = el("span", { class: `vl-tag vl-k-${m.kind}`, text: m.kind });
    const wrote = el("span", { class: "vl-wrote", text: m.written });
    const value = el("span", { class: "vl-value" }, el("span", { class: "vl-arrow", "aria-hidden": "true", text: "\u2192" }), el("span", { class: "vl-val", text: ledgerValue(m) }));
    const row = el("li", { class: `vl-row vl-k-${m.kind}`, "data-m": String(k) }, tag, el("span", { class: "vl-body" }, wrote, value));
    return { row, tag, wrote, value, kind: m.kind };
  });
  const list = el("ol", { class: "vl-ledger", "aria-label": "Each mention beside its value" }, rows.map((r) => r.row));
  const root = el("div", { class: "vl-stage" }, notice, list);

  // The marks: one for each mention in its kind's pattern, and one for each number inside a mention of another kind.
  interface Mark {
    els: HTMLElement[];
    kind: Kind;
    mention: number;
    /** Text order, for the stagger. */
    order: number;
    shown: number;
    g: SVGGElement;
    paths: SVGPathElement[];
    frags: { x0: number; x1: number; y: number }[];
  }
  const makeMark = (els: HTMLElement[], kind: Kind, mention: number, order: number, own: boolean): Mark => {
    const g = svg("g", { class: `vl-mark vl-k-${kind}${own ? "" : " vl-inner"}` });
    overlay.append(g);
    return { els, kind, mention, order, shown: 0, g, paths: [], frags: [] };
  };
  const own = mentions.map((m, k) => makeMark(pieces.get(k) ?? [], m.kind, k, mentions[k].start * 2, true));
  const inner = numberEls.map((x) => makeMark([x.el], "number", x.mention, mentions[x.mention].start * 2 + 1 + x.order / 1e6, false));

  // Where each mark's pieces of line lie, from the elements' boxes.
  const measure = (): void => {
    if (!root.isConnected) return;
    const box = overlay.getBoundingClientRect();
    for (const m of [...own, ...inner]) {
      m.frags = [];
      for (const e of m.els) for (const r of e.getClientRects()) if (r.width > 0.5) m.frags.push({ x0: r.left - box.left, x1: r.right - box.left, y: r.bottom - box.top - 1.4 });
    }
  };
  /** Draws a mark as far as `share` of its length, left to right, line after line. */
  const draw = (m: Mark, share: number): void => {
    m.shown = share;
    const total = m.frags.reduce((a, f) => a + f.x1 - f.x0, 0);
    let left = share * total;
    const ds: string[] = [];
    for (const f of m.frags) {
      const w = Math.min(f.x1 - f.x0, Math.max(0, left));
      left -= f.x1 - f.x0;
      ds.push(...strokes(m.kind, f.x0, f.x0 + w, f.y));
    }
    while (m.paths.length < ds.length) {
      const p = svg("path", { class: `vl-stroke vl-s-${m.kind}` });
      m.g.append(p);
      m.paths.push(p);
    }
    m.paths.forEach((p, k) => {
      if (k < ds.length) p.setAttribute("d", ds[k]);
      else p.removeAttribute("d");
    });
  };

  // The state the drawing follows.
  let frame: ValueFrame | null = null;
  let moving: Move | null = null;
  let finish: () => void = () => {};
  let tell: (mention: number | null, how: How) => void = () => {};
  let lit: number[] = [];

  const wantsOwn = (f: ValueFrame | null, m: Mark): boolean => !!f && f.arrived.includes(m.kind);
  const wantsInner = (f: ValueFrame | null, m: Mark): boolean => !!f && f.numbers && !f.arrived.includes(mentions[m.mention].kind);
  const wants = (f: ValueFrame | null, m: Mark): boolean => (own.includes(m) ? wantsOwn(f, m) : wantsInner(f, m));

  const place = (r: (typeof rows)[number], on: boolean): void => {
    r.row.classList.toggle("on", on);
    r.row.style.transform = "";
    r.row.style.transformOrigin = "";
    r.row.classList.remove("flying");
    r.tag.style.opacity = "";
    r.value.style.opacity = "";
  };

  const show = (next: ValueFrame, ms: number): void => {
    // A move under way ends where it was going before the next one starts.
    moving?.stop();
    finish();
    finish = () => {};
    const before = frame;
    frame = next;
    measure();
    const still = !(ms > 0);
    root.classList.toggle("still", still);

    // The tints, the inner marks' fade and the rows that stay or go.
    mentions.forEach((m, k) => {
      for (const e of pieces.get(k) ?? []) e.classList.toggle("on", next.arrived.includes(m.kind));
    });
    const forward = movesForward(before, next);
    const entering = rows.filter((r) => next.arrived.includes(r.kind) && !(before?.arrived.includes(r.kind) ?? false));
    rows.forEach((r) => {
      if (!entering.includes(r) || still || !forward) place(r, next.arrived.includes(r.kind));
    });

    // Marks: what is wanted now and was not draws in; what is not wanted goes at once.
    const fresh: Mark[] = [];
    for (const m of [...own, ...inner]) {
      const want = wants(next, m);
      m.g.classList.toggle("gone", !want);
      if (!want) draw(m, 0);
      else if (still || !forward || wants(before, m)) draw(m, 1);
      else fresh.push(m);
    }
    if (stampEl) {
      stampEl.classList.toggle("on", next.stamp);
      stampEl.classList.remove("drop");
      if (next.stamp && !before?.stamp && !still && forward) {
        void stampEl.getBoundingClientRect();
        stampEl.classList.add("drop");
      }
    }
    if (still || !forward || (!fresh.length && !entering.length)) {
      for (const m of fresh) draw(m, 1);
      for (const r of entering) place(r, true);
      return;
    }

    // The journeys: each row from on top of its mention to its place, its mark drawing under the mention meanwhile.
    // The marks start one after another in text order, and a row starts with its mention's mark.
    fresh.sort((a, b) => a.order - b.order);
    const markDelay = new Map<Mark, number>(fresh.map((m, k) => [m, k * STAGGER_MS]));
    const flights = entering.map((r) => {
      place(r, true);
      const m = Number(r.row.dataset.m);
      const from = pieces.get(m)?.[0]?.getClientRects()[0];
      const to = r.wrote.getBoundingClientRect();
      const row = r.row.getBoundingClientRect();
      const scale = parseFloat(getComputedStyle(pieces.get(m)?.[0] ?? notice).fontSize) / parseFloat(getComputedStyle(r.wrote).fontSize) || 1;
      r.row.style.transformOrigin = `${n(to.left - row.left)}px ${n(to.top - row.top)}px`;
      r.row.classList.add("flying");
      return { r, dx: from ? from.left - to.left : 0, dy: from ? from.top - to.top : 0, scale, delay: markDelay.get(own[m]) ?? 0 };
    });
    const longest = Math.max(0, ...flights.map((f) => f.delay), ...fresh.map((m) => markDelay.get(m) ?? 0));
    const total = longest + TRAVEL_MS;
    const step = (share: number): void => {
      const t = share * total;
      for (const f of flights) {
        const e = ease(Math.min(1, Math.max(0, (t - f.delay) / TRAVEL_MS)));
        const s = f.scale + (1 - f.scale) * e;
        f.r.row.style.transform = `translate(${n(f.dx * (1 - e))}px, ${n(f.dy * (1 - e))}px) scale(${n(s)})`;
        const fade = String(Math.min(1, Math.max(0, (e - 0.35) / 0.65)));
        f.r.tag.style.opacity = fade;
        f.r.value.style.opacity = fade;
      }
      for (const m of fresh) draw(m, ease(Math.min(1, Math.max(0, (t - (markDelay.get(m) ?? 0)) / TRAVEL_MS))));
    };
    finish = () => {
      for (const f of flights) place(f.r, true);
      for (const m of fresh) draw(m, 1);
    };
    step(0);
    moving = move(total, step, () => root.isConnected, () => {
      finish();
      finish = () => {};
    });
  };

  const light = (next: number[]): void => {
    lit = next;
    const on = new Set(next);
    for (const [k, els] of pieces) for (const e of els) e.classList.toggle("lit", on.has(k));
    rows.forEach((r, k) => r.row.classList.toggle("lit", on.has(k)));
    for (const m of own) m.g.classList.toggle("lit", on.has(m.mention));
  };

  // Pointing at a mention in the notice or at its row.
  const mentionAt = (target: EventTarget | null): number | null => {
    const t = target instanceof Element ? target.closest<HTMLElement>("[data-m]") : null;
    return t ? Number(t.dataset.m) : null;
  };
  for (const area of [notice, list]) {
    let hovered: number | null = null;
    const hover = (k: number | null): void => {
      if (k === hovered) return;
      hovered = k;
      tell(k, "hover");
    };
    pointIn(area, (e) => hover(mentionAt(e.target)), () => hover(null), null);
    area.addEventListener("click", (e) => {
      const k = mentionAt(e.target);
      if (k !== null) tell(k, "pick");
    });
  }
  // The keys walk the mentions in text order.
  notice.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      e.preventDefault();
      tell(null, "pick");
      return;
    }
    const total = mentions.length;
    if (!total) return;
    const now = lit.length === 1 ? lit[0] : -1;
    const keys: Record<string, number> = { ArrowRight: now + 1, ArrowDown: now + 1, ArrowLeft: now < 0 ? 0 : now - 1, ArrowUp: now < 0 ? 0 : now - 1, Home: 0, End: total - 1 };
    if (!(e.key in keys)) return;
    e.preventDefault();
    const next = Math.min(total - 1, Math.max(0, keys[e.key]));
    tell(next, "pick");
    pieces.get(next)?.[0]?.scrollIntoView?.({ block: "nearest", inline: "nearest" });
  });

  // A new width wraps the lines anew: the marks are measured and drawn again where they are.
  let seen = -1;
  const redraw = (): void => {
    measure();
    for (const m of [...own, ...inner]) draw(m, m.shown);
  };
  new ResizeObserver(() => {
    const w = Math.round(sheet.clientWidth);
    if (w !== seen) {
      seen = w;
      redraw();
    }
  }).observe(sheet);
  void document.fonts?.ready.then(redraw);

  return {
    root,
    show,
    light,
    onPoint(f) {
      tell = f;
    },
  };
}
