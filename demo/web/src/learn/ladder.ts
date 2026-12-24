// A ladder: a text as character cells that wrap into lines, each line
// carrying the same rows under its cells (viz/ladder.ts says what the
// rows hold). A cursor stands between two characters, and counters
// above the picture read its place in each count; when it moves it
// glides and the counters roll to their new values, each at its own
// speed because each has its own distance to go. The reader moves it by
// pointing, or with the arrow keys once the picture has focus.

import { el } from "../dom.js";
import { lineOf, lines, marksOf, onLine, type Break, type LadderCell, type LadderRow } from "../viz/ladder.js";
import { n, s as svg } from "../viz/svg.js";
import { pointIn } from "./pointing.js";
import { ease } from "./sumstrip.js";
import { move, type Move } from "./tween.js";

/** One counter above the picture: what it counts, in the hue and shape of its row, and its value at every place. */
export interface Counter {
  key: string;
  /** The unit's name for one, as the counter reads: `byte`. */
  name: string;
  hue: number;
  shape: LadderRow["shape"];
  values: number[];
  note?: string;
}

/** The ladder's measures, in CSS pixels. */
export const LADDER = {
  big: 34,
  small: 25,
  /** The row names' column; below `narrow` the names move to the legend. */
  names: 104,
  narrow: 470,
  /** Room between two lines of the text. */
  between: 22,
  /** A row of marks, a row of marks with numbers, a row of bands. */
  row: 13,
  numbered: 27,
  band: 18,
};

export interface Ladder {
  root: HTMLElement;
  /** Moves the cursor to place `at` (0 to the number of cells) over `ms`, and lights word `focus` of the band rows. */
  show(at: number, focus: number | null, ms: number): void;
  /** Called with the cursor's place whenever the reader moves it. */
  onMove(tell: (at: number) => void): void;
}

/** Where a place stands: its line and its x. */
interface Spot {
  line: number;
  x: number;
}

/**
 * The ladder of `cells`. `reads`, when given, is what a screen reader
 * hears for the cursor at a place (the slider's `aria-valuetext`), the
 * same words as the line under the ladder; without it, the bare number.
 */
export function ladder(cells: readonly LadderCell[], rows: readonly LadderRow[], breaks: readonly Break[], counters: readonly Counter[], label: string, reads?: (at: number) => string): Ladder {
  const count = cells.length;
  const box = el("div", { class: "turbo-scroll turbo-ladder-box" });
  const counterEls = counters.map((c) => {
    const value = el("b", { class: "value", text: "0" });
    const item = el("span", { class: `counter hue-${c.hue}` }, el("i", { class: `turbo-mark ${c.shape} hue-${c.hue}` }), el("span", { class: "name", text: c.name }), value);
    if (c.note) item.append(el("span", { class: "note", text: c.note }));
    return { item, value, shown: c.values[0] ?? 0 };
  });
  const counterRow = el("div", { class: "turbo-counters", "aria-hidden": "true" }, counterEls.map((c) => c.item));
  const legend = el(
    "p",
    { class: "turbo-legend turbo-ladder-legend" },
    rows.map((r) => el("span", { class: r.note ? "asked" : undefined }, el("i", { class: `turbo-mark ${r.shape} hue-${r.hue}` }), r.note ? `${r.name}, ${r.note}` : r.name)),
  );
  const root = el("div", { class: "turbo-ladder-wrap" }, counterRow, legend, box);

  let place = 0;
  /** True once the reader has moved the cursor from where the frame put it, or pointed at that place. */
  let theirs = false;
  let lit: number | null = null;
  let tell: (at: number) => void = () => {};
  let moving: Move | null = null;
  let rolling: Move | null = null;
  let drawn = 0;

  // What a drawing holds, rebuilt when the width changes.
  let spotOf: (at: number) => Spot = () => ({ line: 0, x: 0 });
  let cellAt: (x: number, y: number) => number | null = () => null;
  let cursor: SVGGElement | null = null;
  let lineTops: number[] = [];
  let lineH = 0;
  let bandEls: SVGElement[][] = [];
  let cellEls: SVGGElement[] = [];
  let figure: SVGSVGElement | null = null;

  const layout = (): void => {
    const width = Math.max(280, Math.floor(box.clientWidth || 640));
    drawn = width;
    const narrow = width < LADDER.narrow;
    root.classList.toggle("narrow", narrow);
    const left = narrow ? 2 : LADDER.names;
    const room = width - left - 4;
    const size = Math.max(LADDER.small, Math.min(LADDER.big, Math.floor(room / Math.max(1, Math.min(count, 18)))));
    const per = Math.max(4, Math.floor(room / size));
    const ls = lines(cells, breaks, per);
    const heights = rows.map((r) => (r.shape === "band" ? LADDER.band : r.numbered ? LADDER.numbered : LADDER.row));
    const charH = size + 4;
    lineH = charH + heights.reduce((a, b) => a + b, 0);
    const H = ls.length * lineH + (ls.length - 1) * LADDER.between + 14;
    lineTops = ls.map((_, i) => 8 + i * (lineH + LADDER.between));
    const xOf = (cell: number, line: number): number => left + (cell - ls[line][0]) * size;
    spotOf = (at) => {
      const line = lineOf(ls, at);
      return { line, x: xOf(Math.min(at, ls[line][1]), line) };
    };
    cellAt = (x, y) => {
      const line = lineTops.findIndex((t) => y >= t - LADDER.between / 2 && y < t + lineH + LADDER.between / 2);
      if (line < 0) return null;
      const [a, b] = ls[line];
      // Pointing at a character puts the cursor before it; past the last, at the end of the line.
      return a + Math.max(0, Math.min(b - a, Math.floor((x - left) / size)));
    };

    const fig = svg("svg", { class: "turbo-ladder", viewBox: `0 0 ${width} ${H}`, width, height: H, tabindex: "0", role: "slider", "aria-label": label, "aria-valuemin": 0, "aria-valuemax": count });
    figure = fig;
    valueAt(place);
    cellEls = [];
    bandEls = rows.map(() => []);
    ls.forEach((line, li) => {
      const top = lineTops[li];
      const g = svg("g", { class: "line" });
      // The characters.
      for (let i = line[0]; i < line[1]; i++) {
        const c = cells[i];
        const cg = svg("g", { class: `cell look-${c.look}`, transform: `translate(${n(xOf(i, li))} ${top})` });
        cg.append(svg("rect", { class: "box", x: 1, y: 0, width: size - 2, height: size, rx: 5 }));
        const mid = size / 2;
        if (c.look === "space") cg.append(svg("circle", { class: "space-dot", cx: mid, cy: mid, r: 1.6 }));
        else if (c.look === "invisible") cg.append(svg("text", { class: "label", x: mid, y: mid + 3, "font-size": c.label.length > 4 ? 6.5 : 8 }, c.label));
        else cg.append(svg("text", { class: "glyph", x: mid, y: mid + size * 0.2, "font-size": n(size * 0.56) }, c.label));
        g.append(cg);
        cellEls[i] = cg;
      }
      // The rows under them.
      let y = top + charH;
      rows.forEach((row, r) => {
        const h = heights[r];
        if (!narrow) g.append(svg("text", { class: `row-name${row.note ? " asked" : ""}`, x: 4, y: n(y + 9) }, row.name));
        const rg = svg("g", { class: `row shape-${row.shape} hue-${row.hue}` });
        if (row.shape === "band") {
          row.items.forEach((it, k) => {
            const part = onLine(it.from, it.to, line);
            if (!part) return;
            const band = svg("rect", { class: "band", x: n(xOf(part[0], li) + 2), y: n(y + 3), width: n((part[1] - part[0]) * size - 4), height: 9, rx: 4.5 });
            rg.append(band);
            bandEls[r][k] = band;
          });
        } else {
          for (const m of marksOf(row)) {
            const part = onLine(m.from, m.to, line);
            if (!part) continue;
            const x0 = xOf(m.from, li) + 3;
            const span = (m.to - m.from) * size - 6;
            const slot = span / m.of;
            const cx = x0 + slot * (m.k + 0.5);
            if (row.shape === "square") {
              const side = Math.min(6, slot - 1.5);
              rg.append(svg("rect", { class: "mark", x: n(cx - side / 2), y: n(y + 2), width: n(side), height: n(side), rx: 0.8 }));
            } else if (row.shape === "bar") {
              rg.append(svg("rect", { class: "mark", x: n(x0 + slot * m.k + 0.75), y: n(y + 2.5), width: n(slot - 1.5), height: 5, rx: 2.5 }));
            } else {
              rg.append(svg("circle", { class: "mark", cx: n(cx), cy: n(y + 5), r: 2.6 }));
            }
            if (row.numbered && m.n > 0 && m.n % 10 === 0) {
              const tx = x0 + slot * m.k - 1.5;
              // The number is centred under its tick, and kept inside the picture at the start and the end of a line.
              const half = String(m.n).length * 3.2 + 1;
              const lx = Math.min(Math.max(tx, half), width - half);
              rg.append(svg("line", { class: "tick", x1: n(tx), x2: n(tx), y1: n(y + 1), y2: n(y + 10) }), svg("text", { class: "num", x: n(lx), y: n(y + 19) }, String(m.n)));
            }
          }
        }
        g.append(rg);
        y += h;
      });
      fig.append(g);
    });
    if (narrow) fig.setAttribute("aria-description", rows.map((r) => r.name).join(", "));
    cursor = svg("g", { class: "cursor" });
    cursor.append(svg("line", { x1: 0, x2: 0, y1: -4, y2: lineH + 2 }), svg("path", { class: "head", d: "M-4.5 -8L4.5 -8L0 -3Z" }));
    fig.append(cursor);
    box.replaceChildren(fig);
    wire(fig);
    placeCursor(spotOf(place), 1);
    paintLit();
  };

  const placeCursor = (s: Spot, opacity: number): void => {
    if (!cursor) return;
    cursor.setAttribute("transform", `translate(${n(s.x)} ${n(lineTops[s.line] ?? 0)})`);
    cursor.style.opacity = n(opacity);
  };
  const paintLit = (): void => {
    rows.forEach((row, r) => row.items.forEach((_, k) => bandEls[r][k]?.classList.toggle("lit", k === lit)));
    const band = rows.findIndex((r) => r.shape === "band");
    const item = band >= 0 && lit !== null ? rows[band].items[lit] : null;
    cellEls.forEach((c, i) => c?.classList.toggle("lit", !!item && i >= item.from && i < item.to));
  };
  const setCounters = (at: number, ms: number): void => {
    rolling?.stop();
    const from = counterEls.map((c) => c.shown);
    const to = counters.map((c) => c.values[at] ?? 0);
    rolling = move(ms, (t) => {
      counterEls.forEach((c, i) => {
        c.shown = Math.round(from[i] + (to[i] - from[i]) * ease(t));
        c.value.textContent = String(c.shown);
      });
    }, () => root.isConnected);
  };

  // The slider's value, as a number and in words.
  function valueAt(at: number): void {
    figure?.setAttribute("aria-valuenow", String(at));
    if (reads) figure?.setAttribute("aria-valuetext", reads(at));
  }

  const go = (at: number, ms: number, byReader: boolean): void => {
    const next = Math.max(0, Math.min(count, at));
    const [a, b] = [spotOf(place), spotOf(next)];
    place = next;
    theirs = byReader;
    moving?.stop();
    moving = move(ms, (t) => {
      const e = ease(t);
      if (a.line === b.line) placeCursor({ line: a.line, x: a.x + (b.x - a.x) * e }, 1);
      else if (t < 0.5) placeCursor(a, 1 - 2 * t);
      else placeCursor(b, 2 * t - 1);
    }, () => root.isConnected);
    setCounters(next, ms);
    valueAt(next);
    if (byReader) {
      // The word the reader's cursor stands in is lit, as a frame lights its word.
      const band = rows.find((r) => r.shape === "band");
      const k = band ? band.items.findIndex((it) => next >= it.from && next < it.to) : -1;
      lit = k >= 0 ? k : null;
      paintLit();
      tell(next);
    }
  };

  const wire = (fig: SVGSVGElement): void => {
    // Where on the screen the pointer was last. A page that scrolls under a resting pointer
    // sends a move with the same place, and that is no reader moving the cursor.
    let seen: [number, number] | null = null;
    const goTo = (e: PointerEvent): void => {
      const r = fig.getBoundingClientRect();
      if (r.width <= 0) return;
      const scale = drawn / r.width;
      const at = cellAt((e.clientX - r.left) * scale, (e.clientY - r.top) * scale);
      if (at !== null && (at !== place || !theirs)) go(at, 160, true);
    };
    // The cursor stays where a mouse left it.
    pointIn(
      fig,
      (e) => {
        const still = seen !== null && seen[0] === e.clientX && seen[1] === e.clientY;
        seen = [e.clientX, e.clientY];
        if (!still) goTo(e);
      },
      () => {},
      goTo,
    );
    fig.addEventListener("keydown", (e) => {
      const band = rows.find((r) => r.shape === "band");
      const starts = band ? band.items.map((i) => i.from) : [];
      const word = e.ctrlKey || e.altKey;
      let next: number | null = null;
      if (e.key === "ArrowRight") next = word ? (starts.find((s) => s > place) ?? count) : place + 1;
      else if (e.key === "ArrowLeft") next = word ? ([...starts].reverse().find((s) => s < place) ?? 0) : place - 1;
      else if (e.key === "Home") next = 0;
      else if (e.key === "End") next = count;
      if (next === null) return;
      e.preventDefault();
      go(next, 220, true);
      // Keep the cursor in sight when the picture scrolls in its box.
      const x = spotOf(place).x * (fig.getBoundingClientRect().width / drawn);
      if (x < box.scrollLeft + 24 || x > box.scrollLeft + box.clientWidth - 24) box.scrollLeft = x - box.clientWidth / 2;
    });
  };

  new ResizeObserver(() => {
    if (Math.abs((box.clientWidth || 640) - drawn) > 1) layout();
  }).observe(box);
  layout();

  return {
    root,
    show(at, focus, ms) {
      lit = focus;
      paintLit();
      go(at, ms, false);
    },
    onMove(f) {
      tell = f;
    },
  };
}
