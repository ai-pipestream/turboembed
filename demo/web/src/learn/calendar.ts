// The stage of `run filters`: the query as it was typed, each filter's
// words underlined in the mark of its kind with a chip hanging under it,
// and a calendar with one row per month on which the days from today to
// the filter's first day are counted. The frames are data
// (viz/calendarstory.ts); this draws one, and moves to the next: a chip
// drops in, a row of the count fills day by day while its total counts
// up. The query is one Tab stop whose arrow keys walk the filters, and
// the calendar another whose arrow keys move a cursor over its days.

import { el } from "../dom.js";
import { dayReads, inside, isoOf, type Calendar, type CalendarRow, type Frame, type Kind, type Story } from "../viz/calendarstory.js";
import { n, s as svg } from "../viz/svg.js";
import { pointAt } from "./pointing.js";
import { ease } from "./sumstrip.js";
import { move, type Move } from "./tween.js";

/** What the reading line says when nothing is pointed at. */
export const IDLE = "Point at a filter, or focus the query and use the arrow keys, to read about it.";

/** How long a row of the count takes to fill. */
export const FILL_MS = 900;

/** The calendar's measures, in CSS pixels. */
export const CAL = {
  big: 24,
  /** The smallest cell a day has, and the smallest face of its number. */
  small: 17,
  face: 9,
  /** From this width of the stage a month is one row of its days; under it two (1 to 16, then 17 to the end). */
  narrow: 560,
  /** The days of a month's first row when it has two. */
  half: 16,
  totals: 34,
  /** Room over a row for the labels of today and of the flag. */
  labels: 17,
  /** Room over a month for its name and year. */
  name: 17,
  /** Between the rows of one month, and between two months. */
  within: 4,
  between: 9,
};

/** The room between two chips on one row, and between two rows of chips. */
const CHIP_GAP = 8;
const STEM = 11;

export interface Stage {
  root: HTMLElement;
  legend: HTMLElement;
  /** Shows frame `k`; `animate` for a move from the frame before it. */
  show(k: number, animate: boolean): void;
  /** Lights filter `k` (null for none) as pointing at it does, and reads it. */
  point(k: number | null): void;
  /** Told the filter lit (null for none) and the reading line's words whenever they change. */
  onRead(tell: (k: number | null, line: string) => void): void;
}

const KIND_CLASS: Record<Kind, string> = { money: "k-money", quantity: "k-quantity", time: "k-time", place: "k-place", other: "k-other" };

/** A piece of a line of the query: its characters, and what it belongs to. */
interface Piece {
  from: number;
  to: number;
  filter: number | null;
  words: boolean;
  free: number | null;
}

/** The query's characters from `a` to `b` cut where a filter, its comparison words or a free word starts or ends. */
function piecesOf(s: Story, a: number, b: number): Piece[] {
  const cuts = new Set<number>([a, b]);
  for (const f of s.filters) for (const c of [f.chars[0], f.chars[1], ...(f.words ?? [])]) if (c > a && c < b) cuts.add(c);
  for (const [x, y] of s.free) for (const c of [x, y]) if (c > a && c < b) cuts.add(c);
  const at = [...cuts].sort((x, y) => x - y);
  const out: Piece[] = [];
  for (let i = 0; i + 1 < at.length; i++) {
    const [from, to] = [at[i], at[i + 1]];
    const filter = s.filters.findIndex((f) => from >= f.chars[0] && to <= f.chars[1]);
    const f = filter >= 0 ? s.filters[filter] : null;
    const free = s.free.findIndex(([x, y]) => from >= x && to <= y);
    out.push({ from, to, filter: filter >= 0 ? filter : null, words: !!f?.words && from >= f.words[0] && to <= f.words[1], free: free >= 0 ? free : null });
  }
  return out;
}

/**
 * Where the query breaks into lines at a width: the first character of
 * each line, from the browser's own wrapping of the same text in the
 * same face, so the lines drawn are the lines a paragraph would have.
 */
function breaksOf(box: HTMLElement, text: string): number[] {
  const probe = el("div", { class: "vc-text vc-probe", "aria-hidden": "true", text });
  box.append(probe);
  const node = probe.firstChild;
  const starts = [0];
  if (node) {
    const range = document.createRange();
    let top: number | null = null;
    let height = 0;
    for (let i = 0; i < text.length; i++) {
      // The second half of a pair is no character of its own.
      const unit = text.charCodeAt(i);
      if (unit >= 0xdc00 && unit <= 0xdfff) continue;
      const wide = unit >= 0xd800 && unit <= 0xdbff ? 2 : 1;
      range.setStart(node, i);
      range.setEnd(node, i + wide);
      const r = range.getClientRects()[0];
      if (!r || !r.width) continue;
      if (top === null) [top, height] = [r.top, r.height];
      else if (r.top > top + height / 2) {
        // A space the line broke at ends the line before.
        starts.push(i);
        [top, height] = [r.top, r.height];
      }
    }
  }
  probe.remove();
  return starts;
}

/** Draws the query line with its marks and chips, the calendar and the legend; `reduced` takes the motion out. */
export function calendarStage(s: Story, reduced: boolean): Stage {
  const queryBox = el("div", {
    class: "vc-query",
    tabindex: s.filters.length ? "0" : undefined,
    role: s.filters.length ? "slider" : "group",
    "aria-label": s.filters.length ? "The query and its filters" : "The query",
    // A slider names its range and its place from the start, before any key.
    "aria-valuemin": s.filters.length ? "1" : undefined,
    "aria-valuemax": s.filters.length ? String(s.filters.length) : undefined,
    "aria-valuenow": s.filters.length ? "1" : undefined,
    "aria-valuetext": s.filters.length ? "No filter chosen" : undefined,
  });
  const calBox = s.calendar ? el("div", { class: "vc-calendar" }) : null;
  const root = el("div", { class: "vc-stage" }, queryBox, calBox);
  const legend = legendOf(s);

  let frame: Frame = s.frames[0];
  let lit: number | null = null;
  let tell: (k: number | null, line: string) => void = () => {};
  let drawnWidth = 0;
  let filling: Move | null = null;

  // What the drawing holds, made again when the width changes.
  let surfaceEls: HTMLElement[][] = [];
  let chipEls: HTMLElement[] = [];
  let stemEls: HTMLElement[] = [];
  let freeEls: HTMLElement[] = [];
  let cal: CalendarDrawing | null = null;

  const layoutQuery = (): void => {
    queryBox.replaceChildren();
    const starts = breaksOf(queryBox, s.query);
    surfaceEls = s.filters.map(() => []);
    chipEls = [];
    stemEls = [];
    freeEls = [];
    const lines = starts.map((a, i) => [a, starts[i + 1] ?? s.query.length] as const);
    const lineEls = lines.map(([a, b]) => {
      const text = el("div", { class: "vc-text" });
      for (const p of piecesOf(s, a, b)) {
        const chars = s.query.slice(p.from, p.to);
        if (p.filter !== null) {
          const f = s.filters[p.filter];
          const part = el("span", { class: `vc-surface ${KIND_CLASS[f.kind]}` }, p.words ? el("em", { class: "vc-words", text: chars }) : chars);
          const k = p.filter;
          pointAt(part, () => point(k), () => point(null));
          surfaceEls[k].push(part);
          text.append(part);
        } else if (p.free !== null) {
          const word = el("span", { class: "vc-free", text: chars });
          freeEls.push(word);
          text.append(word);
        } else text.append(chars);
      }
      const band = el("div", { class: "vc-band" });
      const line = el("div", { class: "vc-line" }, text, band);
      queryBox.append(line);
      return { line, band };
    });
    // Each chip hangs under the first part of its filter, on that part's line.
    s.filters.forEach((f, k) => {
      const chip = el("div", { class: `vc-chip ${KIND_CLASS[f.kind]}`, text: f.chip });
      const stem = el("span", { class: `vc-stem ${KIND_CLASS[f.kind]}`, "aria-hidden": "true" });
      pointAt(chip, () => point(k), () => point(null));
      chipEls[k] = chip;
      stemEls[k] = stem;
    });
    const width = lineEls[0]?.line.clientWidth || queryBox.clientWidth;
    lineEls.forEach(({ line, band }) => {
      const mine = s.filters.map((_, k) => k).filter((k) => surfaceEls[k][0] && line.contains(surfaceEls[k][0]));
      if (!mine.length) return;
      for (const k of mine) band.append(stemEls[k], chipEls[k]);
      const base = line.getBoundingClientRect().left;
      // A chip wider than the box wraps its words inside the box's width, and keeps that width where it is placed.
      for (const k of mine) {
        const chip = chipEls[k];
        chip.style.width = "";
        chip.classList.toggle("wrap", chip.offsetWidth > width);
        chip.style.width = `${n(Math.min(width, chip.offsetWidth))}px`;
      }
      const placed = mine
        .map((k) => {
          const r = surfaceEls[k][0].getBoundingClientRect();
          const w = chipEls[k].offsetWidth;
          const mid = r.left - base + r.width / 2;
          return { k, mid, w, x: Math.max(0, Math.min(width - w, mid - w / 2)), row: 0, left: r.left - base, right: r.right - base };
        })
        .sort((a, b) => a.mid - b.mid);
      // A chip that would touch one before it on its row goes down a row.
      const ends: number[] = [];
      for (const p of placed) {
        let row = 0;
        while (ends[row] !== undefined && ends[row] + CHIP_GAP > p.x) row++;
        p.row = row;
        ends[row] = p.x + p.w;
      }
      // Each row of chips is as tall as its tallest chip: a chip that wraps is taller.
      const rows = Math.max(...placed.map((p) => p.row)) + 1;
      const heights = Array.from({ length: rows }, (_, r) => Math.max(...placed.filter((p) => p.row === r).map((p) => chipEls[p.k].offsetHeight)));
      const tops = heights.map((_, r) => STEM + heights.slice(0, r).reduce((a, h) => a + h + CHIP_GAP, 0));
      band.style.height = `${STEM + heights.reduce((a, h) => a + h + CHIP_GAP, 0)}px`;
      for (const p of placed) {
        const top = tops[p.row];
        chipEls[p.k].style.left = `${n(p.x)}px`;
        chipEls[p.k].style.top = `${top}px`;
        // The stem leaves the surface near its middle and meets the chip inside its edges, clear of the chips on the rows above.
        const [lo, hi] = [Math.max(p.x + 10, p.left + 4), Math.min(p.x + p.w - 10, p.right - 4)];
        const above = placed.filter((q) => q.row < p.row).map((q) => [q.x - 3, q.x + q.w + 3]);
        const clear = (x: number): boolean => above.every(([a, b]) => x < a || x > b);
        let sx = Math.max(lo, Math.min(hi, p.mid));
        if (!clear(sx)) {
          const free = Array.from({ length: Math.max(0, Math.floor(hi - lo) + 1) }, (_, i) => lo + i).filter(clear);
          if (free.length) sx = free.reduce((best, x) => (Math.abs(x - p.mid) < Math.abs(best - p.mid) ? x : best));
        }
        stemEls[p.k].style.left = `${n(sx - 1)}px`;
        stemEls[p.k].style.height = `${top + 1}px`;
      }
    });
  };

  const paint = (k: number, animate: boolean): void => {
    const next = s.frames[k];
    const before = frame;
    frame = next;
    root.classList.toggle("vc-still", !animate);
    s.filters.forEach((_, i) => {
      const on = i < next.marks;
      for (const part of surfaceEls[i]) part.classList.toggle("on", on);
      chipEls[i]?.classList.toggle("on", on);
      stemEls[i]?.classList.toggle("on", on);
    });
    for (const w of freeEls) w.classList.toggle("on", next.free);
    if (cal && s.calendar) {
      filling?.stop();
      const c = s.calendar;
      cal.span(next.marks > c.filter);
      cal.today(next.today);
      const grows = animate && next.counted === before.counted + 1;
      cal.count(grows ? next.counted - 1 : next.counted);
      if (grows) filling = move(FILL_MS, (t) => cal?.fill(next.counted - 1, ease(t)), () => root.isConnected);
    }
  };

  const point = (k: number | null): void => {
    lit = k;
    s.filters.forEach((_, i) => {
      for (const part of surfaceEls[i]) part.classList.toggle("lit", i === k);
      chipEls[i]?.classList.toggle("lit", i === k);
    });
    cal?.lit(k !== null && s.calendar?.filter === k);
    const line = k === null ? IDLE : s.filters[k].reads;
    if (s.filters.length) {
      queryBox.setAttribute("aria-valuemin", "1");
      queryBox.setAttribute("aria-valuemax", String(s.filters.length));
      queryBox.setAttribute("aria-valuenow", String((k ?? 0) + 1));
      queryBox.setAttribute("aria-valuetext", k === null ? "No filter chosen" : line);
    }
    tell(k, line);
  };

  queryBox.addEventListener("keydown", (e) => {
    const count = s.filters.length;
    if (!count) return;
    let next: number | null | undefined;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = lit === null ? 0 : Math.min(count - 1, lit + 1);
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = lit === null ? 0 : Math.max(0, lit - 1);
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = count - 1;
    else if (e.key === "Escape") next = lit === null ? undefined : null;
    if (next === undefined) return;
    e.preventDefault();
    point(next);
  });
  queryBox.addEventListener("blur", () => lit !== null && point(null));

  const layout = (): void => {
    const width = root.clientWidth;
    if (!width || Math.abs(width - drawnWidth) < 1) return;
    drawnWidth = width;
    layoutQuery();
    if (calBox && s.calendar) {
      cal = drawCalendar(calBox, s.calendar, (line) => tell(null, line), () => tell(lit, lit === null ? IDLE : s.filters[lit].reads));
    }
    paint(s.frames.indexOf(frame), false);
    if (lit !== null) point(lit);
  };
  new ResizeObserver(layout).observe(root);

  return {
    root,
    legend,
    show(k, animate) {
      if (!drawnWidth) frame = s.frames[k];
      else paint(k, animate && !reduced);
    },
    point,
    onRead(f) {
      tell = f;
    },
  };
}

/** What the calendar's drawing does for a frame. */
interface CalendarDrawing {
  span(on: boolean): void;
  today(on: boolean): void;
  /** Fills the first `rows` rows of the count, and leaves the others empty. */
  count(rows: number): void;
  /** Fills row `row` of the count to the share `t` of its days, its total counting up with it. */
  fill(row: number, t: number): void;
  lit(on: boolean): void;
}

/** The labels' face, near enough to set a label clear of another. */
const LABEL_CHAR = 6.2;

/** Draws calendar `c` into `box` at its width. `reads` is told a day's reading as the cursor or the pointer meets it; `leave` when it goes. */
function drawCalendar(box: HTMLElement, c: Calendar, reads: (line: string) => void, leave: () => void): CalendarDrawing {
  const width = Math.max(260, box.clientWidth);
  // A month is one row of its days on a wide stage, two on a narrow one; its name and year stand over it at every width, its total at the right.
  const cols = width < CAL.narrow ? CAL.half : 31;
  // An open start has an arrow head at the left, which needs room.
  const left = c.first === null ? 9 : 2;
  // On two rows the second (days 17 to 31 at most) is a cell shorter than the first, and the totals stand after it.
  const tail = cols === 31 ? 31 : 31 - cols;
  const size = Math.max(CAL.small, Math.min(CAL.big, Math.floor(Math.min((width - left) / cols, (width - left - CAL.totals) / tail))));
  /** Where the totals' column ends: they stand right-aligned there. */
  const right = left + tail * size + CAL.totals - 4;
  // Under the smallest cells the picture is wider than its box, and scrolls inside it.
  const W = Math.max(width, left + cols * size, right + 4);
  const flagDay = c.first ?? c.last;
  /** The rows of days of a month row: first and last day of the month, from 1. */
  const linesOf = (r: CalendarRow): [number, number][] => {
    if (r.kind === "gap") return [[1, 1]];
    return r.days > cols ? [[1, cols], [cols + 1, r.days]] : [[1, r.days]];
  };
  const labelled = (r: CalendarRow, [a, b]: [number, number]): boolean => {
    if (r.kind !== "month") return false;
    const has = (z: number | null): boolean => z !== null && z >= r.start + a - 1 && z <= r.start + b - 1;
    return has(c.today) || has(flagDay);
  };
  // A few months all keep the room for labels over their first row when one has them, so they stand evenly; many keep it only where it is used.
  const even = c.rows.length <= 4 && c.rows.some((r) => linesOf(r).some((l) => labelled(r, l)));
  // Where each row of days stands.
  let y = 4;
  const tops = c.rows.map((r) => {
    if (r.kind === "gap") {
      const top = y;
      y += Math.max(size, 16) + CAL.between;
      return { top, lines: [] as { top: number; a: number; b: number }[] };
    }
    const top = y;
    y += CAL.name;
    const lines = linesOf(r).map(([a, b], i) => {
      if ((even && i === 0) || labelled(r, [a, b])) y += CAL.labels;
      const at = { top: y, a, b };
      y += size + CAL.within;
      return at;
    });
    y += CAL.between - CAL.within;
    return { top, lines };
  });
  const H = y + 2;
  const fig = svg("svg", {
    class: "vc-cal",
    viewBox: `0 0 ${W} ${H}`,
    width: W,
    height: H,
    tabindex: "0",
    role: "slider",
    "aria-label": `A calendar from ${monthName(c.rows[0])} to ${monthName(c.rows[c.rows.length - 1])}`,
  });
  const fontSize = Math.max(CAL.face, Math.min(11, size * 0.5));
  // Every drawn day, in order, with its cell.
  const cells: { day: number; g: SVGGElement; x: number; y: number }[] = [];
  const totals: SVGTextElement[] = [];
  c.rows.forEach((r, ri) => {
    const at = tops[ri];
    if (r.kind === "gap") {
      fig.append(svg("text", { class: "vc-gap", x: left, y: n(at.top + Math.max(size, 16) / 2 + 4) }, r.says));
      return;
    }
    const name = svg("text", { class: "vc-month", x: left, y: n(at.top + 12.5) });
    name.append(svg("tspan", { class: "name" }, MONTH_SHORT(r.name)), svg("tspan", { class: "year", dx: 4 }, String(r.year)));
    fig.append(name);
    for (const line of at.lines) {
      for (let d = line.a; d <= line.b; d++) {
        const day = r.start + d - 1;
        const x = left + (d - line.a) * size;
        const g = svg("g", { class: "vc-day", transform: `translate(${x} ${line.top})` });
        g.append(svg("rect", { class: "box", x: 1, y: 1, width: size - 2, height: size - 2, rx: n(Math.max(1.5, size * 0.2)) }));
        g.append(svg("text", { class: "num", x: n(size / 2), y: n(size / 2 + fontSize * 0.36), "font-size": n(fontSize) }, String(d)));
        pointAt(
          g,
          () => cursorTo(cells.findIndex((cell) => cell.day === day), false),
          () => document.activeElement !== fig && letGo(),
        );
        fig.append(g);
        cells.push({ day, g, x, y: line.top });
      }
    }
    // The month's total stands at the right of its last row of days.
    const last = at.lines[at.lines.length - 1];
    const total = svg("text", { class: "vc-total", x: right, y: n(last.top + size / 2 + 4.5) });
    fig.append(total);
    totals[ri] = total;
  });
  const cellOf = (day: number) => cells.find((x) => x.day === day);

  // The filter's first day carries a flag with its date; a filter with no first day flags its last.
  const flagEl = svg("g", { class: "vc-flag" });
  const flagCell = flagDay === null ? undefined : cellOf(flagDay);
  const todayEl = svg("g", { class: "vc-today" });
  const todayCell = c.today === null ? undefined : cellOf(c.today);
  const todayW = 5 * LABEL_CHAR;
  let todayX = todayCell ? Math.max(todayW / 2, Math.min(W - todayW / 2, todayCell.x + size / 2)) : 0;
  if (flagCell && flagDay !== null) {
    const fx = flagCell.x + 2;
    const fy = flagCell.y;
    const text = c.first === null ? `up to ${isoOf(flagDay)}` : isoOf(flagDay);
    const tw = text.length * LABEL_CHAR;
    flagEl.append(svg("line", { class: "staff", x1: n(fx), x2: n(fx), y1: n(fy + 1), y2: n(fy - 13) }), svg("path", { class: "pennant", d: `M${n(fx)} ${n(fy - 13)}L${n(fx + 8)} ${n(fy - 10)}L${n(fx)} ${n(fy - 7)}Z` }));
    let tx = fx + 11;
    const anchor = tx + tw > W - 2 ? "end" : "start";
    if (anchor === "end") tx = fx - 3 - tw;
    // Today's label on the same row keeps clear of the flag: to its left when there is room, else past its date.
    const together = !!todayCell && todayCell.y === flagCell.y;
    const [fa, fb] = [Math.min(fx - 2, tx), Math.max(fx + 9, tx + tw)];
    if (together && todayX + todayW / 2 > fa - 4 && todayX - todayW / 2 < fb + 4) {
      if (fa - 5 - todayW >= 0 && anchor === "start") todayX = fa - 5 - todayW / 2;
      else todayX = Math.min(W - todayW / 2, fb + 6 + todayW / 2);
    }
    flagEl.append(svg("text", { class: "label", x: n(anchor === "end" && tx < fx ? tx + tw : tx), y: n(fy - 5), "text-anchor": anchor === "end" && tx < fx ? "end" : "start" }, text));
  }
  // Today: a ring, and its label over it.
  if (todayCell) {
    todayEl.append(svg("rect", { class: "ring", x: n(todayCell.x - 0.5), y: n(todayCell.y - 0.5), width: size + 1, height: size + 1, rx: n(Math.max(2.5, size * 0.26)) }));
    todayEl.append(svg("text", { class: "label", x: n(todayX), y: n(todayCell.y - 5), "text-anchor": "middle" }, "today"));
  }
  // An open end: an arrow head at the edge it runs on past.
  const arrows = svg("g", { class: "vc-arrows" });
  const months = c.rows.map((r, i) => [r, i] as const).filter(([r]) => r.kind === "month");
  if (c.first === null && months.length) {
    const top = tops[months[0][1]].lines[0].top;
    arrows.append(svg("path", { d: `M${n(left - 3)} ${n(top + size / 2 - 4.5)}L${n(left - 9)} ${n(top + size / 2)}L${n(left - 3)} ${n(top + size / 2 + 4.5)}Z` }));
  }
  if (c.last === null && months.length) {
    const lines = tops[months[months.length - 1][1]].lines;
    const line = lines[lines.length - 1];
    const x = left + (line.b - line.a + 1) * size + 3;
    arrows.append(svg("path", { d: `M${n(x)} ${n(line.top + size / 2 - 4.5)}L${n(x + 6)} ${n(line.top + size / 2)}L${n(x)} ${n(line.top + size / 2 + 4.5)}Z` }));
  }
  const cursorEl = svg("rect", { class: "vc-cursor", width: size + 3, height: size + 3, rx: n(Math.max(3, size * 0.28)) });
  fig.append(arrows, todayEl, flagEl, cursorEl);
  box.replaceChildren(fig);

  // The day cursor: Left and Right (Up and Down alike) over the drawn days, Home and End, Escape.
  // The first arrow lands on the filter's first day (its last when it has no first).
  const start = Math.max(0, cells.findIndex((x) => x.day === (flagDay ?? c.today)));
  let at: number | null = null;
  /** The cursor goes, and the slider's words with the reading line. */
  function letGo(): void {
    at = null;
    cursorEl.classList.remove("on");
    fig.setAttribute("aria-valuenow", String(start));
    fig.removeAttribute("aria-valuetext");
    leave();
  }
  const cursorTo = (i: number, keys: boolean): void => {
    if (i < 0 || i >= cells.length) return;
    at = i;
    const cell = cells[i];
    cursorEl.setAttribute("x", n(cell.x - 1.5));
    cursorEl.setAttribute("y", n(cell.y - 1.5));
    cursorEl.classList.add("on");
    const line = dayReads(c, cell.day);
    fig.setAttribute("aria-valuenow", String(i));
    fig.setAttribute("aria-valuetext", line);
    reads(line);
    if (keys) {
      // Keep the cursor in sight when the picture scrolls in its box.
      const x = cell.x * (fig.getBoundingClientRect().width / W);
      if (x < box.scrollLeft + 24 || x > box.scrollLeft + box.clientWidth - 24) box.scrollLeft = x - box.clientWidth / 2;
    }
  };
  // A slider names its range and its place from the start, before any key.
  fig.setAttribute("aria-valuemin", "0");
  fig.setAttribute("aria-valuemax", String(Math.max(0, cells.length - 1)));
  fig.setAttribute("aria-valuenow", String(start));
  fig.addEventListener("keydown", (e) => {
    let next: number | null | undefined;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = at === null ? start : at + 1;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = at === null ? start : at - 1;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = cells.length - 1;
    else if (e.key === "Escape") next = at === null ? undefined : null;
    if (next === undefined) return;
    e.preventDefault();
    if (next === null) return letGo();
    cursorTo(Math.max(0, Math.min(cells.length - 1, next)), true);
  });
  fig.addEventListener("blur", letGo);

  // The days of each count row, and its total.
  const counted = c.count.map((r) => cells.filter((x) => x.day >= r.from && x.day <= r.to));
  const showTotal = (k: number, value: number | null): void => {
    const t = totals[c.count[k].row];
    if (t) t.textContent = value === null ? "" : String(value);
  };
  for (const cell of cells) if (inside(c, cell.day)) cell.g.classList.add("in");
  return {
    span(on) {
      fig.classList.toggle("span-on", on);
    },
    today(on) {
      todayEl.classList.toggle("on", on);
    },
    count(rows) {
      c.count.forEach((r, k) => {
        for (const cell of counted[k]) cell.g.classList.toggle("counted", k < rows);
        showTotal(k, k < rows ? r.total : null);
      });
    },
    fill(k, t) {
      const r = c.count[k];
      const cellsOf = counted[k];
      const done = Math.round(t * cellsOf.length);
      cellsOf.forEach((cell, i) => cell.g.classList.toggle("counted", i < done));
      const before = k > 0 ? c.count[k - 1].total : 0;
      showTotal(k, before + Math.round(t * r.days));
    },
    lit(on) {
      fig.classList.toggle("lit", on);
    },
  };
}

/** A row's month as the calendar's label names it, for its own name. */
const MONTH_SHORT = (name: string): string => name.slice(0, name.lastIndexOf(" "));

/** A row's month and year; the row for months left out is never first or last, and names its first day. */
const monthName = (r: CalendarRow): string => (r.kind === "month" ? r.name : isoOf(r.start));

/** The legend: the marks the query has, the free words, and the calendar's marks. */
function legendOf(s: Story): HTMLElement {
  const kinds = new Set(s.filters.map((f) => f.kind));
  const names: Record<Kind, string> = { money: "money", quantity: "a quantity", time: "time", place: "a place", other: "another kind" };
  const items: HTMLElement[] = (["money", "quantity", "time", "place", "other"] as Kind[])
    .filter((k) => kinds.has(k))
    .map((k) => el("span", {}, el("i", { class: `vc-key-mark ${KIND_CLASS[k]}`, "aria-hidden": "true" }), names[k]));
  if (s.free.length) items.push(el("span", {}, el("i", { class: "vc-key-free", "aria-hidden": "true" }), "free text"));
  if (s.calendar) {
    if (s.calendar.today !== null) items.push(el("span", {}, el("i", { class: "vc-key-day today", "aria-hidden": "true" }), "today"));
    items.push(el("span", {}, el("i", { class: "vc-key-day in", "aria-hidden": "true" }), "the filter's days"));
    if (s.calendar.count.length) items.push(el("span", {}, el("i", { class: "vc-key-day counted", "aria-hidden": "true" }), "the days counted from today"));
  }
  return el("p", { class: "turbo-legend vc-legend" }, items);
}
