// The zoom card of `run views`: one word, or one change, drawn large as
// two rows of character cells, the text as sent above the view the
// server read. Each cell holds its character, its code point and one
// pip per UTF-8 byte, over a ruler of bytes. A cell that did not change
// is joined to its twin below by a thin line; a change is a filled wedge
// in the hue of its kind, with its name. When the focus changes, the
// upper row appears and its cells drop into the lower row along those
// joins. The arithmetic is viz/cardlayout.ts; this only draws it.

import { spanDecoder } from "../viz/units.js";
import { el } from "../dom.js";
import { cardLayout, sentOnly, written, type CardCell, type CardLayout, type CardRow, type Wedge } from "../viz/cardlayout.js";
import { sentName, viewName } from "../viz/changes.js";
import { n, s as svg } from "../viz/svg.js";
import type { Span } from "../viz/views.js";
import { FOLD, type ViewDoc } from "./viewdoc.js";
import { ease } from "./sumstrip.js";
import { move, type Move } from "./tween.js";

/** What the card shows: a word of the doc, one of its changes, or nothing. */
export type Focus = { word: number } | { mark: number } | null;

/** Which rows the card draws: the text as sent alone, before the reader has seen the view, or both. */
export type Part = "sent" | "both";

/** How long the move from one focus to the next takes. */
const MOVE_MS = 600;

const bytesWord = (s: Span): string => (s.start === s.end ? `byte ${s.start}` : `bytes ${s.start} to ${s.end}`);

export { written };

/** What was sent at a change, as running text names it: a character with a name by its name and code point, a plain one as itself, any other with its code points. */
export const sentAs = sentName;

/** The line under the card, for a reader and for a screen reader. */
export function cardReads(doc: ViewDoc, focus: Focus): string {
  if (focus === null) return "Point at a word or a change to see it here, byte by byte.";
  const enc = new TextEncoder();
  const [src, view] = [enc.encode(doc.source), enc.encode(doc.text)];
  const cutOf = (bytes: Uint8Array, s: Span): string => spanDecoder.decode(bytes.subarray(s.start, s.end));
  if ("word" in focus) {
    const w = doc.words[focus.word];
    if (!w) return "";
    const changes = doc.marks.filter((m) => m.kind !== "equal" && m.upper.start < w.upper.end && m.upper.end > w.upper.start);
    const said = `"${written(w.text)}": ${bytesWord(w.upper)} in the text you sent, ${bytesWord(w.lower)} in the view.`;
    if (!changes.length) return `${said} It is byte for byte the same in both.`;
    const each = changes.map((m) => {
      const [a, b] = [cutOf(src, m.upper), cutOf(view, m.lower)];
      return b === "" ? `${sentAs(a)} deleted` : `${sentAs(a)} became ${viewName(b)}`;
    });
    return `${said} ${changes.length === 1 ? "Its change" : `Its ${changes.length} changes`}: ${each.join(", ")}.`;
  }
  const m = doc.marks[focus.mark];
  if (!m) return "";
  const [a, b] = [cutOf(src, m.upper), cutOf(view, m.lower)];
  if (m.kind === "equal") return `An unchanged stretch: ${bytesWord(m.upper)} in the text you sent, ${bytesWord(m.lower)} in the view.`;
  if (b === "") return `${opens(sentAs(a))} at ${bytesWord(m.upper)} in the text you sent was deleted: nothing is left of it in the view, at byte ${m.lower.start}.`;
  if (a === "") return `"${written(b)}" was added at ${bytesWord(m.lower)} in the view, at byte ${m.upper.start} of the text you sent.`;
  return `${opens(sentAs(a))} at ${bytesWord(m.upper)} in the text you sent became ${viewName(b)} at ${bytesWord(m.lower)} in the view.`;
}

/** A character's name as the first words of a sentence: "a no-break space" opens it as "A no-break space". */
const opens = (name: string): string => name.charAt(0).toUpperCase() + name.slice(1);

/** The spans a focus stands for in the two texts. */
function spansOf(doc: ViewDoc, focus: Exclude<Focus, null>): [Span, Span] | null {
  if ("word" in focus) {
    const w = doc.words[focus.word];
    return w ? [w.upper, w.lower] : null;
  }
  const m = doc.marks[focus.mark];
  return m ? [m.upper, m.lower] : null;
}

/** The y of the parts of a row, from its top: the code point's line or lines, the pips, the ruler. */
function rowParts(c: CardLayout): { code: number; pips: number; ruler: number } {
  const code = c.size + 12;
  const pips = code + (c.codeLines === 2 ? 10 : 0) + 6;
  return { code, pips, ruler: pips + 10 };
}

const PIP = 4;

/** One cell: its box, its character or label, its code point and its pips, standing at its own place in the row. */
function cellOf(c: CardLayout, cell: CardCell, withParts: boolean, hue = ""): SVGGElement {
  const s = c.size;
  const g = svg("g", { class: `cell look-${cell.look}${cell.context ? " context" : ""}${hue ? ` vt-k-${hue}` : ""}` });
  g.append(svg("rect", { class: "box", width: s, height: s, rx: Math.round(s * 0.16) }));
  const mid = s / 2;
  if (cell.look === "space") g.append(svg("circle", { class: "space-dot", cx: mid, cy: mid, r: 1.8 }));
  else if (cell.look === "invisible") g.append(svg("text", { class: "label", x: mid, y: mid + 3.5, "font-size": cell.label.length > 4 ? 8 : 9.5 }, cell.label));
  else g.append(svg("text", { class: "glyph", x: mid, y: mid + s * 0.19, "font-size": n(s * 0.54) }, cell.label));
  // A cell of context, outside the word or change, shows its letter alone.
  if (!withParts || cell.context) return g;
  const parts = rowParts(c);
  const code = svg("text", { class: "code", x: mid, y: parts.code });
  if (c.codeLines === 2) {
    code.append(svg("tspan", { x: mid, dy: 0 }, "U+"), svg("tspan", { x: mid, dy: 10 }, cell.code.slice(2)));
  } else code.textContent = cell.code;
  g.append(code);
  const count = cell.end - cell.start;
  const w = count * PIP + (count - 1) * 2;
  for (let k = 0; k < count; k++) g.append(svg("rect", { class: "pip", x: n(mid - w / 2 + k * (PIP + 2)), y: parts.pips, width: PIP, height: PIP, rx: 0.8 }));
  return g;
}

/** A row's ruler: a line from the span's first edge to its last, a tick at every edge, the two numbers. */
function rulerOf(c: CardLayout, row: CardRow, y: number): SVGGElement {
  const g = svg("g", { class: "ruler" });
  const [a, b] = [row.ticks[0], row.ticks[row.ticks.length - 1]];
  g.append(svg("line", { class: "rule", x1: n(a), x2: n(b), y1: y, y2: y }));
  for (const x of row.ticks) g.append(svg("line", { class: "tick", x1: n(x), x2: n(x), y1: y - 3, y2: y + 3 }));
  for (const num of row.numbers) g.append(svg("text", { class: "num", x: n(num.x), y: y + 14 }, num.text));
  return g;
}

/** A wedge's outline: from its top range to its bottom range, with sides that leave and arrive upright. */
function wedgePath(w: Wedge, y0: number, y1: number): string {
  const m = (y0 + y1) / 2;
  const [[a, b], [c, d]] = [w.top, w.bottom];
  return `M${n(a)} ${n(y0)}L${n(b)} ${n(y0)}C${n(b)} ${n(m)} ${n(d)} ${n(m)} ${n(d)} ${n(y1)}L${n(c)} ${n(y1)}C${n(c)} ${n(m)} ${n(a)} ${n(m)} ${n(a)} ${n(y0)}Z`;
}

const clamp01 = (t: number): number => Math.min(1, Math.max(0, t));
/** The share of a part of the move that runs from `a` to `b` of the whole, eased. */
const part = (t: number, a: number, b: number): number => ease(clamp01((t - a) / (b - a)));

/**
 * The card, drawn into `host`. With `reads: false` it prints no line of
 * its own: the figure it is in reads the focus in its one reading line.
 */
export function wordCard(host: HTMLElement, options: { reads?: boolean } = {}): { show(doc: ViewDoc, focus: Focus, part?: Part): void } {
  const box = el("div", { class: "turbo-scroll turbo-card-box" });
  const reads = el("p", { class: "turbo-card-reads" });
  const root = el("div", { class: "turbo-card" }, box, options.reads === false ? null : reads);
  host.append(root);
  let moving: Move | null = null;
  let shown: { doc: ViewDoc; focus: Focus; part: Part } | null = null;
  let drawnWidth = 0;

  const widthNow = (): number => Math.max(260, Math.floor(box.clientWidth || host.clientWidth || 640));

  /** `kept`: the upper row is already on the card, so the move starts with it in place. */
  const draw = (doc: ViewDoc | null, focus: Focus, rows: Part, animate: boolean, kept = false): void => {
    moving?.stop();
    const width = widthNow();
    drawnWidth = width;
    // An empty card says how to fill it in the card itself; the line under it stays empty.
    reads.textContent = doc && focus ? cardReads(doc, focus) : "";
    const spans = doc && focus ? spansOf(doc, focus) : null;
    // An empty card keeps the height of a card of its width, so the page does not jump.
    const folds = new Set(doc ? doc.steps.filter((st) => st.annotator === FOLD).map((st) => st.view) : []);
    const whole = doc && spans ? cardLayout(doc.source, doc.text, doc.marks, spans[0], spans[1], width, folds) : cardLayout("", "", [], { start: 0, end: 0 }, { start: 0, end: 0 }, width);
    const c = rows === "sent" ? sentOnly(whole) : whole;
    const root = svg("svg", { class: "turbo-card-svg", viewBox: `0 0 ${c.width} ${c.height}`, width: c.width, height: c.height, role: "img", "aria-label": reads.textContent || "The zoom card, empty" });
    box.replaceChildren(root);
    if (!spans) {
      root.append(svg("text", { class: "empty", x: n(width / 2), y: n(c.height / 2) }, "Point at a word or a change in the text above."));
      return;
    }
    const parts = rowParts(c);
    const rowNames = ["sent", "view"];
    // The kind of change each cell is part of, so its label takes the hue it has in the panels.
    const hues = c.rows.map((row) => row.cells.map(() => ""));
    for (const w of whole.wedges) {
      for (let i = w.upper[0]; i < w.upper[1]; i++) hues[0][i] = w.hue;
      for (let i = w.lower[0]; i < w.lower[1]; i++) hues[1][i] = w.hue;
    }
    const only = rows === "sent";
    // The rows: their names, cells and rulers, each in its own group so the upper row can arrive and the lower one fill in.
    const rowGroups = c.rows.map((row, r) => {
      const g = svg("g", { class: `row row-${r}` });
      const first = row.cells[0]?.x ?? 0;
      // Before the view is shown, its row keeps its place on the card with its name dimmed and nothing in it.
      const waiting = only && r === 1;
      const name = c.names === "left" ? svg("text", { class: `row-name${waiting ? " waiting" : ""}`, x: 4, y: n(c.top[r] + c.size / 2 + 4) }, rowNames[r]) : svg("text", { class: `row-name${waiting ? " waiting" : ""}`, x: n(first), y: c.top[r] - 6 }, rowNames[r]);
      g.append(name);
      if (waiting) return g;
      row.cells.forEach((cell, i) => {
        const cg = cellOf(c, cell, true, hues[r][i]);
        cg.setAttribute("transform", `translate(${n(cell.x)} ${c.top[r]})`);
        g.append(cg);
      });
      g.append(rulerOf(c, row, c.top[r] + parts.ruler));
      return g;
    });
    // The band between: thin joins, then the wedges with their names on top.
    const [y0, y1] = c.bridge;
    const links = svg("g", { class: "links" });
    const joinLines = c.joins.map((j) => {
      const [a, b] = [c.rows[0].cells[j.from], c.rows[1].cells[j.to]];
      const line = svg("line", { class: `join${j.context ? " context" : ""}`, x1: n(a.x + c.size / 2), y1: y0, x2: n(b.x + c.size / 2), y2: y1 });
      links.append(line);
      return line;
    });
    const wedgeShapes = c.wedges.map((w) => {
      const g = svg("g", { class: `wedge k-${w.kind} vt-k-${w.hue}${w.context ? " context" : ""}` });
      g.append(svg("path", { d: wedgePath(w, y0, y1) }));
      const y = (y0 + y1) / 2 + (w.lane === 0 ? -2 : 12);
      g.append(svg("text", { class: "wedge-name", x: n(w.labelX), y: n(y) }, w.label));
      links.append(g);
      return g;
    });
    // The ghosts: copies of the upper cells that fall along their joins, or into their wedge.
    const ghosts = svg("g", { class: "ghosts" });
    type Fall = { g: SVGGElement; from: [number, number]; to: [number, number]; scale: number };
    const falls: Fall[] = [];
    c.joins.forEach((j) => {
      const [a, b] = [c.rows[0].cells[j.from], c.rows[1].cells[j.to]];
      falls.push({ g: cellOf(c, a, false), from: [a.x, c.top[0]], to: [b.x, c.top[1]], scale: 1 });
    });
    c.wedges.forEach((w) => {
      const below = w.bottom[1] - w.bottom[0];
      for (let i = w.upper[0]; i < w.upper[1]; i++) {
        const a = c.rows[0].cells[i];
        // A cell that is deleted shrinks to its wedge's point; one that is replaced lands on the middle of what it became.
        const scale = below > 0 ? Math.min(1, below / (c.size * (w.upper[1] - w.upper[0]))) : 0.05;
        const toX = (w.bottom[0] + w.bottom[1]) / 2 - (c.size * scale) / 2 + (i - (w.upper[0] + w.upper[1] - 1) / 2) * c.size * scale;
        falls.push({ g: cellOf(c, a, false), from: [a.x, c.top[0]], to: [toX, c.top[1] + (c.size * (1 - scale)) / 2], scale });
      }
    });
    for (const f of falls) {
      f.g.classList.add("ghost");
      ghosts.append(f.g);
    }
    if (only) {
      // The text as sent alone: its row arrives, and nothing joins it to a view yet.
      root.append(rowGroups[1], rowGroups[0]);
      const reducedNow = matchMedia("(prefers-reduced-motion: reduce)").matches;
      moving = move(animate && !reducedNow ? MOVE_MS / 2 : 0, (t) => {
        const a = ease(clamp01(t));
        rowGroups[0].style.opacity = n(a);
        rowGroups[0].setAttribute("transform", `translate(0 ${n((1 - a) * -8)})`);
        if (t >= 1) rowGroups[0].removeAttribute("transform");
      }, () => root.isConnected);
      return;
    }
    root.append(links, rowGroups[1], rowGroups[0], ghosts);

    const lengths = joinLines.map((l) => Math.hypot(Number(l.getAttribute("x2")) - Number(l.getAttribute("x1")), y1 - y0));
    const step = (t: number): void => {
      // The upper row arrives (first third), the joins and wedges grow down from it, the ghosts fall, and the lower row fills in under them.
      const arrive = kept ? 1 : part(t, 0, 0.32);
      rowGroups[0].style.opacity = n(arrive);
      rowGroups[0].setAttribute("transform", `translate(0 ${n((1 - arrive) * -8)})`);
      const grow = part(t, 0.18, 0.55);
      joinLines.forEach((l, i) => {
        l.style.strokeDasharray = `${n(lengths[i])}`;
        l.style.strokeDashoffset = n(lengths[i] * (1 - grow));
      });
      for (const g of wedgeShapes) {
        g.style.opacity = n(grow);
        g.setAttribute("transform", `translate(0 ${n(y0)}) scale(1 ${n(Math.max(0.001, grow))}) translate(0 ${n(-y0)})`);
      }
      const fall = part(t, 0.4, 0.92);
      for (const f of falls) {
        const x = f.from[0] + (f.to[0] - f.from[0]) * fall;
        const y = f.from[1] + (f.to[1] - f.from[1]) * fall;
        const k = 1 + (f.scale - 1) * fall;
        f.g.setAttribute("transform", `translate(${n(x)} ${n(y)}) scale(${n(k)})`);
        f.g.style.opacity = n(t >= 1 ? 0 : fall < 0.001 ? 0 : 0.92 - 0.5 * part(t, 0.86, 1));
      }
      rowGroups[1].style.opacity = n(part(t, 0.7, 1));
      if (t >= 1) {
        ghosts.remove();
        joinLines.forEach((l) => {
          l.style.strokeDasharray = "";
          l.style.strokeDashoffset = "";
        });
        for (const g of wedgeShapes) g.removeAttribute("transform");
        rowGroups[0].removeAttribute("transform");
      }
    };
    const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
    moving = move(animate && !reduced ? MOVE_MS : 0, step, () => root.isConnected);
  };

  // A card whose box changes width is drawn again for its new width, at once.
  new ResizeObserver(() => {
    if (Math.abs(widthNow() - drawnWidth) > 1) draw(shown?.doc ?? null, shown?.focus ?? null, shown?.part ?? "both", false);
  }).observe(host);
  draw(null, null, "both", false);

  return {
    show(doc, focus, part = "both") {
      const sameFocusNow = !!shown && shown.doc === doc && sameFocus(shown.focus, focus);
      if (sameFocusNow && shown!.part === part) return;
      // From the text as sent alone to both rows, on one focus: the row above stays, and its cells drop into the view.
      const kept = sameFocusNow && shown!.part === "sent" && part === "both";
      shown = { doc, focus, part };
      draw(doc, focus, part, focus !== null, kept);
    },
  };
}

function sameFocus(a: Focus, b: Focus): boolean {
  if (a === null || b === null) return a === b;
  if ("word" in a && "word" in b) return a.word === b.word;
  if ("mark" in a && "mark" in b) return a.mark === b.mark;
  return false;
}
