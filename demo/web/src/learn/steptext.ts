// The stage of `run normalize`: one text that passes through its
// normalization steps, the queries of a search, and a rail with a stop
// for each view. A character has a cell of its own and keeps it through
// all the views (viz/normtext.ts), so when a step runs, what it deletes
// leaves, what it changes turns over, and the rest closes up around it.
// The lines are strips of paper, as on a telegram, and the text comes in
// on them character by character when the reader presses Run. A query
// that is found is marked over the text from left to right, and then its
// row is checked.
//
// The cells are placed by the page, so they are for the eye alone: a
// screen reader gets the text of the view in a paragraph of its own.

import { el } from "../dom.js";
import { n } from "../viz/svg.js";
import { markedIn, queryIn, sameFocus, smallestAt, type Focus, type Marked } from "../viz/normplaces.js";
import { editIn, editRows, foundIn, legible, plural, shortName, standings, type EditRow, type NormDoc, type NormFrame } from "../viz/normstory.js";
import { facesOf, flow, rowsOf, stripsOf, type Face, type Place } from "../viz/normtext.js";
import type { Span } from "../viz/views.js";
import type { How } from "./narrated.js";
import { pointIn } from "./pointing.js";
import { stepRail } from "./steprail.js";

export interface StepText {
  root: HTMLElement;
  /** Shows frame `at`; `ms` 0 puts everything in place at once. */
  show(at: number, ms: number): void;
  /** Lights a query or an edit in the text and the list, or lights nothing. */
  light(focus: Focus | null): void;
  /** Called with what the reader points at, clicks or walks to; null when the pointer leaves or Escape is pressed. */
  onPoint(tell: (focus: Focus | null, how: How) => void): void;
  /** Called with the frame of the stop the reader chose on the rail. */
  onStop(tell: (frame: number) => void): void;
}

/** How far into a move the marks have come over the text and the list of queries changes. The rules of `.nz-hit` in manual.css start the marks. */
const FOUND_AT = 1250;
/** How long the text takes to come in, at most, and at most for each character. */
const TYPED_MS = 1300;
const TYPED_CHAR_MS = 7;

/** One frame laid out at the width the page has now. */
interface Layout {
  faces: Face[];
  widths: number[];
  places: Place[];
  /** How far the text of each line runs. */
  tapes: number[];
}

/** One cell on the page, and what it shows. */
interface Shown {
  cell: HTMLElement;
  face: HTMLElement | null;
  key: string;
  /** The line it stands in. */
  line: number;
}

const keyOf = (f: Face): string => `${f.look} ${f.text}`;
const boxed = (f: Face): boolean => f.look === "label" || f.look === "accent";
const faceEl = (f: Face): HTMLElement => el("span", { class: `nz-face ${f.look}` }, boxed(f) ? el("b", { text: f.text }) : f.text);

const bandKey = (focus: Focus): string => ("query" in focus ? `q${focus.query}` : `e${focus.edit}`);
const focusOf = (key: string): Focus => (key.startsWith("q") ? { query: Number(key.slice(1)) } : { edit: Number(key.slice(1)) });

let stages = 0;

/** The stage for one answer and its frames. With `motion` the text comes in character by character. */
export function stepText(doc: NormDoc, frames: readonly NormFrame[], motion: boolean): StepText {
  const rows = rowsOf(doc.views);
  const edits: EditRow[] = editRows(doc);

  // The sheet: strips of paper, the marks on them, and the cells on top.
  const tapes = el("div", { class: "nz-tapes" });
  const bands = el("div", { class: "nz-bands" });
  const shown: Shown[] = rows.map((_, i) => ({ cell: el("span", { class: "nz-c", "data-i": String(i) }), face: null, key: "none ", line: 0 }));
  const text = el("div", { class: "nz-text", "aria-hidden": "true" }, tapes, bands, shown.map((s) => s.cell));
  const spoken = el("p", { class: "nz-spoken" });
  const sheet = el("section", { class: "nz-sheet", role: "tabpanel", tabindex: "0", id: `nz-sheet-${++stages}` }, text, spoken);

  // The rail: a stop for each view, and one for the way back when the story takes it.
  const home = frames.findIndex((f) => f.back);
  const labelled = frames.findIndex((f) => f.labels && f.view === 0 && !f.back);
  const rail = stepRail(
    doc.views.map((v, view) => ({ name: shortName(v.step), note: plural(v.bytes, "byte", "bytes"), title: view === 0 ? "The text you sent" : `The view that ${v.step} made` })),
    sheet,
    home >= 0 ? { name: "mapped back", title: "The queries, mapped back to the text you sent" } : undefined,
  );

  // The queries, each with a mark that is checked while the view has it. A row keeps the room of everything that will stand beside its query, so it is as high in every frame.
  const sayings = frames.map((f) => standings(doc, f).map((s) => s.says));
  const queryEls = doc.queries.map((q, i) => {
    const since = el("span", { class: "nz-since" });
    const room = [...new Set(sayings.map((s) => s[i]))].map((text) => el("span", { class: "nz-room", "aria-hidden": "true", text }));
    const row = el("li", { class: "nz-q", "data-q": String(i) }, el("i", { class: "nz-tick", "aria-hidden": "true" }), el("span", { class: "nz-word", text: legible(q.typed) }), el("span", { class: "nz-when" }, since, room));
    return { row, since };
  });
  const count = el("b", { class: "nz-count" });
  const list = el("ul", { class: "nz-queries", "aria-label": "The queries" }, queryEls.map((q) => q.row));
  const finds = el("div", { class: "nz-finds" }, el("p", { class: "nz-tally" }, "Queries found: ", count), list);
  const root = el("div", { class: "nz-stage still" }, rail.root, sheet, finds);

  // Layout: every frame's lines, from the measured width of each face.
  const widths = new Map<string, number>();
  let line = 30;
  let layouts: Layout[] = [];
  const facesAt = frames.map((f) => facesOf(rows, f.view, f.labels));
  const measure = (): void => {
    if (!root.isConnected) return;
    const wanted = new Map<string, HTMLElement>();
    for (const faces of facesAt) for (const f of faces) if (f.look !== "none" && !widths.has(keyOf(f)) && !wanted.has(keyOf(f))) wanted.set(keyOf(f), faceEl(f));
    const probe = el("div", { class: "nz-probe" }, [...wanted.values()]);
    text.append(probe);
    for (const [key, e] of wanted) widths.set(key, e.getBoundingClientRect().width);
    probe.remove();
    line = parseFloat(getComputedStyle(text).lineHeight) || line;
    const room = text.clientWidth;
    layouts = facesAt.map((faces, f) => {
      const wide = faces.map((face) => (face.look === "none" ? 0 : (widths.get(keyOf(face)) ?? 0)));
      const { places, lines } = flow(faces.map((face, i) => ({ width: wide[i], joint: face.joint })), room);
      const ends = new Array<number>(lines).fill(0);
      places.forEach((p, i) => {
        // A plain space at the end of a line needs no paper, unless the step has just made it.
        const blank = faces[i].look === "plain" && faces[i].joint === "space" && rows[i][frames[f].view]?.edit === null;
        if (wide[i] > 0 && !blank) ends[p.line] = Math.max(ends[p.line], Math.min(room, p.x + wide[i]));
      });
      return { faces, widths: wide, places, tapes: ends };
    });
    // The sheet keeps the height of its longest frame, so nothing under it moves.
    text.style.height = `${n(Math.max(...layouts.map((l) => l.tapes.length)) * line)}px`;
  };

  let at = 0;
  let lit: Focus | null = null;
  let marked: Marked[] = [];
  let tell: (focus: Focus | null, how: How) => void = () => {};
  /** Faces on their way out. They are taken off the page when the marks have come, or at the next frame. */
  let leaving: HTMLElement[] = [];
  const clear = (): void => {
    for (const e of leaving) e.remove();
    leaving = [];
    for (const s of shown) s.cell.classList.remove("hop");
  };

  const put = (e: HTMLElement, x: number, y: number, width: number): void => {
    e.style.transform = `translate(${n(x)}px, ${n(y)}px)`;
    e.style.width = `${n(width)}px`;
  };

  const drawTapes = (l: Layout): void => {
    while (tapes.childElementCount < Math.max(...layouts.map((x) => x.tapes.length))) tapes.append(el("i", { class: "nz-tape" }));
    [...tapes.children].forEach((t, k) => {
      const tape = t as HTMLElement;
      const width = l.tapes[k] ?? 0;
      put(tape, 0, k * line, width);
      tape.classList.toggle("on", width > 0);
    });
  };

  const drawCells = (l: Layout, still: boolean): void => {
    clear();
    shown.forEach((s, i) => {
      const face = l.faces[i];
      // A character that goes to another line crosses the words between: it dims while it travels.
      if (!still && s.line !== l.places[i].line) s.cell.classList.add("hop");
      s.line = l.places[i].line;
      put(s.cell, l.places[i].x, l.places[i].line * line, l.widths[i]);
      const key = keyOf(face);
      // A face that has come in is done with that: it must not come in again after a jump, nor instead of going out.
      s.face?.classList.remove("in");
      if (key === s.key) return;
      if (s.face) {
        if (still) s.face.remove();
        else {
          s.face.classList.add("out");
          leaving.push(s.face);
        }
      }
      s.key = key;
      s.face = null;
      if (face.look === "none") return;
      s.face = faceEl(face);
      if (!still) s.face.classList.add("in");
      s.cell.append(s.face);
    });
  };

  /** The marks on the page, by what they mark and which strip of it they are. */
  const bandEls = new Map<string, HTMLElement>();
  /** The marks of what is lit and has none in this frame: an edit of another step. They last while it is lit. */
  let guests: HTMLElement[] = [];
  const stripsFor = (span: Span): { x: number; y: number; width: number; run: number }[] => {
    const l = layouts[at];
    let run = 0;
    return stripsOf(rows, frames[at].view, l.places, l.widths, span).map((s) => {
      const strip = { x: s.x, y: s.line * line, width: s.width, run };
      run += s.width;
      return strip;
    });
  };
  const bandEl = (key: string, cls: string, strip: { x: number; y: number; width: number; run: number }, nth: number, old?: HTMLElement): HTMLElement => {
    const e = old ?? el("i", { "data-m": key, "data-nth": String(nth) });
    e.className = `nz-band ${cls}${strip.width > 0 ? "" : " nz-cut"}`;
    e.style.setProperty("--run", String(Math.round(strip.run)));
    put(e, strip.x, strip.y, strip.width);
    return e;
  };
  const drawBands = (still: boolean): void => {
    const view = frames[at].view;
    const nth = new Map<string, number>();
    const wanted = new Set<string>();
    for (const m of marked) {
      const key = bandKey(m.focus);
      const count = nth.get(key) ?? 0;
      nth.set(key, count + 1);
      const cls = "query" in m.focus ? "nz-hit" : view === 0 ? "nz-edit nz-will" : "nz-edit";
      stripsFor(m.span).forEach((strip, k) => {
        const id = `${key}.${count}/${k}`;
        wanted.add(id);
        const old = bandEls.get(id);
        const e = bandEl(key, cls, strip, count, old);
        if (old) return;
        if (!still) e.classList.add("new");
        bandEls.set(id, e);
        bands.append(e);
      });
    }
    for (const [id, e] of bandEls) {
      if (wanted.has(id)) continue;
      bandEls.delete(id);
      e.remove();
    }
  };

  const light = (focus: Focus | null): void => {
    lit = focus;
    queryEls.forEach((q, i) => q.row.classList.toggle("lit", sameFocus(focus, { query: i })));
    for (const e of guests) e.remove();
    guests = [];
    if (!layouts.length) return;
    const key = focus ? bandKey(focus) : "";
    // One place of a query is lit alone. A query, or a place that this frame does not have, is lit wherever it is.
    const places = focus && "query" in focus ? queryIn(doc, focus.query, frames[at]) : [];
    const only = focus && "query" in focus && focus.hit !== undefined && places[focus.hit] ? String(focus.hit) : null;
    for (const e of bandEls.values()) e.classList.toggle("lit", e.dataset.m === key && (only === null || e.dataset.nth === only));
    if (!focus || marked.some((m) => bandKey(m.focus) === key)) return;
    const spans: Span[] = "query" in focus ? places : [editIn(doc, edits[focus.edit], frames[at].view)];
    guests = spans.flatMap((s, k) => stripsFor(s).map((strip) => bandEl(key, "nz-edit nz-other lit", strip, k)));
    bands.append(...guests);
  };
  /** Brings the first lit mark into sight in a sheet that holds more than it shows, as it does for a long text. */
  const bring = (): void => {
    const mark = bands.querySelector(".lit")?.getBoundingClientRect();
    const room = sheet.getBoundingClientRect();
    if (mark && (mark.top < room.top || mark.bottom > room.bottom)) sheet.scrollTop += mark.top - room.top - (room.height - mark.height) / 2;
  };

  const drawFinds = (frame: NormFrame, still: boolean): void => {
    standings(doc, frame).forEach((s, i) => {
      const { row, since } = queryEls[i];
      row.classList.toggle("new", s.found && !row.classList.contains("on") && !still);
      row.classList.toggle("on", s.found);
      row.classList.toggle("lost", !s.found && s.says.startsWith("lost"));
      since.textContent = s.says;
    });
    const found = frame.back ? doc.queries.filter((q) => q.sent.length).length : foundIn(doc, frame.view).length;
    count.textContent = `${found} of ${doc.queries.length}`;
  };

  let due: ReturnType<typeof setTimeout> | undefined;
  /** True until the text has been drawn once: only then can it come in. */
  let fresh = true;
  const show = (next: number, ms: number): void => {
    at = next;
    const frame = frames[at];
    if (!layouts.length) measure();
    const still = !(ms > 0);
    const typed = fresh && motion && still && at === 0 && layouts.length > 0;
    if (layouts.length) fresh = false;
    root.classList.toggle("typed", typed);
    root.classList.toggle("still", still && !typed);
    marked = markedIn(doc, frame, edits);
    rail.show(frame.back ? "back" : frame.view);
    spoken.textContent = doc.views[frame.view].text;
    // The list changes when the marks have come over the text.
    clearTimeout(due);
    if (still) drawFinds(frame, true);
    else {
      due = setTimeout(() => {
        drawFinds(frame, false);
        clear();
      }, FOUND_AT);
    }
    if (!layouts.length) return;
    drawTapes(layouts[at]);
    drawCells(layouts[at], still);
    drawBands(still);
    if (typed) comeIn(layouts[at]);
    else if (still) {
      // What was put in place at once stays put when the moves come back.
      void root.offsetWidth;
      requestAnimationFrame(() => root.classList.remove("still"));
    }
  };

  /** Tells each character and each strip when it comes in, for the rules of `.typed`: in reading order, at an even pace. */
  const comeIn = (l: Layout): void => {
    const drawn = shown.filter((_, i) => l.faces[i].look !== "none");
    const pace = Math.min(TYPED_CHAR_MS, TYPED_MS / Math.max(1, drawn.length));
    const from = new Map<number, [number, number]>();
    let k = 0;
    shown.forEach((s, i) => {
      if (l.faces[i].look === "none") return;
      s.cell.style.setProperty("--in", `${Math.round(k * pace)}ms`);
      const row = l.places[i].line;
      from.set(row, [from.get(row)?.[0] ?? k, k + 1]);
      k += 1;
    });
    [...tapes.children].forEach((t, row) => {
      const [first, end] = from.get(row) ?? [0, 0];
      (t as HTMLElement).style.setProperty("--in", `${Math.round(first * pace)}ms`);
      (t as HTMLElement).style.setProperty("--for", `${Math.round((end - first) * pace)}ms`);
    });
  };

  // Pointing: the smallest marked place under the pointer, a deletion's own mark, or a row of the list.
  const focusAt = (target: EventTarget | null): Focus | null => {
    const t = target instanceof Element ? target : null;
    const own = t?.closest<HTMLElement>("[data-m]");
    if (own) return focusOf(own.dataset.m as string);
    const q = t?.closest<HTMLElement>("[data-q]");
    if (q) return { query: Number(q.dataset.q) };
    const cell = t?.closest<HTMLElement>("[data-i]");
    const c = cell ? rows[Number(cell.dataset.i)][frames[at].view] : null;
    return c ? smallestAt(marked, c) : null;
  };
  for (const area of [text, list]) {
    let hovered: Focus | null = null;
    const hover = (f: Focus | null): void => {
      if (sameFocus(f, hovered)) return;
      hovered = f;
      tell(f, "hover");
    };
    pointIn(area, (e) => hover(focusAt(e.target)), () => hover(null), null);
    area.addEventListener("click", (e) => {
      const f = focusAt(e.target);
      if (f) tell(f, "pick");
    });
  }
  // The keys walk the marked places of the frame in the order of the text.
  sheet.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      e.preventDefault();
      return tell(null, "pick");
    }
    const stopsIn = marked.filter((m, k) => marked.findIndex((x) => sameFocus(x.focus, m.focus)) === k);
    if (!stopsIn.length) return;
    const now = stopsIn.findIndex((m) => sameFocus(m.focus, lit));
    const back = now < 0 ? 0 : now - 1;
    const keys: Record<string, number> = { ArrowRight: now + 1, ArrowDown: now + 1, ArrowLeft: back, ArrowUp: back, Home: 0, End: stopsIn.length - 1 };
    if (!(e.key in keys)) return;
    e.preventDefault();
    tell(stopsIn[Math.min(stopsIn.length - 1, Math.max(0, keys[e.key]))].focus, "pick");
    bring();
  });

  // A new width wraps the lines anew, and a font that arrives changes every width.
  let seen = -1;
  const again = (): void => {
    measure();
    show(at, 0);
    light(lit);
  };
  new ResizeObserver(() => {
    const w = Math.round(text.clientWidth);
    if (w === seen) return;
    seen = w;
    again();
  }).observe(text);
  if (document.fonts && document.fonts.status !== "loaded") {
    void document.fonts.ready.then(() => {
      widths.clear();
      again();
    });
  }

  return {
    root,
    show,
    light(focus) {
      light(focus);
      // What the reader points at in the text itself is in sight already.
      if (focus && !text.matches(":hover")) bring();
    },
    onPoint(f) {
      tell = f;
    },
    onStop(f) {
      rail.onStop((stop) => f(stop === "back" ? home : stop === 0 ? Math.max(0, labelled) : frames.findIndex((x) => x.view === stop)));
    },
  };
}
