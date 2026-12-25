// The stage of `run graph`, "the score": the text on top, and under it
// a ruler of bytes and one lane per layer, so that marks one above the
// other are at the same place in the text. The frames are data
// (viz/scorestory.ts); this draws one, and moves to the next: a lane
// slides in and its marks are drawn from left to right while the lanes
// it was made from glow. Pointing at a mark lights the chain it leads
// to, joins each lit item to it with an upright line and marks their
// bytes in the text. The score is one Tab stop: Left and Right walk a
// lane, Up and Down go from lane to lane.
//
// Every mark stands at a share of the text's length, so the lanes shrink
// with the page and stay lined up at any width.

import { el } from "../dom.js";
import { chainOf, columnReads, countWords, fromWords, IDLE, innermost, itemReads, notWritten, scoreLabel, stepInLane, stepLane, type Item, type Lane, type Ref, type Score } from "../viz/scorestory.js";
import { spanDecoder } from "../viz/units.js";
import { ease } from "./sumstrip.js";
import { onTap, pointIn } from "./pointing.js";
import { move, type Move } from "./tween.js";

/** How long a new lane takes to draw its marks from left to right. */
export const DRAW_MS = 700;

/** The height of one sub-row of a lane, in CSS pixels, by kind. */
const ROW: Record<Lane["kind"], number> = { structure: 15, sentences: 13, tokens: 14, boundaries: 24, entities: 16, subwords: 14, chunks: 13, levels: 11, embeddings: 13, other: 14 };

/** How far from a mark a finger's press may land and still hold it, in CSS pixels. */
export const TOUCH_PX = 16;

/** A tick of the ruler every this many bytes. */
const TICK = 50;

/** The page's highlights, where the browser has them (CSS Custom Highlight API). */
interface Highlights {
  set(name: string, h: unknown): void;
  delete(name: string): void;
}
const registry = (): Highlights | null => (globalThis as unknown as { CSS?: { highlights?: Highlights } }).CSS?.highlights ?? null;
const HighlightOf = (): (new (...ranges: Range[]) => unknown) | null => (globalThis as unknown as { Highlight?: new (...ranges: Range[]) => unknown }).Highlight ?? null;

let made = 0;

export interface ScoreStage {
  root: HTMLElement;
  /** The text box above the score, for the figure to place. */
  text: HTMLElement;
  /** Shows frame `k`; `animate` for a move from the frame before it (for the first frame: the ruler drawn in). */
  show(k: number, animate: boolean): void;
  /** Points at an item (null for none), as the pointer or a table row does. */
  point(r: Ref | null): void;
  /** Lights lane `k` (null for none), as a row of the layers table does. */
  lightLane(k: number | null): void;
  /** Told the item pointed at (or null) and the reading line's words whenever they change. */
  onRead(tell: (r: Ref | null, line: string) => void): void;
  /** Told when a lane's label is pressed: the reader chose that lane for the items table. */
  onChoose(tell: (lane: number) => void): void;
  /** Marks the lane the items table shows. */
  chosen(lane: number): void;
}

/** A share of the text, as a CSS percentage. */
const pct = (b: number, len: number): string => `${len > 0 ? (100 * b) / len : 0}%`;

/** Draws the score of `s`. */
export function scoreStage(s: Score): ScoreStage {
  const uid = `sc${++made}`;
  const len = s.utf8.length;

  // The text, one paragraph per element, with a caret for the cursor's byte.
  const paras = s.paragraphs.map((p) => el("p", { class: "sc-para", text: spanDecoder.decode(s.utf8.subarray(p.start, p.end)) }));
  const caret = el("span", { class: "sc-caret", "aria-hidden": "true" });
  caret.hidden = true;
  const text = el("div", { class: "sc-text" }, paras, caret);

  // Where each byte is in UTF-16 units of the whole text, for ranges in the paragraphs.
  const u16 = new Int32Array(len + 1);
  {
    let unit = 0;
    let b = 0;
    for (const ch of s.text) {
      const bytes = new TextEncoder().encode(ch).length;
      for (let k = 0; k < bytes && b + k <= len; k++) u16[b + k] = unit;
      b += bytes;
      unit += ch.length;
    }
    u16[len] = unit;
  }
  /** The paragraph that holds byte `b`, or the next one after a break; the last at the end. */
  const paraAt = (b: number, end: boolean): number => {
    for (let k = 0; k < s.paragraphs.length; k++) {
      const p = s.paragraphs[k];
      if (end ? b <= p.end && (k === s.paragraphs.length - 1 || b < s.paragraphs[k + 1].start) : b < p.end) return k;
    }
    return s.paragraphs.length - 1;
  };
  const rangeOf = (start: number, end: number): Range | null => {
    if (!s.paragraphs.length || end <= start) return null;
    const a = paraAt(start, false);
    const z = paraAt(end, true);
    const pa = s.paragraphs[a];
    const pz = s.paragraphs[z];
    const sa = Math.max(start, pa.start);
    const ez = Math.min(end, pz.end);
    const na = paras[a].firstChild;
    const nz = paras[z].firstChild;
    if (!na || !nz || (a === z && ez <= sa) || a > z) return null;
    const r = document.createRange();
    r.setStart(na, u16[sa] - u16[pa.start]);
    r.setEnd(nz, u16[ez] - u16[pz.start]);
    return r;
  };

  // The ruler, then one lane per layer: a label and a track.
  const ticks: HTMLElement[] = [];
  const ruler = el("div", { class: "sc-ruler", "aria-hidden": "true" });
  for (let b = 0; b < len; b += TICK) {
    const t = el("span", { class: "sc-tick", style: `left:${pct(b, len)}` }, el("span", { class: "sc-num", text: String(b) }));
    ticks.push(t);
    ruler.append(t);
  }
  ruler.append(el("span", { class: "sc-tick sc-end", style: "left:100%" }, el("span", { class: "sc-num", text: String(len) })));
  const cursorNum = el("span", { class: "sc-cursor-num" });
  cursorNum.hidden = true;
  ruler.append(cursorNum);
  const rulerRow = el("div", { class: "sc-row sc-ruler-row" }, el("div", { class: "sc-corner" }), ruler);

  const markEls: HTMLElement[][] = [];
  const labelEls: HTMLElement[] = [];
  const buttons: HTMLButtonElement[] = [];
  const fromEls: HTMLElement[] = [];
  const trackEls: HTMLElement[] = [];
  const inkEls: HTMLElement[] = [];
  const rowEls = s.lanes.map((lane, k) => {
    const name = el("button", { type: "button", class: "sc-name", "aria-pressed": "false" }, el("i", { class: "sc-swatch", "aria-hidden": "true" }), el("span", {}, codeOf(lane.id), " ", el("span", { class: "sc-count", text: countWords(lane) })));
    // A finger that pressed a mark near a label must not choose the lane: the browser may give the label that tap's click.
    name.addEventListener("click", (e) => {
      const type = (e as PointerEvent).pointerType;
      if (type && type !== "mouse" && !pressOnLabel) return;
      chooseTell(k);
    });
    buttons.push(name);
    const from = el("span", { class: "sc-from", text: fromWords(lane) });
    fromEls.push(from);
    const label = el("div", { class: `sc-label sc-k-${lane.kind}` }, name, from);
    labelEls.push(label);
    const ink = el("div", { class: "sc-ink" });
    const rh = ROW[lane.kind];
    const marks = lane.items.map((it) => markOf(lane, it, rh, len));
    marks.forEach((m, i) => {
      m.id = `${uid}-${k}-${i}`;
      m.setAttribute("role", "img");
      m.setAttribute("aria-label", itemReads(s, { lane: k, i }));
    });
    markEls.push(marks);
    ink.append(...marks);
    inkEls.push(ink);
    const track = el("div", { class: `sc-track sc-k-${lane.kind}`, style: `height:${lane.rows * rh}px` }, lane.status ? el("span", { class: "sc-status", text: notWritten(lane) }) : null, ink);
    track.dataset.lane = String(k);
    trackEls.push(track);
    return el("div", { class: `sc-row sc-lane sc-k-${lane.kind}` }, label, track);
  });

  // Over the tracks: the paragraph guides, the cursor and the lines to what a mark names.
  const guides = s.guides.map((b) => el("span", { class: "sc-guide", style: `left:${pct(b, len)}` }));
  const hair = el("span", { class: "sc-hair" });
  hair.hidden = true;
  const links = el("div", { class: "sc-links" });
  const over = el("div", { class: "sc-over", "aria-hidden": "true" }, guides, links, hair);
  const bend = el("div", { class: "sc-bend", "aria-hidden": "true" });
  const lanesBox = el("div", { class: "sc-lanes" }, rowEls, over, bend);
  const idle = el("span", { class: "sc-sr", id: `${uid}-idle`, text: IDLE });
  const score = el(
    "div",
    {
      class: "sc-score",
      tabindex: "0",
      role: "group",
      "aria-label": scoreLabel(s),
      // The mark the keys are on, named from the start: none yet.
      "aria-activedescendant": `${uid}-idle`,
    },
    rulerRow,
    lanesBox,
    idle,
  );
  const root = el("div", { class: "sc-stage" }, text, score);

  let shown = 0;
  let frameK = 0;
  let pointed: Ref | null = null;
  let held: Ref | null = null;
  let heldBy: "keys" | "press" | null = null;
  /** Whether the last press of a finger or a pen in the score began on a lane's label. */
  let pressOnLabel = false;
  let litLane: number | null = null;
  let tell: (r: Ref | null, line: string) => void = () => {};
  let chooseTell: (lane: number) => void = () => {};
  let drawing: Move | null = null;

  // The text's marks: the item pointed at in its lane's hue, and what it names, fainter.
  const marked = new Set<string>();
  const markText = (main: { kind: string; start: number; end: number } | null, named: { start: number; end: number }[]): void => {
    const reg = registry();
    const H = HighlightOf();
    if (!reg || !H) return;
    for (const name of marked) reg.delete(name);
    marked.clear();
    if (!main) return;
    const ranges = named.map((n) => rangeOf(n.start, n.end)).filter((r): r is Range => r !== null);
    if (ranges.length) {
      reg.set("sc-named", new H(...ranges));
      marked.add("sc-named");
    }
    const r = rangeOf(main.start, main.end);
    if (r) {
      reg.set(`sc-main-${main.kind}`, new H(r));
      marked.add(`sc-main-${main.kind}`);
    }
  };

  /** The cursor at byte `b`: the hairline, its number on the ruler and the caret in the text. */
  const cursorAt = (b: number | null): void => {
    hair.hidden = cursorNum.hidden = caret.hidden = b === null;
    if (b === null) return;
    hair.style.left = pct(b, len);
    cursorNum.style.left = pct(b, len);
    cursorNum.textContent = String(b);
    const r = rangeOf(b, Math.min(len, b + 1)) ?? (b >= len ? rangeOf(Math.max(0, len - 1), len) : null);
    const rect = r?.getClientRects()[0];
    if (!rect) return void (caret.hidden = true);
    const box = text.getBoundingClientRect();
    caret.style.left = `${(b >= len ? rect.right : rect.left) - box.left}px`;
    caret.style.top = `${rect.top - box.top}px`;
    caret.style.height = `${rect.height}px`;
  };

  /**
   * Where a part of lane `k` stands, in pixels from the top of the lanes
   * box: the row's own place plus the part's inset in it. A row is always
   * the offset parent of its parts (`.sc-lane` is positioned), and an
   * offset ignores a transform, so a row that slides in is measured where
   * it comes to rest.
   */
  const topIn = (k: number, part: HTMLElement): number => rowEls[k].offsetTop + part.offsetTop;

  /** The middle of a mark, in pixels from the top of the lanes box, and its sub-row's middle. */
  const middleOf = (r: Ref): number => {
    const lane = s.lanes[r.lane];
    const it = lane.items[r.i];
    const rh = ROW[lane.kind];
    return topIn(r.lane, trackEls[r.lane]) + it.row * rh + rh / 2;
  };

  /** One upright line from the pointed mark to each lit item, at the middle of the bytes they share. */
  const drawLinks = (r: Ref | null, chain: Ref[]): void => {
    links.replaceChildren();
    if (!r) return;
    const from = s.lanes[r.lane].items[r.i];
    const y0 = middleOf(r) - over.offsetTop;
    for (const c of chain) {
      const to = s.lanes[c.lane].items[c.i];
      const [a, z] = [Math.max(from.start, to.start), Math.min(from.end, to.end)];
      const x = a < z ? (a + z) / 2 : (to.start + to.end) / 2;
      const y1 = middleOf(c) - over.offsetTop;
      const [top, bottom] = [Math.min(y0, y1), Math.max(y0, y1)];
      links.append(el("span", { class: `sc-link sc-k-${s.lanes[c.lane].kind}`, style: `left:${pct(x, len)};top:${top}px;height:${bottom - top}px` }), el("span", { class: `sc-end-dot sc-k-${s.lanes[c.lane].kind}`, style: `left:${pct(x, len)};top:${y1}px` }));
    }
  };

  const read = (r: Ref | null, b: number | null): void => {
    for (const m of score.querySelectorAll(".sc-mark.lit, .sc-mark.named")) m.classList.remove("lit", "named");
    score.classList.toggle("pointing", r !== null);
    const chain = r ? chainOf(s, r) : [];
    if (r) {
      markEls[r.lane][r.i]?.classList.add("lit");
      for (const c of chain) markEls[c.lane][c.i]?.classList.add("named");
      const it = s.lanes[r.lane].items[r.i];
      markText({ kind: s.lanes[r.lane].kind, start: it.start, end: it.end }, chain.map((c) => s.lanes[c.lane].items[c.i]));
      cursorAt(s.lanes[r.lane].kind === "boundaries" ? it.end : it.start);
    } else {
      markText(null, []);
      cursorAt(b);
    }
    drawLinks(r, chain);
    const line = r ? itemReads(s, r) : b !== null ? columnReads(s, b, shown) : IDLE;
    tell(r, line);
  };

  const point = (r: Ref | null): void => {
    pointed = r;
    read(r, null);
  };

  // The keys: the cursor walks the marks of the lanes shown. A tap holds a mark the same way.
  const hold = (r: Ref | null, by: "keys" | "press" = "keys"): void => {
    held = r;
    heldBy = r ? by : null;
    score.setAttribute("aria-activedescendant", r ? `${uid}-${r.lane}-${r.i}` : `${uid}-idle`);
    point(r);
    if (r) markEls[r.lane][r.i]?.scrollIntoView?.({ block: "nearest", inline: "nearest" });
  };
  const firstRef = (): Ref | null => {
    for (let k = 0; k < shown; k++) if (s.lanes[k].items.length) return { lane: k, i: 0 };
    return null;
  };
  score.addEventListener("keydown", (e) => {
    if (e.target !== score) return;
    const keys = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End"];
    if (e.key === "Escape") {
      if (!held && !pointed) return;
      e.preventDefault();
      hold(null);
      return;
    }
    if (!keys.includes(e.key)) return;
    e.preventDefault();
    const at = held && held.lane < shown ? held : null;
    if (!at) return void hold(firstRef());
    const it = s.lanes[at.lane].items[at.i];
    if (e.key === "ArrowLeft") hold(stepInLane(s, at, "prev"));
    else if (e.key === "ArrowRight") hold(stepInLane(s, at, "next"));
    else if (e.key === "Home") hold(stepInLane(s, at, "first"));
    else if (e.key === "End") hold(stepInLane(s, at, "last"));
    // The cursor stands at a mark's first byte, and at a boundary's last: the end of its sentence.
    else hold(stepLane(s, at, e.key === "ArrowUp" ? -1 : 1, s.lanes[at.lane].kind === "boundaries" ? Math.max(0, it.end - 1) : it.start, shown));
  });
  // Leaving the score lets go of what the keys held; what a press held stays until the next press.
  score.addEventListener("blur", () => {
    if (held && heldBy === "keys") hold(null);
  });

  // The pointer: the cursor follows it over the tracks, and a mark under it is read.
  const at = (e: PointerEvent): { r: Ref | null; b: number } | null => {
    const track = (e.target as Element | null)?.closest?.(".sc-track") as HTMLElement | null;
    const box = (track ?? over).getBoundingClientRect();
    if (!box.width) return null;
    const b = Math.min(len - 1, Math.max(0, Math.floor(((e.clientX - box.left) / box.width) * len)));
    if (!track) return { r: null, b };
    const k = Number(track.dataset.lane);
    const lane = s.lanes[k];
    if (!lane || k >= shown) return { r: null, b };
    const row = Math.floor((e.clientY - box.top) / ROW[lane.kind]);
    let hit: Item | undefined;
    if (lane.kind === "boundaries") {
      // A tick is a point: the nearest within 6 pixels.
      const px = (x: number): number => (x / len) * box.width;
      hit = lane.items.filter((it) => Math.abs(px(it.end) - (e.clientX - box.left)) <= 6).sort((p, q) => Math.abs(px(p.end) - (e.clientX - box.left)) - Math.abs(px(q.end) - (e.clientX - box.left)))[0];
    } else {
      const inRow = { ...lane, items: lane.items.filter((it) => it.row === row) };
      hit = innermost(inRow, b) ?? innermost(lane, b);
    }
    return { r: hit ? { lane: k, i: hit.i } : null, b };
  };
  const onMove = (e: PointerEvent): void => {
    if (!shown || e.pointerType !== "mouse") return;
    const p = at(e);
    if (!p) return;
    if (p.r) {
      if (!pointed || pointed.lane !== p.r.lane || pointed.i !== p.r.i) point(p.r);
      cursorAt(p.b);
    } else {
      pointed = null;
      read(null, p.b);
    }
  };
  lanesBox.addEventListener("pointerdown", onMove);
  pointIn(
    lanesBox,
    onMove,
    () => {
      pointed = null;
      if (held) point(held);
      else read(null, null);
    },
    null,
  );
  // A finger is wider than a mark: a tap in a lane's row holds the nearest mark of that lane within
  // TOUCH_PX, until another mark is tapped, a tap lands away from every mark, or Escape.
  score.addEventListener("pointerdown", (e) => {
    if (e.pointerType === "mouse") return;
    // Where the finger is, not what the browser aimed the press at: it may aim a press near a label at the label.
    pressOnLabel = labelEls.some((l, k) => {
      const b = l.getBoundingClientRect();
      return !rowEls[k].hidden && e.clientX >= b.left && e.clientX <= b.right && e.clientY >= b.top && e.clientY <= b.bottom;
    });
  });
  onTap(score, (press) => {
    if (!pressOnLabel && shown) hold(pressed(press.clientX, press.clientY), "press");
  });
  /** The mark a press at (`x`, `y`) holds, or null for a press away from every mark. */
  const pressed = (x: number, y: number): Ref | null => {
    for (let k = 0; k < shown; k++) {
      const lane = s.lanes[k];
      const box = trackEls[k].getBoundingClientRect();
      if (!box.width || !lane.items.length || y < box.top - 3 || y > box.bottom + 3) continue;
      const rh = ROW[lane.kind];
      const row = Math.min(lane.rows - 1, Math.max(0, Math.floor((y - box.top) / rh)));
      const px = (b: number): number => box.left + (b / len) * box.width;
      // How far the press is from a mark: 0 inside it; a boundary is the point at its end.
      const far = (it: Item): number => (lane.kind === "boundaries" ? Math.abs(px(it.end) - x) : Math.max(0, px(it.start) - x, x - px(it.end)));
      const near = (items: Item[]): Item | undefined =>
        items.filter((it) => far(it) <= TOUCH_PX).sort((p, q) => far(p) - far(q) || p.end - p.start - (q.end - q.start))[0];
      const hit = near(lane.items.filter((it) => it.row === row)) ?? near(lane.items);
      return hit ? { lane: k, i: hit.i } : null;
    }
    return null;
  };

  /** The bent line in the label column from the lanes a new lane was made from to it, on a wide page. */
  const drawBend = (adding: number | null, sources: number[], fromText: boolean): void => {
    bend.replaceChildren();
    if (adding === null || (!sources.length && !fromText)) return;
    const mid = (k: number): number => topIn(k, labelEls[k]) + Math.min(labelEls[k].offsetHeight, 22) / 2;
    const ys = sources.map(mid);
    if (fromText) ys.unshift(rulerRow.offsetTop - lanesBox.offsetTop + rulerRow.offsetHeight / 2);
    const y1 = mid(adding);
    const top = Math.min(...ys);
    bend.append(el("span", { class: "sc-trunk", style: `top:${top}px;height:${y1 - top}px` }));
    for (const y of ys) bend.append(el("span", { class: "sc-stub", style: `top:${y}px` }));
    bend.append(el("span", { class: "sc-stub sc-into", style: `top:${y1}px` }));
  };

  // A lane that slides in is measured where it rests, and once more when it has come to rest, in case anything else moved.
  rowEls.forEach((row, j) =>
    row.addEventListener("transitionend", (e) => {
      const f = s.frames[frameK];
      if (e.target === row && f.adding === j) drawBend(f.adding, f.sources, f.fromText);
    }),
  );

  const show = (k: number, animate: boolean): void => {
    const f = s.frames[k];
    frameK = k;
    drawing?.stop();
    drawing = null;
    shown = f.lanes;
    // The ruler is there from the first frame; a first frame that moves draws it in from left to right.
    ruler.classList.remove("sc-drawing");
    if (k === 0 && animate) {
      void ruler.offsetWidth;
      ruler.classList.add("sc-drawing");
    }
    rowEls.forEach((row, j) => {
      row.hidden = j >= f.lanes;
      row.classList.toggle("source", f.sources.includes(j));
      row.classList.toggle("adding", j === f.adding);
      row.classList.remove("enter");
      inkEls[j].style.clipPath = "";
    });
    text.classList.toggle("source", f.fromText);
    if (f.adding !== null && animate) {
      const row = rowEls[f.adding];
      const ink = inkEls[f.adding];
      row.classList.add("enter");
      ink.style.clipPath = "inset(-6px 100% -6px -6px)";
      // The lane slides in on the next frame, then its marks are drawn from left to right.
      requestAnimationFrame(() => row.classList.remove("enter"));
      drawing = move(
        DRAW_MS,
        (t) => void (ink.style.clipPath = `inset(-6px ${100 - 100 * ease(t)}% -6px -6px)`),
        () => root.isConnected,
        () => void (ink.style.clipPath = ""),
      );
    }
    // A mark of a lane that went is let go.
    if (held && held.lane >= f.lanes) hold(null);
    else if (pointed && pointed.lane >= f.lanes) point(null);
    else read(pointed, null);
    drawBend(f.adding, f.sources, f.fromText);
  };

  // On a new width: the ruler's numbers that would meet the last one go, and the lines are drawn again.
  const relayout = (): void => {
    const w = ruler.clientWidth;
    for (const [n, t] of ticks.entries()) t.classList.toggle("crowded", w > 0 && ((len - n * TICK) / len) * w < 36);
    const f = s.frames[frameK];
    drawBend(f.adding, f.sources, f.fromText);
    read(pointed, null);
  };
  if (typeof ResizeObserver === "function") {
    const watcher = new ResizeObserver(() => (score.isConnected ? relayout() : watcher.disconnect()));
    watcher.observe(score);
  }

  return {
    root,
    text,
    show,
    point: (r) => {
      held = null;
      heldBy = null;
      score.setAttribute("aria-activedescendant", `${uid}-idle`);
      point(r && r.lane < shown ? r : null);
    },
    lightLane(k) {
      litLane = k;
      labelEls.forEach((l, j) => l.classList.toggle("lit", j === litLane));
      trackEls.forEach((t, j) => t.classList.toggle("lit", j === litLane));
    },
    onRead(f) {
      tell = f;
    },
    onChoose(f) {
      chooseTell = f;
    },
    chosen(lane) {
      buttons.forEach((b, j) => b.setAttribute("aria-pressed", String(j === lane)));
    },
  };
}

/** One mark of a lane: its place, and the shape its kind has. */
function markOf(lane: Lane, it: Item, rh: number, len: number): HTMLElement {
  const m = el("div", { class: `sc-mark sc-k-${lane.kind}` });
  m.style.setProperty("--row", String(it.row));
  m.style.setProperty("--rh", `${rh}px`);
  if (lane.kind === "boundaries") {
    // A point at the end of its sentence: a tick as tall as its share of the largest cost, or a ring for a cut that costs nothing.
    m.style.setProperty("--x", pct(it.end, len));
    m.style.setProperty("--h", String(it.height ?? 0));
    if (!(it.height && it.height > 0)) m.classList.add("ring");
    return m;
  }
  m.style.setProperty("--x", pct(it.start, len));
  m.style.setProperty("--w", pct(it.end - it.start, len));
  if (it.value.case === "structure" && it.value.value.kind === "heading") m.classList.add("heading");
  if (lane.kind === "embeddings") for (const shade of it.shades ?? []) m.append(el("i", { style: `--s:${Math.round(12 + 88 * shade)}%` }));
  return m;
}

/** A name as code that may break after a slash and before an angle bracket, and nowhere else. */
export function codeOf(name: string): HTMLElement {
  const code = el("code");
  for (const part of name.split(/(?<=\/)|(?=<)/)) code.append(part, el("wbr"));
  code.lastChild?.remove();
  return code;
}
