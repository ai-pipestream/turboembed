// The two panels of `run views`: the text as it was sent above the view
// the server read, both drawn from one list of pieces (viz/changes.ts),
// so a word or a change can be lit in both. Every change is a mark with
// faces: the text as sent plain, the same with its labels and tints,
// and, in the lower panel, what the view holds. A frame says which face
// each mark shows; the stylesheet moves between them (width, opacity,
// a short slide), at once under reduced motion. A ribbon in an SVG laid
// over both panels joins the focused word's two places, drawn from the
// elements' real boxes and drawn again when the layout changes.

import { spanDecoder } from "../viz/units.js";
import { el } from "../dom.js";
import { combining, labelled, labelOf, codePoint, nameOf } from "../viz/charnames.js";
import { pieces, type Kind } from "../viz/changes.js";
import { s as svg, n } from "../viz/svg.js";
import { faceOf, kindsOf, lowerTitle, walk, type Change, type Face, type Focus, type ViewFrame } from "../viz/viewstory.js";
import { pointIn } from "./pointing.js";
import type { ViewDoc } from "./viewdoc.js";

/** How a focus was set: by pointing (it lasts while the pointer stays) or by a click or a key (it stays). */
export type How = "hover" | "pick";

export interface ViewText {
  root: HTMLElement;
  /** Shows a frame's parts; `ms` 0 jumps there at once. */
  show(frame: ViewFrame, ms: number): void;
  /** Lights a word or a change in both panels and joins its two places, or lights nothing. */
  light(focus: Focus | null): void;
  /** Called with what the reader points at, clicks or moves to with the keys; null when the pointer leaves or Escape is pressed. */
  onPoint(tell: (focus: Focus | null, how: How) => void): void;
}

/** How long a stagger along the text may take in all, and the most one mark waits after the one before. */
const STAGGER_MS = 900;
const STEP_MS = 140;

const enc = new TextEncoder();

/** A text drawn with its labels: a character nobody can see as a small label, a combining mark on its dotted circle, a space inside a change as a faint dot. */
function labelledNodes(text: string, dots: boolean): Node[] {
  const out: Node[] = [];
  let run = "";
  const flush = (): void => {
    if (run) out.push(document.createTextNode(run));
    run = "";
  };
  for (const ch of text) {
    if (ch === "\n" && !dots) {
      run += " ";
    } else if (labelled(ch)) {
      flush();
      out.push(el("span", { class: "vt-label", title: `${nameOf(ch) ?? "character"} ${codePoint(ch)}`, text: labelOf(ch) }));
    } else if (combining(ch)) {
      flush();
      out.push(el("span", { class: "vt-comb", title: `${nameOf(ch) ?? "combining mark"} ${codePoint(ch)}`, text: `\u25cc${ch}` }));
    } else if (ch === " " && dots) {
      flush();
      out.push(el("span", { class: "vt-dot", text: " " }));
    } else run += ch;
  }
  flush();
  return out;
}

/**
 * Shows one face of a mark. The faces it does not show are hidden from
 * a screen reader and from a copy too, so a panel reads and copies as
 * the text it draws.
 */
function setFace(m: HTMLElement, face: Face): void {
  m.dataset.face = face;
  for (const f of m.children) {
    if (f.classList.contains(face)) f.removeAttribute("aria-hidden");
    else f.setAttribute("aria-hidden", "true");
  }
}

/** The two panels for one answer. `changes` are the document's changes with their kinds (viewstory's `changesOf`). */
export function viewText(doc: ViewDoc, changes: Change[]): ViewText {
  const [up, low] = [enc.encode(doc.source), enc.encode(doc.text)];
  const byAt = new Map(changes.map((c) => [c.at, c]));
  const cut = pieces(
    doc.marks,
    doc.words.map((w) => w.lower),
  );

  // The marks and the words of each panel, by index, for lighting and for the ribbon.
  type Side = "upper" | "lower";
  const marks: Record<Side, Map<number, HTMLElement>> = { upper: new Map(), lower: new Map() };
  const words: Record<Side, Map<number, HTMLElement>> = { upper: new Map(), lower: new Map() };
  const markList: Record<Side, { el: HTMLElement; c: Change; k: number }[]> = { upper: [], lower: [] };

  const mark = (c: Change, side: Side): HTMLElement => {
    const faces = [el("span", { class: "vt-face plain" }, c.sent.replace(/\n/g, " ")), el("span", { class: "vt-face shown" }, labelledNodes(c.sent, true))];
    if (side === "lower") faces.push(el("span", { class: "vt-face view" }, labelledNodes(c.view, false)));
    const m = el("span", { class: `vt-mark vt-k-${c.kind}${c.view === "" ? " deleted" : ""}`, "data-mark": String(c.at) }, faces);
    setFace(m, side === "upper" ? "plain" : "shown");
    marks[side].set(c.at, m);
    markList[side].push({ el: m, c, k: markList[side].length });
    return m;
  };

  const panelText = (side: Side): HTMLElement => {
    const body = el("div", { class: "vt-text", tabindex: "0", role: "group" });
    let word: HTMLElement | null = null;
    let wordAt: number | null = null;
    for (const p of cut) {
      let node: Node;
      if (p.mark !== null) {
        const c = byAt.get(p.mark);
        if (!c) throw new Error(`change ${p.mark} has no kind`);
        node = mark(c, side);
      } else {
        node = document.createTextNode(spanDecoder.decode((side === "upper" ? up : low).subarray(side === "upper" ? p.upper.start : p.lower.start, side === "upper" ? p.upper.end : p.lower.end)));
      }
      if (p.word === null) {
        word = null;
        wordAt = null;
        body.append(node);
        continue;
      }
      if (p.word !== wordAt || !word) {
        wordAt = p.word;
        word = el("span", { class: "vt-word", "data-word": String(p.word), style: `--wi: ${p.word}` });
        words[side].set(p.word, word);
        body.append(word);
      }
      word.append(node);
    }
    return body;
  };

  const bytes = (text: string): string => {
    const k = enc.encode(text).length;
    return `${k} ${k === 1 ? "byte" : "bytes"}`;
  };
  const head = (title: string, text: string): HTMLElement => el("div", { class: "vt-head" }, el("span", { class: "vt-title", text: title }), el("span", { class: "vt-bytes", text: bytes(text) }));
  // The lower title changes with the frame; it keeps the room of its longest, so the panel keeps its height.
  const lowerName = el("span", { class: "vt-name" });
  const lowerBytes = el("span", { class: "vt-bytes", text: bytes(doc.text) });
  const lowerHead = el("div", { class: "vt-head" }, el("span", { class: "vt-title vt-titles" }, lowerName, el("span", { class: "vt-room", "aria-hidden": "true", text: "The view the server read" })), lowerBytes);
  const kinds = kindsOf(changes);

  const upperText = panelText("upper");
  const lowerText = panelText("lower");
  upperText.setAttribute("aria-label", "The text you sent. The left and right arrow keys move over its words.");
  lowerText.setAttribute("aria-label", "The view the server read. The left and right arrow keys move over its words.");
  const upper = el("section", { class: "vt-panel vt-upper" }, head("The text you sent", doc.source), upperText);
  const lower = el("section", { class: "vt-panel vt-lower" }, lowerHead, lowerText);
  const figures = ++count;
  const ribbon = svg("svg", { class: "vt-ribbon", "aria-hidden": "true" });
  const root = el("div", { class: "vt-pair still" }, upper, lower);
  root.append(ribbon);

  // Each face is as wide as what it holds, measured, so a face can grow from nothing and shrink to it.
  const measure = (): void => {
    if (!root.isConnected) return;
    const faces = [...root.querySelectorAll<HTMLElement>(".vt-face")];
    const wasStill = root.classList.contains("still");
    root.classList.add("vt-measure", "still");
    const widths = faces.map((f) => f.getBoundingClientRect().width);
    root.classList.remove("vt-measure");
    faces.forEach((f, k) => f.style.setProperty("--w", `${Math.ceil(widths[k] * 100) / 100}px`));
    // Both panels keep the height of the text with its labels, the tallest it is, so nothing under them moves as the marks change.
    upperText.style.minHeight = "";
    lowerText.style.minHeight = "";
    const faceNow = markList.upper.map((m) => m.el.dataset.face as Face);
    const lowerNow = markList.lower.map((m) => m.el.dataset.face as Face);
    for (const m of [...markList.upper, ...markList.lower]) m.el.dataset.face = "shown";
    // A word longer than its line, at its widest (with its labels), may break inside it; every other word stays whole on its line.
    for (const body of [upperText, lowerText]) {
      for (const w of body.querySelectorAll<HTMLElement>(".vt-word")) w.classList.remove("vt-long");
      const room = body.clientWidth;
      for (const w of body.querySelectorAll<HTMLElement>(".vt-word")) if (room > 0 && w.getBoundingClientRect().width > room) w.classList.add("vt-long");
    }
    // A long text scrolls inside its panel: the panel is no taller than its largest height.
    const most = parseFloat(getComputedStyle(upperText).maxHeight);
    const tallest = Math.min(upperText.scrollHeight, Number.isFinite(most) ? most : Infinity);
    markList.upper.forEach((m, k) => (m.el.dataset.face = faceNow[k]));
    markList.lower.forEach((m, k) => (m.el.dataset.face = lowerNow[k]));
    upperText.style.minHeight = `${Math.ceil(tallest)}px`;
    lowerText.style.minHeight = `${Math.ceil(tallest)}px`;
    // Settle the restored faces before the moves come back, so none of this plays as a move.
    void root.offsetWidth;
    if (!wasStill) root.classList.remove("still");
  };

  // The state the drawing follows.
  let frame: ViewFrame | null = null;
  let lit: Focus | null = null;
  let tell: (focus: Focus | null, how: How) => void = () => {};

  const elementOf = (side: Side, f: Focus): HTMLElement | undefined => ("word" in f ? words[side].get(f.word) : marks[side].get(f.mark));
  const box = (e: HTMLElement): DOMRect => {
    const rects = e.getClientRects();
    return rects.length ? rects[0] : e.getBoundingClientRect();
  };

  // The ribbon keeps its shapes and moves them, so it can follow the faces a frame at a time.
  const gradId = `vt-grad-${figures}`;
  const stops = ["end", "middle", "end"].map((c, k) => svg("stop", { offset: String(k / 2), class: c }));
  const grad = svg("linearGradient", { id: gradId, gradientUnits: "userSpaceOnUse", x1: 0, x2: 0, y1: 0, y2: 1 }, ...stops);
  const band = svg("path", { class: "band", fill: `url(#${gradId})` });
  const edge = svg("path", { class: "edge" });
  const joined = svg("g", { class: "joined" }, band, edge);
  ribbon.append(svg("defs", {}, grad), joined);
  const drawRibbon = (): void => {
    const a = lit && frame?.lower && root.isConnected ? elementOf("upper", lit) : undefined;
    const b = a && lit ? elementOf("lower", lit) : undefined;
    const r = root.getBoundingClientRect();
    const ra = a ? box(a) : null;
    const rb = b ? box(b) : null;
    const inSight = (e: DOMRect | null, body: HTMLElement): boolean => {
      if (!e) return false;
      const v = body.getBoundingClientRect();
      return e.bottom > v.top && e.top < v.bottom;
    };
    if (!ra || !rb || !(rb.top - ra.bottom > 0) || !inSight(ra, upperText) || !inSight(rb, lowerText)) {
      joined.classList.remove("on");
      return;
    }
    const [ax0, ax1, ay] = [ra.left - r.left, ra.right - r.left, ra.bottom - r.top];
    let [bx0, bx1] = [rb.left - r.left, rb.right - r.left];
    const by = rb.top - r.top;
    if (bx1 - bx0 < 3) [bx0, bx1] = [(bx0 + bx1) / 2 - 1.5, (bx0 + bx1) / 2 + 1.5];
    const mid = (ay + by) / 2;
    grad.setAttribute("y1", n(ay));
    grad.setAttribute("y2", n(by));
    band.setAttribute("d", `M${n(ax0)} ${n(ay)}L${n(ax1)} ${n(ay)}C${n(ax1)} ${n(mid)} ${n(bx1)} ${n(mid)} ${n(bx1)} ${n(by)}L${n(bx0)} ${n(by)}C${n(bx0)} ${n(mid)} ${n(ax0)} ${n(mid)} ${n(ax0)} ${n(ay)}Z`);
    edge.setAttribute("d", `M${n(ax1)} ${n(ay)}C${n(ax1)} ${n(mid)} ${n(bx1)} ${n(mid)} ${n(bx1)} ${n(by)}M${n(bx0)} ${n(by)}C${n(bx0)} ${n(mid)} ${n(ax0)} ${n(mid)} ${n(ax0)} ${n(ay)}`);
    joined.classList.add("on");
  };

  // While the faces move, the ribbon follows them, a frame at a time.
  let follow = 0;
  let until = 0;
  const track = (ms: number): void => {
    until = Math.max(until, performance.now() + ms);
    if (follow) return;
    const tick = (): void => {
      drawRibbon();
      follow = performance.now() < until && root.isConnected ? requestAnimationFrame(tick) : 0;
    };
    follow = requestAnimationFrame(tick);
  };


  const setDelays = (list: { el: HTMLElement }[], ms: number): void => {
    const step = list.length > 1 ? Math.min(STEP_MS, STAGGER_MS / (list.length - 1)) : 0;
    list.forEach((m, k) => m.el.style.setProperty("--delay", `${Math.round(ms > 0 ? k * step : 0)}ms`));
  };

  const show = (next: ViewFrame, ms: number): void => {
    const before = frame;
    frame = next;
    const still = !(ms > 0);
    root.classList.toggle("still", still);
    // A forward move staggers along the text; any other move goes at once, together.
    const labelling = !!next.labels && !before?.labels;
    setDelays(markList.upper, labelling && !still ? ms : 0);
    upper.classList.toggle("labels", next.labels);
    for (const m of markList.upper) setFace(m.el, faceOf("upper", m.c.kind, next));
    lower.classList.toggle("on", next.lower);
    lower.classList.toggle("words", next.words);
    const title = lowerTitle(next, kinds);
    lowerName.textContent = title.title;
    lowerBytes.classList.toggle("vt-none", !title.count);
    lowerBytes.setAttribute("aria-hidden", title.count ? "false" : "true");
    lowerText.setAttribute("aria-hidden", next.lower ? "false" : "true");
    lowerText.tabIndex = next.lower ? 0 : -1;
    const turning = next.turning;
    const wasTurned = new Set(before?.turned ?? []);
    const turningMarks = markList.lower.filter((m) => m.c.kind === turning && !wasTurned.has(turning));
    for (const m of markList.lower) m.el.style.setProperty("--delay", "0ms");
    setDelays(turningMarks, still ? 0 : ms);
    const turned = new Set<Kind>(next.turned);
    for (const m of markList.lower) {
      setFace(m.el, faceOf("lower", m.c.kind, next));
      m.el.classList.remove("glow");
    }
    if (!still && turningMarks.length) {
      void root.offsetWidth;
      for (const m of turningMarks) m.el.classList.add("glow");
    }
    if (still) {
      void root.offsetWidth;
      requestAnimationFrame(() => root.classList.remove("still"));
    }
    drawRibbon();
    track(still ? 0 : 2200);
  };

  const light = (f: Focus | null): void => {
    lit = f;
    for (const side of ["upper", "lower"] as Side[]) {
      for (const [k, w] of words[side]) w.classList.toggle("lit", !!f && "word" in f && f.word === k);
      for (const [k, m] of marks[side]) m.classList.toggle("lit", !!f && "mark" in f && f.mark === k);
    }
    drawRibbon();
  };

  // Pointing: a word, or a change that is in no word.
  const focusAt = (target: EventTarget | null): Focus | null => {
    const t = target instanceof Element ? target : null;
    const w = t?.closest<HTMLElement>(".vt-word");
    if (w) return { word: Number(w.dataset.word) };
    const m = t?.closest<HTMLElement>(".vt-mark");
    if (m) return { mark: Number(m.dataset.mark) };
    return null;
  };
  // The keys walk the words and the changes in no word, in text order.
  const steps = walk(doc);
  const same = (a: Focus | null, b: Focus | null): boolean => (a === null || b === null ? a === b : "word" in a ? "word" in b && a.word === b.word : "mark" in b && a.mark === b.mark);
  for (const [side, body] of [
    ["upper", upperText],
    ["lower", lowerText],
  ] as [Side, HTMLElement][]) {
    let hovered: Focus | null = null;
    const hover = (f: Focus | null): void => {
      if (same(f, hovered)) return;
      hovered = f;
      tell(f, "hover");
    };
    pointIn(body, (e) => (side === "lower" && !frame?.lower) || hover(focusAt(e.target)), () => hover(null), null);
    body.addEventListener("scroll", () => drawRibbon(), { passive: true });
    body.addEventListener("click", (e) => {
      if (side === "lower" && !frame?.lower) return;
      const f = focusAt(e.target);
      if (f) tell(f, "pick");
    });
    body.addEventListener("keydown", (e) => {
      const total = steps.length;
      if (e.key === "Escape") {
        e.preventDefault();
        tell(null, "pick");
        return;
      }
      if (!total) return;
      const now = steps.findIndex((f) => same(f, lit));
      const keys: Record<string, number> = { ArrowRight: now + 1, ArrowLeft: now < 0 ? 0 : now - 1, Home: 0, End: total - 1 };
      if (!(e.key in keys)) return;
      e.preventDefault();
      const next = steps[Math.min(total - 1, Math.max(0, keys[e.key]))];
      tell(next, "pick");
      elementOf(side, next)?.scrollIntoView?.({ block: "nearest", inline: "nearest" });
    });
  }

  // A new width can wrap the lines anew: measure again then. Any other change of size only moves the ribbon.
  let seenWidth = -1;
  new ResizeObserver(() => {
    const w = Math.round(root.clientWidth);
    if (w !== seenWidth) {
      seenWidth = w;
      measure();
    }
    drawRibbon();
  }).observe(root);
  void document.fonts?.ready.then(() => {
    measure();
    drawRibbon();
  });

  return {
    root,
    show,
    light,
    onPoint(f) {
      tell = f;
    },
  };
}

let count = 0;
