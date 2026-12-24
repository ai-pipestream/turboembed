// The stage of `run roundtrip`: the graph that was sent as one strip of
// bytes cut into its parts, a lens of sixteen bytes under it joined to
// its place by a wedge, and the strip that came back with a cursor that
// compares the two. The frames are data (viz/tapestory.ts); this draws
// one, and moves to the next. The strip is one Tab stop whose arrow keys
// walk its parts; pointing at a part or its table row lights both, moves
// the lens and reads the part. A finger cannot point: its tap holds the
// part or the row, as the arrow keys do, until another is tapped, a tap
// lands elsewhere, or Escape.

import { el } from "../dom.js";
import { group } from "../viz/streamstory.js";
import { n, s as svg } from "../viz/svg.js";
import {
  changeWords,
  countLine,
  IDLE,
  lensAt,
  lensOnChange,
  lensOnPiece,
  lensOnSegment,
  pieceNear,
  pieceReads,
  segmentReads,
  verdict,
  type Comparison,
  type Lens,
  type Story,
  type Tape,
} from "../viz/tapestory.js";
import { ease } from "./sumstrip.js";
import { move, type Move } from "./tween.js";
import { onTap, pointAt } from "./pointing.js";

/** How long a strip takes to draw in from the left, and the cursor to run along both strips. */
export const SWEEP_MS = 1100;
export const COMPARE_MS = 1200;

/** The strip's measures, in CSS pixels. */
export const STRIP = {
  height: 56,
  /** The ruler at the top, and the row of leader labels between it and the strip. */
  ruler: 20,
  labels: 28,
  /** The wedge between the strip and the lens. */
  wedge: 30,
  /** How far a leader label may stand from the middle of its part. */
  far: 48,
  /** About how wide a character of a label is, near enough to set labels clear of each other. */
  char: 6.6,
};

/** What is pointed at: a piece of the strip, a row of the table (a segment), or nothing. */
export type Target = { piece: number } | { segment: number } | null;

export interface TapeStage {
  root: HTMLElement;
  /** Shows frame `k`; `animate` for the move from the frame before it. */
  show(k: number, animate: boolean): void;
  /** Lights a piece or a segment as pointing at it does, and reads it; null goes back to what the keys or a finger hold. */
  point(t: Target): void;
  /** Holds a piece or a segment until another is held or let go, as a tap does; null lets go. */
  hold(t: Target): void;
  /** Told the segment lit (null for none) and the reading line's words whenever they change. */
  onRead(tell: (segment: number | null, line: string) => void): void;
}

let figures = 0;

/** A drawn strip: where each byte is, each piece's element, and the cursor. */
interface Drawn {
  svg: SVGSVGElement;
  x(byte: number): number;
  pieces: SVGGElement[];
  ring: SVGRectElement;
  cursor: SVGLineElement;
  sweep: SVGRectElement;
  width: number;
}

/**
 * Draws `t` as a strip `width` wide into an SVG: every part to scale, a
 * layer cut into its header and its body (filled stronger and
 * hatched), short names inside the parts wide enough, and, with `marks`,
 * the leader labels and the ruler over it.
 */
function drawStrip(t: Tape, width: number, id: string, marks: boolean, label: string): Drawn {
  const top = marks ? STRIP.labels + STRIP.ruler : 0;
  const H = top + STRIP.height;
  const W = width;
  const x = (b: number): number => (t.total ? (b / t.total) * W : 0);
  const root = svg("svg", { class: "tp-strip-svg", viewBox: `0 0 ${n(W)} ${H}`, width: n(W), height: H });
  const defs = svg("defs");
  const hatch = svg("pattern", { id: `${id}-hatch`, width: 5, height: 5, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" });
  hatch.append(svg("line", { class: "tp-hatch-line", x1: 0, y1: 0, x2: 0, y2: 5 }));
  const clip = svg("clipPath", { id: `${id}-clip` });
  const sweep = svg("rect", { x: 0, y: 0, width: n(W), height: H });
  clip.append(sweep);
  defs.append(hatch, clip);
  root.append(defs);
  const body = svg("g", { "clip-path": `url(#${id}-clip)` });
  const pieces: SVGGElement[] = [];
  t.pieces.forEach((p, i) => {
    const seg = t.segments[p.segment];
    const g = svg("g", { class: `tp-piece tp-k-${seg.hue} tp-${p.part}`, id: `${id}-p${i}`, role: "img", "aria-label": pieceReads(t, p) });
    const [a, b] = [x(p.at), x(p.at + p.len)];
    g.append(svg("rect", { class: "base", x: n(a), y: top, width: n(Math.max(0, b - a)), height: STRIP.height }));
    if (p.part === "body") g.append(svg("rect", { class: "hatch", x: n(a), y: top, width: n(Math.max(0, b - a)), height: STRIP.height, fill: `url(#${id}-hatch)` }));
    body.append(g);
    pieces.push(g);
  });
  // The count of the layers: four bytes of the layers' part before the first record.
  if (t.layerCount.len) body.append(svg("rect", { class: "tp-count", x: n(x(t.layerCount.at)), y: top, width: n(x(t.layerCount.at + t.layerCount.len) - x(t.layerCount.at)), height: STRIP.height }));
  root.append(body);
  // Short names inside the parts wide enough; the others go on a leader over the ruler.
  const leaders: { k: number; text: string }[] = [];
  t.segments.forEach((sg, k) => {
    if (!sg.label) return;
    const w = x(sg.at + sg.len) - x(sg.at);
    if (w >= sg.label.length * STRIP.char + 8) {
      body.append(svg("text", { class: "tp-inside", x: n(x(sg.at) + w / 2), y: n(top + STRIP.height / 2 + 4), "text-anchor": "middle" }, sg.label));
    } else leaders.push({ k, text: sg.label });
  });
  if (marks) {
    // One row of labels, left to right, each as near its part as the one before it allows; a label with no room is left to the table.
    let end = -Infinity;
    for (const { k, text } of leaders) {
      const sg = t.segments[k];
      const mid = x(sg.at + sg.len / 2);
      const w = text.length * STRIP.char;
      const lx = Math.max(0, end + 8, mid - w / 2);
      // A label pushed far from its part would point at the wrong place: it is left to the table.
      if (lx + w > W || lx + w / 2 - mid > STRIP.far) continue;
      end = lx + w;
      root.append(svg("text", { class: "tp-leader-label", x: n(lx), y: STRIP.ruler + 11 }, text));
      root.append(svg("line", { class: "tp-leader", x1: n(Math.min(lx + w - 2, Math.max(lx + 2, mid))), y1: STRIP.ruler + 14, x2: n(mid), y2: top }));
    }
    // The ruler: 0, every 2,000 bytes, and the length at the right.
    const ry = STRIP.ruler - 3;
    root.append(svg("line", { class: "tp-ruler", x1: 0, x2: n(W), y1: ry, y2: ry }));
    const endLabel = group(t.total);
    const endW = endLabel.length * STRIP.char;
    let last = -Infinity;
    const ticks: number[] = [];
    for (let b = 0; b < t.total; b += 2000) ticks.push(b);
    ticks.push(t.total);
    for (const b of ticks) {
      const tx = x(b);
      root.append(svg("line", { class: "tp-tick", x1: n(tx), x2: n(tx), y1: ry - 4, y2: ry + 2 }));
      const text = group(b);
      const w = text.length * STRIP.char;
      const isEnd = b === t.total;
      const [l, r] = isEnd ? [W - w, W] : b === 0 ? [0, w] : [tx - w / 2, tx + w / 2];
      if (!isEnd && (l < last + 6 || r > W - endW - 6)) continue;
      last = r;
      root.append(svg("text", { class: "tp-ruler-label", x: n(isEnd ? W : b === 0 ? 0 : tx), y: ry - 6, "text-anchor": isEnd ? "end" : b === 0 ? "start" : "middle" }, text));
    }
  }
  const ring = svg("rect", { class: "tp-ring", x: 0, y: top + 1, width: 0, height: STRIP.height - 2 });
  const cursor = svg("line", { class: "tp-cursor", x1: 0, x2: 0, y1: top - 3, y2: top + STRIP.height + 3 });
  root.append(ring, cursor);
  root.setAttribute("aria-label", label);
  return { svg: root, x, pieces, ring, cursor, sweep, width: W };
}

/** The label under a bracket. A layer's name is longer than a few cells: it may break after a colon and before `<`, and its title has it whole where the page cuts it. */
function bracketLabel(label: string): HTMLElement {
  if (!label.startsWith("turbo:")) return el("span", { text: label });
  const name = el("span", { class: "tp-name", title: label });
  for (const part of label.split(/(?<=:)|(?=<)/)) name.append(part, el("wbr"));
  return name;
}

/** Draws lens `l` into `box`: the cells, the brackets under them, and over the changed cell what it was and is. */
function drawLens(box: HTMLElement, caption: HTMLElement, l: Lens, t: Tape, changed: { at: number; was: number; now: number } | null, room: boolean): void {
  const hueOf = (at: number): string => {
    const p = t.pieces.find((q) => at >= q.at && at < q.at + q.len);
    return p ? t.segments[p.segment].hue : "none";
  };
  const callout = room ? el("div", { class: "tp-callout-row" }) : null;
  if (callout && changed && changed.at >= l.from && changed.at < l.to) {
    const [was, now] = changeWords(changed.was, changed.now);
    const col = changed.at - l.from;
    const a = Math.max(0, Math.min(l.cells.length - 4, col - 1));
    callout.append(el("div", { class: "tp-callout", style: `grid-column: ${a + 1} / span 4` }, el("span", { text: was }), el("span", { text: now })));
  }
  const cells = l.cells.map((c) =>
    el(
      "div",
      { class: `tp-cell tp-k-${hueOf(c.at)}${changed && c.at === changed.at ? " changed" : ""}` },
      el("span", { class: "h", text: c.hex }),
      el("span", { class: "c", text: c.ch || "\u00a0" }),
    ),
  );
  const brackets = l.brackets.map((b) => el("div", { class: "tp-bracket", style: `grid-column: ${b.from + 1} / ${b.to + 1}` }, bracketLabel(b.label)));
  box.replaceChildren(callout ?? "", el("div", { class: "tp-cells" }, cells), el("div", { class: "tp-brackets" }, brackets));
  box.setAttribute("aria-label", `${l.caption} ${l.cells.map((c) => c.hex).join(" ")}`);
  caption.textContent = l.caption;
}

/** The tick the comparison ends on. */
function tick(): SVGSVGElement {
  const t = svg("svg", { class: "tp-tickmark", viewBox: "0 0 14 14", width: 14, height: 14, "aria-hidden": "true" });
  t.append(svg("path", { d: "M2 7.5L5.5 11L12 3.5" }));
  return t;
}

/** Draws the tape of story `s`; `reduced` takes the motion out. */
export function tapeStage(s: Story, reduced: boolean): TapeStage {
  const id = `tp${++figures}`;
  const t = s.tape;
  const change = s.outcome.change;
  const changed = change === null ? null : { at: change, was: s.saved[change], now: s.sent[change] };
  const sentHolder = el("div", {
    class: "tp-strip",
    tabindex: "0",
    role: "group",
    "aria-label": `The ${group(s.sent.length)} bytes that were sent, cut into their parts. Use the arrow keys to walk the parts.`,
    // A group that takes arrow keys names its item from the start, before any key: at rest, none.
    "aria-activedescendant": `${id}-rest`,
  });
  const rest = el("span", { id: `${id}-rest`, class: "tp-rest", role: "img", "aria-label": "No part of the strip chosen" });
  const wedgeHolder = el("div", { class: "tp-wedge", "aria-hidden": "true" });
  const lensBox = el("div", { class: "tp-lens", role: "img" });
  const lensCaption = el("p", { class: "tp-lens-caption" });
  const backHolder = el("div", { class: "tp-strip tp-strip-back" });
  const counter = el("span", { class: "tp-counter" });
  const verdictEl = el("span", { class: "tp-verdict" });
  const compareLine = el("p", { class: "tp-compare" }, counter, " ", verdictEl);
  const savedEl = el("p", { class: "tp-saved", text: s.savedLine });
  const refused = s.outcome.refused;
  const panel =
    refused === null
      ? null
      : el(
          "div",
          { class: "tp-refused" },
          el("p", { class: "tp-refused-head" }, "The server refused the graph: ", el("code", { text: "INVALID_ARGUMENT" })),
          el("p", { class: "tp-message", text: refused }),
        );
  const back = el("div", { class: "tp-back" }, panel ?? [backHolder, compareLine, s.savedLine ? savedEl : null]);
  const root = el("div", { class: "tp-stage" }, sentHolder, wedgeHolder, lensBox, lensCaption, back);

  let frame = 0;
  let target: Target = null;
  let walked: number | null = null;
  /** What a finger's press holds: a piece or a segment, until another press, a press elsewhere, or Escape. */
  let held: Target = null;
  let tell: (segment: number | null, line: string) => void = () => {};
  let sent: Drawn | null = null;
  let came: Drawn | null = null;
  let drawnWidth = 0;
  let moves: Move[] = [];
  /** A sweep asked for before the strip had a width: run once it is drawn. */
  let pendingSweep = false;

  const stopMoves = (): void => {
    moves.forEach((m) => m.stop());
    moves = [];
  };

  const frameLens = (): Lens => {
    const f = s.frames[frame];
    if (f.change && change !== null) return lensOnChange(s.sent, t, change);
    return lensAt(s.sent, t, f.lens);
  };

  const showLens = (): void => {
    const f = s.frames[frame];
    let l: Lens;
    if (target && "piece" in target) l = lensOnPiece(s.sent, t, t.pieces[target.piece]);
    else if (target && "segment" in target) l = lensOnSegment(s.sent, t, target.segment);
    else l = frameLens();
    drawLens(lensBox, lensCaption, l, t, f.change ? changed : null, change !== null);
    drawWedge(l);
  };

  const drawWedge = (l: Lens): void => {
    if (!sent) return;
    const W = sent.width;
    const rr = root.getBoundingClientRect();
    const lr = lensBox.getBoundingClientRect();
    const [la, lb] = [lr.left - rr.left, lr.right - rr.left];
    const [a, b] = [sent.x(l.from), Math.max(sent.x(l.from) + 1, sent.x(l.to))];
    const H = STRIP.wedge;
    const w = svg("svg", { viewBox: `0 0 ${n(W)} ${H}`, width: n(W), height: H });
    w.append(svg("path", { class: "tp-wedge-fill", d: `M${n(a)} 0L${n(b)} 0L${n(lb)} ${H}L${n(la)} ${H}Z` }));
    const f = s.frames[frame];
    if (f.change && change !== null) {
      const px = sent.x(change);
      const text = `byte ${change}`;
      const tw = text.length * STRIP.char;
      const tx = Math.max(0, Math.min(W - tw, px - tw / 2));
      w.append(svg("line", { class: "tp-pin", x1: n(px), x2: n(px), y1: 0, y2: 6 }), svg("text", { class: "tp-pin-label", x: n(tx), y: 17 }, text));
    }
    wedgeHolder.replaceChildren(w);
  };

  const showPin = (): void => {
    const f = s.frames[frame];
    for (const d of [sent]) {
      if (!d) continue;
      d.svg.querySelector(".tp-pin-strip")?.remove();
      if (f.change && change !== null) {
        const px = d.x(change);
        const top = STRIP.labels + STRIP.ruler;
        d.svg.append(svg("line", { class: "tp-pin tp-pin-strip", x1: n(px), x2: n(px), y1: top - 6, y2: top + STRIP.height }));
      }
    }
  };

  const showLit = (): void => {
    const f = s.frames[frame];
    const lit = new Set(f.lit);
    sent?.pieces.forEach((g, i) => g.classList.toggle("dim", lit.size > 0 && !lit.has(i)));
  };

  const showRing = (): void => {
    if (!sent) return;
    let range: [number, number] | null = null;
    if (target && "piece" in target) {
      const p = t.pieces[target.piece];
      range = [p.at, p.at + p.len];
    } else if (target && "segment" in target) {
      const sg = t.segments[target.segment];
      range = [sg.at, sg.at + sg.len];
    }
    sent.ring.classList.toggle("on", range !== null);
    if (range) {
      const [a, b] = [sent.x(range[0]), sent.x(range[1])];
      sent.ring.setAttribute("x", n(Math.max(1, a)));
      sent.ring.setAttribute("width", n(Math.max(2, Math.min(sent.width - 1, b) - Math.max(1, a))));
    }
  };

  const setCompare = (c: Comparison | null, share: number): void => {
    const W = sent?.width ?? 0;
    const end = c ? (c.differs === null ? c.total : c.differs) : 0;
    const at = end * share;
    for (const d of [sent, came]) {
      if (!d) continue;
      d.cursor.setAttribute("x1", n((at / Math.max(1, c?.total ?? 1)) * W));
      d.cursor.setAttribute("x2", n((at / Math.max(1, c?.total ?? 1)) * W));
    }
    if (!c) return;
    counter.textContent = countLine(c, Math.round(c.compared * share));
    const done = share >= 1;
    verdictEl.replaceChildren(...(done ? [c.differs === null ? tick() : "", verdict(c)] : []));
    verdictEl.classList.toggle("differs", done && c.differs !== null);
  };

  const paint = (animate: boolean): void => {
    const f = s.frames[frame];
    stopMoves();
    root.classList.toggle("tp-still", !animate);
    showLit();
    showPin();
    showLens();
    showRing();
    back.classList.toggle("on", f.back);
    const showCursor = f.compared && !!s.comparison;
    for (const d of [sent, came]) d?.cursor.classList.toggle("on", showCursor);
    compareLine.classList.toggle("on", f.compared);
    savedEl.classList.toggle("on", f.compared);
    if (f.compared && s.comparison) {
      const c = s.comparison;
      if (animate) moves.push(move(COMPARE_MS, (x) => setCompare(c, x), () => root.isConnected));
      else setCompare(c, 1);
    }
    // A strip draws in from the left when the figure moves to the frame that brings it.
    const sweepIn = (d: Drawn | null): void => {
      if (!d) return;
      const r = d.sweep;
      moves.push(move(SWEEP_MS, (x) => r.setAttribute("width", n(ease(x) * d.width)), () => root.isConnected));
    };
    for (const d of [sent, came]) d?.sweep.setAttribute("width", n(d.width));
    if (animate && f.id === "bytes") sweepIn(sent);
    if (animate && f.id === "back") sweepIn(came);
  };

  const readLine = (): string => {
    if (target && "piece" in target) return pieceReads(t, t.pieces[target.piece]);
    if (target && "segment" in target) return segmentReads(t, target.segment);
    return IDLE;
  };

  /** What shows when the mouse leaves: the part the keys walked to, else what a finger holds, else nothing. */
  const resting = (): Target => (walked !== null ? { piece: walked } : held);

  const point = (next: Target): void => {
    target = next;
    const seg = next === null ? null : "piece" in next ? t.pieces[next.piece].segment : next.segment;
    // The upper strip is drawn under the id `${id}-a`, and its pieces carry that.
    sentHolder.setAttribute("aria-activedescendant", next && "piece" in next ? `${id}-a-p${next.piece}` : `${id}-rest`);
    showRing();
    showLens();
    tell(seg, readLine());
  };

  const hold = (next: Target): void => {
    held = next;
    walked = null;
    point(next);
  };
  const release = (): void => {
    held = null;
    point(resting());
  };

  const layout = (): void => {
    const width = Math.floor(sentHolder.clientWidth);
    if (!width || Math.abs(width - drawnWidth) < 1) return;
    drawnWidth = width;
    sent = drawStrip(t, width, `${id}-a`, true, `The ${group(s.sent.length)} bytes that were sent.`);
    // A mouse over a part reads it; a tap is the strip's to read, as many parts are narrower than a finger.
    sent.pieces.forEach((g, i) => pointAt(g, () => point({ piece: i }), () => point(resting()), null));
    // The pieces are read through the group's active descendant, so the picture around them is no image of its own.
    sent.svg.setAttribute("role", "presentation");
    sentHolder.replaceChildren(rest, sent.svg);
    if (s.backTape && !refused) {
      came = drawStrip(s.backTape, width, `${id}-b`, false, `The ${group(s.outcome.back?.length ?? 0)} bytes that came back.`);
      came.svg.setAttribute("role", "img");
      backHolder.replaceChildren(came.svg);
    }
    paint(false);
    if (pendingSweep) {
      pendingSweep = false;
      paint(true);
    }
  };

  sentHolder.addEventListener("keydown", (e) => {
    const count = t.pieces.length;
    let next: number | null | undefined;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = walked === null ? 0 : Math.min(count - 1, walked + 1);
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = walked === null ? 0 : Math.max(0, walked - 1);
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = count - 1;
    else if (e.key === "Escape") next = walked === null && held === null ? undefined : null;
    if (next === undefined) return;
    e.preventDefault();
    walked = next;
    held = null;
    point(next === null ? null : { piece: next });
  });
  sentHolder.addEventListener("blur", () => {
    if (walked === null) return;
    walked = null;
    point(resting());
  });
  // A finger's tap on the strip takes the part under it, or the nearest within reach.
  onTap(sentHolder, (press) => {
    if (!sent) return;
    const i = pieceNear(t, sent.width, press.clientX - sent.svg.getBoundingClientRect().left);
    if (i === null) release();
    else hold({ piece: i });
  });
  // A tap or a click away from the strip lets go, as Escape does; one on a row of the table then holds that row.
  const away = (e: MouseEvent): void => {
    if (!root.isConnected && sent) return void document.removeEventListener("click", away, true);
    if (held !== null && !(e.target instanceof Node && sentHolder.contains(e.target))) release();
  };
  const escape = (e: KeyboardEvent): void => {
    if (!root.isConnected && sent) return void document.removeEventListener("keydown", escape);
    if (e.key === "Escape" && held !== null) release();
  };
  if (typeof document !== "undefined") {
    document.addEventListener("click", away, true);
    document.addEventListener("keydown", escape);
  }

  new ResizeObserver(layout).observe(sentHolder);

  return {
    root,
    show(k, animate) {
      frame = k;
      const moving = animate && !reduced;
      if (!sent) {
        pendingSweep = moving && s.frames[k].id === "bytes";
        return;
      }
      paint(moving);
    },
    point: (next) => point(next ?? resting()),
    hold,
    onRead(f) {
      tell = f;
    },
  };
}
