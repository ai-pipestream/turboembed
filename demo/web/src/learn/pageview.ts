// The picture of `run blocks`: a page of Markdown whose blocks come off
// it as cards, one level of the tree after another, while the page turns
// to the side (viz/pagelayers.ts). A character is drawn on the innermost
// block it is in. The reader can turn the page with a slider or by
// dragging it, and it goes flat again at the slider's left end.
//
// The cards are one stop of the Tab key: Left and Right go through them
// in the order of the text, Up goes to the block around one and Down into
// it. A block whose card is still on the page is not there yet, for the
// keys and for the mouse: the one around it is read in its place.

import { el } from "../dom.js";
import type { BlockFrame } from "../viz/blockstory.js";
import { childrenOf, namerOf, pathOf, type Page } from "../viz/blocktree.js";
import { CELL, LINE, MOST_TURN, SHEET, TURN, extentOf, fitOf, matrixAt, type Cell, type Layers, type Look } from "../viz/pagelayers.js";
import { smooth } from "../viz/scene.js";
import { n as px, s as svg } from "../viz/svg.js";
import { pointIn } from "./pointing.js";
import type { By } from "./rowwalk.js";
import { move, type Move } from "./tween.js";

export interface PageView {
  root: HTMLElement;
  /** The slider that turns the page, under its name. */
  turner: HTMLElement;
  /** Shows a frame; the move into it takes `ms`. */
  show(frame: BlockFrame, ms: number): void;
  /** Lights a block and every block it is in, or none. */
  light(block: number | null): void;
  /** Called with the block the reader points at or walks to, or null. */
  onPoint(tell: (block: number | null, by: By) => void): void;
}

/** The hue of a kind: what belongs together has one. */
const FAMILY: Record<string, string> = {
  section: "section",
  heading: "heading",
  paragraph: "text",
  list: "list",
  loose_list: "list",
  list_item: "list",
  table: "table",
  table_row: "table",
  table_cell: "table",
  quote: "quote",
  code: "code",
  html: "code",
};
export const familyOf = (kind: string): string => FAMILY[kind] ?? "other";

/** What the key says of each hue. */
const HUES: Record<string, string> = { section: "section", heading: "heading", text: "paragraph", list: "list, item", table: "table, row, cell", quote: "quote", code: "code, HTML", other: "other" };

/** The key to the hues of the kinds that `page` has. */
export function hueKey(page: Page): HTMLElement {
  const has = new Set(page.blocks.map((b) => familyOf(b.kind)));
  return el("p", { class: "pl-key" }, Object.keys(HUES).filter((f) => has.has(f)).map((f) => el("span", { class: `pl-kind pl-${f}`, text: HUES[f] })));
}

const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;

/** The letters that are written from right to left. */
const RIGHT_TO_LEFT = /[\p{Script=Arabic}\p{Script=Hebrew}\p{Script=Syriac}\p{Script=Thaana}\p{Script=Nko}]/u;

/** The characters of one block in one line, each in its cell. */
function words(cells: readonly Cell[], top: number, cls: string): SVGTextElement {
  const [y, text] = [px(top + LINE - 6), cells.map((c) => c.ch).join("")];
  if (RIGHT_TO_LEFT.test(text)) {
    // Letters that join and go the other way cannot have a place each: the browser sets the whole line, as wide as its cells are together.
    const [first, last] = [cells[0], cells[cells.length - 1]];
    const [left, right] = [first.col * CELL, (last.col + last.wide) * CELL];
    const back = RIGHT_TO_LEFT.test(first.ch);
    return svg("text", { class: cls, y, x: px(back ? right : left), direction: back ? "rtl" : "ltr", textLength: px(right - left), lengthAdjust: "spacingAndGlyphs" }, text);
  }
  // Browsers do not agree on how many places in a list of them a character
  // of several code units takes, so each such character is a run of its own.
  const runs: Cell[][] = [];
  for (const c of cells) {
    const run = runs[runs.length - 1];
    if (run && c.ch.length === 1 && run[0].ch.length === 1) run.push(c);
    else runs.push([c]);
  }
  return svg("text", { class: cls, y }, ...runs.map((run) => svg("tspan", { x: run.map((c) => px(c.col * CELL)).join(" ") }, run.map((c) => c.ch).join(""))));
}

/** The view of `page`, laid out as `layers`. `label` names it for a screen reader. */
export function pageView(page: Page, layers: Layers, label: string): PageView {
  const groups = Array.from({ length: layers.levels + 1 }, (_, level) => svg("g", { class: "pl-level", "data-level": level }));
  const blocks: SVGGElement[] = [];
  const sheet = svg("rect", { class: "pl-sheet", x: -SHEET, y: -SHEET, width: px(layers.width + 2 * SHEET), height: px(layers.height + 2 * SHEET), rx: 4 });
  groups[0].append(sheet);

  /** The text of block `i` (-1 for the page itself) that is in no block inside it, a line at a time. */
  const own = (i: number): SVGTextElement[] => {
    const rows = new Map<number, Cell[]>();
    for (const c of layers.cells) if (c.block === i) rows.set(c.row, [...(rows.get(c.row) ?? []), c]);
    const leaf = i < 0 || !childrenOf(page, i).length;
    return [...rows].flatMap(([row, cells]) => {
      const seen = cells.filter((c) => c.ch.trim());
      return seen.length ? [words(cells.slice(cells.indexOf(seen[0]), cells.indexOf(seen[seen.length - 1]) + 1), layers.tops[row], leaf ? "pl-words" : "pl-marks")] : [];
    });
  };
  groups[0].append(...own(-1));
  for (const card of layers.cards) {
    if (!card) continue;
    const b = page.blocks[card.i];
    const place = { x: px(card.left), y: px(card.top), width: px(card.right - card.left), height: px(card.bottom - card.top), rx: 3 };
    // The shade a card throws on what is behind it.
    const shade = svg("rect", { class: "pl-shade", ...place, transform: "translate(-3.5 3.5)" });
    blocks[b.i] = svg("g", { class: `pl-block pl-${familyOf(b.kind)}`, "data-block": b.i }, shade, svg("rect", { class: "pl-card", ...place }), ...own(b.i));
    groups[b.level].append(blocks[b.i]);
  }
  // For a screen reader the words are in the reading line and the table: here they come in the order of the cards.
  const all = svg("g", { "aria-hidden": "true" }, ...groups);
  const root = svg("svg", { class: "pl-view", tabindex: "0", role: "group", "aria-label": label }, all);
  const box = el("div", { class: "pl-box" }, root);

  let width = 0;
  const at = { turn: 0, level: 0 };
  let frame: BlockFrame = { level: 0, lit: null, says: [] };
  /** The turn the reader has given the page, which it keeps from then on, and whether that was during the move under way. */
  let ownTurn: number | null = null;
  let taken = false;
  let chosen: number | null = null;
  let moving: Move | null = null;
  let tell: (block: number | null, by: By) => void = () => {};
  let fit = fitOf(layers, 0);

  const turnOf = (f: BlockFrame): number => (f.level === 0 ? 0 : (ownTurn ?? TURN));
  const slider = el("input", { type: "range", min: "0", max: String(MOST_TURN), step: "1" });
  const turner = el("label", { class: "pl-turn" }, "Rotate the page ", slider);

  const draw = (): void => {
    if (!width) return;
    const look: Look = { turn: at.turn, apart: fit.apart };
    // The page is in the middle of the stage at every turn, with the cards that have come off it.
    const e = extentOf(layers, look, at.level);
    const left = (width - (e.right - e.left) * fit.scale) / 2 - e.left * fit.scale;
    all.setAttribute("transform", `translate(${px(left)} ${px(fit.top * fit.scale)}) scale(${fit.scale.toFixed(4)})`);
    groups.forEach((g, level) => {
      const off = Math.min(level, at.level);
      g.setAttribute("transform", `matrix(${matrixAt(look, off * fit.apart).map((v) => v.toFixed(5)).join(" ")})`);
      // The cards of a level come up as the level leaves the one under it.
      g.style.setProperty("--card", px(Math.min(1, Math.max(0, (at.level - level + 1) * 2.5))));
    });
    slider.value = String(Math.round(at.turn));
    slider.setAttribute("aria-valuetext", at.turn < 0.5 ? "seen from the front" : `rotated by ${Math.round(at.turn)} degrees`);
  };
  const size = (): void => {
    const w = Math.floor(box.clientWidth);
    if (!w || w === width) return;
    width = w;
    fit = fitOf(layers, w);
    root.setAttribute("width", String(w));
    root.setAttribute("height", String(Math.ceil(fit.height * fit.scale)));
    draw();
  };
  new ResizeObserver(size).observe(box);

  const mark = (): void => {
    const lit = chosen ?? frame.lit;
    const path = lit === null ? [] : pathOf(page, lit);
    const way = new Set(path.map((b) => b.i));
    // The headings and items that say what the block is part of stay as they are.
    const names = new Set(path.map((b) => namerOf(page, b)?.i));
    root.classList.toggle("lit", lit !== null);
    for (const [i, g] of blocks.entries()) {
      g?.classList.toggle("on", way.has(i));
      g?.classList.toggle("name", names.has(i));
      g?.classList.toggle("top", i === lit);
    }
  };

  /** The reader turns the page: it stays as they turn it, and cards that are on their way go on. */
  const turned = (to: number): void => {
    at.turn = ownTurn = Math.min(MOST_TURN, Math.max(0, to));
    taken = true;
    draw();
  };
  slider.addEventListener("input", () => turned(Number(slider.value)));

  // A drag to the side turns the page; the block under a pointer that only moves is read.
  let drag: { id: number; x: number; from: number } | null = null;
  root.addEventListener("pointerdown", (e) => {
    if (e.button === 0) drag = { id: e.pointerId, x: e.clientX, from: at.turn };
  });
  root.addEventListener("pointermove", (e) => {
    if (!drag || e.pointerId !== drag.id) return;
    // The button was let go outside the picture, before the picture held the pointer.
    if (!e.buttons) return void (drag = null);
    const by = e.clientX - drag.x;
    if (!root.hasPointerCapture(e.pointerId)) {
      if (Math.abs(by) < 6) return;
      root.setPointerCapture(e.pointerId);
    }
    turned(drag.from + (by / Math.max(200, width)) * MOST_TURN * 1.6);
  });
  for (const end of ["pointerup", "pointercancel"] as const) root.addEventListener(end, () => (drag = null));
  /** Whether the card of a block has come off the page. */
  const there = (i: number): boolean => Boolean(blocks[i]) && page.blocks[i].level <= Math.max(1, frame.level);
  /** The block `i`, or the closest one around it whose card has come off. */
  const seen = (i: number | null | undefined): number | null => {
    let at = i ?? undefined;
    while (at !== undefined && !there(at)) at = page.blocks[at].parent;
    return at ?? null;
  };
  const under = (e: Event): number | null => {
    const g = (e.target as Element | null)?.closest?.("[data-block]");
    return seen(g && Number(g.getAttribute("data-block")));
  };
  pointIn(root, (e) => tell(under(e), "over"), () => tell(null, "over"), (e) => tell(under(e), "tap"));

  // The keys walk the cards, and go on from the one last clicked or tapped.
  let walked: number | null = null;
  let clicked: number | null = null;
  root.addEventListener("click", (e) => (clicked = under(e)));
  const next = (from: number, by: number): number => {
    for (let i = from + by; i >= 0 && i < page.blocks.length; i += by) if (there(i)) return i;
    return from;
  };
  root.addEventListener("keydown", (e) => {
    // With one of these held a key is the browser's own.
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    const from = seen(clicked ?? walked ?? chosen ?? frame.lit);
    const first = next(-1, 1);
    const go: Record<string, () => number> = {
      ArrowRight: () => (from === null ? first : next(from, 1)),
      ArrowLeft: () => (from === null ? first : next(from, -1)),
      ArrowUp: () => (from === null ? first : (page.blocks[from].parent ?? from)),
      ArrowDown: () => (from === null ? first : (childrenOf(page, from).find((b) => there(b.i))?.i ?? from)),
      Home: () => first,
      End: () => next(page.blocks.length, -1),
    };
    if (e.key === "Escape" && walked !== null) {
      walked = clicked = null;
      return tell(null, "keys");
    }
    if (!(e.key in go) || first < 0) return;
    e.preventDefault();
    walked = go[e.key]();
    clicked = null;
    tell(walked, "keys");
  });
  root.addEventListener("blur", () => {
    clicked = null;
    if (walked === null) return;
    walked = null;
    tell(null, "keys");
  });

  return {
    root: box,
    turner,
    show(to, ms) {
      moving?.stop();
      const from = { ...at };
      taken = false;
      frame = to;
      const goal = { turn: turnOf(to), level: to.level };
      mark();
      moving = move(
        ms,
        (t) => {
          const s = smooth(t);
          if (!taken) at.turn = lerp(from.turn, goal.turn, s);
          at.level = lerp(from.level, goal.level, s);
          draw();
        },
        () => box.isConnected,
      );
    },
    light(block) {
      if (block === chosen) return;
      chosen = block;
      mark();
    },
    onPoint(f) {
      tell = f;
    },
  };
}
