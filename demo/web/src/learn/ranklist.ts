// A ranked list whose rows go to their new places from one frame of a
// story to the next: a place, the text with what is marked in it, a line
// under it, a bar of one or more stretches and the score. The rows are
// data (viz/rankrow.ts), and how they travel is learn/listmoves.ts.

import { el } from "../dom.js";
import type { RankFrame, RankRow } from "../viz/rankrow.js";
import { howOf, narrated } from "./narrated.js";
import { EASING, listMoves } from "./listmoves.js";
import { rowWalk, type By } from "./rowwalk.js";
import type { Sentence } from "../viz/sentence.js";

export interface RankList {
  root: HTMLElement;
  /** Puts `rows` in the list; the move there takes `ms`. */
  show(rows: readonly RankRow[], ms: number): void;
  /** Lights the row with this key, or none. */
  light(key: number | null): void;
  /** Called with the key of the row the reader points at or walks to, or null. */
  onPoint(tell: (key: number | null, by: By) => void): void;
}

const percent = (share: number): string => `${(100 * share).toFixed(2)}%`;

export function rankList(heads: readonly [string, string, string], label: string): RankList {
  const body = el("tbody", {});
  const head = el("tr", {}, heads.map((text, i) => el("th", { scope: "col", class: ["rk-place", "rk-text", "rk-score"][i], text })));
  const table = el("table", {}, el("thead", {}, head), body);
  const root = el("div", { class: "rk-list", tabindex: "0", role: "group", "aria-label": label }, table);
  let tell: (key: number | null, by: By) => void = () => {};
  let shown: { row: RankRow; tr: HTMLElement; bars: HTMLElement[] }[] = [];
  const put = listMoves(root, table, body);
  const walk = rowWalk(root, [], (i, by) => tell(i === null ? null : shown[i].row.key, by));

  const build = (row: RankRow): (typeof shown)[number] => {
    const bars = row.bar.map((b) => el("i", { style: `width: ${percent(b.share)}; background: var(--hue-${b.hue})` }));
    const words = row.words.map((w) => (w.mark ? el("mark", { text: w.text }) : w.text));
    const tr = el(
      "tr",
      { class: row.told ? "rk-told" : undefined },
      el("td", { class: "rk-place", text: row.place }),
      el("td", { class: "rk-text" }, el("span", { class: "rk-words" }, row.tag === undefined ? null : [el("b", { text: row.tag }), " "], words), el("span", { class: "rk-bar", "aria-hidden": "true" }, bars), el("span", { class: "rk-note", text: row.note || "\u00a0" })),
      el("td", { class: "rk-score", text: row.score }),
    );
    return { row, tr, bars };
  };

  return {
    root,
    show(rows, ms) {
      const widths = new Map(shown.map((s) => [s.row.key, s.bars.map((b) => b.style.width)]));
      shown = rows.map(build);
      put(shown.map(({ row, tr }) => ({ key: row.key, tr })), ms);
      walk.moved(shown.map((s) => s.tr));
      if (!(ms > 0)) return;
      for (const { row, bars } of shown) {
        const was = widths.get(row.key);
        if (was === undefined) continue;
        bars.forEach((bar, i) => {
          const width = was[i] ?? "0%";
          if (width !== bar.style.width) bar.animate([{ width }, { width: bar.style.width }], { duration: ms, easing: EASING });
        });
      }
    },
    light(key) {
      for (const { row, tr } of shown) tr.classList.toggle("lit", row.key === key);
    },
    onPoint(f) {
      tell = f;
    },
  };
}

/** What a told ranking is made of. */
export interface RankStory {
  frames: readonly RankFrame[];
  heads: readonly [string, string, string];
  /** What the list is, and what the clock plays, for a screen reader. */
  label: string;
  plays: string;
  idle: string;
  reads(key: number, frame: number): Sentence;
  /** A picture over the list that changes with the frames, or with what is read. */
  above?: { root: HTMLElement; show?(frame: number, ms: number): void; light?(key: number | null): void };
  /** Each row has its text and its note on one line, for a list of many short rows. */
  dense?: boolean;
  /** A line under the list, such as the key to the hues of its bars. */
  below?: HTMLElement;
  /** The table under the figure: its caption, its heads, and a row of cells for each key. */
  caption: string;
  columns: readonly string[];
  rows: readonly { key: number; cells: readonly string[] }[];
  /** The columns that are numbers begin here. */
  numbers?: number;
}

/** A box that never gets lower than it was at this width: a frame with fewer rows then leaves the clock under them where it is. */
function holdsHeight(inner: HTMLElement): HTMLElement {
  const root = el("div", { class: "rk-hold" }, inner);
  let [width, height] = [0, 0];
  new ResizeObserver(() => {
    const now = root.clientWidth;
    height = now === width ? Math.max(height, inner.offsetHeight) : inner.offsetHeight;
    width = now;
    root.style.minHeight = `${height}px`;
  }).observe(inner);
  return root;
}

/** How long a frame stays while the figure plays, and how long its move takes. */
const FRAME_MS = 4600;
const MOVE_MS = 1400;
let figures = 0;

/** The key to the hues of a list's bars. */
export const hueKey = (names: readonly string[], hues: readonly number[] = names.map((_, i) => i)): HTMLElement =>
  el("p", { class: "rk-key" }, names.map((name, i) => el("span", {}, el("i", { style: `background: var(--hue-${hues[i]})`, "aria-hidden": "true" }), name)));

/** The figure of a told ranking: the sentence, the list, the clock, the reading line, and the table with every number. */
export function rankFigure(story: RankStory): HTMLElement {
  const { frames, above } = story;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const id = `rk-${++figures}`;
  const list = rankList(story.heads, story.label);
  if (frames.every((f) => f.rows.every((r) => !r.note))) list.root.classList.add("rk-noteless");
  if (story.dense) list.root.classList.add("rk-dense");
  const from = story.numbers ?? 1;
  const rows = story.rows.map((r) => el("tr", {}, r.cells.map((text, i) => (i === 0 ? el("th", { scope: "row", text }) : el("td", { class: i >= from ? "num" : undefined, "data-head": story.columns[i], text })))));
  const table = el("table", { class: `turbo-matrix vt-table rk-table${story.rows.some((r) => r.cells.some((c) => c.length > 24)) ? " rk-cards" : ""}`, "aria-labelledby": id }, el("thead", {}, el("tr", {}, story.columns.map((text) => el("th", { scope: "col", text })))), el("tbody", {}, rows));
  const box = el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": story.caption }, table);
  const keys = [...new Set(frames.flatMap((f) => f.rows.map((r) => r.key)))];
  const told = narrated<number>(
    {
      frames,
      frameMs: FRAME_MS,
      moveMs: MOVE_MS,
      label: story.plays,
      idle: story.idle,
      readings: keys.flatMap((key) => frames.map((_, frame) => story.reads(key, frame))),
      reads: story.reads,
      show(frame, ms) {
        above?.show?.(frame, ms);
        list.show(frames[frame].rows, ms);
      },
      light(key) {
        list.light(key);
        above?.light?.(key);
        rows.forEach((tr, i) => tr.classList.toggle("lit", story.rows[i].key === key));
      },
    },
    reduced,
  );
  list.onPoint((key, by) => told.point(key, howOf(by)));
  rowWalk(box, rows, (i, by) => told.point(i === null ? null : story.rows[i].key, howOf(by)));
  return el(
    "div",
    { class: "rc-figure" },
    el("div", { class: "turbo-stage rk-stage" }, told.says, above?.root, holdsHeight(list.root), story.below, told.clock, told.line),
    el("div", { class: "vt-tables" }, el("p", { class: "vt-caption", id, text: story.caption }), box),
  );
}
