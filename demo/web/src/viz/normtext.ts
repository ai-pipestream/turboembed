// A text on its way through a chain of normalization steps, one
// character to a cell (`run normalize`). Each step makes a view from the
// one before it, and the answer lists the edits it made. From those this
// module follows every character through all the views: it stays, it
// becomes another, it goes, or it comes in. A picture can then move each
// character from its place in one view to its place in the next.
//
// `flow` lays the cells out in lines from their widths. Nothing here
// touches a page.

import { spanDecoder } from "./units.js";
import { combining, DOTTED, labelled, labelOf, white } from "./charnames.js";
import type { Edit, Span } from "./views.js";

/** One character in one view. */
export interface Cell {
  text: string;
  /** Its bytes in that view. */
  start: number;
  end: number;
  /** The edit it came from, by its index among the edits of the step that made the view; null where the step changed nothing. */
  edit: number | null;
}

/**
 * One character followed through the views: what stands in its place in
 * each of them, and null where nothing does. The rows of a text are in
 * the text's order in every view.
 */
export type Row = (Cell | null)[];

const enc = new TextEncoder();
/** What is drawn apart from the character it belongs to: an accent of its own, a voicing mark, the letters of a Korean syllable. */
const APART = /[\u0300-\u036f\u3099\u309a\u1100-\u11ff]/;

let segments: Intl.Segmenter | undefined;

/**
 * The characters of a text, one to a cell. What a reader takes for one
 * character is one cell, such as an emoji made of several code points,
 * except for a letter with an accent of its own: the two are the point
 * here, so each has a cell. A browser without `Intl.Segmenter` gets one
 * cell per code point.
 */
export function charsOf(text: string): string[] {
  if (typeof Intl === "undefined" || !Intl.Segmenter) return [...text];
  segments ??= new Intl.Segmenter(undefined, { granularity: "grapheme" });
  const out: string[] = [];
  for (const { segment } of segments.segment(text)) {
    if (APART.test(segment) || /[\r\n]/.test(segment)) out.push(...segment);
    else out.push(segment);
  }
  return out;
}

/** The cells of `text`, whose first byte is byte `at` of its view. */
function cellsOf(text: string, at: number, edit: number | null): Cell[] {
  return charsOf(text).map((ch) => {
    const start = at;
    at += enc.encode(ch).length;
    return { text: ch, start, end: at, edit };
  });
}

/** The rows with every cell of view `k` that a byte in `cuts` falls inside split there. */
function splitAt(rows: readonly Row[], k: number, cuts: readonly number[]): Row[] {
  const out: Row[] = [];
  for (const row of rows) {
    const cell = row[k];
    const inside = cell ? cuts.filter((x) => cell.start < x && x < cell.end) : [];
    if (!cell || !inside.length) {
      out.push(row);
      continue;
    }
    const bytes = enc.encode(cell.text);
    const ends = [...new Set(inside), cell.end].sort((a, b) => a - b);
    let from = cell.start;
    ends.forEach((to, n) => {
      const part: Cell = { text: spanDecoder.decode(bytes.subarray(from - cell.start, to - cell.start)), start: from, end: to, edit: cell.edit };
      out.push(n === 0 ? [...row.slice(0, k), part] : [...row.slice(0, k).map(() => null), part]);
      from = to;
    });
  }
  return out;
}

/** One view as the rows are made from it: its text, and the edits that made it from the view before. */
export interface Made {
  text: string;
  edits: readonly Edit[];
}

/**
 * Every character of a chain of views, followed from the text as sent,
 * `views[0]`, to the last view. The characters an edit replaces and the
 * ones it puts there are paired in order: the first becomes the first.
 * What is left over goes, or comes in beside them.
 */
export function rowsOf(views: readonly Made[]): Row[] {
  let rows: Row[] = cellsOf(views[0].text, 0, null).map((c) => [c]);
  for (let k = 1; k < views.length; k++) {
    const { text, edits } = views[k];
    const bytes = enc.encode(text);
    const before = splitAt(
      rows,
      k - 1,
      edits.flatMap((e) => [e.parent.start, e.parent.end]),
    );
    const out: Row[] = [];
    let i = 0;
    let shift = 0;
    /** Copies the rows up to byte `end` of the view before, which the step left as they were. */
    const copy = (end: number): void => {
      for (; i < before.length; i++) {
        const c = before[i][k - 1];
        if (c && c.start >= end) return;
        out.push([...before[i], c && { text: c.text, start: c.start + shift, end: c.end + shift, edit: null }]);
      }
    };
    edits.forEach((e, n) => {
      copy(e.parent.start);
      const now = cellsOf(spanDecoder.decode(bytes.subarray(e.child.start, e.child.end)), e.child.start, n);
      for (; i < before.length; i++) {
        const c = before[i][k - 1];
        if (c && c.start >= e.parent.end) break;
        out.push([...before[i], c ? (now.shift() ?? null) : null]);
      }
      for (const c of now) out.push([...new Array<null>(k).fill(null), c]);
      shift = e.child.end - e.parent.end;
    });
    copy(Infinity);
    rows = out;
    if (rows.map((r) => r[k]?.text ?? "").join("") !== text) throw new Error(`the edits of view ${k} do not make its text`);
  }
  return rows;
}

/** How a cell takes part in the lines: glued to its neighbours as a letter in a word, a space a line may end at, a character a line may end on either side of, a line break, or not there. */
export type Joint = "glue" | "space" | "free" | "line" | "none";

/** What stands in a cell of the picture. */
export interface Face {
  text: string;
  look: "plain" | "label" | "accent" | "dot" | "none";
  joint: Joint;
}

const NONE: Face = { text: "", look: "none", joint: "none" };

/** Japanese and Chinese, where a line may end after any character. */
const FREE = /^[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\u3000-\u303f\uff00-\uffef]/u;

/**
 * What each row shows of view `k`. With `labels` a character nobody can
 * see stands there as its label, an accent of its own on a dotted
 * circle, and a space beside a label or another space as a dot, so that
 * each can be counted. Without, the text is as a screen shows it: an
 * accent on its letter, and nothing for a character that draws nothing.
 */
export function facesOf(rows: readonly Row[], k: number, labels: boolean): Face[] {
  const out: Face[] = rows.map(() => NONE);
  let last = -1;
  // The space that turns into a dot if the character after it is a space or a label.
  let space = -1;
  rows.forEach((row, i) => {
    const c = row[k];
    if (!c) return;
    const ch = c.text;
    const wasSpace = space;
    space = -1;
    if (labels) {
      if ((white(ch) || labelled(ch)) && wasSpace >= 0) out[wasSpace] = { ...out[wasSpace], text: "\u00b7", look: "dot" };
      if (labelled(ch)) out[i] = { text: labelOf(ch), look: "label", joint: ch === "\n" ? "line" : "glue" };
      else if (combining(ch)) out[i] = { text: DOTTED + ch, look: "accent", joint: "glue" };
      else if (ch === " ") {
        const prev = last >= 0 ? (rows[last][k]?.text ?? "") : "";
        const beside = prev !== "" && (white(prev) || labelled(prev));
        out[i] = { text: beside ? "\u00b7" : " ", look: beside ? "dot" : "plain", joint: "space" };
        space = i;
      } else out[i] = { text: ch, look: "plain", joint: FREE.test(ch) ? "free" : "glue" };
      last = i;
      return;
    }
    if (ch === "\n") out[i] = { text: "", look: "none", joint: "line" };
    else if (combining(ch) && last >= 0) out[last] = { ...out[last], text: out[last].text + ch };
    else if (ch !== "\r" && (white(ch) || !labelled(ch))) {
      const blank = white(ch);
      out[i] = { text: blank ? " " : ch, look: "plain", joint: blank ? (ch === " " ? "space" : "glue") : FREE.test(ch) ? "free" : "glue" };
      last = i;
    }
  });
  return out;
}

/** A cell as the lines are made of it. */
export interface Box {
  width: number;
  joint: Joint;
}

/** What adding up measured widths may be off by, in pixels. */
const ROUND = 0.05;

/** Where a cell stands: how far along its line, and which line, from 0. */
export interface Place {
  x: number;
  line: number;
}

/**
 * The cells in lines no wider than `room`. A line ends at a space, a
 * line break or a character that allows it; a word wider than a line
 * breaks where the line is full. A cell that is not there stands where
 * it would come in, with no width.
 */
export function flow(boxes: readonly Box[], room: number): { places: Place[]; lines: number } {
  const places: Place[] = [];
  let [x, line] = [0, 0];
  const put = (b: Box): void => {
    // One space may stand over the edge, as on any page. A second one, and the label of a line break, go on in a new line.
    if (b.width > 0 && x > 0 && x + (b.joint === "space" ? 0 : b.width) > room + ROUND) [x, line] = [0, line + 1];
    places.push({ x, line });
    x += b.width;
    if (b.joint === "line") [x, line] = [0, line + 1];
  };
  let i = 0;
  while (i < boxes.length) {
    if (boxes[i].joint !== "glue") {
      put(boxes[i++]);
      continue;
    }
    let [to, width] = [i, 0];
    while (to < boxes.length && (boxes[to].joint === "glue" || boxes[to].joint === "none")) width += boxes[to++].width;
    if (x > 0 && x + width > room + ROUND) [x, line] = [0, line + 1];
    while (i < to) put(boxes[i++]);
  }
  return { places, lines: Math.max(1, line + (x > 0 ? 1 : 0)) };
}

/** A stretch of one line. */
export interface Strip {
  x: number;
  width: number;
  line: number;
}

/**
 * The strips that cover the cells of view `k` which overlap bytes
 * `[span.start, span.end)`, one a line. An empty span, where characters
 * were deleted, is one strip with no width.
 */
export function stripsOf(rows: readonly Row[], k: number, places: readonly Place[], widths: readonly number[], span: Span): Strip[] {
  const out: Strip[] = [];
  if (span.start === span.end) {
    let at = rows.findIndex((r) => r[k] !== null && (r[k] as Cell).start >= span.start);
    if (at < 0) at = rows.length - 1;
    const c = rows[at]?.[k];
    if (!places[at]) return [];
    return [{ x: places[at].x + (c && c.start < span.start ? widths[at] : 0), width: 0, line: places[at].line }];
  }
  rows.forEach((row, i) => {
    const c = row[k];
    if (!c || c.end <= span.start || c.start >= span.end || !(widths[i] > 0)) return;
    const last = out[out.length - 1];
    if (last && last.line === places[i].line) last.width = places[i].x + widths[i] - last.x;
    else out.push({ x: places[i].x, width: widths[i], line: places[i].line });
  });
  return out;
}
