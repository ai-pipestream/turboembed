// The frames of the `run solve` figure, with no page: how the table of
// lowest costs is filled, one start sentence a frame from the last
// sentence back, and then read from the front. Each frame names its
// start and how much of the table is filled; the sentence it says is
// built from the numbers of `solve` (viz/cuts.ts), so it is true for any
// text. Sentences are counted from 1 in everything a reader sees.

import type { Row, Solved, Try } from "./cuts.js";

/** One frame: which entry is worked out, how much of the table holds a number, and what it says. */
export interface SolveFrame {
  kind: "empty" | "start" | "walk" | "count";
  /** The start sentence whose entry this frame works out, from 0; -1 when there is none. */
  start: number;
  /** The table holds a number for every start from `filled` on; the sentence count when it is empty. */
  filled: number;
  says: string;
}

/** A large count as a reader reads it: thousands separated by commas. */
export function grouped(n: bigint): string {
  const digits = n.toString();
  let out = "";
  for (let i = 0; i < digits.length; i++) {
    if (i > 0 && (digits.length - i) % 3 === 0) out += ",";
    out += digits[i];
  }
  return out;
}

/** `a`, `a and b`, `a, b and c`. */
function both(items: string[]): string {
  if (items.length < 2) return items.join("");
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

/** `a`, `a or b`, `a, b or c`. */
function either(items: string[]): string {
  if (items.length < 2) return items.join("");
  return `${items.slice(0, -1).join(", ")} or ${items[items.length - 1]}`;
}

/** Where a chunk from one start can end, in words: `after sentence 9, 10 or 11`, with the end of the text named as such. */
export function endsOf(row: Row, n: number): string {
  const ends = row.tries.map((t) => t.end);
  const last = ends[ends.length - 1] === n;
  if (ends.length > 6) {
    const to = last ? "the end of the text" : `after sentence ${ends[ends.length - 1]}`;
    return `in ${ends.length} places, from after sentence ${ends[0]} to ${to}`;
  }
  const inside = (last ? ends.slice(0, -1) : ends).map(String);
  if (!last) return `after sentence ${either(inside)}`;
  if (!inside.length) return "at the end of the text";
  if (inside.length === 1) return `after sentence ${inside[0]} or at the end of the text`;
  return `after sentence ${either(inside)}, or at the end of the text`;
}

/** The three parts of a candidate's total: `400 for the boundary, 165 for the size and 660 for the rest, which is already in the table`. */
const parts = (t: Try): string => `${t.piece.closing} for the boundary, ${t.piece.size} for the size and ${t.rest} for the rest, which is already in the table`;

/** What a candidate does, at the start of a sentence: `Ending after 12`, or `Running to the end`. */
const ending = (t: Try, n: number): string => (t.end === n ? "running to the end" : `ending after ${t.end}`);
const capital = (s: string): string => s.charAt(0).toUpperCase() + s.slice(1);

/** The sentence of the frame that works out the entry of start `i`. */
export function startSays(s: Solved, i: number, n: number, max: number): string {
  const row = s.rows[i];
  const kept = row.tries[row.kept];
  const p = kept.piece;
  let out: string;
  if (row.tries.length > 1) {
    const why = kept.end === n ? `a size penalty of ${p.size}, and no boundary cost` : parts(kept);
    out = `A chunk that starts at sentence ${i + 1} can end ${endsOf(row, n)}. ${capital(ending(kept, n))} costs the least: ${why}.`;
    const tied = row.tries.filter((t, k) => k !== row.kept && t.total === kept.total);
    if (tied.length) out += ` ${capital(either(tied.map((t) => ending(t, n))))} costs the same, and the ${tied.length > 1 ? "earliest" : "earlier"} end is kept.`;
  } else {
    const alone = p.over
      ? `Sentence ${i + 1} is a chunk by itself. It has ${p.tokens} tokens, over the budget of ${max}, and a sentence is never split.`
      : kept.end === n
        ? `Only one chunk can start at the last sentence: sentence ${i + 1} by itself.`
        : `Sentence ${i + 1} can only be a chunk by itself: with sentence ${i + 2} it would not fit.`;
    out = `${alone} ${kept.end === n ? `Its size penalty is ${p.size}, and the text ends there` : `It costs ${parts(kept)}`}.`;
  }
  return `${out} The entry for sentence ${i + 1} is ${row.best}.`;
}

/** The sentence of the frame that reads the chunks off the table. */
export function walkSays(s: Solved, n: number): string {
  const head = "Now read the table from the front.";
  if (s.pieces.length === 1) return `${head} The best chunk from sentence 1 runs to the end of the text, so the text is not split, as on the server. ${s.total} is the lowest total cost there is.`;
  const steps = s.pieces.slice(0, 6).map((p, k) => {
    const to = p.end === n ? "at the end of the text" : `after ${p.end}`;
    return k === 0 ? `The best chunk from sentence ${p.start + 1} ends ${to}` : `from ${p.start + 1} ${to}`;
  });
  const list = s.pieces.length > 6 ? `${steps.join(", ")}, and so on to the end of the text` : `${steps.slice(0, -1).join(", ")}, and ${steps[steps.length - 1]}`;
  return `${head} ${list}. Those are the server's chunks, and ${s.total} is the lowest total cost there is.`;
}

/** The sentences longer than the budget, from 0: each is a chunk by itself however the text is split, and over the budget every time. */
export function overLong(s: Solved): number[] {
  return s.rows.flatMap((r, i) => (r.tries[0]?.piece.over ? [i] : []));
}

/** "within the budget", or, where sentences are longer than it, what is true of every way that was counted. */
export function withinWords(s: Solved): string {
  const over = overLong(s).map((i) => i + 1);
  if (!over.length) return "within the budget";
  const which = over.length === 1 ? `sentence ${over[0]}, which is over it by itself` : `sentences ${both(over.map(String))}, which are over it by themselves`;
  return `with no chunk over the budget except ${which}`;
}

/** The sentence of the last frame: how many candidates filled the table, and how many ways there are to split the text. */
export function countSays(s: Solved, n: number, plans: bigint): string {
  const filled = s.priced === 1 ? "One candidate chunk was enough to fill the table." : `${s.priced} candidate chunks were enough to fill the table.`;
  if (n === 1) return `${filled} A text of one sentence is always one chunk.`;
  const within = withinWords(s);
  if (plans === 1n) return `${filled} There is one way to split these ${n} sentences ${within}, and it costs ${s.total}.`;
  const ways = plans > 1_000_000_000_000n ? "more than a million million" : grouped(plans);
  return `${filled} There are ${ways} ways to split these ${n} sentences ${within}, and none of them costs less than ${s.total}.`;
}

export const EMPTY_SAYS = "The table has one entry for each sentence: the lowest cost of splitting the text from that sentence on. It is filled from the last sentence back.";

/** The frames for a solved text of `n` sentences with `plans` ways to split it, at a budget of `max` tokens: n + 3 of them. */
export function story(s: Solved, n: number, plans: bigint, max: number): SolveFrame[] {
  const frames: SolveFrame[] = [{ kind: "empty", start: -1, filled: n, says: EMPTY_SAYS }];
  if (!n) return frames;
  for (let i = n - 1; i >= 0; i--) frames.push({ kind: "start", start: i, filled: i, says: startSays(s, i, n, max) });
  frames.push({ kind: "walk", start: -1, filled: 0, says: walkSays(s, n) });
  frames.push({ kind: "count", start: -1, filled: 0, says: countSays(s, n, plans) });
  return frames;
}

/** A candidate's sum, as the figure and the reading write it: `400 + 165 + 660 = 1225`. */
export function sumOf(t: Try): string {
  return `${t.piece.closing} + ${t.piece.size} + ${t.rest} = ${t.total}`;
}

/** What pointing at candidate `t` of start `i` reads: "Sentences 9 to 11 as a chunk: 1000 for the boundary + 8 for the size + 1024 for the rest = 2032." */
export function trySays(i: number, t: Try, n: number, kept: boolean): string {
  const which = t.end === i + 1 ? `Sentence ${i + 1}` : `Sentences ${i + 1} to ${t.end}`;
  const over = t.piece.over ? `, over the budget at ${t.piece.tokens} tokens` : "";
  const to = t.end === n ? ", to the end of the text" : "";
  const sum = `${t.piece.closing} for the boundary + ${t.piece.size} for the size + ${t.rest} for the rest = ${t.total}`;
  return `${which} as a chunk${over}${to}: ${sum}.${kept ? ` This is the lowest total from sentence ${i + 1}.` : ""}`;
}

/** Where a kept chunk ends, in the table's words: `after 12`, or `the end`. */
export function endWord(t: Try, n: number): string {
  return t.end === n ? "the end" : `after ${t.end}`;
}

/** What the line under the figure reads for the cell of start `i`, once the table holds starts from `filled` on. */
export function cellSays(s: Solved, i: number, n: number, filled: number): string {
  if (i < filled) return `The entry for sentence ${i + 1} is not filled in yet.`;
  const row = s.rows[i];
  const kept = row.tries[row.kept];
  const count = `${row.tries.length} candidate ${row.tries.length === 1 ? "chunk" : "chunks"}`;
  const where = kept.end === n ? "runs to the end of the text" : `ends after sentence ${kept.end}`;
  return `From sentence ${i + 1}: ${count}. The best ${where}: ${sumOf(kept)}.`;
}

/** Whether `solve` gives the server's chunks: the same sentences in each, at the same cost. */
export function agrees(s: Solved, chunks: { start: number; end: number; cost: number }[]): boolean {
  return s.pieces.length === chunks.length && s.pieces.every((p, k) => p.start === chunks[k].start && p.end === chunks[k].end && p.cost === chunks[k].cost);
}
