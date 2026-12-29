// What `run context` tells: the passages of a page ranked against a
// question, each embedded by itself, then the context that goes in front
// of each, and the ranking once they are embedded with it. Here are the
// frames, the reading line and the rows of the table;
// learn/contextlist.ts draws the list.

import { short } from "./blocktree.js";
import { ordinal } from "./calendarstory.js";
import { inContext, JOIN, type Passage, type Placed } from "./context.js";
import { grouped } from "./scorestory.js";
import { code, say, type Sentence } from "./sentence.js";

/** The passages of a page and what they scored. */
export interface ContextDoc {
  query: string;
  passages: Passage[];
  /** The place and cosine of each passage when it is embedded by itself, and with its context in front. */
  alone: Placed[];
  within: Placed[];
}

/** How many rows the list has. */
export const ROWS = 8;

/** When the passage to be seen is further down: how many of the first rows are shown over the gap, and how many rows around it under the gap. */
const HEAD = 3;
const NEAR = ROWS - HEAD - 1;

/** The story follows a passage that comes up at least this many places, to one of the first three. */
const CLIMB = 3;
const UPPER = 3;

/** One row of the list: a passage with its place, or the gap over one from further down. */
export type Row = { passage: number; place: number; cosine: number } | "gap";

export interface ContextFrame {
  says: Sentence;
  rows: Row[];
  /** Whether the passages show their context, and whether the scores are those with it. */
  context: boolean;
  scored: boolean;
}

/** The passage the story follows: of those in the upper places with their context, the one that has come up the most. -1 when none has come up far. */
export function climber(doc: ContextDoc): number {
  let [best, by] = [-1, CLIMB - 1];
  doc.passages.forEach((_, i) => {
    const up = doc.alone[i].place - doc.within[i].place;
    if (doc.within[i].place <= UPPER && up > by) [best, by] = [i, up];
  });
  return best;
}

/** The first rows of a ranking. When the passage `seen` is further down, the first few, a gap, and the rows around it. */
export function rowsOf(placed: readonly Placed[], seen: number): Row[] {
  const order = placed.map((_, i) => i).sort((a, b) => placed[a].place - placed[b].place);
  const row = (passage: number): Row => ({ passage, ...placed[passage] });
  const place = seen < 0 ? 1 : placed[seen].place;
  if (place <= ROWS) return order.slice(0, ROWS).map(row);
  // One row over it and the rest under it, as far as the ranking goes.
  const from = Math.min(place - 2, order.length - NEAR);
  return [...order.slice(0, HEAD).map(row), "gap", ...order.slice(from, from + NEAR).map(row)];
}

/** A cosine with three decimals; one that rounds to nothing has no minus sign. */
export const f3 = (v: number): string => v.toFixed(3).replace(/^-(0\.0+)$/, "$1");
const quoted = (text: string) => code(short(text, 44));
const first = (placed: readonly Placed[]): number => placed.findIndex((p) => p.place === 1);

/** The story of a run. */
export function contextStory(doc: ContextDoc): ContextFrame[] {
  const up = climber(doc);
  const [before, after] = [first(doc.alone), first(doc.within)];
  const total = grouped(doc.passages.length);
  const name = (i: number) => quoted(doc.passages[i].alone);
  const at = (place: number): string => (place === 1 ? "first" : ordinal(place));
  const rest = up >= 0 && up !== before ? say`, and ${name(up)} comes ${ordinal(doc.alone[up].place)} of ${total}, with a cosine of ${f3(doc.alone[up].cosine)}` : say``;
  const one = say`Each passage is embedded by itself. ${name(before)} comes first${rest}.`;
  // A page of plain paragraphs has nothing to put in front of them.
  if (doc.passages.every((p) => inContext(p) === p.alone)) return [{ says: say`${one} Nothing on this page goes in front of a passage, so there is only one ranking. Put a heading over the text and run both blocks again to see the second.`, rows: rowsOf(doc.alone, up), context: false, scored: true }];
  const two = say`Now every passage gets its context in front: the headings of its sections, the list items and quotes it is in, and for a row of a table the names of its columns.`;
  const [was, now] = [doc.alone[before], doc.within[before]];
  const three =
    up >= 0
      ? say`With its context in front, ${name(up)} comes ${at(doc.within[up].place)}, with a cosine of ${f3(doc.within[up].cosine)}.`
      : after === before
        ? say`With its context in front, ${name(after)} still comes first. Its cosine goes from ${f3(was.cosine)} to ${f3(now.cosine)}.`
        : say`With its context in front, ${name(after)} comes first, with a cosine of ${f3(doc.within[after].cosine)}. ${name(before)} is now ${ordinal(now.place)}.`;
  return [
    { says: one, rows: rowsOf(doc.alone, up), context: false, scored: true },
    { says: two, rows: rowsOf(doc.alone, up), context: true, scored: false },
    { says: three, rows: rowsOf(doc.within, up < 0 ? before : up), context: true, scored: true },
  ];
}

/** The most characters of a sent text that the reading line has; the table has it whole. */
const SENT = 220;

/** The text that is sent, and a full stop after it unless it ends with a mark of its own. */
function sentAs(text: string): Sentence {
  const some = short(text, SENT);
  return say`Sent to the model: ${code(some)}${/[.!?\u2026\u3002]$/.test(some) ? "" : "."}`;
}

/** What the reading line says of a passage: what is sent for it, and what that scored. With `scored` false the list still has the scores of the first ranking. */
export function passageReads(doc: ContextDoc, i: number, context: boolean, scored = true): Sentence {
  const [passage, alone, within, total] = [doc.passages[i], doc.alone[i], doc.within[i], grouped(doc.passages.length)];
  if (!context) return say`${sentAs(passage.alone)} Its cosine to the question is ${f3(alone.cosine)}, and it comes ${ordinal(alone.place)} of ${total}.`;
  if (!scored) return say`${sentAs(inContext(passage))} By itself it came ${ordinal(alone.place)} of ${total}, with a cosine of ${f3(alone.cosine)}.`;
  return say`${sentAs(inContext(passage))} Its cosine is ${f3(within.cosine)}, and it comes ${ordinal(within.place)} of ${total}. By itself it came ${ordinal(alone.place)}, with ${f3(alone.cosine)}.`;
}

/** The cells of each passage, in the order of the ranking in context: its text, its context, then its place and cosine by itself and in context. */
export function contextRows(doc: ContextDoc): { passage: number; cells: string[] }[] {
  return doc.passages
    .map((_, i) => i)
    .sort((a, b) => doc.within[a].place - doc.within[b].place)
    .map((i) => ({ passage: i, cells: [doc.passages[i].alone, doc.passages[i].around.join(JOIN), ...[doc.alone[i], doc.within[i]].flatMap((p) => [String(p.place), f3(p.cosine)])] }));
}

/** What the block says of a page that has nothing to search. */
export const NOTHING = "The page has no paragraph, no row of a table and no code, so there is nothing to search.";

/** The caption over the table. */
export const tableSays = (doc: ContextDoc): string => (doc.passages.length === 1 ? "The one passage of the page" : `The ${grouped(doc.passages.length)} passages, in the order of the ranking in context`);

/** The line over the figure. */
export const contextNote = (doc: ContextDoc, model: string, where: string): string =>
  `${grouped(doc.passages.length)} ${doc.passages.length === 1 ? "passage" : "passages"} from the graph, embedded by ${model}${where ? ` on ${where}` : ""}.`;
