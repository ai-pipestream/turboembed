// The frames of `run cuts`, and every sentence the figure reads out:
// a pure function from the text as the chunker saw it, the budget and
// two ways to split it (greedy chunking, and the lowest total cost) to
// six frames. Built from the data, so it is true for any text. Tested
// word for word by test/vizcutstory.test.ts.

import type { CutDoc, ServerChunk } from "../learn/cutdoc.js";
import { cutsOf, run, type Budget, type Piece, type Plan } from "./cuts.js";

/** One frame: which parts of the picture show, and the sentence that says what just happened. */
export interface CutFrame {
  /** The budget bar over the text. */
  bar: boolean;
  /** The posts: the cost of every boundary between two sentences. */
  posts: boolean;
  /** The row of greedy chunking, its chunks and the marks where it splits the text. */
  fill: boolean;
  /** The cost of each greedy chunk and the row's total. */
  costs: boolean;
  /** The row of optimal chunking, with its costs and total. */
  best: boolean;
  /** The row of the server's own chunks, where the page's calculation does not cover the text. */
  server: boolean;
  says: string;
}

/** "a", "a and b", "a, b and c". */
export function list(xs: (string | number)[]): string {
  const s = xs.map(String);
  if (s.length < 2) return s.join("");
  return `${s.slice(0, -1).join(", ")} and ${s[s.length - 1]}`;
}

/** "400, 1000 and 1000", or "400 each" where several are the same. */
function each(xs: number[]): string {
  return xs.length > 1 && xs.every((x) => x === xs[0]) ? `${xs[0]} each` : list(xs);
}

/** More splits or chunks than this are counted, not listed. */
export const MANY = 6;

/** Where a text is split: "after sentence 4", "after sentences 4, 8 and 12", or "in 15 places" for more than six. */
export function splitsAt(cuts: number[]): string {
  if (cuts.length > MANY) return `in ${cuts.length} places`;
  return `after ${cuts.length === 1 ? "sentence" : "sentences"} ${list(cuts)}`;
}

/** The tokens of the whole text. */
export function tokensOf(doc: CutDoc): number {
  const n = doc.units.cut.length;
  return n ? run(doc.units, 0, n) : 0;
}

/** Whether anything but two plain sentences meets at some boundary (a paragraph, a section, a heading), which changes how a plain boundary is worded. */
function hasBreaks(doc: CutDoc): boolean {
  for (let i = 0; i < doc.reasons.length - 1; i++) if (doc.reasons[i] !== "sentence" || doc.heading[i]) return true;
  return false;
}

/** The cost of the boundary after sentence i and where such a boundary is: "400 where a paragraph ends". */
export function costWords(doc: CutDoc, i: number): string {
  const cost = doc.units.cut[i];
  if (doc.heading[i]) return `${cost} after a heading`;
  switch (doc.reasons[i] ?? "") {
    case "paragraph":
      return `${cost} where a paragraph ends`;
    case "sentence":
      return `${cost} between two sentences${hasBreaks(doc) ? " of one paragraph" : ""}`;
    case "section":
      return `${cost} where a section ends`;
    case "heading":
      return `${cost} before a heading`;
    case "item":
      return `${cost} where a list item or a table row ends`;
    default:
      return `${cost} where the server's reason is "${doc.reasons[i]}"`;
  }
}

/** Why the boundary after sentence i costs what it does, as the reading of one sentence words it. */
function becauseOf(doc: CutDoc, i: number): string {
  if (doc.heading[i]) return "it is a heading, and a heading stays with its text";
  switch (doc.reasons[i] ?? "") {
    case "paragraph":
      return "a paragraph ends there";
    case "sentence":
      return "no paragraph ends there";
    case "section":
      return "a section ends there";
    case "heading":
      return "a heading follows";
    case "item":
      return "a list item or a table row ends there";
    default:
      return `the server's reason is "${doc.reasons[i]}"`;
  }
}

/** The boundary costs of the text, lowest first, each with where such a boundary is. */
export function boundariesSay(doc: CutDoc): string {
  const n = doc.units.cut.length;
  if (n < 2) return "The text is one sentence, so there is no boundary to split it at.";
  const seen = new Map<string, number>();
  for (let i = 0; i < n - 1; i++) {
    const words = costWords(doc, i);
    if (!seen.has(words)) seen.set(words, i);
  }
  const head = "Every boundary between two sentences has a cost";
  if (seen.size > 1) {
    const all = [...seen.entries()].sort((a, b) => doc.units.cut[a[1]] - doc.units.cut[b[1]]).map(([words]) => words);
    return `${head}: ${list(all)}.`;
  }
  // One kind of boundary only: say what it costs, and why where the reason is plain.
  const cost = doc.units.cut[0];
  const reason = doc.heading[0] ? "" : doc.reasons[0];
  const why = reason === "sentence" ? ", because the text is one paragraph" : reason === "paragraph" ? `, because a paragraph ends ${n === 2 ? "there" : "at each"}` : "";
  return `${head}. ${n === 2 ? "This text has one, and it costs" : "In this text each one costs"} ${cost}${why}.`;
}

/** What the line under the figure reads for sentence i. */
export function sentenceReads(doc: CutDoc, i: number): string {
  const n = doc.units.cut.length;
  const t = doc.tokens[i];
  const head = `Sentence ${i + 1}: "${doc.sentences[i]?.text ?? ""}" ${t} ${t === 1 ? "token" : "tokens"}.`;
  if (i >= n - 1) return `${head} The text ends after it.`;
  return `${head} The boundary after it costs ${doc.units.cut[i]}: ${becauseOf(doc, i)}.`;
}

/** "sentences 5 to 9" or "sentence 5". */
export function spanWords(start: number, end: number): string {
  return end - start === 1 ? `sentence ${start + 1}` : `sentences ${start + 1} to ${end}`;
}

/** A chunk's tokens as a reading words them: with the model's own share named when it adds tokens to every chunk, so the numbers add up. */
export function chunkTokens(tokens: number, overhead: number): string {
  const words = `${tokens} ${tokens === 1 ? "token" : "tokens"}`;
  if (!(overhead > 0)) return words;
  return `${words} (${tokens - overhead} of its sentences and ${overhead} the model adds to every chunk)`;
}

/** What pointing at chunk k (0-based) of a row reads; `row` names the row: "Greedy chunking", "Optimal chunking". */
export function chunkReads(row: string, k: number, p: Piece, last: boolean, budget: Budget): string {
  const over = p.over ? `, over the budget of ${budget.max}: a sentence is never split` : "";
  const head = `${row}, chunk ${k + 1}: ${spanWords(p.start, p.end)}, ${chunkTokens(p.tokens, budget.overhead)}${over}.`;
  if (last) return `${head} It ends with the text, so its cost is the size penalty: ${p.cost}.`;
  return `${head} Boundary cost ${p.closing} + size penalty ${p.size} = ${p.cost}.`;
}

/** What pointing at one of the server's chunks reads, where the page has no calculation of its own to show. */
export function serverReads(k: number, c: ServerChunk, budget: Budget): string {
  const over = c.over ? `, over the budget of ${budget.max}: a sentence is never split` : "";
  return `The server's chunks, chunk ${k + 1}: ${spanWords(c.start, c.end)}, ${chunkTokens(c.tokens, budget.overhead)}${over}. Its cost is ${c.cost}.`;
}

/** The sentences the server's chunks end after, counted from 1, without the last. */
export function serverCuts(chunks: ServerChunk[]): number[] {
  return chunks.slice(0, -1).map((c) => c.end);
}

/** Whether two plans split the text at the same places. */
function same(a: Plan, b: Plan): boolean {
  const [x, y] = [cutsOf(a), cutsOf(b)];
  return x.length === y.length && x.every((c, i) => c === y[i]);
}

/** The boundary costs a plan has to add up: one for each chunk but the last. */
const closings = (p: Plan): number[] => p.pieces.slice(0, -1).map((c) => c.closing);

function sum(xs: number[]): number {
  return xs.reduce((s, x) => s + x, 0);
}

/** The sentences of the first three frames: the text, the budget and the boundary costs. */
function opening(doc: CutDoc, b: Budget): [string, string, string] {
  const n = doc.units.cut.length;
  const all = tokensOf(doc);
  const tokens = `${all} ${all === 1 ? "token" : "tokens"}`;
  const text =
    n === 1
      ? `The text is one sentence with ${tokens}. The block's width is its number of tokens.`
      : `The text has ${n} sentences and ${tokens}. Each block is one sentence, and its width is its number of tokens.`;
  const length = b.max > all ? "The bar above the text ends in an arrow, because the budget is longer than the whole text." : "The bar above the text is that long.";
  const own = b.overhead > 0 ? ` The model adds ${b.overhead} ${b.overhead === 1 ? "token" : "tokens"} of its own to every chunk, so the sentences of a chunk may have ${Math.max(0, b.max - b.overhead)}.` : "";
  const limit = doc.tokens.some((t) => t + b.overhead > b.max)
    ? `The budget is ${b.max} tokens. A longer sentence stays whole in a chunk of its own, over the budget.`
    : `A chunk may have at most ${b.max} tokens: that is the budget.`;
  const bar = `${limit} ${length} The mark on it is the target, ${b.target} ${b.target === 1 ? "token" : "tokens"}, the size that costs nothing.${own}`;
  return [text, bar, boundariesSay(doc)];
}

/** The six frames for a text the page's calculation covers: `fill` and `best` are greedy chunking and the lowest total at `b`. */
export function story(doc: CutDoc, b: Budget, fill: Plan, best: Plan, confirmed = true): CutFrame[] {
  const [text, bar, boundaries] = opening(doc, b);
  const base = { bar: false, posts: false, fill: false, costs: false, best: false, server: false };
  return [
    { ...base, says: text },
    { ...base, bar: true, says: bar },
    { ...base, bar: true, posts: true, says: boundaries },
    { ...base, bar: true, posts: true, fill: true, says: greedySays(fill) },
    { ...base, bar: true, posts: true, fill: true, costs: true, says: penaltySays(fill, b) },
    { ...base, bar: true, posts: true, fill: true, costs: true, best: true, says: bestSays(fill, best, confirmed) },
  ];
}

function greedySays(fill: Plan): string {
  const cuts = cutsOf(fill);
  const how = "Greedy chunking adds sentences to a chunk until the next one would not fit";
  if (!cuts.length && fill.pieces[0]?.over) return "Greedy chunking keeps the sentence whole even though it is over the budget.";
  if (!cuts.length) return `${how}. This whole text fits in one chunk, so greedy chunking does not split it.`;
  const costs = closings(fill);
  const cost = cuts.length > MANY ? `Together those boundaries cost ${sum(costs)}.` : cuts.length === 1 ? `That boundary costs ${costs[0]}.` : `Those boundaries cost ${each(costs)}.`;
  return `${how}, then starts a new chunk. It splits the text ${splitsAt(cuts)}. ${cost}`;
}

function penaltySays(fill: Plan, b: Budget): string {
  const head = `A chunk also has a size penalty. It is 0 at the target, ${b.target} ${b.target === 1 ? "token" : "tokens"}, and grows with the distance from it.`;
  const p = fill.pieces;
  if (p.length === 1) return `${head} This chunk has ${p[0].tokens} ${p[0].tokens === 1 ? "token" : "tokens"}, so its penalty is ${p[0].size}, and that is the total.`;
  const penalties =
    p.length > MANY
      ? `The penalties of these ${p.length} chunks add up to ${sum(p.map((c) => c.size))}.`
      : `These chunks have ${list(p.map((c) => c.tokens))} tokens, so their penalties are ${list(p.map((c) => c.size))}.`;
  return `${head} ${penalties} With the boundary costs, the total is ${fill.total}.`;
}

function bestSays(fill: Plan, best: Plan, confirmed: boolean): string {
  const who = confirmed ? "The server" : "The page";
  const rule = best.pieces.some((p) => p.over) ? "keeping overlong sentences whole in their own chunks" : "within the budget";
  if (same(fill, best)) return `${who} makes the same chunks as greedy chunking here. No other way to split this text ${rule} costs less than ${best.total}.`;
  const cuts = cutsOf(best);
  const costs = closings(best);
  const sizes = best.pieces.map((p) => p.size);
  const end = `No other way to split this text ${rule} costs less.`;
  if (cuts.length > MANY) return `${who} splits the text ${splitsAt(cuts)}. The boundaries cost ${sum(costs)}, the size penalties add up to ${sum(sizes)}, and the total is ${best.total}. ${end}`;
  return `${who} splits the text ${splitsAt(cuts)}. ${cuts.length === 1 ? "The boundary costs" : "The boundaries cost"} ${each(costs)}, the size penalties are ${list(sizes)}, and the total is ${best.total}. ${end}`;
}

/** Why a figure shows only the server's chunks, when the text has several sections: the server splits each one separately. */
export const SECTIONS_ONLY = "This text has more than one section. The server splits each section separately, so this figure shows only the server's chunks.";
/** Why, for any other text the page's calculation does not give the server's chunks for. */
export const UNMATCHED_ONLY = "The page's own calculation does not give the server's chunks for this text, so this figure shows only the server's.";

/** Which of the two is true of `doc`: more than one section (a row of the answer stands for each), or anything else. */
export function serverOnlySays(doc: Pick<CutDoc, "parents">): string {
  return doc.parents > 1 ? SECTIONS_ONLY : UNMATCHED_ONLY;
}

/** The last sentence where the page's calculation does not cover the text: why, then where the server splits it. */
export function structureSays(doc: Pick<CutDoc, "parents" | "chunks">): string {
  const cuts = serverCuts(doc.chunks);
  const total = sum(doc.chunks.map((c) => c.cost));
  const where = cuts.length ? `The text is split ${splitsAt(cuts)}, for a total cost of ${total}.` : `The whole text is one chunk, with a cost of ${total}.`;
  return `${serverOnlySays(doc)} ${where}`;
}

/** The four frames of that case: the text, the budget, the boundary costs, and the server's own row. */
export function serverStory(doc: CutDoc, b: Budget): CutFrame[] {
  const [text, bar, boundaries] = opening(doc, b);
  const base = { bar: false, posts: false, fill: false, costs: false, best: false, server: false };
  return [
    { ...base, says: text },
    { ...base, bar: true, says: bar },
    { ...base, bar: true, posts: true, says: boundaries },
    { ...base, bar: true, posts: true, server: true, says: structureSays(doc) },
  ];
}

/** What the narration says once the reader moves the budget to `max`. */
export function sliderSays(max: number, fill: Plan, best: Plan): string {
  const [bc, fc] = [cutsOf(best), cutsOf(fill)];
  if (!bc.length && best.pieces[0]?.over) return `The sentence exceeds the budget of ${max}. It stays whole, with a size penalty of ${best.total}.`;
  if (!bc.length) return `At a budget of ${max} the whole text fits in one chunk, with a size penalty of ${best.total}.`;
  const greedy = same(fill, best) ? "gives the same chunks" : fc.length ? `splits ${splitsAt(fc)}, for ${fill.total}` : `keeps the whole text in one chunk, for ${fill.total}`;
  return `At a budget of ${max}, optimal chunking splits ${splitsAt(bc)}, for a total of ${best.total}. Greedy chunking ${greedy}.`;
}
