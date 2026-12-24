// What `run pairs` shows: pairs of words, all through one chain of
// normalization steps, and the view from which the two of a pair are the
// same bytes. Two words that are equal in one view are equal in every
// view after it, since each step sees the same bytes twice. The frames,
// the sentences, the reading lines and the table are here. No page: it
// is tested under Node.

import { codePoints, labelled } from "./charnames.js";
import { aside, plural, said, shortName, type Normalized } from "./normstory.js";
import { code, say, type Sentence } from "./sentence.js";

/** One word of a pair in every view, and its length in bytes there. */
export interface PairWord {
  texts: string[];
  bytes: number[];
}

export interface Pair {
  a: PairWord;
  b: PairWord;
  /** The first view in which the two are the same bytes, 0 for the text as sent, or -1 for never. */
  equalAt: number;
}

export interface PairDoc {
  /** The step that made each view, by its short name; "as sent" for view 0. */
  names: string[];
  pairs: Pair[];
}

const enc = new TextEncoder();

/**
 * What stands between the words of one call: a vertical bar with a space
 * on each side of it. No normalization step changes one, and a word with
 * a bar in it, or with U+FF5C, which nfkc turns into one, is refused
 * before the call.
 */
export const APART = " | ";

/**
 * The document of the figure, from the answer for all the words in one
 * text. When a step leaves nothing of a word and another one tidies the
 * spaces up, the words around it can't be told apart any more, so a view
 * with another number of words is refused.
 */
export function pairDoc(text: Normalized): PairDoc {
  const views = text.texts.map((view) => view.split(APART));
  const names = text.steps.map(shortName);
  views.forEach((words, k) => {
    if (words.length !== views[0].length) throw new Error(`a step left nothing of a word, so the pairs can't be told apart after ${names[k - 1]}: ${views[0].length} words were sent, and ${words.length} came back`);
  });
  const word = (i: number): PairWord => ({ texts: views.map((v) => v[i]), bytes: views.map((v) => enc.encode(v[i]).length) });
  const pairs = Array.from({ length: Math.floor(views[0].length / 2) }, (_, p): Pair => {
    const [a, b] = [word(2 * p), word(2 * p + 1)];
    return { a, b, equalAt: a.texts.findIndex((t, k) => t === b.texts[k]) };
  });
  return { names: ["as sent", ...names], pairs };
}

/** The pairs, by index, whose words are the same bytes in view `k`. */
export function equalIn(doc: PairDoc, k: number): number[] {
  return doc.pairs.flatMap((p, i) => (p.equalAt >= 0 && p.equalAt <= k ? [i] : []));
}

export interface PairFrame {
  view: number;
  says: Sentence;
}

/** The most pairs a sentence names. */
const NAMED = 3;

/** The words of some pairs, as they were sent: `"A" and "B", then "C" and "D"`. Of more than a sentence holds, the first two and how many others. */
function bothSaid(pairs: readonly Pair[]): string {
  const said = pairs.slice(0, pairs.length > NAMED ? 2 : NAMED).map((p) => `"${aside(p.a.texts[0])}" and "${aside(p.b.texts[0])}"`);
  if (pairs.length > NAMED) said.push(`${pairs.length - 2} others`);
  return said.length === 1 ? said[0] : `${said.slice(0, -1).join(", ")}, then ${said[said.length - 1]}`;
}

/** One frame for each view. */
export function pairStory(doc: PairDoc): PairFrame[] {
  const n = doc.pairs.length;
  // Two words that a screen draws the same way are the ones worth pointing out.
  const twins = doc.pairs.find((p) => p.equalAt !== 0 && p.a.texts[0].normalize("NFC") === p.b.texts[0].normalize("NFC"));
  const typed = equalIn(doc, 0).length;
  const sizes = (p: Pair): string => (p.a.bytes[0] === p.b.bytes[0] ? `its ${p.a.bytes[0]} bytes are not the same on both sides` : `it is ${p.a.bytes[0]} bytes on the left and ${p.b.bytes[0]} on the right`);
  const look = twins ? ` "${aside(twins.a.texts[0])}" looks the same twice, but ${sizes(twins)}.` : "";
  const first = n === 1 ? (typed ? "This is the pair as you sent it. Both sides have the same bytes." : "This is the pair as you sent it. The two sides have different bytes.") : `These are the ${n} pairs as you sent them. ${typed ? `${typed} of them ${typed === 1 ? "has" : "have"}` : "No pair has"} the same bytes on both sides.`;
  const frames: PairFrame[] = [{ view: 0, says: [`${first}${look}`] }];
  for (let k = 1; k < doc.names.length; k++) {
    const now = equalIn(doc, k);
    const came = now.filter((i) => doc.pairs[i].equalAt === k);
    const before = now.length - came.length;
    const step = code(doc.names[k]);
    const last = k === doc.names.length - 1;
    const rest = n - now.length;
    const others = !last || !rest ? "" : now.length ? (rest === 1 ? " The other pair stays different." : ` The other ${rest} pairs stay different.`) : "";
    if (!came.length) frames.push({ view: k, says: say`The step ${step} makes no ${before ? "other " : ""}pair equal. It is still ${now.length} of ${n}.${others}` });
    else frames.push({ view: k, says: say`The step ${step} makes ${came.length}${before ? " more" : ""} ${came.length === 1 ? "pair" : "pairs"} equal: ${bothSaid(came.map((i) => doc.pairs[i]))}. That makes ${now.length} of ${n}.${others}` });
  }
  return frames;
}

/** A stretch of a word with its code points: `"ß" (U+00DF)`, or by name for one a screen does not show or puts on the letter before it. */
function named(chars: readonly string[]): string {
  const text = chars.join("");
  if (chars.length === 1 || chars.every((ch) => ch === " " || labelled(ch))) {
    const name = said(text);
    if (!name.startsWith('"') || name.endsWith(")")) return name;
  }
  return `"${aside(text)}" (${codePoints(text)})`;
}

/** The longest stretch, in characters, that a sentence sets against another one. */
const SHORT = 3;

/**
 * Where two words that are not equal differ, as a sentence. When little
 * is left of them without what they share at the start and at the end,
 * it is what each has there. When they are as long as each other and the
 * same character stands against the same other one wherever they differ,
 * it is those two. Otherwise it is the first place where they differ.
 */
export function difference(a: string, b: string): string {
  const [x, y] = [[...a], [...b]];
  let head = 0;
  while (head < x.length && head < y.length && x[head] === y[head]) head += 1;
  let tail = 0;
  while (tail < x.length - head && tail < y.length - head && x[x.length - 1 - tail] === y[y.length - 1 - tail]) tail += 1;
  const [p, q] = [x.slice(head, x.length - tail), y.slice(head, y.length - tail)];
  if (!p.length) return `The right has ${named(q)} that the left doesn't have.`;
  if (!q.length) return `The left has ${named(p)} that the right doesn't have.`;
  const against = (l: readonly string[], r: readonly string[]): string => `The left has ${named(l)} where the right has ${named(r)}.`;
  if (p.length <= SHORT && q.length <= SHORT) return against(p, q);
  if (p.length === q.length && p.every((ch, i) => ch === q[i] || (ch === p[0] && q[i] === q[0]))) return against([p[0]], [q[0]]);
  return `The first difference is at character ${head + 1}: ${named([p[0]])} on the left, ${named([q[0]])} on the right.`;
}

/** The reading line of pair `i` in view `k`. */
export function pairReads(doc: PairDoc, i: number, k: number): Sentence {
  const { a, b, equalAt } = doc.pairs[i];
  const long = (w: PairWord): string => plural(w.bytes[k], "byte", "bytes");
  if (equalAt >= 0 && equalAt <= k) {
    const both = a.texts[k] === "" ? "Nothing is left of either word." : `Both are "${aside(a.texts[k])}" in this view, ${long(a)} long.`;
    return equalAt === 0 ? [`${both} You sent them equal.`] : say`${both} ${code(doc.names[equalAt])} made them equal.`;
  }
  const size = a.bytes[k] === b.bytes[k] ? `${long(a)} on both sides, but not the same ${a.bytes[k] === 1 ? "one" : "ones"}.` : `${long(a)} on the left, ${b.bytes[k]} on the right.`;
  return [`${size} ${difference(a.texts[k], b.texts[k])}`];
}

/** What stands beside a pair in view `k`: since when it is equal, or that it is not. */
export function pairSays(doc: PairDoc, i: number, k: number): string {
  const { equalAt } = doc.pairs[i];
  if (equalAt === 0) return "equal as sent";
  if (equalAt > 0 && equalAt <= k) return `equal since ${doc.names[equalAt]}`;
  return k === doc.names.length - 1 ? "never equal" : "different";
}

/** One cell of the table: the length of both words in view `k`. */
export function pairCell(p: Pair, k: number): string {
  return p.equalAt >= 0 && p.equalAt <= k ? `both ${p.a.bytes[k]}` : `${p.a.bytes[k]} and ${p.b.bytes[k]}`;
}

/** The line above the figure. */
export function pairsLine(doc: PairDoc): string {
  const n = doc.pairs.length;
  const equal = equalIn(doc, doc.names.length - 1).length;
  if (n === 1) return `The server answered: the pair is ${equal ? "equal" : "not equal"} after the last step.`;
  return `The server answered: ${equal} of the ${n} pairs ${equal === 1 ? "is" : "are"} equal after the last step.`;
}

export const PAIRS_CAPTION = `The length of each word in bytes, in every view. "both" means that the two words have the same bytes.`;
