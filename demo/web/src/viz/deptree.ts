// The dependency tree of one sentence: every word has a head, the word it
// belongs to, and a relation that says how. One word, the root, has none.
// Here is what the tree says of the sentence: the words under a word, the
// phrase they make, how deep a word hangs and how high its arc goes over
// the arcs under it. No DOM here.

import { RELATIONS } from "./modeltags.js";

export interface DepWord {
  /** Where it is in the document's text, in UTF-16 units, and how it is written there. */
  start: number;
  end: number;
  written: string;
  /** Its part of speech, or "" when the model gives none. */
  tag: string;
  /** Its head, by its number in the sentence; null for the root. */
  head: number | null;
  relation: string;
}

/** A sentence with its words, and the document's text that both are places in. */
export interface Parse {
  text: string;
  start: number;
  end: number;
  words: readonly DepWord[];
}

/** What a relation says of a word, in plain words; "" for one the page has no words for. */
export function meaningOf(relation: string): string {
  if (relation === "conj") return "joined to its head by “and”, “or” or “but”";
  return Object.hasOwn(RELATIONS, relation) ? RELATIONS[relation] : "";
}

/** The number of the root, or null when the answer is no tree: no root or two, a head outside the sentence, or words that are each other's heads in a circle. */
export function rootOf(words: readonly DepWord[]): number | null {
  const roots = words.flatMap((w, i) => (w.head === null ? [i] : []));
  if (roots.length !== 1) return null;
  const all = words.every((_, i) => {
    let at: number | null | undefined = i;
    for (let steps = 0; at !== null && steps <= words.length; steps++) at = words[at]?.head;
    return at === null;
  });
  return all ? roots[0] : null;
}

/** The words whose head is each word, in the order of the sentence. */
export function dependents(words: readonly DepWord[]): number[][] {
  const out: number[][] = words.map(() => []);
  words.forEach((w, i) => w.head !== null && out[w.head].push(i));
  return out;
}

/** The subtree of word `at`: the word and every word under it, in the order of the sentence. */
export function subtree(words: readonly DepWord[], at: number): number[] {
  const under = dependents(words);
  const out = [at];
  for (let i = 0; i < out.length; i++) out.push(...under[out[i]]);
  return out.sort((a, b) => a - b);
}

/** The text of some words of the sentence: as it is written from the first to the last, with "…" where words are left out. */
export function textOf({ text, words }: Parse, at: readonly number[]): string {
  let out = "";
  at.forEach((i, k) => {
    if (k === 0) out = words[i].written;
    else out += at[k - 1] === i - 1 ? text.slice(words[i - 1].end, words[i].end) : ` … ${words[i].written}`;
  });
  return out.replace(/\s+/g, " ");
}

/** The phrase of word `at`: the text of its subtree. */
export const phraseOf = (parse: Parse, at: number): string => textOf(parse, subtree(parse.words, at));

/** How many arcs lead from each word up to the root. */
export function depths(words: readonly DepWord[]): number[] {
  return words.map((w) => {
    let depth = 0;
    for (let up = w.head; up !== null; up = words[up].head) depth++;
    return depth;
  });
}

/** An arc of the sentence: the word it goes to, and the first and the last of the two words it joins. */
interface Reach {
  to: number;
  from: number;
  last: number;
}

/**
 * How high the arc to each word goes when no arc may touch one it goes
 * over: 1 with none under it, and one more than the highest of those
 * under it otherwise. 0 for the root, which no arc goes to.
 */
export function levels(words: readonly DepWord[]): number[] {
  const arcs: Reach[] = words.flatMap((w, to) => (w.head === null ? [] : [{ to, from: Math.min(to, w.head), last: Math.max(to, w.head) }]));
  arcs.sort((a, b) => a.last - a.from - (b.last - b.from));
  const out = words.map(() => 0);
  arcs.forEach((arc, k) => {
    const under = arcs.slice(0, k).filter((a) => arc.from <= a.from && a.last <= arc.last);
    out[arc.to] = 1 + Math.max(0, ...under.map((a) => out[a.to]));
  });
  return out;
}

/** The first word of `at` that hangs from `head` by one of `relations`, or null. */
export function childBy(words: readonly DepWord[], head: number, ...relations: string[]): number | null {
  const at = words.findIndex((w) => w.head === head && relations.includes(w.relation));
  return at < 0 ? null : at;
}

/**
 * Where `key` takes a reader from word `at`, or from none (null). Along
 * the sentence one arrow goes to the word before and one to the word
 * after; across it, one goes up to the word's head and one down to the
 * first word under it. `row` is whether the sentence goes from left to
 * right. Null lets go of the word; undefined is a key that does nothing
 * here and is the page's own.
 */
export function keyFrom(words: readonly DepWord[], at: number | null, key: string, row: boolean): number | null | undefined {
  if (!words.length) return undefined;
  if (key === "Escape") return at === null ? undefined : null;
  if (key === "Home") return 0;
  if (key === "End") return words.length - 1;
  const [back, on, up, down] = row ? ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"] : ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"];
  if (![back, on, up, down].includes(key)) return undefined;
  if (at === null) return 0;
  if (key === back) return Math.max(0, at - 1);
  if (key === on) return Math.min(words.length - 1, at + 1);
  return (key === up ? words[at].head : dependents(words)[at][0]) ?? at;
}
