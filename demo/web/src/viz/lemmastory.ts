// The frames of `run lemmas`, and what its picture, its reading line and
// its table say: the words of a text that are not stopwords, each with
// the stem that rules make of it and the lemma that a model reads in its
// sentence, and which words a stem or a lemma brings together. No DOM
// here.

import { count, listed, quoted, say, type Sentence } from "./sentence.js";

/** A word of the text with everything the server says of it. */
export interface LemmaWord {
  /** Where it is in the text, in UTF-16 units, and how it is written there. */
  start: number;
  end: number;
  written: string;
  stem: string;
  lemma: string;
  /** Its part of speech, by its name in Universal Dependencies. */
  tag: string;
  /** Whether it is on the list of stopwords. */
  stop: boolean;
}

export interface LemmaDoc {
  text: string;
  words: readonly LemmaWord[];
}

/** The parts of speech of Universal Dependencies: as a dictionary shortens them, and in full. */
const PARTS: Readonly<Record<string, readonly [short: string, full: string]>> = {
  ADJ: ["adj.", "adjective"],
  ADP: ["prep.", "preposition"],
  ADV: ["adv.", "adverb"],
  AUX: ["aux.", "auxiliary verb"],
  CCONJ: ["conj.", "conjunction"],
  DET: ["det.", "determiner"],
  INTJ: ["intj.", "interjection"],
  NOUN: ["n.", "noun"],
  NUM: ["num.", "number"],
  PART: ["part.", "particle"],
  PRON: ["pron.", "pronoun"],
  PROPN: ["name", "proper noun"],
  PUNCT: ["punct.", "punctuation mark"],
  SCONJ: ["conj.", "conjunction"],
  SYM: ["sym.", "symbol"],
  VERB: ["v.", "verb"],
};

/** A part of speech as a dictionary shortens it: "adj." */
export const shortOf = (tag: string): string => PARTS[tag]?.[0] ?? tag;
/** A part of speech in full: "adjective". */
export const partOf = (tag: string): string => PARTS[tag]?.[1] ?? tag;

/** The rows of the picture: the words that are not stopwords, in the order of the text. */
export const rowsOf = (doc: LemmaDoc): LemmaWord[] => doc.words.filter((w) => !w.stop);

/** A stem or a lemma: the rows of its words, and where it stands between them, in rows from the first. */
export interface Knot {
  name: string;
  rows: number[];
  at: number;
}

/**
 * Where to put things that want to be at `wants`, which only rises:
 * at least one row apart, within `rows` rows, and together as near to
 * what they want as they can be.
 */
export function settle(wants: readonly number[], rows: number): number[] {
  // With i taken from the i-th, "one row apart" is "never falling": neighbours that would fall share their mean.
  const pools: { sum: number; size: number }[] = [];
  wants.forEach((want, i) => {
    let last = { sum: want - i, size: 1 };
    while (pools.length && pools[pools.length - 1].sum / pools[pools.length - 1].size > last.sum / last.size) {
      const before = pools.pop() as { sum: number; size: number };
      last = { sum: before.sum + last.sum, size: before.size + last.size };
    }
    pools.push(last);
  });
  const most = Math.max(0, rows - wants.length);
  return pools.flatMap((p) => Array.from({ length: p.size }, () => Math.min(most, Math.max(0, p.sum / p.size)))).map((v, i) => v + i);
}

/** The stems or the lemmas of the rows, from top to bottom. A search ignores capitals, and so does this. */
export function knotsOf(rows: readonly LemmaWord[], side: "stem" | "lemma"): Knot[] {
  const knots = new Map<string, { name: string; rows: number[] }>();
  rows.forEach((w, row) => {
    const key = w[side].toLowerCase();
    const knot = knots.get(key);
    if (knot) knot.rows.push(row);
    else knots.set(key, { name: w[side], rows: [row] });
  });
  const middle = (k: { rows: number[] }): number => k.rows.reduce((a, b) => a + b, 0) / k.rows.length;
  const sorted = [...knots.values()].sort((a, b) => middle(a) - middle(b) || a.rows[0] - b.rows[0]);
  const at = settle(sorted.map(middle), rows.length);
  return sorted.map((k, i) => ({ ...k, at: at[i] }));
}

/** What a reader can point at: a row, or a stem or a lemma by its number from the top. */
export type Focus = { row: number } | { stem: number } | { lemma: number };

/** The picture's parts. */
export interface Lanes {
  rows: LemmaWord[];
  stems: Knot[];
  lemmas: Knot[];
}

export function lanesOf(doc: LemmaDoc): Lanes {
  const rows = rowsOf(doc);
  return { rows, stems: knotsOf(rows, "stem"), lemmas: knotsOf(rows, "lemma") };
}

/** What lights with a focus: the rows whose line to the stem does, and those whose line to the lemma does. */
export interface Lit {
  stem: Set<number>;
  lemma: Set<number>;
}

export function litOf(lanes: Lanes, focus: Focus | null): Lit {
  if (!focus) return { stem: new Set(), lemma: new Set() };
  if ("stem" in focus) return { stem: new Set(lanes.stems[focus.stem].rows), lemma: new Set(lanes.stems[focus.stem].rows) };
  if ("lemma" in focus) return { stem: new Set(lanes.lemmas[focus.lemma].rows), lemma: new Set(lanes.lemmas[focus.lemma].rows) };
  const has = (k: Knot): boolean => k.rows.includes(focus.row);
  return { stem: new Set(lanes.stems.find(has)?.rows), lemma: new Set(lanes.lemmas.find(has)?.rows) };
}

/** What a frame shows, and what it lights by itself. */
export interface Frame {
  stage: "words" | "stems" | "tags" | "lemmas";
  focus: Focus | null;
  says: Sentence;
}

/** The different ones of `names`, whatever their capitals, in their order. */
const distinct = (names: readonly string[]): string[] => [...new Map(names.map((n) => [n.toLowerCase(), n] as const).reverse()).values()].reverse();
/** The words of `rows` with how often each is there: "left (2 times)". */
const times = (rows: readonly LemmaWord[]): string => listed(distinct(rows.map((w) => w.written)).map((w) => {
  const n = rows.filter((r) => r.written.toLowerCase() === w.toLowerCase()).length;
  return n > 1 ? `${w} (${n} times)` : w;
}));

/** Of `knots`, the one whose words have the most different `other`s, two at least; the first of several. */
function mixed(lanes: Lanes, knots: readonly Knot[], other: "stem" | "lemma"): number | null {
  const kinds = knots.map((k) => distinct(k.rows.map((r) => lanes.rows[r][other])).length);
  const most = Math.max(0, ...kinds);
  return most > 1 ? kinds.indexOf(most) : null;
}

/** A word that is written the same twice and is a different part of speech each time. */
function twoParts(rows: readonly LemmaWord[]): [LemmaWord, LemmaWord] | null {
  for (const [i, a] of rows.entries()) {
    const b = rows.slice(i + 1).find((w) => w.written.toLowerCase() === a.written.toLowerCase() && partOf(w.tag) !== partOf(a.tag));
    if (b) return [a, b];
  }
  return null;
}

const a = (part: string): string => (/^[aeiou]/.test(part) ? `an ${part}` : `a ${part}`);

export function story(doc: LemmaDoc, lanes: Lanes): Frame[] {
  const { rows, stems, lemmas } = lanes;
  const stops = doc.words.length - rows.length;
  const two = twoParts(rows);
  const [only, all] = [rows.length === 1 ? rows[0] : null, count(doc.words.length, "word")];
  const listing = "listed in the order of the text";
  const left = stops ? `${all}, of which ${count(stops, "is a stopword", "are stopwords")}. ${only ? "One is left." : `The other ${rows.length} are ${listing}.`}` : only ? `${all}, and it is no stopword.` : `${all}, and none of them is a stopword. They are ${listing}.`;
  const cut = !only ? `It looks at one word at a time and makes ${count(stems.length, "stem")} of the ${rows.length} words.` : only.stem === only.written ? `It finds none on ${quoted(only.written)}.` : `Here it makes ${quoted(only.stem)} of ${quoted(only.written)}.`;
  const frames: Frame[] = [
    { stage: "words", focus: null, says: say`${left}` },
    { stage: "stems", focus: null, says: say`The stemmer cuts endings off. ${cut}` },
    { stage: "tags", focus: null, says: two ? say`The model reads whole sentences. In one place ${quoted(two[0].written)} is ${a(partOf(two[0].tag))}, in another ${a(partOf(two[1].tag))}.` : say`The model reads whole sentences and says which part of speech each word is.` },
    { stage: "lemmas", focus: null, says: say`It also gives each word its lemma, the form that a dictionary lists it under: ${only ? quoted(only.lemma) : count(lemmas.length, "lemma")}.` },
  ];
  const [stem, lemma] = [mixed(lanes, stems, "lemma"), mixed(lanes, lemmas, "stem")];
  if (stem !== null) {
    const k = stems[stem];
    const theirs = distinct(k.rows.map((r) => rows[r].lemma));
    frames.push({ stage: "lemmas", focus: { stem }, says: say`The stem ${quoted(k.name)} belongs to ${theirs.length} different words here, ${listed(theirs.map(quoted))}. A search by stem cannot tell them apart.` });
  }
  if (lemma !== null) {
    const k = lemmas[lemma];
    const forms = [...new Set(k.rows.map((r) => rows[r].written))];
    frames.push({ stage: "lemmas", focus: { lemma }, says: say`${listed(forms.map(quoted))} have ${distinct(k.rows.map((r) => rows[r].stem)).length} stems and one lemma, ${quoted(k.name)}. A search by lemma finds them all.` });
  }
  return frames;
}

/** What the reading line says of what is pointed at. */
export function reads(lanes: Lanes, focus: Focus): Sentence {
  const { rows } = lanes;
  const words = (k: Knot): LemmaWord[] => k.rows.map((r) => rows[r]);
  if ("row" in focus) {
    const w = rows[focus.row];
    const has = (k: Knot): boolean => k.rows.includes(focus.row);
    const by = (k: Knot | undefined): string => (k && k.rows.length > 1 ? times(words(k)) : "only this one");
    return say`${quoted(w.written)}, ${partOf(w.tag)}. By its stem, ${quoted(w.stem)}, a search finds ${by(lanes.stems.find(has))}. By its lemma, ${quoted(w.lemma)}, it finds ${by(lanes.lemmas.find(has))}.`;
  }
  const [k, name, other, others] = "stem" in focus ? ([lanes.stems[focus.stem], "stem", "lemma", "lemmas"] as const) : ([lanes.lemmas[focus.lemma], "lemma", "stem", "stems"] as const);
  const theirs = distinct(words(k).map((w) => w[other])).map(quoted);
  return say`The ${name} ${quoted(k.name)}: ${count(k.rows.length, "word has it", "words have it")}, ${times(words(k))}. ${k.rows.length === 1 ? "Its" : "Their"} ${theirs.length === 1 ? other : others} ${theirs.length === 1 ? "is" : "are"} ${listed(theirs)}.`;
}

/** The table: a row for each word, with its part of speech, its stem and its lemma. */
export const HEADINGS = ["word", "part of speech", "stem", "lemma"] as const;
export const cells = (w: LemmaWord): string[] => [w.written, partOf(w.tag), w.stem, w.lemma];
