// What the server finds in the sample of `run models`: the sentences,
// places, dates and money of the steps that need no model, as marks in
// the text and rows of a table, and what each kind of model answers, as
// the lines and tables of its card. Every place in the text is counted
// in UTF-8 bytes, as the server counts them. No page here: tested under
// Node against the real answers. learn/modelsample.ts and
// learn/modelresults.ts draw it.

import type { ModelInferResponse } from "../gen/open_inference_grpc_pb.js";
import type { TypedAnnotation, TypedDocumentResult } from "../gen/turbo_typed_annotations_pb.js";
import { cosine, vectorsOf } from "../vectors.js";
import { isDoubtful } from "./entities.js";
import type { Kind } from "./modelstory.js";
import { PENN, RELATIONS } from "./modeltags.js";
import { counted, group, listed } from "./streamstory.js";
import { spanDecoder } from "./units.js";
import { mentionsOf, valueDoc, type Annotation, type Value } from "./valuestory.js";

/** The steps that need no model: where the blocks, sentences and words are, the list of cities, and the rules for dates and money. */
export const BUILT_IN_STEPS = ["turbo-structure:blocks", "turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", "turbo-geo:names", "turbo-namefind:rule-entities"];

/** The steps a card's model is tried with: the sentences and words, then the one step the card shows. */
export function stepsOf(kind: Exclude<Kind, "embeddings">): string[] {
  const own = { pos: "turbo-tagger:pos", dependencies: "turbo-tagger:dependencies", lemmas: "turbo-tagger:lemmas" }[kind];
  return ["turbo-structure:blocks", "turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", own];
}

const enc = new TextEncoder();

/** The annotations of layer `id`: its default instance, or the first; undefined for a layer the answer lacks. */
function layer(typed: TypedDocumentResult, id: string): TypedAnnotation[] | undefined {
  const all = typed.layers.filter((l) => l.id === id);
  return (all.find((l) => l.instance === "") ?? all[0])?.annotations;
}

/** The annotations of a layer that this block asked for. */
function asked(typed: TypedDocumentResult, id: string): TypedAnnotation[] {
  const found = layer(typed, id);
  if (!found) throw new Error(`the answer has no ${id} layer`);
  return found;
}

/** Where an annotation lies, checked against the bytes of the text. */
function placeOf(a: TypedAnnotation, bytes: Uint8Array): { start: number; end: number } {
  const [first, last] = [a.spans[0], a.spans[a.spans.length - 1]];
  if (!first || !last) throw new Error("an annotation has no span");
  if (!(first.start <= last.end && last.end <= bytes.length)) throw new Error(`a span runs from ${first.start} to ${last.end}, and the text has ${bytes.length} bytes`);
  return { start: first.start, end: last.end };
}

/** A sentence of the sample, numbered from 1. */
export interface Sentence {
  n: number;
  start: number;
  end: number;
  text: string;
}

/** The sentences of an answer, in the text's order. */
export function sentencesOf(typed: TypedDocumentResult): Sentence[] {
  const bytes = enc.encode(typed.rawText);
  return asked(typed, "turbo:sentences")
    .map((a) => placeOf(a, bytes))
    .sort((a, b) => a.start - b.start)
    .map((s, i) => ({ n: i + 1, ...s, text: spanDecoder.decode(bytes.subarray(s.start, s.end)) }));
}

/** A word of the sample: its number in the whole text from 1, and the number of the sentence whose bytes hold it, 0 when none does. */
export interface Word {
  n: number;
  text: string;
  sentence: number;
}

/** The words of an answer, in the order the server counts them. */
export function wordsOf(typed: TypedDocumentResult, sentences: readonly Sentence[]): Word[] {
  const bytes = enc.encode(typed.rawText);
  return asked(typed, "turbo:tokens").map((a, i) => {
    const s = placeOf(a, bytes);
    const at = sentences.find((x) => x.start <= s.start && s.end <= x.end);
    return { n: i + 1, text: spanDecoder.decode(bytes.subarray(s.start, s.end)), sentence: at?.n ?? 0 };
  });
}

/** What a mark in the sample stands for; its name is written under it. */
export type MarkKind = "place" | "date" | "money";

/** One place, date or amount of money in the sample. */
export interface Mark {
  kind: MarkKind;
  start: number;
  end: number;
  written: string;
  /** What its row of the table says: the words as written and, in brackets, what they were read as. */
  item: string;
}

/** What the built-in steps found. */
export interface Found {
  text: string;
  sentences: Sentence[];
  /** How many words the sample has. */
  words: number;
  /** Every mark, in the text's order. */
  marks: Mark[];
}

/** A plain amount with its thousands set apart: `20,000`, `1,234.50`. */
export function grouped(plain: string): string {
  const [, sign, whole, rest] = /^([-+]?)(\d+)(.*)$/.exec(plain) ?? [];
  if (whole === undefined) return plain;
  return `${sign}${whole.replace(/\B(?=(?:\d{3})+$)/g, ",")}${rest}`;
}

const once = (parts: string[]): string => [...new Set(parts)].join(" and ");

/** What an amount was read as: `(20,000 GBP)`. */
function amountOf(values: Value[]): string {
  return `(${once(values.flatMap((v) => (v.case === "money" ? [`${grouped(v.plainAmount)} ${v.currency}`] : [])))})`;
}

/** The kinds of a times reading that are dates: a day, or a stretch of days, with or without an hour. A length of time and a repeated time are none. */
const DATE_KINDS = ["date", "daterange", "datetime", "datetimerange"];

/** What a date was read as: its day, month, quarter or year, or that the calendar has no day for it. */
function dayOf(values: Value[]): string {
  const iso = values.flatMap((v) => (v.case === "temporal" ? [v.iso] : []));
  const timex = values.flatMap((v) => (v.case === "time" && v.timex ? [v.timex] : []));
  const said = once(iso.length ? iso : timex);
  if (!said) return "(no day of the calendar)";
  return said.startsWith("(") ? said : `(${said})`;
}

/** The marks of one kind of value: annotations that overlap are one mark. */
function valueMarks(typed: TypedDocumentResult, kind: MarkKind, keep: (r: Annotation) => boolean, read: (values: Value[]) => string): Mark[] {
  const doc = valueDoc(typed);
  return mentionsOf({ ...doc, annotations: doc.annotations.filter(keep) }).map((m) => ({ kind, start: m.start, end: m.end, written: m.written, item: `${m.written} ${read(m.annotations.map((r) => r.value))}` }));
}

/** Reads the answer of the built-in steps: each place once, by its bytes, whichever layers list it. A name that the step doubts, by its score, is no place. */
export function foundIn(typed: TypedDocumentResult): Found {
  const bytes = enc.encode(typed.rawText);
  const places = new Map<string, Mark>();
  for (const l of typed.layers.filter((x) => x.id === "turbo:entities")) {
    for (const a of l.annotations) {
      if (a.value.case !== "entity" || a.value.value.tagset !== "turbo-geo:names" || a.value.value.kind !== "location" || isDoubtful(a.value.value.tagset, a.probability)) continue;
      const s = placeOf(a, bytes);
      const written = spanDecoder.decode(bytes.subarray(s.start, s.end));
      places.set(`${s.start}..${s.end}`, { kind: "place", ...s, written, item: written });
    }
  }
  const dates = valueMarks(typed, "date", (r) => r.value.case === "temporal" || (r.value.case === "time" && DATE_KINDS.includes(r.value.kind)), dayOf);
  const money = valueMarks(typed, "money", (r) => r.value.case === "money", amountOf);
  const marks = [...places.values(), ...dates, ...money].sort((a, b) => a.start - b.start || b.end - a.end);
  return { text: typed.rawText, sentences: sentencesOf(typed), words: asked(typed, "turbo:tokens").length, marks };
}

/** The first card, which has no model: its title and what is in it. */
export const BUILT_IN = "Built into the server";
/** The cities in the list that is compiled into the server: the rows of `analysis/geo/data/naturalearth-populated-places.txt`. No answer says how many they are. */
export const CITIES = 7342;
export const BUILT_IN_WHAT = `Named entity recognition (NER) with rules and a list of ${group(CITIES)} cities from Natural Earth, which is in the public domain. No model to download, nothing to agree to.`;

/** What a screen reader calls the sample and the table of what is in it. */
export const SAMPLE_NAME = "The sample, with its sentences numbered and its places, dates and money marked. The arrow keys move from one mark to the next.";
export const FOUND_NAME = "What the server finds with no model. The arrow keys move from one item to the next.";

/** What a row of the first card is about. */
export type RowKind = "sentence" | MarkKind;

/** One row of the first card: its label and what was found, each item with the index of its mark. The count of the sentences has no mark of its own: it stands for every number in the text. */
export interface Row {
  kind: RowKind;
  label: string;
  items: { text: string; mark: number | null }[];
}

/** What a row with nothing in it says. */
export const NONE = "none in this sample";

/** The four rows of the first card, in the order they come in. */
export function rowsOf(found: Found): Row[] {
  const of = (kind: MarkKind): Row["items"] => found.marks.flatMap((m, i) => (m.kind === kind ? [{ text: m.item, mark: i }] : []));
  const n = found.sentences.length;
  return [
    { kind: "sentence", label: "Sentences", items: n ? [{ text: group(n), mark: null }] : [] },
    { kind: "place", label: "Places", items: of("place") },
    { kind: "date", label: "Dates", items: of("date") },
    { kind: "money", label: "Money", items: of("money") },
  ];
}

/** How many places the reading line names before it counts the rest. */
const NAMED = 5;

/** The reading line's sentence for each row as it comes in. */
export function rowSays(found: Found): string[] {
  const names = [...new Set(found.marks.filter((m) => m.kind === "place").map((m) => m.written))];
  const count = (kind: MarkKind): number => found.marks.filter((m) => m.kind === kind).length;
  const shown = names.length > NAMED ? [...names.slice(0, NAMED), `${names.length - NAMED} more`] : names;
  return [
    `The rules find ${counted(found.sentences.length, "sentence")}.`,
    names.length ? `The list of cities has ${listed(shown)}.` : "The list of cities has no place in this sample.",
    `The rules read ${count("date") ? counted(count("date"), "date") : "no date"}.`,
    `The rules read ${count("money") ? counted(count("money"), "amount of money", "amounts of money") : "no amount of money"}.`,
  ];
}

/** What a mark or its item reads as, for the line a screen reader hears when it is pointed at. */
export function markReads(found: Found, mark: number | null): string {
  if (mark === null) return found.sentences.length === 1 ? "One sentence." : `${group(found.sentences.length)} sentences, each with its number before it.`;
  const m = found.marks[mark];
  return `${m.item}: ${{ place: "a place", date: "a date", money: "an amount of money" }[m.kind]}.`;
}

/** A stretch of the sample to draw: the number of the sentence that starts with it, and the marks over it, by index. */
export interface Piece {
  text: string;
  sentence: number | null;
  marks: number[];
  /** The marks that start with this stretch, whose kinds are written under it. */
  starts: number[];
}

/** The sample cut at every place where a sentence or a mark starts or ends, so that marks may overlap. */
export function piecesOf(found: Found): Piece[] {
  const bytes = enc.encode(found.text);
  const cuts = new Set([0, bytes.length]);
  for (const s of found.sentences) cuts.add(s.start).add(s.end);
  for (const m of found.marks) cuts.add(m.start).add(m.end);
  const at = [...cuts].sort((a, b) => a - b);
  return at.slice(0, -1).map((start, i) => {
    const end = at[i + 1];
    const over = found.marks.flatMap((m, k) => (m.start <= start && end <= m.end ? [k] : []));
    return {
      text: spanDecoder.decode(bytes.subarray(start, end)),
      sentence: found.sentences.find((s) => s.start === start)?.n ?? null,
      marks: over,
      starts: over.filter((k) => found.marks[k].start === start),
    };
  });
}

/** One row of the embeddings card's table. */
export interface Score {
  n: number;
  /** The sentence's first words. */
  words: string;
  /** The cosine to three decimals. */
  cosine: string;
  /** The length of the bar, from 0 to 1. */
  share: number;
  closest: boolean;
}

/** A row of a key: a tag or a label, and what it means, or "" for one the page has no words for. */
export interface Meaning {
  term: string;
  meaning: string;
}

/** The table behind "Every word": its columns, and its rows under each sentence's name. */
export interface Every {
  head: string[];
  groups: { title: string; rows: string[][] }[];
}

/** What a model found, as its card shows it: `line` first, then the parts of its kind. `says` is the reading line's sentence for it. */
export type Result =
  | { kind: "embeddings"; line: string; says: string; rows: Score[] }
  | { kind: "pos"; line: string; says: string; pairs: { word: string; tag: string }[]; key: Meaning[]; every: Every }
  | { kind: "dependencies"; line: string; says: string; tree: TreeLine[] | null; key: Meaning[]; every: Every }
  | { kind: "lemmas"; line: string; says: string; rows: { word: string; lemma: string }[]; every: Every };

export const EVERY_WORD = "Every word";
export const CLOSEST = "closest";
export const SCORE_HEAD = ["Sentence", "Cosine similarity"];
export const PAIRS_NAME = "The first sentence, each word with its tag";
export const TREE_NAME = "The first sentence as a tree";
export const TAG_HEAD = ["Tag", "Meaning"];
export const LABEL_HEAD = ["Label", "Meaning"];
export const LEMMA_HEAD = ["Word", "Lemma"];
export const NO_QUESTION = "Type a question into the box above and click Run.";
export const NO_WORD = "The server finds no word in this sample, so there is nothing for the model to read.";
export const NOT_A_TREE = "The model's answer for this sentence is not a tree.";

/** Why a loaded model is not tried on the sample, or "": every model needs a word to read, and the embeddings one a question too. */
export function notTried(kind: Kind, question: string, found: Found): string {
  if (!found.words) return NO_WORD;
  return kind === "embeddings" && !question ? NO_QUESTION : "";
}

/** How many characters of a sentence a row of the embeddings table shows, so that it stays on one line. */
export const FIRST_WORDS = 48;

/** The first words of a sentence, cut at a space with an ellipsis; one word longer than the row is cut inside. */
export function firstWords(sentence: string, most = FIRST_WORDS): string {
  const all = [...sentence];
  if (all.length <= most) return sentence;
  const head = all.slice(0, most).join("");
  const space = head.lastIndexOf(" ");
  return `${(space > most / 2 ? head.slice(0, space) : head).replace(/[\s.,;:!?]+$/, "")}\u2026`;
}

/** A cosine to three decimals, a zero without a sign. */
function three(c: number): string {
  const s = c.toFixed(3);
  return s === "-0.000" ? "0.000" : s;
}

/**
 * The embeddings card's result: the cosine of the question's vector to
 * each sentence's. Sentences whose scores read the same to three
 * decimals tie. The answer holds the question's vector first.
 */
export function scored(question: string, sentences: readonly Sentence[], answer: ModelInferResponse): Result {
  const [q, ...rest] = vectorsOf(answer, sentences.length + 1);
  const cosines = rest.map((v) => cosine(q, v));
  const best = three(Math.max(...cosines));
  const rows = sentences.map((s, i): Score => ({ n: s.n, words: firstWords(s.text), cosine: three(cosines[i]), share: Math.min(1, Math.max(0, cosines[i])), closest: three(cosines[i]) === best }));
  const won = rows.filter((r) => r.closest).map((r) => String(r.n));
  // A question with no word the model knows has a vector of zeros, which is close to nothing.
  const line = q.every((x) => x === 0) ? "The model found no word that it knows in the question, so every score is 0." : `"${question}" is closest to ${won.length === 1 ? "sentence" : "sentences"} ${listed(won)}.`;
  return { kind: "embeddings", line, says: line, rows: q.every((x) => x === 0) ? rows.map((r) => ({ ...r, closest: false })) : rows };
}

/** How many numbers each vector of an answer has. */
export function widthOf(answer: ModelInferResponse): number {
  return Number(answer.outputs[0]?.shape[1] ?? 0n);
}

/** The words by the sentence they are in, for "Every word"; words outside every sentence come last. */
function grouping(words: readonly Word[], sentences: readonly Sentence[], cells: (w: Word) => string[]): Every["groups"] {
  const groups = sentences.map((s) => ({ title: `Sentence ${s.n}`, rows: words.filter((w) => w.sentence === s.n).map((w) => [String(w.n), w.text, ...cells(w)]) }));
  const outside = words.filter((w) => w.sentence === 0).map((w) => [String(w.n), w.text, ...cells(w)]);
  return outside.length ? [...groups, { title: "In no sentence", rows: outside }] : groups;
}

/** Each term once, in the order it first comes, with its meaning. */
function keyOf(terms: readonly string[], meanings: Readonly<Record<string, string>>): Meaning[] {
  return [...new Set(terms)].filter(Boolean).map((term) => ({ term, meaning: Object.hasOwn(meanings, term) ? meanings[term] : "" }));
}

/** The words of an answer with what the model said of each, by the word's index. */
function readWords<T>(typed: TypedDocumentResult, id: string, read: (a: TypedAnnotation) => [number, T] | null): { sentences: Sentence[]; words: Word[]; said: Map<number, T> } {
  const sentences = sentencesOf(typed);
  const words = wordsOf(typed, sentences);
  const said = new Map<number, T>();
  for (const a of asked(typed, id)) {
    const one = read(a);
    if (one && one[0] < words.length) said.set(...one);
  }
  return { sentences, words, said };
}

/** The part-of-speech card's result: the first sentence's words over their tags, a key, and every word's tag. */
export function taggedWords(typed: TypedDocumentResult): Result {
  const { sentences, words, said } = readWords(typed, "turbo:pos", (a) => (a.value.case === "posTag" ? [a.value.value.targetIndex, a.value.value.tag] : null));
  const tag = (w: Word): string => said.get(w.n - 1) ?? "";
  const pairs = words.filter((w) => w.sentence === 1).map((w) => ({ word: w.text, tag: tag(w) }));
  return {
    kind: "pos",
    line: "The first sentence, with the model's tag under each word.",
    says: `The model has a tag for ${said.size === words.length ? "each of the" : `${group(said.size)} of the`} ${counted(words.length, "word")}.`,
    pairs,
    key: keyOf(pairs.map((p) => p.tag), PENN),
    every: { head: ["#", "Word", "Tag"], groups: grouping(words, sentences, (w) => [tag(w)]) },
  };
}

/** The word a word depends on, by its index in the whole sample, or null for a root; and how. */
export interface Arc {
  head: number | null;
  relation: string;
}

/** One line of a tree: the branch drawn before the word, the word and its label. */
export interface TreeLine {
  branch: string;
  word: string;
  label: string;
}

/**
 * The words of one sentence as a tree, the root first and under each
 * word its dependents in the text's order. Null when the answer is no
 * tree, which is when not every word hangs on one root: there is no
 * root or there are two, a word has no answer or a head outside the
 * sentence, or words hang on each other in a circle.
 */
export function treeOf(words: readonly Word[], arcs: ReadonlyMap<number, Arc>): TreeLine[] | null {
  const under = new Map<number | null, Word[]>();
  for (const w of words) {
    const arc = arcs.get(w.n - 1);
    if (arc) under.set(arc.head, [...(under.get(arc.head) ?? []), w]);
  }
  const root = under.get(null)?.[0];
  if (!root) return null;
  const lines: TreeLine[] = [];
  const walk = (w: Word, branch: string, rest: string): void => {
    lines.push({ branch, word: w.text, label: arcs.get(w.n - 1)?.relation ?? "" });
    const next = under.get(w.n - 1) ?? [];
    next.forEach((d, i) => {
      const last = i === next.length - 1;
      walk(d, `${rest}${last ? "\u2514\u2500 " : "\u251c\u2500 "}`, `${rest}${last ? "   " : "\u2502  "}`);
    });
  };
  walk(root, "", "");
  return lines.length === words.length ? lines : null;
}

/** The tree's lines as text, the labels in one column two spaces after the longest branch and word. */
export function treeText(lines: readonly TreeLine[]): string[] {
  const long = (l: TreeLine): number => [...l.branch, ...l.word].length;
  const column = Math.max(...lines.map(long)) + 2;
  return lines.map((l) => `${l.branch}${l.word}${" ".repeat(column - long(l))}${l.label}`.trimEnd());
}

/** The dependencies card's result: the first sentence as a tree, a key, and every word with the one it depends on. */
export function parsedWords(typed: TypedDocumentResult): Result {
  const { sentences, words, said } = readWords<Arc>(typed, "turbo:dependencies", (a) => (a.value.case === "dependency" ? [a.value.value.targetIndex, { head: a.value.value.headIndex ?? null, relation: a.value.value.relation }] : null));
  const tree = treeOf(words.filter((w) => w.sentence === 1), said);
  const on = (w: Word): string => {
    const arc = said.get(w.n - 1);
    if (!arc) return "";
    if (arc.head === null) return "none";
    const head = words[arc.head];
    return head ? `${head.text} (${head.n})` : "";
  };
  return {
    kind: "dependencies",
    line: tree ? "The first sentence as a tree: each word under the word it depends on." : NOT_A_TREE,
    says: tree ? `The first sentence hangs on the word "${tree[0].word}".` : NOT_A_TREE,
    tree,
    key: keyOf((tree ?? []).map((l) => l.label), RELATIONS),
    every: { head: ["#", "Word", "Depends on", "Label"], groups: grouping(words, sentences, (w) => [on(w), said.get(w.n - 1)?.relation ?? ""]) },
  };
}

/** The lemmas card's result: the words that are not in their dictionary form, capitals aside, and every word's lemma. */
export function lemmaWords(typed: TypedDocumentResult): Result {
  const { sentences, words, said } = readWords(typed, "turbo:lemmas", (a) => (a.value.case === "lemma" ? [a.value.value.targetIndex, a.value.value.lemma] : null));
  const lemma = (w: Word): string => said.get(w.n - 1) ?? "";
  const rows = words.filter((w) => lemma(w) && lemma(w).toLowerCase() !== w.text.toLowerCase()).map((w) => ({ word: w.text, lemma: lemma(w) }));
  const [n, m] = [group(rows.length), counted(words.length, "word")];
  const line = !rows.length ? `None of the ${m} differs from its dictionary form.` : `${n} of ${m} ${rows.length === 1 ? "is not in its" : "are not in their"} dictionary form.`;
  return { kind: "lemmas", line, says: line, rows, every: { head: ["#", "Word", "Lemma"], groups: grouping(words, sentences, (w) => [lemma(w)]) } };
}
