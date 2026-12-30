// The story of `run graph`, "the score": a document graph drawn as a
// page of music. The bytes of the text run from left to right, each
// layer is one lane, and marks that stand one above the other are at
// the same place in the text. This turns the final answer of
// `AnalyzeDocumentProgressive` into lanes, their items and sub-rows, the
// links between items, the two tables, the reading lines and the
// frames. Pure: no page, tested under Node (test/vizscorestory.test.ts).

import { LayerWireStatus, type TypedAnnotation, type TypedDocumentResult } from "../gen/turbo_typed_annotations_pb.js";
import { list } from "./cutstory.js";
import { isDoubtful } from "./entities.js";
import { spanDecoder } from "./units.js";

/** How each layer is drawn; a layer this module does not know is `other`. */
export type LaneKind = "structure" | "sentences" | "tokens" | "boundaries" | "entities" | "subwords" | "chunks" | "levels" | "embeddings" | "other";

/** The stripes a vector's strip has: each the mean of an equal share of its numbers. */
export const STRIPES = 64;

/** The longest text a cell of the items table shows before it is cut. */
export const CUT_AT = 40;

/** What the reading line says when nothing is pointed at. */
export const IDLE = "Point at an annotation to see what it refers to in the other layers.";

/** One layer as the answer lists it (`LayerInfo` of the complete event). */
export interface LayerFact {
  layer: string;
  instance: string;
  status: LayerWireStatus;
  annotator: string;
  version: string;
  /** The model that wrote it, `""` for a layer no model wrote. */
  model: string;
  items: number;
}

/** What the story is made from: the text as sent, the graph's length, the layers and the typed projection. */
export interface ScoreInput {
  text: string;
  graphBytes: number;
  layers: LayerFact[];
  typed: TypedDocumentResult;
}

/** One mark: its item number, bytes `[start, end)`, sub-row and value. */
export interface Item {
  i: number;
  start: number;
  end: number;
  row: number;
  value: TypedAnnotation["value"];
  /** A boundary's tick, from 0 to 1 of the largest cost in its layer; 0 is drawn as a ring. */
  height?: number;
  /** A vector's stripes, each from 0 (lightest) to 1 (darkest) over the whole layer. */
  shades?: number[];
  /** The score of a doubtful name (`isDoubtful` of entities.ts); no other item has it. */
  lowScore?: number;
  /** The reported score, for distinguishing overlapping readings. */
  score?: number;
}

export interface Lane {
  id: string;
  instance: string;
  kind: LaneKind;
  annotator: string;
  version: string;
  model: string;
  /** The items the answer lists for the layer. */
  count: number;
  /** "" for a layer that is OK, else its status in words. */
  status: string;
  /** The layers it was made from, as the provenance names them. */
  reads: string[];
  rows: number;
  items: Item[];
}

/** One frame: how many lanes are in, the lane that comes in now, and the lanes and text it was made from. */
export interface Frame {
  says: string;
  lanes: number;
  adding: number | null;
  sources: number[];
  fromText: boolean;
}

/** An item by its lane and number. */
export interface Ref {
  lane: number;
  i: number;
}

export interface Score {
  text: string;
  /** The text in UTF-8, which every span counts in. */
  utf8: Uint8Array;
  graphBytes: number;
  lanes: Lane[];
  total: number;
  /** Each paragraph's bytes. */
  paragraphs: { start: number; end: number }[];
  /** Where a faint guide stands: the middle of each break between paragraphs. */
  guides: number[];
  frames: Frame[];
  summary: string;
}

const KINDS: Record<string, LaneKind> = {
  "turbo:structure": "structure",
  "turbo:sentences": "sentences",
  "turbo:tokens": "tokens",
  "turbo:boundaries": "boundaries",
  "turbo:entities": "entities",
  "turbo:subwords": "subwords",
  "turbo:chunks": "chunks",
  "turbo:levels": "levels",
};

/** How a layer id is drawn. */
export function kindOf(id: string): LaneKind {
  return KINDS[id] ?? (id.startsWith("turbo:embeddings") ? "embeddings" : "other");
}

/** Groups a whole number in threes with commas: 11591 is "11,591". */
export function grouped(n: number): string {
  return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

/** A count and its noun: every count the block prints is grouped by `grouped`. */
const plural = (n: number, one: string, many: string): string => `${grouped(n)} ${n === 1 ? one : many}`;
const article = (word: string): string => (/^[aeiou]/i.test(word) ? `an ${word}` : `a ${word}`);

/** `turbo:view` is the text itself; every other layer by its id. */
export function sourceName(layer: string): string {
  return layer === "turbo:view" ? "the text" : layer;
}

/** The words of a status that is not OK. */
export function statusWords(status: LayerWireStatus): string {
  if (status === LayerWireStatus.OK) return "";
  if (status === LayerWireStatus.SKIPPED) return "skipped";
  if (status === LayerWireStatus.FAILED) return "failed";
  return "not reported";
}

/** The depth of each item in the tree its `parent` links make: a root is 0. A link that loops or points nowhere ends the walk. */
function depths(parents: (number | undefined)[]): number[] {
  return parents.map((_, k) => {
    let d = 0;
    let at = parents[k];
    const seen = new Set<number>([k]);
    while (at !== undefined && at >= 0 && at < parents.length && !seen.has(at)) {
      seen.add(at);
      d++;
      at = parents[at];
    }
    return d;
  });
}

/** The parent of a structure block, level unit or chunk; undefined for a root and any other item. */
function parentOf(v: TypedAnnotation["value"]): number | undefined {
  if (v.case === "structure" || v.case === "levelUnit" || v.case === "chunk") return v.value.parentIndex;
  return undefined;
}

/** The paragraphs of the text in bytes: the runs between line breaks. */
function paragraphsOf(utf8: Uint8Array): { start: number; end: number }[] {
  const out: { start: number; end: number }[] = [];
  let start = -1;
  for (let b = 0; b <= utf8.length; b++) {
    const brk = b === utf8.length || utf8[b] === 0x0a;
    if (!brk && start < 0) start = b;
    if (brk && start >= 0) {
      out.push({ start, end: b });
      start = -1;
    }
  }
  return out;
}

/** The lanes of an answer, one per layer, in the graph's order. */
function lanesOf(input: ScoreInput): Lane[] {
  const reads = new Map<string, string[]>();
  for (const p of input.typed.provenance) if (!reads.has(p.layer)) reads.set(p.layer, p.reads.map((r) => r.layer));
  const lanes: Lane[] = input.layers.map((fact) => {
    const kind = kindOf(fact.layer);
    const status = statusWords(fact.status);
    const typed = input.typed.layers.filter((l) => l.id === fact.layer);
    const layer = typed.find((l) => l.instance === fact.instance) ?? typed[0];
    const items: Item[] = status
      ? []
      : (layer?.annotations ?? []).map((a, i) => ({ i, start: a.spans[0]?.start ?? 0, end: a.spans[a.spans.length - 1]?.end ?? 0, row: 0, value: a.value, ...(kind === "entities" ? { score: a.probability } : {}), ...(isDoubtful(fact.annotator, a.probability) ? { lowScore: a.probability } : {}) }));
    return { id: fact.layer, instance: fact.instance, kind, annotator: fact.annotator, version: fact.version, model: fact.model, count: fact.items, status, reads: reads.get(fact.layer) ?? [], rows: 1, items };
  });
  for (const lane of lanes) {
    if (lane.kind === "structure" || lane.kind === "levels") {
      const d = depths(lane.items.map((it) => parentOf(it.value)));
      lane.items.forEach((it, k) => (it.row = d[k]));
      lane.rows = Math.max(1, ...d.map((x) => x + 1));
    } else if (lane.kind === "entities") {
      // Lay out half-open spans in start order without renumbering the
      // annotations. Equal spans also need separate pointer targets.
      const ends: number[] = [];
      for (const it of [...lane.items].sort((a, b) => a.start - b.start || a.i - b.i)) {
        const free = ends.findIndex((end) => end <= it.start);
        it.row = free < 0 ? ends.length : free;
        ends[it.row] = it.end;
      }
      lane.rows = Math.max(1, ends.length);
    } else if (lane.kind === "chunks") {
      // One sub-row per level, the parent on top.
      const levels = [...new Set(lane.items.map((it) => (it.value.case === "chunk" ? it.value.value.level : 0)))].sort((a, b) => b - a);
      lane.items.forEach((it) => (it.row = levels.indexOf(it.value.case === "chunk" ? it.value.value.level : 0)));
      lane.rows = Math.max(1, levels.length);
    } else if (lane.kind === "boundaries") {
      const cost = (it: Item): number => (it.value.case === "boundary" ? Math.max(0, it.value.value.cost) : 0);
      const most = Math.max(0, ...lane.items.map(cost));
      for (const it of lane.items) it.height = most > 0 ? cost(it) / most : 0;
    }
  }
  // A vector stands under its chunk, on the chunk's sub-row; its stripes share one scale over the layer.
  const chunks = lanes.find((l) => l.kind === "chunks");
  for (const lane of lanes.filter((l) => l.kind === "embeddings")) {
    lane.rows = chunks?.rows ?? 1;
    const means = lane.items.map((it) => stripesOf(it.value.case === "vector" ? it.value.value.values : []));
    const all = means.flat();
    const [lo, hi] = [Math.min(...all), Math.max(...all)];
    lane.items.forEach((it, k) => {
      it.row = chunks?.items[targetOf(it)]?.row ?? 0;
      it.shades = means[k].map((m) => (hi > lo ? (m - lo) / (hi - lo) : 0.5));
    });
  }
  return lanes;
}

/** The chunk a vector belongs to: its `target_index`, which is its own number in the lesson's graphs. */
function targetOf(it: Item): number {
  return it.value.case === "vector" ? it.value.value.targetIndex : it.i;
}

/** A vector's numbers as `STRIPES` means, each over an equal share of them (fewer stripes for a shorter vector). */
export function stripesOf(values: number[]): number[] {
  const n = Math.min(STRIPES, values.length);
  const out: number[] = [];
  for (let k = 0; k < n; k++) {
    const [a, b] = [Math.floor((k * values.length) / n), Math.floor(((k + 1) * values.length) / n)];
    let sum = 0;
    for (let j = a; j < b; j++) sum += values[j];
    out.push(sum / (b - a));
  }
  return out;
}

/** The whole score of an answer. */
export function scoreOf(input: ScoreInput): Score {
  const utf8 = new TextEncoder().encode(input.text);
  const lanes = lanesOf(input);
  const paragraphs = paragraphsOf(utf8);
  const guides = paragraphs.slice(1).map((p, k) => (paragraphs[k].end + p.start) / 2);
  const total = input.layers.reduce((s, l) => s + l.items, 0);
  const s: Score = { text: input.text, utf8, graphBytes: input.graphBytes, lanes, total, paragraphs, guides, frames: [], summary: "" };
  s.summary = `${plural(lanes.length, "layer", "layers")} over ${grouped(utf8.length)} bytes of text: ${plural(total, "annotation", "annotations")}. The graph is ${grouped(input.graphBytes)} bytes.`;
  s.frames = framesOf(s);
  return s;
}

/** The text of bytes `[start, end)`. */
export function textOf(s: Score, start: number, end: number): string {
  return spanDecoder.decode(s.utf8.subarray(Math.max(0, start), Math.min(s.utf8.length, end)));
}

/** A text cut after `CUT_AT` characters, with "..." where it was cut. */
export function cut(text: string): string {
  const chars = [...text];
  return chars.length > CUT_AT ? `${chars.slice(0, CUT_AT).join("")}...` : text;
}

/** How many names of a lane are read as places: its locations, without the doubtful ones. */
const placesIn = (lane: Lane): number => lane.items.filter((it) => it.value.case === "entity" && it.value.value.kind === "location" && it.lowScore === undefined).length;

/** What one annotation of a lane is, for the narration: a clause, or "" for a layer this module does not know. */
export function whatItemIs(lane: Lane): string {
  switch (lane.kind) {
    case "structure":
      return "a section, a heading or a paragraph";
    case "sentences":
      return "a sentence";
    case "tokens":
      return "a word";
    case "boundaries":
      return "the cost of a cut after a sentence";
    case "entities":
      return lane.items.length && placesIn(lane) === lane.items.length ? "the name of a place" : "a name";
    case "subwords":
      return "a word, part of a word or punctuation, as the model reads it";
    case "chunks":
      return "a passage that gets a vector";
    case "levels":
      return "a level of the document's outline";
    case "embeddings": {
      const first = lane.items.find((it) => it.value.case === "vector");
      const dim = first?.value.case === "vector" ? first.value.value.dim || first.value.value.values.length : 0;
      return `a vector of ${grouped(dim)} numbers`;
    }
    default:
      return "";
  }
}

/** The layers a lane was made from, in words: "the text and turbo:tokens". */
export function madeFrom(lane: Lane): string {
  return list(lane.reads.map(sourceName));
}

/** The two sentences a lane's frame says, which the layers table reads too. */
export function laneSays(lane: Lane): string {
  const what = whatItemIs(lane);
  const count = plural(lane.count, "annotation", "annotations");
  const places = what === "a name" ? placesIn(lane) : 0;
  const some = places ? `, ${grouped(places)} of them read as ${places === 1 ? "a place" : "places"}` : "";
  const items = !what ? `${count}.` : lane.count === 1 ? `${count}, ${what}.` : `${count}, each ${what}${some}.`;
  const first = lane.status ? `The step ${lane.annotator} did not write the layer ${lane.id}: its status is ${lane.status}, and its row is empty.` : `The step ${lane.annotator} wrote the layer ${lane.id}: ${items}`;
  return lane.reads.length ? `${first} It was made from ${madeFrom(lane)}.` : first;
}

/** The frames: the text alone, one per layer in the graph's order, then the finished score. */
function framesOf(s: Score): Frame[] {
  const index = new Map(s.lanes.map((l, k) => [l.id, k] as const));
  const frames: Frame[] = [{ says: `The text as it was sent: ${grouped(s.utf8.length)} bytes. Every layer is a list of annotations on these bytes.`, lanes: 0, adding: null, sources: [], fromText: false }];
  s.lanes.forEach((lane, k) => {
    const sources = lane.reads.map((r) => index.get(r)).filter((x): x is number => x !== undefined && x < k);
    frames.push({ says: laneSays(lane), lanes: k + 1, adding: k, sources, fromText: lane.reads.includes("turbo:view") });
  });
  frames.push({ says: `${plural(s.lanes.length, "layer", "layers")} over one text: ${plural(s.total, "annotation", "annotations")}. ${IDLE}`, lanes: s.lanes.length, adding: null, sources: [], fromText: false });
  return frames;
}

// The links between items.

/** The first lane of a kind, or -1. */
export function laneOf(s: Score, kind: LaneKind): number {
  return s.lanes.findIndex((l) => l.kind === kind && !l.status);
}

const item = (s: Score, r: Ref): Item | undefined => s.lanes[r.lane]?.items[r.i];

/** The level-0 chunk (the lowest level there is) that holds sentence `k`, or -1. */
function chunkOfSentence(s: Score, k: number): number {
  const lane = s.lanes[laneOf(s, "chunks")];
  if (!lane) return -1;
  const levels = lane.items.map((it) => (it.value.case === "chunk" ? it.value.value.level : 0));
  const low = Math.min(...levels);
  return lane.items.findIndex((it, j) => levels[j] === low && it.value.case === "chunk" && it.value.value.sentenceStart <= k && k < it.value.value.sentenceEnd);
}

/** The vector of chunk `c`, or -1. */
function vectorOfChunk(s: Score, c: number): number {
  const lane = s.lanes[laneOf(s, "embeddings")];
  return lane ? lane.items.findIndex((it) => targetOf(it) === c) : -1;
}

/** The sentence of token `t`, or -1. */
function sentenceOfToken(s: Score, t: number): number {
  const v = s.lanes[laneOf(s, "tokens")]?.items[t]?.value;
  return v?.case === "token" ? (v.value.sentenceIndex ?? -1) : -1;
}

/**
 * The tokens an entity or a subword names. A subword names its token
 * only when its bytes lie inside that token's: a piece that lies in no
 * word (the `#` of a heading, a full stop) is stored with the token
 * before it, and is in no word.
 */
function tokensOfItem(s: Score, r: Ref): number[] {
  const it = item(s, r);
  const v = it?.value;
  if (v?.case === "entity") return Array.from({ length: Math.max(0, v.value.tokenEnd - v.value.tokenStart) }, (_, k) => v.value.tokenStart + k);
  if (it && v?.case === "subword") return inWord(s, it) ? [v.value.tokenIndex!] : [];
  return [];
}

/** True when a subword's bytes lie inside the bytes of the token the graph names for it. */
function inWord(s: Score, it: Item): boolean {
  if (it.value.case !== "subword" || it.value.value.tokenIndex === undefined) return false;
  const t = s.lanes[laneOf(s, "tokens")]?.items[it.value.value.tokenIndex];
  return !!t && t.start <= it.start && it.end <= t.end;
}

/** The sentence that holds byte `b`, as the column reading finds it, or -1. */
function sentenceAt(s: Score, b: number): number {
  const lane = s.lanes[laneOf(s, "sentences")];
  return (lane && innermost(lane, b)?.i) ?? -1;
}

/** The pieces of a chain, by kind: what an item leads to. */
interface Chain {
  tokens: number[];
  sentences: number[];
  chunks: number[];
  vectors: number[];
  blocks: number[];
  units: number[];
}

const uniq = (xs: number[]): number[] => [...new Set(xs.filter((x) => x >= 0))];

function chainParts(s: Score, r: Ref): Chain {
  const c: Chain = { tokens: [], sentences: [], chunks: [], vectors: [], blocks: [], units: [] };
  const it = item(s, r);
  if (!it) return c;
  const v = it.value;
  const down = (sentences: number[]): void => {
    c.sentences = uniq(sentences);
    c.chunks = uniq(c.sentences.map((k) => chunkOfSentence(s, k)));
    c.vectors = uniq(c.chunks.map((k) => vectorOfChunk(s, k)));
  };
  switch (v.case) {
    case "entity":
      c.tokens = tokensOfItem(s, r);
      down(c.tokens.map((t) => sentenceOfToken(s, t)));
      break;
    case "subword":
      // A piece in no word finds its sentence by its own bytes.
      c.tokens = tokensOfItem(s, r);
      down(c.tokens.length ? c.tokens.map((t) => sentenceOfToken(s, t)) : [sentenceAt(s, it.start)]);
      break;
    case "token":
      down([v.value.sentenceIndex ?? -1]);
      break;
    case "sentence":
      down([r.i]);
      c.sentences = [];
      break;
    case "boundary":
      c.sentences = [v.value.sentenceIndex];
      break;
    case "chunk":
      c.sentences = Array.from({ length: Math.max(0, v.value.sentenceEnd - v.value.sentenceStart) }, (_, k) => v.value.sentenceStart + k);
      c.chunks = v.value.parentIndex === undefined ? [] : [v.value.parentIndex];
      c.vectors = uniq([vectorOfChunk(s, r.i)]);
      break;
    case "vector":
      c.chunks = [targetOf(it)];
      break;
    case "structure":
      c.blocks = v.value.parentIndex === undefined ? [] : [v.value.parentIndex];
      break;
    case "levelUnit":
      if (v.value.kind === "chunk") c.chunks = [v.value.unitIndex];
      else if (v.value.kind !== "document") c.blocks = [v.value.unitIndex];
      c.units = v.value.parentIndex === undefined ? [] : [v.value.parentIndex];
      break;
  }
  return c;
}

/** What pointing at an item lights besides itself, as refs to items that exist. */
export function chainOf(s: Score, r: Ref): Ref[] {
  const c = chainParts(s, r);
  const out: Ref[] = [];
  const add = (kind: LaneKind, is: number[]): void => {
    const lane = laneOf(s, kind);
    if (lane < 0) return;
    for (const i of is) if (s.lanes[lane].items[i]) out.push({ lane, i });
  };
  add("tokens", c.tokens);
  add("sentences", c.sentences);
  add("chunks", c.chunks);
  add("embeddings", c.vectors);
  add("structure", c.blocks);
  add("levels", c.units);
  return out;
}

/** "token 10" or "tokens 53 and 54". */
const numbered = (one: string, many: string, is: number[]): string => `${is.length === 1 ? one : many} ${list(is)}`;
/** "sentence 4", "sentences 0 and 1" or "sentences 2 to 4", for a run of numbers. */
const run = (one: string, many: string, is: number[]): string => (is.length === 1 ? `${one} ${is[0]}` : is.length === 2 ? `${many} ${is[0]} and ${is[1]}` : `${many} ${is[0]} to ${is[is.length - 1]}`);
const quoted = (s: Score, kind: LaneKind, is: number[]): string => {
  const lane = s.lanes[laneOf(s, kind)];
  return is.map((i) => `"${textOf(s, lane.items[i].start, lane.items[i].end)}"`).join(", ");
};
const bytesWords = (it: Item): string => `bytes ${it.start} to ${it.end}`;

/** "in sentence 6, in chunk 3, which has vector 3", the tail every reading down the chain shares. */
function downWords(c: Chain): string[] {
  const out: string[] = [];
  if (c.sentences.length) out.push(`in ${numbered("sentence", "sentences", c.sentences)}`);
  if (c.chunks.length) out.push(`in ${numbered("chunk", "chunks", c.chunks)}${c.vectors.length ? `, which ${c.vectors.length === 1 ? "has" : "have"} ${numbered("vector", "vectors", c.vectors)}` : ""}`);
  return out;
}

/** What a block or a unit is: "block 3, a section". */
function blockWords(s: Score, k: number): string {
  const v = s.lanes[laneOf(s, "structure")]?.items[k]?.value;
  return v?.case === "structure" ? `block ${k}, ${article(v.value.kind)}` : `block ${k}`;
}

function unitWords(s: Score, k: number): string {
  const v = s.lanes[laneOf(s, "levels")]?.items[k]?.value;
  return v?.case === "levelUnit" ? `unit ${k}, ${article(v.value.kind)}` : `unit ${k}`;
}

/**
 * What an item holds of its own, beside its bytes and its links: the
 * words the reading line says it in, and the column `details` of the
 * items table. "" for a kind whose items hold nothing of their own (a
 * sentence, a token and a subword are their bytes).
 */
export function holdsOf(it: Item): string {
  const v = it.value;
  switch (v.case) {
    case "structure":
    case "levelUnit":
      return article(v.value.kind);
    case "entity":
      return `${article(v.value.kind)}${it.lowScore === undefined ? "" : `, with a score of only ${it.lowScore.toFixed(2)}`}`;
    case "boundary":
      return `a cut here costs ${v.value.cost} (${v.value.reason})`;
    case "chunk":
      return `${plural(v.value.modelTokens, "token", "tokens")} of the model${v.value.overBudget ? ", over the budget" : ""}`;
    case "vector":
      return plural(v.value.dim || v.value.values.length, "number", "numbers");
    default:
      return "";
  }
}

/** The reading line for an item. */
export function itemReads(s: Score, r: Ref): string {
  const lane = s.lanes[r.lane];
  const it = item(s, r);
  if (!lane || !it) return IDLE;
  const c = chainParts(s, r);
  const v = it.value;
  const holds = holdsOf(it);
  const text = `"${textOf(s, it.start, it.end)}"`;
  const tail = (parts: string[]): string => (parts.length ? `: ${parts.join(", ")}.` : ".");
  switch (v.case) {
    case "entity":
    case "subword": {
      const head = `${v.case === "entity" ? "Entity" : "Subword"} ${r.i}, ${text}, ${bytesWords(it)}`;
      const toks = c.tokens.length && laneOf(s, "tokens") >= 0 ? [`${numbered("token", "tokens", c.tokens)} (${quoted(s, "tokens", c.tokens.filter((t) => s.lanes[laneOf(s, "tokens")].items[t]))})`] : [];
      const word = v.case === "subword" && !c.tokens.length ? ["in no word"] : [];
      const reading = v.case === "entity" && lane.rows > 1 ? [`${v.value.kind}${it.score ? `, score ${it.score.toFixed(2)}` : ""}`] : [];
      return head + tail([...reading, ...toks, ...word, ...downWords(c)]);
    }
    case "token":
      return `Token ${r.i}, ${text}, ${bytesWords(it)}` + tail(downWords(c));
    case "sentence":
      return `Sentence ${r.i}, ${bytesWords(it)}` + tail(downWords({ ...c, sentences: [] }));
    case "boundary":
      return `Boundary ${r.i}, after sentence ${v.value.sentenceIndex}: ${holds}.`;
    case "chunk": {
      const parts = [run("sentence", "sentences", c.sentences.length ? c.sentences : [v.value.sentenceStart]), holds];
      if (v.value.parentIndex !== undefined) parts.push(`under chunk ${v.value.parentIndex}`);
      const vec = c.vectors.length ? ` It has vector ${c.vectors[0]}.` : "";
      return `Chunk ${r.i}, ${bytesWords(it)}: ${parts.join(", ")}.${vec}`;
    }
    case "vector":
      return `Vector ${r.i}, ${holds}: the vector of chunk ${targetOf(it)}.`;
    case "structure":
      return `Block ${r.i}, ${holds}, ${bytesWords(it)}` + (v.value.parentIndex === undefined ? "." : `: inside ${blockWords(s, v.value.parentIndex)}.`);
    case "levelUnit": {
      const parts: string[] = [];
      if (v.value.kind === "chunk") parts.push(`it is chunk ${v.value.unitIndex}`);
      else if (v.value.kind !== "document") parts.push(`it is block ${v.value.unitIndex}`);
      if (v.value.parentIndex !== undefined) parts.push(`under ${unitWords(s, v.value.parentIndex)}`);
      return `Unit ${r.i}, ${holds}, ${bytesWords(it)}` + tail(parts);
    }
    default:
      return `Annotation ${r.i} of ${lane.id}, ${bytesWords(it)}.`;
  }
}

/** The kinds the column reading names: those whose marks are the bytes they cover. A boundary is a point, and a unit or a vector repeats a chunk's or a block's bytes. */
const COLUMN: LaneKind[] = ["structure", "sentences", "tokens", "entities", "subwords", "chunks", "other"];

/** The innermost item of a lane at byte `b`: the shortest span that holds it, the later on a tie. Undefined when none does. */
export function innermost(lane: Lane, b: number): Item | undefined {
  let best: Item | undefined;
  for (const it of lane.items) if (it.start <= b && b < it.end && (!best || it.end - it.start <= best.end - best.start)) best = it;
  return best;
}

/** The reading line off an item: what each layer holds at byte `b`. */
export function columnReads(s: Score, b: number, lanes = s.lanes.length): string {
  const parts: string[] = [];
  s.lanes.slice(0, lanes).forEach((lane) => {
    if (!COLUMN.includes(lane.kind)) return;
    const it = innermost(lane, b);
    if (!it) return;
    const text = `"${textOf(s, it.start, it.end)}"`;
    const v = it.value;
    if (lane.kind === "structure" && v.case === "structure") parts.push(`block ${it.i} (${v.value.kind})`);
    else if (lane.kind === "sentences") parts.push(`sentence ${it.i}`);
    else if (lane.kind === "tokens") parts.push(`token ${it.i} ${text}`);
    else if (lane.kind === "entities") parts.push(`entity ${it.i} ${text}`);
    else if (lane.kind === "subwords") parts.push(`subword ${it.i} ${text}`);
    else if (lane.kind === "chunks") parts.push(`chunk ${it.i}`);
    else parts.push(`annotation ${it.i} of ${lane.id}`);
  });
  return parts.length ? `Byte ${b}: ${parts.join(", ")}.` : `Byte ${b}: no annotation in the layers shown covers it.`;
}

// The tables.

/** The head of the layers table. */
export const LAYERS_HEAD = ["layer", "written by", "version", "model", "annotations", "made from"];
/** The head of the items table. */
export const ITEMS_HEAD = ["#", "bytes", "text", "refers to", "details"];

/** The name a screen reader gives the score, with the keys that walk it. */
export function scoreLabel(s: Score): string {
  return `${plural(s.lanes.length, "layer", "layers")} and ${plural(s.total, "annotation", "annotations")} over the ${plural(s.utf8.length, "byte", "bytes")} of the text, one row per layer. Left and Right move along a row, Up and Down go to the row above or below, Home and End go to a row's first and last annotation, and Escape clears the choice.`;
}

/** What a lane says under its name on a narrow page while it comes in: "made from: the text, turbo:tokens". */
export function fromWords(lane: Lane): string {
  return `made from: ${lane.reads.map(sourceName).join(", ")}`;
}

/** What a lane or the items table shows for a layer its step did not write. */
export function notWritten(lane: Lane): string {
  return `The step did not write this layer: its status is ${lane.status}.`;
}

/** What the items table shows for a layer with no items. */
export const NO_ITEMS = "This layer has no annotations.";

/** A lane's count in words, for its label: "9 annotations", or its status. */
export function countWords(lane: Lane): string {
  return lane.status ? `${lane.status}, no annotations` : plural(lane.count, "annotation", "annotations");
}

/** The layers table, one row per layer. */
export function layerRows(s: Score): string[][] {
  return s.lanes.map((l) => [l.id, l.annotator, l.version, l.model, l.status ? `${grouped(l.count)} (${l.status})` : grouped(l.count), l.reads.map(sourceName).join(", ")]);
}

/** What an item names in the items table: its own links, and the sentence of the tokens it names. */
export function namesOf(s: Score, r: Ref): string {
  const it = item(s, r);
  if (!it) return "";
  const c = chainParts(s, r);
  const v = it.value;
  switch (v.case) {
    case "entity":
    case "subword":
      return [c.tokens.length ? numbered("token", "tokens", c.tokens) : "", c.sentences.length ? numbered("sentence", "sentences", c.sentences) : ""].filter(Boolean).join(", ");
    case "token":
    case "boundary":
      return c.sentences.length ? numbered("sentence", "sentences", c.sentences) : "";
    case "chunk":
      return [c.sentences.length ? run("sentence", "sentences", c.sentences) : "", ...c.chunks.map((k) => `chunk ${k}`)].filter(Boolean).join(", ");
    case "vector":
      return `chunk ${targetOf(it)}`;
    case "structure":
      return c.blocks.map((k) => `block ${k}`).join(", ");
    case "levelUnit":
      return [...c.chunks.map((k) => `chunk ${k}`), ...c.blocks.map((k) => `block ${k}`), ...c.units.map((k) => `unit ${k}`)].join(", ");
    default:
      return "";
  }
}

/** The items table of a lane, one row per item; a break between paragraphs in a text is one space. */
export function itemRows(s: Score, lane: number): string[][] {
  const l = s.lanes[lane];
  if (!l) return [];
  return l.items.map((it) => [String(it.i), `${it.start}..${it.end}`, cut(textOf(s, it.start, it.end).replace(/\n+/g, " ")), namesOf(s, { lane, i: it.i }), holdsOf(it)]);
}

/** The lane the items table shows first: the entities when the answer has them, else the first layer. */
export function firstChosen(s: Score): number {
  const e = s.lanes.findIndex((l) => l.kind === "entities" && l.items.length > 0);
  return e >= 0 ? e : 0;
}

// The keys.

/** Where Left or Right (`step` -1 or 1), Home or End take the cursor in its lane. */
export function stepInLane(s: Score, r: Ref, key: "prev" | "next" | "first" | "last"): Ref {
  const n = s.lanes[r.lane]?.items.length ?? 0;
  if (!n) return r;
  const i = key === "first" ? 0 : key === "last" ? n - 1 : Math.min(n - 1, Math.max(0, r.i + (key === "next" ? 1 : -1)));
  return { lane: r.lane, i };
}

/**
 * Where Up or Down take the cursor: the nearest lane above or below
 * among the first `shown` that has marks, at the item that holds byte
 * `b` (the innermost), or the nearest that starts after it, or its
 * last. The same ref when there is no such lane.
 */
export function stepLane(s: Score, r: Ref, dir: -1 | 1, b: number, shown = s.lanes.length): Ref {
  for (let k = r.lane + dir; k >= 0 && k < shown; k += dir) {
    const lane = s.lanes[k];
    if (!lane.items.length) continue;
    const at = innermost(lane, b) ?? lane.items.filter((it) => it.start >= b).sort((x, y) => x.start - y.start)[0] ?? lane.items[lane.items.length - 1];
    return { lane: k, i: at.i };
  }
  return r;
}
