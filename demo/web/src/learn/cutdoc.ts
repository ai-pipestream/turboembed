// What the chunking blocks read from one analysis: the sentences, what
// the optimizer was given (token counts and the cost of the boundary
// after each sentence), and the chunks the server made.

import { create } from "@bufbuild/protobuf";
import { AnalyzePipelineRequestSchema, type AnalyzePipelineRequest, type CapabilitiesResponse } from "../gen/turbo_analysis_pb.js";
import type { TypedDocumentResult } from "../gen/turbo_typed_annotations_pb.js";
import { run, type Units } from "../viz/cuts.js";
import { annotationsOf, layerOf, spanOf } from "./analysis.js";
import type { Context, Pick, Settings } from "./contract.js";
import { where } from "./devices.js";

/** The profile both chunking blocks run: sentences, subwords, boundary costs, chunks and their vectors. */
export const PROFILE = "default-v1";

/** The budget of a block whose lesson gives none. */
export const MAX_TOKENS = 64;

/** The served embedding models, in the server's order. */
function models(served: CapabilitiesResponse | null): string[] {
  return (served?.bundles ?? []).filter((b) => b.task === "TASK_EMBED").map((b) => b.name);
}

/** Why a chunking block cannot run against this server, or "" when it can. */
export function cutOff(settings: Settings, ctx: Context): string {
  const [want, served] = [settings.one("model"), models(ctx.served)];
  if (!ctx.served) return "";
  if (want && !served.includes(want)) return `The server does not serve the embedding model ${want}. Load it in the workbench's Models tab.`;
  return served.length ? "" : "No embedding model is loaded. Install and load one in the workbench's Models tab.";
}

/** What the reader may change: the paragraphs, and the model when the lesson names none. */
export function cutPicks(settings: Settings, ctx: Context): Pick[] {
  const text: Pick = { kind: "lines", key: "text", label: "The text, one paragraph per line", values: settings.all("text") };
  if (settings.one("model")) return [text];
  const options = models(ctx.served).map((name) => ({ value: name, label: [name, where(ctx.served, name)].filter(Boolean).join(" on ") }));
  return [text, { kind: "choice", key: "model", label: "Model", options }];
}

/** The budget a block's settings ask for: `max-tokens` as a whole number of at least 1. */
export function maxTokens(settings: Settings): number {
  const given = settings.one("max-tokens");
  if (given === undefined) return MAX_TOKENS;
  const n = Number(given);
  if (!Number.isInteger(n) || n < 1) throw new Error(`max-tokens is ${given}, and it must be a whole number of at least 1`);
  return n;
}

/**
 * The request both chunking blocks send: each `text` line is one
 * paragraph, chunked by `default-v1` to at most `max` tokens a chunk,
 * with the typed projection of the answer asked for.
 */
export function cutRequest(settings: Settings, ctx: Context, max = maxTokens(settings)): AnalyzePipelineRequest {
  const paragraphs = settings.all("text");
  if (!paragraphs.length) throw new Error("there is no text to split: write one or more paragraphs in the box, one on each line");
  return create(AnalyzePipelineRequestSchema, {
    docId: "lesson",
    text: paragraphs.join("\n\n"),
    profile: PROFILE,
    model: settings.one("model") ?? models(ctx.served)[0] ?? "",
    typedResult: {},
    chunkBudget: { maxTokens: max },
  });
}

/** One chunk as the server made it: sentences `[start, end)`. */
export interface ServerChunk {
  start: number;
  end: number;
  tokens: number;
  cost: number;
  /** Why it starts where it does, in the server's word: `paragraph`, `sentence`, `document_start`. */
  reason: string;
  over: boolean;
}

/** A text as the chunker saw it, and the chunks it made. */
export interface CutDoc {
  sentences: { text: string; start: number; end: number }[];
  /** The optimizer's input, one unit per sentence. */
  units: Units;
  /** The tokens of each sentence alone. */
  tokens: number[];
  /** The kind of break after each sentence, in the server's word: `sentence`, `paragraph`. */
  reasons: string[];
  /** Whether each sentence is a heading: the boundary after a heading costs 4000 more than its kind of break does. */
  heading: boolean[];
  /** The chunks, in text order, without the rows that stand for a whole section. */
  chunks: ServerChunk[];
  /** How many rows stand for a whole section: one for a text with no headings. */
  parents: number;
  /** What the server's chunks cost in all. */
  total: number;
  /** The tokens the model adds to every chunk besides its sentences' (2 for a BERT-style model: its start and end marks), read off the first chunk: 0 when there is none. */
  overhead: number;
}

/** What every chunk carries besides its sentences' tokens: the first chunk's model tokens less the run of its sentences, never under 0. As `overhead()` in manual/examples/cuts.rs. */
export function overheadOf(units: Units, chunks: ServerChunk[]): number {
  const c = chunks[0];
  if (!c || !(c.end > c.start)) return 0;
  return Math.max(0, c.tokens - run(units, c.start, c.end));
}

/**
 * Reads the layers `turbo:sentences`, `turbo:subwords`, `turbo:boundaries`
 * and `turbo:chunks` of a typed answer. Tokens are counted as the
 * chunker counts them (`Lengths::new`, analysis/chunker/src/lib.rs): for
 * each sentence, the subwords that end by the time it starts and those
 * that start before it ends.
 */
export function cutDoc(typed: TypedDocumentResult): CutDoc {
  const sentences = annotationsOf(typed, "turbo:sentences").map((a) => {
    const { start, end } = spanOf(a);
    return { text: a.value.case === "sentence" ? a.value.value.text : "", start, end };
  });
  const subwords = annotationsOf(typed, "turbo:subwords").map(spanOf);
  const bounds = annotationsOf(typed, "turbo:boundaries").map((a) => {
    if (a.value.case !== "boundary") throw new Error("an annotation of turbo:boundaries is not a boundary");
    return a.value.value;
  });
  if (bounds.length !== sentences.length) throw new Error(`${sentences.length} sentences and ${bounds.length} boundary costs`);

  // Both lists are in text order, so each count only moves forward.
  const start: number[] = [];
  const end: number[] = [];
  let ended = 0;
  let begun = 0;
  for (const s of sentences) {
    while (ended < subwords.length && subwords[ended].end <= s.start) ended++;
    while (begun < subwords.length && subwords[begun].start < s.end) begun++;
    start.push(ended);
    end.push(begun);
  }
  const units: Units = { cut: bounds.map((b) => b.cost), start, end };

  // A heading is a block of the structure layer; a sentence inside one is a heading's text.
  const headings = (layerOf(typed, "turbo:structure")?.annotations ?? []).filter((a) => a.value.case === "structure" && a.value.value.kind === "heading").map(spanOf);
  const heading = sentences.map((s) => headings.some((h) => h.start <= s.start && s.end <= h.end));

  const chunks: ServerChunk[] = [];
  let parents = 0;
  for (const a of annotationsOf(typed, "turbo:chunks")) {
    if (a.value.case !== "chunk") throw new Error("an annotation of turbo:chunks is not a chunk");
    const c = a.value.value;
    if (c.level > 0) {
      parents++;
      continue;
    }
    chunks.push({ start: c.sentenceStart, end: c.sentenceEnd, tokens: c.modelTokens, cost: Number(c.cost), reason: c.cutReason, over: c.overBudget });
  }
  return {
    sentences,
    units,
    tokens: sentences.map((_, i) => run(units, i, i + 1)),
    reasons: bounds.map((b) => b.reason),
    heading,
    chunks,
    parents,
    total: chunks.reduce((s, c) => s + c.cost, 0),
    overhead: overheadOf(units, chunks),
  };
}
