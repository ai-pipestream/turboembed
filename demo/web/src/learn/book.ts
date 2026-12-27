// A sample text as something to search: its sentences, as the server
// splits them, the ranges that int8 is calibrated with, and the vectors
// of the sentences in three forms. `run recall` and `run quantize` start
// from the same ones, so what one of them has asked for the other has.

import { create } from "@bufbuild/protobuf";
import { Code, ConnectError } from "@connectrpc/connect";
import { AnalyzePipelineRequestSchema } from "../gen/turbo_analysis_pb.js";
import { ModelInferRequestSchema, type ModelInferRequest, type ModelInferResponse } from "../gen/open_inference_grpc_pb.js";
import { OffsetMode } from "../gen/turbo_typed_annotations_pb.js";
import { evenly, rangesOf, rangeTable, type Forms, type Ranges } from "../viz/codes.js";
import { oneLine } from "../viz/recallstory.js";
import { grouped } from "../viz/scorestory.js";
import { analyzed, annotationsOf, typedOf } from "./analysis.js";
import type { Context, Pick as Choice, Settings } from "./contract.js";
import { where } from "./devices.js";
import { choiceOf, countOf } from "./picks.js";
import { listed, sampleFile, samplePick, sampleText } from "./sampletexts.js";

/** The step that splits a text into sentences by rules, with no model, and the layer it makes. */
const SPLIT = "turbo-sentdetect:rules";
const LAYER = "turbo:sentences";

/** The three outputs, by name: one encoder run returns all of them. */
const FLOAT32 = "vectors";
const INT8 = "vectors_int8";
const BINARY = "vectors_ubinary";

/** The calibration sizes a reader may choose, after the block's own. */
export const CALIBRATE = [2, 10, 100, 1000];

/** The served embedding models, in the server's order. */
export function models(ctx: Pick<Context, "served">): string[] {
  return (ctx.served?.bundles ?? []).filter((b) => b.task === "TASK_EMBED").map((b) => b.name);
}

/** Why a block that embeds cannot run: its model is not served. */
export function modelOff(settings: Settings, ctx: Pick<Context, "served">): string {
  const [want, served] = [settings.one("model"), models(ctx)];
  if (!ctx.served) return "";
  if (want && !served.includes(want)) return `The server does not serve the embedding model ${want}. Load it in the workbench's Models tab.`;
  if (!served.length) return "No embedding model is loaded. Install and load one in the workbench's Models tab.";
  return "";
}

/** Why a block on a book cannot run: its model is not served, or the page has no sample texts. */
export function bookOff(settings: Settings, ctx: Pick<Context, "served">): string {
  return modelOff(settings, ctx) || (!ctx.served || listed() ? "" : "This page has no sample texts to search: they come with the workbench.");
}

/** The choice of the model, for a block whose settings name none. */
export function modelPick(settings: Settings, ctx: Pick<Context, "served">): Choice[] {
  if (settings.one("model")) return [];
  const named = (name: string): string => [name, where(ctx.served, name)].filter(Boolean).join(" on ");
  return [{ kind: "choice", key: "model", label: "Model", options: models(ctx).map((name) => ({ value: name, label: named(name) })) }];
}

/** How many sentences the block's settings calibrate int8 on. */
export const calibrateOf = (settings: Settings): number => countOf(settings, "calibrate") ?? 100;

/** The choices of the book, the model and how many sentences int8 is calibrated on. */
export function bookPicks(settings: Settings, ctx: Pick<Context, "served">): Choice[] {
  return [
    samplePick(sampleFile(settings)),
    ...modelPick(settings, ctx),
    choiceOf("calibrate", "Calibrate int8 on", String(calibrateOf(settings)), CALIBRATE, (v) => `${grouped(Number(v))} sentences`),
  ];
}

/** The most texts the page sends in one call, when the model takes so many. */
export const MOST_TEXTS = 1000;

/** How often a call is sent while every session of the model is in use, and how long the page waits after the first time, in milliseconds. */
export const TRIES = 8;
const PAUSE = 60;

/**
 * Sends `request`. A server has few sessions of a model, and it refuses
 * a call at once while all of them are in use (docs/grpc.md). Two
 * readers may press Run at the same moment, so the page asks again after
 * a pause that grows. `took` gets the round trip of the call that was
 * answered, in milliseconds, without the refused ones and the pauses.
 */
export async function infer(request: ModelInferRequest, ctx: Context, took: (ms: number) => void = () => {}): Promise<ModelInferResponse> {
  for (let tried = 1; ; tried++) {
    ctx.signal.throwIfAborted();
    if (ctx.inference) {
      ctx.inference.attempts++;
      if (tried > 1) ctx.inference.retries++;
    }
    try {
      const sent = performance.now();
      const answer = await ctx.clients.inference.modelInfer(request, { signal: ctx.signal });
      const duration = performance.now() - sent;
      if (ctx.inference) ctx.inference.completed++;
      took(duration);
      return answer;
    } catch (e) {
      const busy = e instanceof ConnectError && e.code === Code.Unavailable && e.message.includes("TURBO_E_BUSY");
      if (!busy || tried >= TRIES || ctx.signal.aborted) throw e;
      await new Promise<void>((done) => {
        const wake = () => {
          clearTimeout(timer);
          ctx.signal.removeEventListener("abort", wake);
          done();
        };
        const timer = setTimeout(wake, PAUSE * tried);
        ctx.signal.addEventListener("abort", wake, { once: true });
      });
    }
  }
}

/** The vectors int8 is calibrated with: which sentences they are of, and the ranges they give. */
export interface Calibration {
  at: number[];
  vectors: Float32Array[];
  ranges: Ranges;
}

const splits = new Map<string, string[]>();
const calibrations = new Map<string, Calibration>();
const limits = new Map<string, number>();
const keyOf = (file: string, model: string, size: number): string => [file, model, size].join("\n");

/** What a run has asked for before: the sentences of a sample, its calibration, and how many texts the model takes in one call. */
export const known = (file: string, model: string, size: number): { sentences?: string[]; calibration?: Calibration; perCall: number } => ({
  sentences: splits.get(file),
  calibration: calibrations.get(keyOf(file, model, size)),
  perCall: limits.get(model) ?? MOST_TEXTS,
});

/**
 * How many texts go in one call: as many as a session of the model
 * takes, which its metadata says (docs/kserve.md), and never more than
 * `MOST_TEXTS`. The server refuses a call with more. It is asked once.
 */
export async function textsPerCall(model: string, ctx: Context): Promise<number> {
  const before = limits.get(model);
  if (before) return before;
  const { properties } = await ctx.clients.inference.modelMetadata({ name: model }, { signal: ctx.signal });
  const takes = parseInt(properties["session_info.max_batch"] ?? "", 10);
  const most = takes > 0 ? Math.min(takes, MOST_TEXTS) : MOST_TEXTS;
  limits.set(model, most);
  return most;
}

/** The request for the vectors of `texts` in three forms. Without ranges it is not complete yet: int8 needs them. */
export function formsRequest(model: string, texts: readonly string[], ranges?: Ranges): ModelInferRequest {
  const inputs = [textsInput(texts)];
  if (ranges) inputs.push({ name: "int8_ranges", datatype: "FP32", shape: [2n, BigInt(ranges.low.length)], contents: { fp32Contents: rangeTable(ranges) } });
  return create(ModelInferRequestSchema, { modelName: model, inputs, outputs: [{ name: FLOAT32 }, { name: INT8 }, { name: BINARY }] });
}

type Input = { name: string; datatype: string; shape: bigint[]; contents: { bytesContents?: Uint8Array[]; fp32Contents?: number[] } };

/** The `texts` input of a call. */
export function textsInput(texts: readonly string[]): Input {
  const encoder = new TextEncoder();
  return { name: "texts", datatype: "BYTES", shape: [BigInt(texts.length)], contents: { bytesContents: texts.map((t) => encoder.encode(t)) } };
}

/** The raw bytes of the output `name`, held to its data type and to `rows` rows, and how wide a row is in elements. */
function output(answer: ModelInferResponse, name: string, datatype: string, rows: number, bytesEach: number): { raw: Uint8Array; width: number } {
  const i = answer.outputs.findIndex((o) => o.name === name);
  const out = answer.outputs[i];
  const raw = answer.rawOutputContents[i];
  if (!out || !raw) throw new Error(`the answer has no output ${name}`);
  if (out.datatype !== datatype) throw new Error(`the output ${name} is ${out.datatype}, and this page reads ${datatype}`);
  const [n, width] = out.shape.map(Number);
  if (n !== rows || raw.byteLength !== rows * width * bytesEach) throw new Error(`the output ${name} is not ${rows} rows of ${width}`);
  return { raw, width };
}

/** The rows of the output `vectors`. */
export function floatsOf(answer: ModelInferResponse, rows: number): Float32Array[] {
  const { raw, width } = output(answer, FLOAT32, "FP32", rows, 4);
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  return Array.from({ length: rows }, (_, r) => Float32Array.from({ length: width }, (_, d) => view.getFloat32((r * width + d) * 4, true)));
}

/** The rows of all three outputs. */
export function formsOf(answer: ModelInferResponse, rows: number): Forms {
  const codes = output(answer, INT8, "INT8", rows, 1);
  const bits = output(answer, BINARY, "UINT8", rows, 1);
  const row = (o: { raw: Uint8Array; width: number }, r: number): Uint8Array => o.raw.slice(r * o.width, (r + 1) * o.width);
  return {
    float32: floatsOf(answer, rows),
    int8: Array.from({ length: rows }, (_, r) => new Int8Array(row(codes, r).buffer)),
    binary: Array.from({ length: rows }, (_, r) => row(bits, r)),
  };
}

/** `texts` in groups of at most `most`, one for each call. */
export function batches(texts: readonly string[], most: number): string[][] {
  return Array.from({ length: Math.ceil(texts.length / most) }, (_, i) => texts.slice(i * most, (i + 1) * most));
}

/** The vectors of `texts` as float32, asked for in as many calls as the model needs. */
export async function embedded(model: string, texts: readonly string[], ctx: Context): Promise<Float32Array[]> {
  const out: Float32Array[] = [];
  for (const some of batches(texts, await textsPerCall(model, ctx))) {
    const answer = await infer(create(ModelInferRequestSchema, { modelName: model, inputs: [textsInput(some)] }), ctx);
    out.push(...floatsOf(answer, some.length));
  }
  return out;
}

/** The sentences of the sample `file`, each on one line. A text is split once. */
export async function sentencesOf(file: string, ctx: Context): Promise<string[]> {
  const before = splits.get(file);
  if (before) return before;
  const request = create(AnalyzePipelineRequestSchema, { docId: "lesson", text: sampleText(file), steps: [SPLIT], typedResult: { offsets: OffsetMode.UTF8 } });
  const found = annotationsOf(typedOf(await analyzed(request, ctx)), LAYER);
  const sentences = found.map((a) => {
    if (a.value.case !== "sentence") throw new Error(`the ${LAYER} layer has an annotation that is not a sentence`);
    return oneLine(a.value.value.text);
  });
  if (!sentences.length) throw new Error("the text has no sentence to search");
  splits.set(file, sentences);
  return sentences;
}

/** The ranges from `size` of the sentences, evenly spaced through the text, or from all when there are fewer. */
export async function calibrationOf(file: string, model: string, size: number, ctx: Context): Promise<Calibration> {
  const key = keyOf(file, model, size);
  const before = calibrations.get(key);
  if (before) return before;
  const sentences = await sentencesOf(file, ctx);
  const at = evenly(sentences.length, size);
  const vectors = await embedded(model, at.map((i) => sentences[i]), ctx);
  const calibration = { at, vectors, ranges: rangesOf(vectors) };
  calibrations.set(key, calibration);
  return calibration;
}
