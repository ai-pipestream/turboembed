// A made-up server for the blocks that search a book (learn/book.ts):
// its sentences are a text's lines, its vectors are small and made of a
// text's letters, and its int8 codes and bits are made as
// core/src/quantize.rs makes them, in 32-bit arithmetic.

import { create } from "@bufbuild/protobuf";
import { ModelInferResponseSchema, type ModelInferRequest, type ModelInferResponse } from "../src/gen/open_inference_grpc_pb.js";
import { AnalyzeProgressiveEventSchema, type AnalyzePipelineRequest } from "../src/gen/turbo_analysis_pb.js";
import type { Context, Settings } from "../src/learn/contract.js";
import type { Ranges } from "../src/viz/codes.js";

export const settings = (values: Record<string, string[]>): Settings => ({ one: (key) => values[key]?.[0], all: (key) => values[key] ?? [] });

/** One row of int8 codes, by the rule of `int8_row`. */
export function int8Row(x: ArrayLike<number>, r: Ranges): Int8Array {
  return Int8Array.from({ length: x.length }, (_, d) => {
    const step = Math.fround(Math.fround(r.high[d] - r.low[d]) / 255) || 1;
    const q = Math.floor(Math.fround(Math.fround(x[d] - r.low[d]) / step));
    return Math.min(255, Math.max(0, q)) - 128;
  });
}

/** One row of bits, by the rule of `ubinary_row`. */
export function binaryRow(x: ArrayLike<number>): Uint8Array {
  const out = new Uint8Array(Math.ceil(x.length / 8));
  for (let d = 0; d < x.length; d++) if (x[d] > 0) out[d >> 3] |= 0x80 >> (d & 7);
  return out;
}

export const DIM = 12;

/** A vector of a text's letters, as long as 1. */
export function vectorOf(text: string): Float32Array {
  const v = Float64Array.from({ length: DIM }, (_, d) => Math.sin(d + 1) / 9);
  [...text.toLowerCase()].forEach((c, i) => (v[(c.codePointAt(0)! * 7 + i) % DIM] += c === " " ? -0.4 : 1 / (1 + (i % 5)) - 0.35));
  const long = Math.hypot(...v);
  return Float32Array.from(v, (x) => x / long);
}

const bytesOf = (a: Float32Array | Int8Array | Uint8Array): Uint8Array => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);

function joined(rows: Uint8Array[]): Uint8Array {
  const out = new Uint8Array(rows.reduce((n, r) => n + r.length, 0));
  let at = 0;
  for (const r of rows) {
    out.set(r, at);
    at += r.length;
  }
  return out;
}

/** What the server answers one call with. */
export function answerTo(request: ModelInferRequest): ModelInferResponse {
  const input = (name: string) => request.inputs.find((i) => i.name === name);
  const texts = (input("texts")?.contents?.bytesContents ?? []).map((b) => new TextDecoder().decode(b));
  const vectors = texts.map(vectorOf);
  const names = request.outputs.length ? request.outputs.map((o) => o.name) : ["vectors"];
  const table = input("int8_ranges")?.contents?.fp32Contents;
  if (names.includes("vectors_int8") !== (table !== undefined)) throw new Error("int8_ranges is needed exactly when vectors_int8 is named");
  const outputs = names.map((name) => {
    if (name === "vectors") return { name, datatype: "FP32", width: DIM, raw: joined(vectors.map(bytesOf)) };
    if (name === "vectors_ubinary") return { name, datatype: "UINT8", width: Math.ceil(DIM / 8), raw: joined(vectors.map(binaryRow)) };
    const ranges = { low: Float32Array.from(table!.slice(0, DIM)), high: Float32Array.from(table!.slice(DIM)) };
    return { name, datatype: "INT8", width: DIM, raw: joined(vectors.map((v) => bytesOf(int8Row(v, ranges)))) };
  });
  return create(ModelInferResponseSchema, {
    modelName: request.modelName,
    outputs: outputs.map((o) => ({ name: o.name, datatype: o.datatype, shape: [BigInt(texts.length), BigInt(o.width)] })),
    rawOutputContents: outputs.map((o) => o.raw),
  });
}

/** The server, with what it was sent. `served` names its embedding models, and `takes` is how many texts each of them takes in one call: it refuses more, and says so in its metadata. */
export function server(served: string[] = ["small"], takes = 1024): { ctx: Context; split: string[]; inferred: ModelInferRequest[]; looked: string[]; stop: AbortController } {
  const split: string[] = [];
  const inferred: ModelInferRequest[] = [];
  const looked: string[] = [];
  const stop = new AbortController();
  const analysis = {
    async *analyzeDocumentProgressive(request: AnalyzePipelineRequest) {
      split.push(request.text);
      const lines = request.text.split("\n\n").filter((l) => l.trim());
      const annotations = lines.map((text, index) => ({ spans: [{ start: 0, end: 1 }], value: { case: "sentence" as const, value: { index, text } } }));
      yield create(AnalyzeProgressiveEventSchema, { event: { case: "complete", value: { typed: { layers: [{ id: "turbo:sentences", annotations }] } } } });
    },
  };
  const inference = {
    async modelInfer(request: ModelInferRequest) {
      inferred.push(structuredClone(request));
      if (textsOf(request).length > takes) throw new Error(`TURBO_E_CAPACITY: ${textsOf(request).length} texts is over the session's max_batch ${takes}`);
      return answerTo(request);
    },
    async modelMetadata({ name }: { name: string }) {
      looked.push(name);
      return { properties: takes ? { "session_info.max_batch": String(takes) } : {} };
    },
  };
  const bundles = served.map((name) => ({ name, task: "TASK_EMBED" }));
  return { ctx: { served: { bundles, defaultEmbedModel: served[0] ?? "" }, clients: { analysis, inference }, signal: stop.signal } as unknown as Context, split, inferred, looked, stop };
}

/** The texts a call has, decoded. */
export const textsOf = (request: ModelInferRequest): string[] => (request.inputs.find((i) => i.name === "texts")?.contents?.bytesContents ?? []).map((b) => new TextDecoder().decode(b));
