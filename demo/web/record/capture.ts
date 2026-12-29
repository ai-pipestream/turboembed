import { BinaryWriter } from "@bufbuild/protobuf/wire";
import { stemExercise } from "../src/learn/recorded-stems.js";
import { toBinary } from "@bufbuild/protobuf";
import { AnalyzeProgressiveEventSchema, type AnalyzePipelineRequest } from "../src/gen/turbo_analysis_pb.js";
import { isTextKind, textExercise } from "../src/learn/recorded-text.js";
import { MAX_STREAM } from "../src/learn/recorded-events.js";
import { ledgerExercise, calendarExercise } from "../src/learn/recorded-values.js";
import { AnalyzeQueryResponseSchema, type AnalyzeQueryRequest } from "../src/gen/turbo_analyze_query_pb.js";
import { currencyExercise } from "../src/learn/recorded-money.js";
import { settingsOf } from "../src/learn/contract.js";

import { createClient } from "@connectrpc/connect";
import { createConnectTransport } from "@connectrpc/connect-web";
import { GRPCInferenceService, type ModelInferRequest } from "../src/gen/open_inference_grpc_pb.js";
import { AnalysisService, DeviceBackend, DeviceKind, Dtype } from "../src/gen/turbo_analysis_pb.js";
import { pin } from "../src/learn/recording.js";

export { exercise } from "../src/learn/recording.js";

export function description(model: string) {
  const { id, source, digest } = pin(model);
  return [`model ${id}`, "revision 1", `source ${source}`, `sha256 ${digest}`, "device CPU FP32"].join("\n");
}

async function checkModel(analysis: ReturnType<typeof analysisClient>, model: string) {
  const { id, source, digest } = pin(model);
  const served = await analysis.capabilities({}, { timeoutMs: 15000 });
  const bundle = served.bundles.find((entry) => entry.name === model);
  const run = bundle?.execution;
  if (bundle?.model?.id !== id || bundle.model.revision !== "1" || bundle.model.sha256 !== digest ||
      bundle.source?.commit !== source || run?.kind !== DeviceKind.CPU ||
      run.backend !== DeviceBackend.CPU || run.computeDtype !== Dtype.F32) {
    throw new Error(`Expected the pinned ${model} CPU FP32 bundle.`);
  }
}

export async function capture(baseUrl: string) {
  let bytes: Promise<ArrayBuffer> | undefined;
  const transport = createConnectTransport({
    baseUrl, useBinaryFormat: true, useHttpGet: false,
    async fetch(input, init) {
      const reply = await globalThis.fetch(input, { ...init, redirect: "error" });
      if (reply.url.endsWith("/ModelInfer") && reply.ok) bytes = reply.clone().arrayBuffer();
      return reply;
    },
  });
  const client = createClient(GRPCInferenceService, transport);
  const analysis = createClient(AnalysisService, transport);
  return async (request: ModelInferRequest) => {
    await checkModel(analysis, request.modelName);
    bytes = undefined;
    await client.modelInfer(request, { timeoutMs: 15000 });
    await checkModel(analysis, request.modelName);
    if (!bytes) throw new Error("No ModelInfer response.");
    return new Uint8Array(await bytes);
  };
}

export function rules(name: string, values: Record<string, string[]>) {
  const settings = settingsOf([], values);
  if (name === "stems") return stemExercise(settings);
  if (isTextKind(name)) return textExercise(name, settings);
  if (name === "values") return ledgerExercise(settings);
  if (name === "filters") return calendarExercise(settings);
  if (name === "money") return currencyExercise(settings);
  throw Error("Unknown rule exercise.");
}

function analysisClient(baseUrl: string) {
  const transport = createConnectTransport({
    baseUrl, useBinaryFormat: true, useHttpGet: false,
    fetch: (input, init) => globalThis.fetch(input, { ...init, redirect: "error" }),
  });
  return createClient(AnalysisService, transport);
}

export async function filters(baseUrl: string, query: AnalyzeQueryRequest) {
  const answer = await analysisClient(baseUrl).analyzeQuery(query, { timeoutMs: 15000 });
  return toBinary(AnalyzeQueryResponseSchema, answer);
}

export async function stemReplies(baseUrl: string, queries: AnalyzeQueryRequest[]) {
  const writer = new BinaryWriter();
  for (const query of queries) writer.bytes(await filters(baseUrl, query));
  return writer.finish();
}

export async function events(baseUrl: string, requests: AnalyzePipelineRequest[]) {
  const client = analysisClient(baseUrl);
  const frames = new Uint8Array(MAX_STREAM);
  const view = new DataView(frames.buffer);
  let at = 0;
  for (const request of requests) {
    if (request.model) await checkModel(client, request.model);
    const start = performance.now();
    for await (const event of client.analyzeDocumentProgressive(request, { timeoutMs: 15000 })) {
      const time = Math.round((performance.now() - start) * 1000);
      const payload = toBinary(AnalyzeProgressiveEventSchema, event);
      if (at + 8 + payload.length > MAX_STREAM) throw Error("Too many recorded bytes.");
      view.setUint32(at, payload.length, true);
      view.setUint32(at + 4, time, true);
      frames.set(payload, at + 8);
      at += 8 + payload.length;
    }
    if (request.model) await checkModel(client, request.model);
  }
  return frames.subarray(0, at);
}
