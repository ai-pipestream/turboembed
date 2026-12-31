// `turbo run embed`: each `text` through `ModelInfer` on a served
// embedding model, and the cosine between every pair of vectors.

import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { GRPCInferenceService, ModelInferRequestSchema, type ModelInferRequest, type ModelInferResponse } from "../../gen/open_inference_grpc_pb.js";
import type { CapabilitiesResponse } from "../../gen/turbo_analysis_pb.js";
import { cosine, vectorsOf } from "../../vectors.js";
import { byteView } from "../byteview.js";
import { recipe, type Context, type Recipe, type Settings } from "../contract.js";
import { requireDirections } from "../directions.js";
import { where } from "../devices.js";
import { similarity } from "../figures/similarity.js";
import { pairList } from "../pairlist.js";

/** The served embedding models, in the server's order. */
function models(served: CapabilitiesResponse | null): string[] {
  return (served?.bundles ?? []).filter((b) => b.task === "TASK_EMBED").map((b) => b.name);
}

/** The model the block runs on: the one it names, else the first served. */
function model(settings: Settings, ctx: Context): string {
  return settings.one("model") ?? models(ctx.served)[0] ?? "";
}

/**
 * Throws unless the answer holds one vector per text: a short or a long
 * answer would draw a table whose rows name the wrong texts.
 */
export function matched(texts: string[], vectors: number[][]): void {
  const count = (n: number, what: string): string => `${n} ${what}${n === 1 ? "" : "s"}`;
  if (vectors.length !== texts.length) throw new Error(`the answer holds ${count(vectors.length, "vector")} for ${count(texts.length, "text")}`);
}

const embedding: Recipe<ModelInferRequest, ModelInferResponse> = {
  method: GRPCInferenceService.method.modelInfer,
  off(settings, ctx) {
    const [want, served] = [settings.one("model"), models(ctx.served)];
    if (!ctx.served) return "";
    if (want && !served.includes(want)) return `The server does not serve the embedding model ${want}. Load it in the workbench's Models tab.`;
    return served.length ? "" : "No embedding model is loaded. Install and load one in the workbench's Models tab.";
  },
  picks(settings, ctx) {
    const texts = { kind: "lines" as const, key: "text", label: "Texts, one per line", values: settings.all("text") };
    // A lesson that names its model has chosen; else the reader may.
    if (settings.one("model")) return [texts];
    const options = models(ctx.served).map((name) => ({ value: name, label: [name, where(ctx.served, name)].filter(Boolean).join(" on ") }));
    return [{ kind: "choice", key: "model", label: "Model", options }, texts];
  },
  request(settings, ctx) {
    const encoder = new TextEncoder();
    const texts = settings.all("text");
    return create(ModelInferRequestSchema, {
      modelName: model(settings, ctx),
      inputs: [{ name: "texts", datatype: "BYTES", shape: [BigInt(texts.length)], contents: { bytesContents: texts.map((t) => encoder.encode(t)) } }],
    });
  },
  call: (request, ctx) => ctx.clients.inference.modelInfer(request, { signal: ctx.signal }),
  // The Embed tab takes texts one per line, and compares models side by side.
  tab: (settings) => ({ tab: "embed", label: "Embed", fields: { "embed-texts": settings.all("text").join("\n") } }),
  draw(box, answer, request, ctx) {
    const decoder = new TextDecoder();
    const texts = (request.inputs[0]?.contents?.bytesContents ?? []).map((b) => decoder.decode(b));
    const figure = el("div", {});
    const vectors = vectorsOf(answer);
    matched(texts, vectors);
    requireDirections(vectors);
    similarity(figure, texts, vectors);
    const on = where(ctx.served, request.modelName);
    const [a, b] = texts;
    const pairs = texts.length === 2 ? pairList(box, { model: request.modelName, texts: [a, b], cosine: cosine(vectors[0], vectors[1]) }) : null;
    box.replaceChildren(el("p", { class: "turbo-note turbo-where", text: on ? `${request.modelName} answered on ${on}.` : `${request.modelName} answered.` }), ...(pairs ? [pairs] : []), figure);
  },
};

export const embed = recipe(embedding);

// Same call, read as a check against the three terminal programs.
export const clients = recipe<ModelInferRequest, ModelInferResponse>({
  ...embedding,
  draw(box, answer, request) {
    const rows = request.inputs[0].contents!.bytesContents.length;
    if (answer.outputs[0]?.datatype !== "FP32") throw new Error("Expected one FP32 vector per text.");
    const [first] = vectorsOf(answer, rows);
    const text = `${request.modelName} [${rows}, ${first.length}] first ${first[0].toFixed(6)}`;
    const texts = request.inputs[0].contents!.bytesContents.map((b) => new TextDecoder().decode(b));
    const line = el("div", { class: "clients-line" }, el("span", { text: "Each of the three programs should print" }), el("p", { class: "clients-result", text }));
    box.replaceChildren(byteView({ texts, width: first.length, raw: answer.rawOutputContents[0] }), line);
  },
});
