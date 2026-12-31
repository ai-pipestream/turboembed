// Six ModelInfer calls. Only the question gets a query prompt. A
// change of width or pooling needs new vectors on both sides.
import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { GRPCInferenceService, ModelInferRequestSchema, type ModelInferRequest, type ModelInferResponse } from "../../gen/open_inference_grpc_pb.js";
import { cosine } from "../../vectors.js";
import { SETTINGS, widthReads, widthRows, widthStory, type WidthDoc } from "../../viz/widthstory.js";
import { floatsOf, infer, textsInput } from "../book.js";
import { recipe } from "../contract.js";
import { rankFigure } from "../ranklist.js";
import { widthStrip } from "../widthstrip.js";
import { where } from "../devices.js";

const MODEL = "snowflake-arctic-embed-m-v1.5";
const plans = new WeakMap<ModelInferRequest, { query: string; docs: string[] }>();
const results = new WeakMap<ModelInferResponse, { prefix: string; columns: number[][] }>();

export function widthRequest(modelName: string, texts: string[], prompt: boolean, width: number, mean = false): ModelInferRequest {
  const string = (value: string) => ({ parameterChoice: { case: "stringParam" as const, value } });
  return create(ModelInferRequestSchema, {
    modelName, inputs: [textsInput(texts)], outputs: [{ name: "vectors" }],
    parameters: {
      prompt_role: string(prompt ? "PROMPT_QUERY" : "PROMPT_NONE"),
      pooling: string(mean ? "POOLING_MEAN" : "POOLING_CLS"),
      output_dim: { parameterChoice: { case: "int64Param", value: BigInt(width) } },
      truncate: string("TRUNCATE_NONE"),
      normalize: string("NORMALIZE_L2"),
    },
  });
}

function rows(answer: ModelInferResponse, n: number, width: number): Float32Array[] {
  const raw = floatsOf(answer, n);
  if (raw.some((v) => v.length !== width || !v.every(Number.isFinite) || v.every((x) => x === 0))) {
    throw new Error("Expected a finite, nonzero vector of the requested width for each text.");
  }
  return raw;
}

export const widths = recipe<ModelInferRequest, ModelInferResponse>({
  method: GRPCInferenceService.method.modelInfer,
  lead: true,
  off(settings, ctx) {
    if (!ctx.served) return "";
    const name = settings.one("model") ?? MODEL;
    const b = ctx.served.bundles.find((v) => v.name === name && v.task === "TASK_EMBED");
    return b && b.widths[0] === 768 && b.widths.includes(256) && b.roles.includes("PROMPT_QUERY")
      ? "" : `Load ${name} with its query prompt and widths 768 and 256. The setup is below the example.`;
  },
  picks(settings) {
    return [
      { kind: "line", key: "query", label: "Question", value: settings.one("query") ?? "" },
      { kind: "lines", key: "text", label: "Two to six passages, one per line", values: settings.all("text") },
    ];
  },
  request(settings) {
    const query = settings.one("query") ?? "";
    const docs = settings.all("text");
    if (!query.trim() || docs.length < 2 || docs.length > 6 || docs.some((d) => !d.trim())) throw new Error("Give a question and two to six nonempty passages.");
    const request = widthRequest(settings.one("model") ?? MODEL, [query, ...docs], false, 768);
    plans.set(request, { query, docs });
    return request;
  },
  async call(request, ctx) {
    const { query, docs } = plans.get(request)!;
    const name = request.modelName;
    const { properties: meta } = await ctx.clients.inference.modelMetadata({ name }, { signal: ctx.signal });
    const prefix = meta["model_info.prefix_query"];
    if (!prefix || meta["model_info.dim"] !== "768" || !meta["model_info.output_dims"]?.split(",").includes("256")) {
      throw new Error("Load an embedding model with a query prompt and widths 768 and 256.");
    }
    if (!(Number(meta["session_info.max_batch"]) >= docs.length + 1)) throw new Error(`This run needs a session batch of at least ${docs.length + 1}.`);
    const answer = await infer(request, ctx);
    const [plain, ...passages] = rows(answer, docs.length + 1, 768);
    const ask = async (texts: string[], prompt: boolean, width: number, mean = false) =>
      rows(await infer(widthRequest(name, texts, prompt, width, mean), ctx), texts.length, width);
    const [prompted] = await ask([query], true, 768);
    const short = await ask(docs, false, 256);
    const [question] = await ask([query], true, 256);
    const mean = await ask(docs, false, 768, true);
    const [pooled] = await ask([query], true, 768, true);
    const columns = [passages.map((v) => cosine(plain, v)), passages.map((v) => cosine(prompted, v)), short.map((v) => cosine(question, v)), mean.map((v) => cosine(pooled, v))];
    results.set(answer, { prefix, columns });
    return answer;
  },
  draw(box, answer, request, ctx) {
    const result = results.get(answer);
    if (!result) throw new Error("This comparison needs all six live replies.");
    const doc: WidthDoc = { ...plans.get(request)!, ...result };
    box.replaceChildren(
      el("p", { class: "turbo-note turbo-where", text: [request.modelName, where(ctx.served, request.modelName)].filter(Boolean).join(" on ") }),
      rankFigure({
        frames: widthStory(doc),
        heads: ["#", "passage", "cosine"],
        label: "The passages, in the order of their cosine to the question",
        plays: "Four rankings of the same passages",
        idle: "Point at a passage to read its four cosines and places.",
        reads: (i) => widthReads(doc, i),
        above: widthStrip(doc),
        caption: "The cosine of each passage to the question, and its place, by setting",
        columns: ["passage", ...SETTINGS],
        rows: widthRows(doc),
      }),
    );
  },
});
