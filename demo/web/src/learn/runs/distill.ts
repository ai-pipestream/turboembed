// Read each training update, compare the teacher with its table, then
// delete only a model for which we received a matching training receipt.
import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { TrainStage, TrainStaticModelRequestSchema, TurboTrainingService, type StaticModelDescriptor, type Teacher, type TrainStaticModelProgress, type TrainStaticModelRequest, type TrainStaticModelUpdate } from "../../gen/turbo_training_pb.js";
import { cosine, vectorsOf } from "../../vectors.js";
import { AnalyzePipelineRequestSchema } from "../../gen/turbo_analysis_pb.js";
import { OffsetMode } from "../../gen/turbo_typed_annotations_pb.js";
import { distillReads, distillRows, distillStory, type DistillDoc } from "../../viz/distillstory.js";
import { analyzed, annotationsOf, spanOf, typedOf } from "../analysis.js";
import { bagView } from "../bagview.js";
import { recipe, type Context, type Settings } from "../contract.js";
import { requireDirections } from "../directions.js";
import { rankFigure } from "../ranklist.js";
import { readIn } from "../readbar.js";
import { rowWalk } from "../rowwalk.js";
import { freshName } from "./search.js";

const ready = new WeakMap<Context["clients"], { teachers: Teacher[]; reason: string }>();
/** How many numbers a vector of the table may have here. */
const WIDTHS = ["16", "64", "256"];
function widthOf(s: Settings): number {
  const dims = s.one("dims") ?? WIDTHS[0];
  if (!WIDTHS.includes(dims)) throw new Error("Choose 16, 64 or 256 numbers per vector.");
  return Number(dims);
}

const nameOf = () => freshName().replace(/^lesson-/, "table-");

export function stage(p: TrainStaticModelProgress): [string, string] {
  const count = `${p.completedItems} of ${p.totalItems}`;
  switch (p.stage) {
    case TrainStage.ADMITTED: return ["Admitted", "Training slot reserved"];
    case TrainStage.KEPT: return ["Kept", count + " entries"];
    case TrainStage.EMBEDDING: return ["Embedding", count + " rows"];
    case TrainStage.REDUCED: return ["Reduced", `${p.completedItems} dimensions, ${(p.explainedVariance * 100).toFixed(1)}% of variance`];
    case TrainStage.MEASURED: {
      const q = p.quality;
      const share = (v: number): string => `${(100 * v).toFixed(1)}%`;
      return ["Measured", q ? `Nearest text is of the same group: teacher ${share(q.baseTop1)}, table ${share(q.staticTop1)}` : "Compared on the quality texts"];
    }
    case TrainStage.SEALED: return ["Sealed", "Bundle verified"];
    case TrainStage.LOADED: return ["Loaded", "Ready to embed"];
    default: throw new Error("Unknown training stage.");
  }
}

function timeline(panel: HTMLElement) {
  const idle = "Point at a stage or use the arrow keys to read it.";
  const line = el("p", { class: "turbo-pointed", "aria-live": "polite", text: idle });
  const body = el("tbody");
  const header = el("thead", {}, el("tr", {}, el("th", { text: "Stage" }), el("th", { text: "Last report" })));
  const region = el("div", { class: "turbo-scroll", tabindex: "0", role: "region", "aria-label": "Training stages" },
    el("table", {}, header, body));
  panel.append(line, region);
  const rows: HTMLElement[] = [];
  const notes: string[] = [];
  rowWalk(region, rows, (i) => {
    rows.forEach((row, j) => row.classList.toggle("lit", i === j));
    readIn(line, i === null ? idle : notes[i], idle);
  });
  let previous: TrainStage | undefined;
  return (p: TrainStaticModelProgress) => {
    const [name, text] = stage(p);
    if (previous !== p.stage) {
      const row = el("tr", {}, el("th", { scope: "row", text: name }), el("td"));
      rows.push(row);
      body.append(row);
      previous = p.stage;
    }
    const i = rows.length - 1;
    rows[i].lastElementChild!.textContent = text;
    notes[i] = name + ". " + text + ".";
    if (rows[i].classList.contains("lit")) readIn(line, notes[i], idle);
  };
}

/** The pieces of each line, as the tokenizer of the teacher cuts it. The table has the same tokenizer. */
async function cut(ctx: Context, model: string, texts: string[]): Promise<string[][]> {
  const text = texts.join("\n");
  const doc = typedOf(await analyzed(create(AnalyzePipelineRequestSchema, { docId: "lesson", text, model, steps: ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", "turbo:subwords"], typedResult: { offsets: OffsetMode.UTF16 } }), ctx));
  const starts = texts.map((_, i) => texts.slice(0, i).reduce((n, line) => n + line.length + 1, 0));
  const lines: string[][] = texts.map(() => []);
  for (const a of annotationsOf(doc, "turbo:subwords")) {
    const { start, end } = spanOf(a);
    lines[starts.filter((at) => at <= start).length - 1].push(text.slice(start, end).toLowerCase());
  }
  return lines;
}

async function compare(ctx: Context, modelName: string, texts: string[]) {
  const encoder = new TextEncoder();
  const reply = await ctx.clients.inference.modelInfer({
    modelName, inputs: [{ name: "texts", datatype: "BYTES", shape: [BigInt(texts.length)],
      contents: { bytesContents: texts.map((t) => encoder.encode(t)) } }],
  }, { signal: ctx.signal });
  const vectors = vectorsOf(reply, texts.length);
  requireDirections(vectors);
  return { width: vectors[0].length, scores: vectors.slice(1).map((v) => cosine(vectors[0], v)) };
}

export function owns(model: StaticModelDescriptor, name: string, teacher: Teacher): boolean {
  return !!teacher.manifestSha256 && model.name === name && model.teacher?.manifestSha256 === teacher.manifestSha256;
}

export const distill = recipe<TrainStaticModelRequest, TrainStaticModelUpdate>({
  method: TurboTrainingService.method.trainStaticModel,
  freshName: nameOf,
  lead: true,
  async ready(_, ctx) {
    if (ctx.source.kind !== "live" || ready.has(ctx.clients)) return;
    const { training, vocabulary } = ctx.clients;
    const opts = { signal: ctx.signal };
    const [{ teachers }, { limits }] = await Promise.all([training.listTeachers({}, opts), vocabulary.listDictionaryFormats({}, opts), training.listStaticModels({}, opts)]);
    ready.set(ctx.clients, { teachers, reason: limits?.admin ? "" : "Use a separate server with --admin." });
  },
  off(s, ctx) {
    if (ctx.source.kind !== "live") return "";
    const info = ready.get(ctx.clients);
    if (!ctx.forwarded || !info) return "Check the training permissions and --training-dir.";
    if (info.reason) return info.reason;
    return info.teachers.some((t) => t.name === s.one("teacher")) ? "" : "Load the MiniLM teacher as minilm. See Setting up.";
  },
  picks: (s) => [{ kind: "choice", key: "dims", label: "Numbers per vector", options: WIDTHS.map((w) => ({ value: w, label: w })) }, { kind: "lines", key: "text", label: "Compare the first line with the others", values: s.all("text") }],
  request(s, ctx) {
    const texts = s.all("text");
    if (texts.length < 2 || texts.length > 5 || texts.some((t) => !t.trim() || [...t].length > 48)) throw new Error("Give two to five lines of up to 48 characters.");
    return create(TrainStaticModelRequestSchema, { name: ctx.resourceName ?? nameOf(), teacher: s.one("teacher"), pcaDims: widthOf(s), sessions: 1 });
  },
  async watch(box, request, s, ctx) {
    const { signal, clients: { training } } = ctx;
    const { name, teacher } = request;
    const source = ready.get(ctx.clients)?.teachers.find((t) => t.name === teacher);
    if (!source) throw new Error("Teacher missing.");
    const panel = el("div", { class: "training-lesson" });
    box.replaceChildren(panel);
    const report = timeline(panel);
    const texts = s.all("text");
    const base = await compare(ctx, teacher, texts);
    const pieces = await cut(ctx, teacher, texts);
    signal.throwIfAborted();
    let trained: StaticModelDescriptor | undefined;
    try {
      for await (const { update } of training.trainStaticModel(request, { signal })) {
        if (trained) throw new Error("Unexpected event after the model receipt.");
        if (update.case === "progress") report(update.value);
        else if (update.case === "trained" && update.value.model && owns(update.value.model, name, source)) trained = update.value.model;
        else throw new Error("Unexpected training receipt.");
      }
      if (!trained?.verified || !trained.served || trained.dims !== request.pcaDims) throw new Error("Missing verified model at the requested width.");
      const { models } = await training.listStaticModels({}, { signal });
      if (!models.some((m) => m.name === name && m.manifestSha256 === trained?.manifestSha256 && m.served && m.verified)) throw new Error("The model is not listed as served and verified.");
      const table = await compare(ctx, name, texts);
      if (table.width !== request.pcaDims) throw new Error("Unexpected vector width.");
      const doc: DistillDoc = { texts, pieces, teacher: base.scores, table: table.scores, widths: [base.width, table.width] };
      const bytes = trained.files.find((f) => f.path.endsWith(".safetensors") && f.path.startsWith("weights/"))?.size;
      panel.append(el("p", { class: "turbo-note", text: `The table has ${trained.vocabSize.toLocaleString("en")} rows of ${trained.dims} numbers${bytes === undefined ? "" : `, ${bytes.toLocaleString("en")} bytes`}.` }), rankFigure({
        frames: distillStory(doc),
        heads: ["#", "line", "cosine"],
        label: `How near each line is to ${texts[0]}`,
        plays: "The ranking of the teacher, then the ranking of the table",
        idle: "Point at a line to read both of its cosines.",
        reads: (key) => distillReads(doc, key),
        above: bagView(doc),
        caption: `The cosine of each line to the first, ${texts[0]}`,
        columns: ["line", `teacher, ${base.width} numbers`, `table, ${table.width} numbers`],
        rows: distillRows(doc),
      }));
    } finally {
      if (!trained) ctx.unconfirmed?.(`Training ended without a receipt. Check Models for ${name}.`);
      else {
        try {
          const deleted = await training.deleteStaticModel({ name }, { timeoutMs: 15000 });
          if (!deleted.unloaded) throw new Error("Unload not confirmed.");
        } catch (e) {
          const message = `Check removal of ${name}. ${String(e)}`;
          if (signal.aborted) ctx.unconfirmed?.(message);
          throw new Error(message);
        }
      }
    }
    return `Verified, used and removed ${name}.`;
  },
  async call() { throw new Error("Training needs a live stream."); },
  draw(box, reply) {
    box.replaceChildren(el("p", { text: reply.update.case === "trained" ? "Recorded model receipt. No model was trained here." : "One recorded training update." }));
  },
});
