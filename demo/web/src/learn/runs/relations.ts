// The scorer refers to mentions in the graph. Resolve both ends before
// grouping names in the drawing, and keep a row for every prediction.
import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { AnalysisService, AnalyzePipelineRequestSchema, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent } from "../../gen/turbo_analysis_pb.js";
import { LayerWireStatus, OffsetMode, type TypedDocumentResult } from "../../gen/turbo_typed_annotations_pb.js";
import { gather, kindSlots, link, together, type Mention, type Relation } from "../../viz/entities.js";
import { analyzed, finalOf, spanOf } from "../analysis.js";
import { recipe, type Context, type Pick } from "../contract.js";
import { constellation } from "../figures/constellation.js";
import { textOf } from "../viewdoc.js";

const entity = "turbo:gliner";
const relation = "turbo:zero-shot-relations";
const got = new WeakMap<AnalyzeProgressiveEvent, TypedDocumentResult>();

function names(ctx: Context, step: string): string[] {
  return (ctx.served?.bundles ?? []).filter((b) => b.headSteps.includes(step)).map((b) => b.name);
}

function display(box: HTMLElement, doc: TypedDocumentResult): void {
  const layer = (id: string) => {
    const l = doc.layers.find((l) => l.id === id && !l.instance);
    if (!l || l.status !== LayerWireStatus.OK) throw new Error(`Missing or incomplete ${id} layer.`);
    return l;
  };
  const text = doc.rawText;
  const source = layer("turbo:entities");
  const scored = layer("turbo:relations");
  const mentions: Mention[] = source.annotations.map((a) => {
    if (a.value.case !== "entity") throw new Error("Expected a mention.");
    const { start, end } = spanOf(a);
    if (start >= end || end > text.length) throw new Error("The mention lies outside the text.");
    return { start, end, text: text.slice(start, end), kind: a.value.value.kind, canonical: a.value.value.canonical };
  });
  // Unrelated mentions may follow the last one named by an arrow.
  const bound = scored.indexesLayer.find((l) => l.layer === source.id && !l.instance)?.bound ?? 0;
  if (bound > mentions.length) {
    throw new Error("The relations do not index these mentions.");
  }
  const rows: Relation[] = scored.annotations.map((a) => {
    if (a.value.case !== "relation") throw new Error("Expected a relation.");
    const { subjectEntity: subject, objectEntity: object, kind } = a.value.value;
    if (Math.max(subject, object) >= bound || !mentions[subject] || !mentions[object]) throw new Error("A relation refers to a missing mention.");
    return { subject, object, kind, score: a.probability };
  });
  const report = el("div", { class: "relations-result" });
  const mention = (i: number) => `[${i}] ${mentions[i].text}`;
  report.append(el("p", { text: mentions.length ? mentions.map((m, i) => `${mention(i)} (${m.kind})`).join(", ") : "No mentions found." }));
  if (!rows.length) report.append(el("p", { text: "No relation was returned for these mentions and labels. Check the names and try another label." }));
  const { entities, of } = gather(mentions);
  if (entities.length && entities.length <= 16 && rows.length <= 24) {
    const edges = link(rows, of);
    const sentences = layer("turbo:sentences").annotations.map(spanOf);
    const pairs = together(mentions, of, sentences);
    const slots = kindSlots(mentions.map((m) => m.kind), 8);
    const info = el("p", { class: "info", role: "status", text: "Point to a name or use Tab. A dotted line joins names in the same sentence." });
    const listeners: ((i: number | null) => void)[] = [];
    const listParallel = new Set(edges.map((e) => [Math.min(e.from, e.to), Math.max(e.from, e.to)].join("/"))).size < edges.length;
    if (listParallel) report.append(el("p", { text: "Several arrows join the same two names. Read their labels and directions in the list below." }));
    const chart = constellation({ listParallel, entities, mentions, edges, pairs, slots, text, sentences, chunks: [] }, info,
      (i) => listeners.forEach((fn) => fn(i)), (fn) => listeners.push(fn));
    chart.tabIndex = 0;
    chart.setAttribute("role", "group");
    chart.setAttribute("aria-label", "Relations from subject to object");
    report.append(el("p", { class: "entity-pan", text: "Scroll the picture sideways to see every name." }), chart, info);
  } else if (entities.length) {
    report.append(el("p", { text: "Use at most 16 names and 24 predictions for the drawing." }));
  }
  if (rows.length) {
    const list = el("ol", { class: "relation-list" });
    for (const r of rows) {
      const score = r.score === undefined ? "unreported" : r.score.toFixed(3);
      list.append(el("li", {}, mention(r.subject), " → ", el("strong", { text: r.kind }), " → ", mention(r.object), ` (score ${score})`));
    }
    report.append(list);
  }
  box.replaceChildren(report);
}

export const relations = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  lead: true,
  calls: () => 2,
  off(settings, ctx) {
    if (!ctx.served) return "";
    for (const [key, step] of [["model", entity], ["relation-model", relation]]) {
      const fixed = settings.one(key);
      if (fixed !== undefined && !names(ctx, step).includes(fixed)) return `Load ${fixed} for ${step} on the server. Check the terms in Setting up.`;
    }
    if (names(ctx, entity).length && names(ctx, relation).length) return "";
    return "Load both an entity model for turbo:gliner and a relation model for turbo:zero-shot-relations. Check the terms in Setting up.";
  },
  picks(settings, ctx) {
    const options = (step: string) => names(ctx, step).map((name) => ({ value: name, label: name }));
    const picks: Pick[] = [
      { kind: "lines", key: "text", label: "Text", values: settings.all("text"), whole: true },
      { kind: "line", key: "labels", label: "Relation labels, separated by commas", value: settings.one("labels") ?? "" },
    ];
    if (settings.one("model") === undefined) picks.push({ kind: "choice", key: "model", label: "Entity model", options: options(entity) });
    if (settings.one("relation-model") === undefined) picks.push({ kind: "choice", key: "relation-model", label: "Relation model", options: options(relation) });
    return picks;
  },
  request(settings, ctx) {
    const labels = (settings.one("labels") ?? "").split(",").map((name) => ({ name: name.trim() }));
    if (labels.length > 4 || labels.some((l) => !l.name)) throw new Error("Give one to four relation labels separated by commas.");
    const text = textOf(settings);
    if (!text.trim()) throw new Error("Give a sentence.");
    return create(AnalyzePipelineRequestSchema, {
      docId: "lesson", text,
      model: settings.one("model") ?? names(ctx, entity)[0],
      relationModel: settings.one("relation-model") ?? names(ctx, relation)[0],
      steps: ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", "turbo:subwords", entity, relation],
      openSpan: { labels: ["person", "organization", "location"], threshold: 0.5 },
      relations: { labels, threshold: 0.5, withinSentence: true },
    });
  },
  async call(request, ctx) {
    const event = await analyzed(request, ctx, (e) => {
      if (e.event.case === "stepFailed") throw new Error(`Step ${e.event.value.stepId} failed.`);
    });
    const doc = await ctx.clients.analysis.inspectDocumentGraph({
      graph: finalOf(event).graph, docId: request.docId, offsets: OffsetMode.UTF16,
    }, { signal: ctx.signal });
    got.set(event, doc);
    return event;
  },
  draw(box, event) {
    const doc = got.get(event);
    if (!doc) throw new Error("This drawing needs the live inspection reply.");
    display(box, doc);
  },
});
