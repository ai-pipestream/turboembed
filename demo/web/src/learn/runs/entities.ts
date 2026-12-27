// One independent analysis per block. In particular, do not combine
// the steps into a vote: the reader wants to see what each one missed.
import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { AnalysisService, AnalyzePipelineRequestSchema, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent } from "../../gen/turbo_analysis_pb.js";
import { OffsetMode } from "../../gen/turbo_typed_annotations_pb.js";
import { legend, type Seg } from "../../marks.js";
import { gather, together, type Mention } from "../../viz/entities.js";
import { analyzed, annotationsOf, spanOf, typedOf } from "../analysis.js";
import { recipe, type Context, type Pick, type Settings } from "../contract.js";
import { annotated, colourSlot, foundList } from "../figures/annotated.js";
import { constellation } from "../figures/constellation.js";
import { textOf } from "../viewdoc.js";

const RULES = "turbo-namefind:rule-entities";
const OPEN = "turbo:gliner";
const HEAD = "turbo-tagger:entities";

function step(settings: Settings): string {
  switch (settings.one("method")) {
    case "rules": return RULES;
    case "head": return HEAD;
    case "open": return OPEN;
    default: throw new Error("Choose rules, head or open.");
  }
}

function models(settings: Settings, ctx: Context): string[] {
  return (ctx.served?.bundles ?? []).filter((b) => b.headSteps.includes(step(settings))).map((b) => b.name);
}

// A stretch of text may carry more than one label. Cut at every edge
// so that no part of an overlapping mention hides another one.
export function stretches(text: string, mentions: Mention[]): Seg[] {
  const ends = [...new Set([0, text.length, ...mentions.flatMap((m) => [m.start, m.end])])].sort((a, b) => a - b);
  return ends.slice(1).map((end, i) => {
    const start = ends[i];
    const annotations = mentions.flatMap((m, item) =>
      m.start <= start && end <= m.end ? [{ layer: "turbo:entities", instance: "", item, label: m.kind, score: 0 }] : [],
    );
    return { text: text.slice(start, end), annotations };
  });
}

// Use the marks' reading order and wrap at the same palette boundary.
export function entitySlots(segs: Seg[]): Map<string, number> {
  return new Map(legend(segs, new Set()).map((s) => [s.name, colourSlot(s.index)]));
}

export const entities = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  off(settings, ctx) {
    const which = step(settings);
    if (!ctx.served || which === RULES) return "";
    const want = settings.one("model");
    const names = models(settings, ctx);
    if (want ? names.includes(want) : names.length) return "";
    const needs = which === HEAD ? "an entity tagger" : "a GLiNER package after checking and accepting its terms";
    return `Load ${needs} for ${which} on the server. This lesson downloads nothing.`;
  },
  picks(settings, ctx) {
    const picks: Pick[] = [{ kind: "lines", key: "text", label: "Text", values: settings.all("text"), whole: true }];
    if (step(settings) === OPEN) picks.push({ kind: "line", key: "labels", label: "Labels, separated by commas", value: settings.one("labels") ?? "" });
    if (step(settings) !== RULES && !settings.one("model")) picks.push({ kind: "choice", key: "model", label: "Model", options: models(settings, ctx).map((name) => ({ value: name, label: name })) });
    return picks;
  },
  request(settings, ctx) {
    const which = step(settings);
    const model = which === RULES ? "" : settings.one("model") ?? models(settings, ctx)[0];
    const steps = ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", ...(which === OPEN ? ["turbo:subwords"] : []), which];
    const labels = (settings.one("labels") ?? "").split(",").map((label) => label.trim());
    if (which === OPEN && labels.some((label) => !label)) throw new Error("Give a label on each side of a comma.");
    const openSpan = which === OPEN ? { labels, threshold: 0.5 } : undefined;
    return create(AnalyzePipelineRequestSchema, { docId: "lesson", text: textOf(settings), steps, model, openSpan, typedResult: { offsets: OffsetMode.UTF16 } });
  },
  call: (request, ctx) => analyzed(request, ctx),
  draw(box, answer, request) {
    const typed = typedOf(answer);
    const text = typed.rawText;
    const mentions = annotationsOf(typed, "turbo:entities").map((a) => {
      if (a.value.case !== "entity") throw new Error("Expected an entity.");
      const { start, end } = spanOf(a);
      if (start >= end || end > text.length) throw new Error("An entity lies outside the text.");
      const { kind, canonical } = a.value.value;
      return { start, end, text: text.slice(start, end), kind, canonical };
    });
    const source = request.model || RULES;
    const count = mentions.length;
    const note = el("p", { class: "turbo-note", text: count ? `${source} found ${count} ${count === 1 ? "mention" : "mentions"}.` : `${source} found no mentions.` });
    if (count > 100) throw new Error("This figure shows at most 100 mentions. Try a shorter text.");
    if (!count) {
      box.replaceChildren(note, el("p", { class: "doc", text }));
      return;
    }
    const segs = stretches(text, mentions);
    box.replaceChildren(note, annotated(segs, new Set(), true));
    const list = foundList(segs);
    if (list) box.append(list);
    const { entities, of } = gather(mentions);
    if (entities.length > 16) {
      box.append(el("p", { text: "More than 16 names. Try a shorter text to see the constellation." }));
      return;
    }
    const sentences = annotationsOf(typed, "turbo:sentences").map(spanOf);
    const pairs = together(mentions, of, sentences);
    const slots = entitySlots(segs);
    const info = el("p", { class: "info", role: "status", text: "Focus a dot to read its name. A dotted line joins names in the same sentence." });
    const listeners: ((i: number | null) => void)[] = [];
    const chart = constellation({ entities, mentions, edges: [], pairs, slots, text, sentences, chunks: [] }, info,
      (i) => listeners.forEach((fn) => fn(i)), (fn) => listeners.push(fn));
    chart.tabIndex = 0;
    chart.setAttribute("role", "group");
    chart.setAttribute("aria-label", "Names in the same sentence");
    const hint = el("p", { class: "entity-pan", text: "Scroll the picture sideways to see every name." });
    box.append(hint, el("div", { class: "figure" }, chart), info);
  },
});
