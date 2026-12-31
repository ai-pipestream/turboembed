// One independent analysis per method, also when a block compares them.
// In particular, do not combine the steps into a vote: the reader wants
// to see what each one missed.
import { create } from "@bufbuild/protobuf";
import { AnalysisService, AnalyzePipelineRequestSchema, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent } from "../../gen/turbo_analysis_pb.js";
import { OffsetMode, type TypedDocumentResult } from "../../gen/turbo_typed_annotations_pb.js";
import type { Mention } from "../../viz/entities.js";
import type { WaysDoc } from "../../viz/threeways.js";
import { analyzed, annotationsOf, spanOf, typedOf } from "../analysis.js";
import { recipe, type Context, type Pick, type Settings } from "../contract.js";
import { textOf } from "../viewdoc.js";
import { waysFigure } from "../waysview.js";

const RULES = "turbo-namefind:rule-entities";
const OPEN = "turbo:gliner";
const HEAD = "turbo-tagger:entities";

function step(settings: Settings): string {
  switch (settings.one("method")) {
    case "rules": return RULES;
    case "head": return HEAD;
    case "open": return OPEN;
    // The first of the three; the call runs the other two after it.
    case "all": return RULES;
    default: throw new Error("Choose rules, head, open or all.");
  }
}

/** The methods of `method: all`, in the order the figure tells them. */
const WAYS = [
  { step: RULES, name: "Rules", about: "The rules know what a date, a time, a sum of money and a percentage look like.", many: true },
  { step: HEAD, name: "Tagger", about: "The tagger has seen marked texts, and its labels were fixed then." },
  { step: OPEN, name: "Your labels", about: "This model gets your labels together with the text." },
];
const others = new WeakMap<AnalyzePipelineRequest, (AnalyzePipelineRequest | null)[]>();
const ways = new WeakMap<AnalyzeProgressiveEvent, WaysDoc>();

function models(settings: Settings, ctx: Context): string[] {
  return (ctx.served?.bundles ?? []).filter((b) => b.headSteps.includes(step(settings))).map((b) => b.name);
}

function requestFor(which: string, model: string, text: string, settings: Settings): AnalyzePipelineRequest {
  const steps = ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", ...(which === OPEN ? ["turbo:subwords"] : []), which];
  const labels = (settings.one("labels") ?? "").split(",").map((label) => label.trim());
  if (which === OPEN && labels.some((label) => !label)) throw new Error("Give a label on each side of a comma.");
  const openSpan = which === OPEN ? { labels, threshold: 0.5 } : undefined;
  return create(AnalyzePipelineRequestSchema, { docId: "lesson", text, steps, model, openSpan, typedResult: { offsets: OffsetMode.UTF16 } });
}

/** What one step found. */
function foundIn(typed: TypedDocumentResult): Mention[] {
  const text = typed.rawText;
  return annotationsOf(typed, "turbo:entities").map((a) => {
    if (a.value.case !== "entity") throw new Error("Expected an entity.");
    const { start, end } = spanOf(a);
    if (start >= end || end > text.length) throw new Error("An entity lies outside the text.");
    const { kind, canonical } = a.value.value;
    return { start, end, text: text.slice(start, end), kind, canonical };
  });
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
    if (step(settings) === OPEN || settings.one("method") === "all") picks.push({ kind: "line", key: "labels", label: "Labels, separated by commas", value: settings.one("labels") ?? "" });
    if (step(settings) !== RULES && !settings.one("model")) picks.push({ kind: "choice", key: "model", label: "Model", options: models(settings, ctx).map((name) => ({ value: name, label: name })) });
    return picks;
  },
  request(settings, ctx) {
    const text = textOf(settings);
    if (settings.one("method") === "all") {
      const first = requestFor(RULES, "", text, settings);
      const by = (which: string): string | undefined => ctx.served?.bundles.find((b) => b.headSteps.includes(which))?.name;
      others.set(first, [HEAD, OPEN].map((which) => (by(which) === undefined ? null : requestFor(which, by(which)!, text, settings))));
      return first;
    }
    const which = step(settings);
    return requestFor(which, which === RULES ? "" : settings.one("model") ?? models(settings, ctx)[0], text, settings);
  },
  calls: (request) => 1 + (others.get(request) ?? []).filter(Boolean).length,
  async call(request, ctx) {
    const event = await analyzed(request, ctx);
    const rest = others.get(request);
    if (rest) {
      const found = [foundIn(typedOf(event)).map(({ start, end, kind }) => ({ start, end, kind }))] as WaysDoc["ways"][number]["found"][];
      for (const next of rest) {
        const answer = next && (await analyzed(next, ctx));
        found.push(answer ? foundIn(typedOf(answer)).map(({ start, end, kind }) => ({ start, end, kind })) : null);
      }
      ways.set(event, { text: request.text, ways: WAYS.map((w, i) => ({ ...w, found: found[i] })) });
    }
    return event;
  },
  draw(box, answer, request) {
    const typed = typedOf(answer);
    const text = typed.rawText;
    const compared = ways.get(answer);
    if (compared) return box.replaceChildren(waysFigure(compared));
    const mentions = foundIn(typed);
    if (mentions.length > 100) throw new Error("This figure shows at most 100 mentions. Try a shorter text.");
    const way = WAYS.find((w) => request.steps.includes(w.step))!;
    box.replaceChildren(waysFigure({ text, ways: [{ ...way, name: request.model || way.name, found: mentions }] }));
  },
});
