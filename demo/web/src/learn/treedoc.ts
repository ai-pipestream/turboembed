// What the blocks about dependency trees read from one analysis: the
// sentences of a text, and for each word its head and its relation.

import { create } from "@bufbuild/protobuf";
import { AnalyzePipelineRequestSchema, type AnalyzePipelineRequest } from "../gen/turbo_analysis_pb.js";
import { OffsetMode, type TypedDocumentResult } from "../gen/turbo_typed_annotations_pb.js";
import { rootOf, type DepWord, type Parse } from "../viz/deptree.js";
import { annotationsOf, layerOf, spanOf } from "./analysis.js";
import type { Context, Pick as Choice, Settings } from "./contract.js";
import { where } from "./devices.js";
import { unmet } from "./needs.js";
import { textOf } from "./viewdoc.js";

const [PARSE, TAGS] = ["turbo-tagger:dependencies", "turbo-tagger:pos"];

/** The steps, in the order they run. The parser is a model's; the parts of speech come too when the same model gives them. */
export const stepsOf = (tags: boolean): string[] => ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", PARSE, ...(tags ? [TAGS] : [])];

type Served = Pick<Context, "served">;

/** The served models that find the head of a word. */
const models = (ctx: Served): { name: string; tags: boolean }[] => (ctx.served?.bundles ?? []).filter((b) => b.headSteps.includes(PARSE)).map((b) => ({ name: b.name, tags: b.headSteps.includes(TAGS) }));

/** Why the server cannot parse, or "" when it can. */
export function parserOff(settings: Settings, ctx: Served): string {
  if (!ctx.served) return "";
  const want = settings.one("model");
  if (want && !models(ctx).some((m) => m.name === want)) return `The server does not serve the model ${want}, or it is no parser. Load it in the workbench's Models tab.`;
  return unmet({ kind: "step", name: PARSE }, ctx.served, null);
}

/** The text's box, and the choice of a model when the server has more than one and the lesson names none. */
export const parserPicks = (settings: Settings, ctx: Context): Choice[] => [
  { kind: "lines", key: "text", label: "The text, in English", values: settings.all("text"), whole: true },
  ...(settings.one("model") ? [] : [{ kind: "choice" as const, key: "model", label: "Model", options: models(ctx).map(({ name }) => ({ value: name, label: [name, where(ctx.served, name)].filter(Boolean).join(" on ") })) }]),
];

export function parserRequest(settings: Settings, ctx: Context): AnalyzePipelineRequest {
  const model = settings.one("model") ?? models(ctx)[0]?.name ?? "";
  const tags = models(ctx).some((m) => m.name === model && m.tags);
  return create(AnalyzePipelineRequestSchema, { docId: "lesson", text: textOf(settings), steps: stepsOf(tags), model, typedResult: { view: 0, offsets: OffsetMode.UTF16 } });
}

/**
 * The sentences of an answer that have a word. The server numbers the
 * words of the whole text; here a head is a number in its own sentence,
 * and one outside of it becomes a number that no word has, so that the
 * sentence counts as no tree.
 */
export function parsesOf(typed: TypedDocumentResult): Parse[] {
  const text = typed.rawText;
  const tokens = annotationsOf(typed, "turbo:tokens").map(spanOf);
  const arcs = new Map(annotationsOf(typed, "turbo:dependencies").flatMap((a) => (a.value.case === "dependency" ? [[a.value.value.targetIndex, a.value.value] as const] : [])));
  const tags = layerOf(typed, "turbo:pos")?.annotations ?? [];
  const tagAt = new Map(tags.flatMap((a) => (a.value.case === "posTag" ? [[spanOf(a).start, a.value.value.tag] as const] : [])));
  return annotationsOf(typed, "turbo:sentences").flatMap((s) => {
    const { start, end } = spanOf(s);
    const its = tokens.flatMap((t, i) => (start <= t.start && t.end <= end ? [i] : []));
    if (!its.length) return [];
    const words = its.map((i): DepWord => {
      const arc = arcs.get(i);
      if (!arc) throw new Error(`the answer has no head for word ${i + 1} of the text`);
      const { start: from, end: to } = tokens[i];
      return { start: from, end: to, written: text.slice(from, to), tag: tagAt.get(from) ?? "", head: arc.headIndex === undefined ? null : its.indexOf(arc.headIndex), relation: arc.relation };
    });
    return [{ text, start, end, words }];
  });
}

/** The same sentences when each of them is a tree. Neither block can draw one that is not. */
export function treesOf(typed: TypedDocumentResult): Parse[] {
  const parses = parsesOf(typed);
  if (parses.some(({ words }) => rootOf(words) === null)) throw new Error("the heads of a sentence do not make a tree");
  return parses;
}
