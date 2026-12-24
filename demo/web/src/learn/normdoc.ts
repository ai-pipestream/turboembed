// What `run normalize` and `run pairs` send, and what they read from an
// answer: a text through a chain of normalization steps, with the text
// of every view and the edits that made it. The typed answer has the
// edits, and the text of the one view it was asked for. The document
// graph beside it has the text of all of them.

import { spanDecoder } from "../viz/units.js";
import { create } from "@bufbuild/protobuf";
import { AnalyzePipelineRequestSchema, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent } from "../gen/turbo_analysis_pb.js";
import { OffsetMode } from "../gen/turbo_typed_annotations_pb.js";
import { walkGraph } from "../graphwire.js";
import type { Normalized } from "../viz/normstory.js";
import { decode } from "../viz/views.js";
import { finalOf, typedOf } from "./analysis.js";
import type { Settings } from "./contract.js";

/** What the id of every normalization step starts with. */
export const NORMALIZE = "turbo:normalize";

/** The most normalization steps the server puts one text through. */
export const MOST_STEPS = 8;

/** The normalization steps a block's `step` lines name, in order. Another step makes no view, so it is refused before anything is sent. */
export function stepsOf(settings: Settings): string[] {
  const steps = settings.all("step");
  if (!steps.length) throw new Error("there is no step: write one or more in the box, such as turbo:normalize:nfkc");
  const other = steps.find((s) => s !== NORMALIZE && !s.startsWith(`${NORMALIZE}:`));
  if (other !== undefined) throw new Error(`"${other}" is not a normalization step. Their names start with ${NORMALIZE}, as in ${NORMALIZE}:nfkc`);
  if (steps.length > MOST_STEPS) throw new Error(`there are ${steps.length} steps, and a call takes at most ${MOST_STEPS} normalization steps`);
  return steps;
}

/**
 * The request that puts `text` through `steps`. Each step makes one view
 * from the one before it, so the last view's number is how many steps
 * there are, and the typed answer is asked for there.
 */
export function normRequest(text: string, steps: readonly string[]): AnalyzePipelineRequest {
  return create(AnalyzePipelineRequestSchema, { docId: "lesson", text, steps: [...steps], typedResult: { view: steps.length, offsets: OffsetMode.UTF8 } });
}

/** The text of every view of a document graph, the text as sent first. */
export function viewTexts(graph: Uint8Array): string[] {
  const views = walkGraph(graph).parts?.find((p) => p.name === "views")?.parts ?? [];
  return views.map((v, k) => {
    // An option's tag of one byte, the length in four, then the text.
    const text = v.parts?.find((p) => p.name === "text");
    if (!text || text.len < 5) throw new Error(`the answer's graph has no text for view ${k}`);
    return spanDecoder.decode(graph.subarray(text.at + 5, text.at + text.len));
  });
}

/** Reads the final event of an analysis that `normRequest` asked for. */
export function normalizedOf(event: AnalyzeProgressiveEvent, steps: readonly string[]): Normalized {
  const mapping = typedOf(event).mapping?.payload;
  if (mapping?.case !== "inline") throw new Error("the answer has no mapping between its views");
  const texts = viewTexts(finalOf(event).graph);
  if (texts.length !== steps.length + 1) throw new Error(`${steps.length} steps were asked for, and the answer has ${texts.length - 1} views`);
  const edits = texts.map((_, k) => decode(mapping.value.views.find((v) => v.view === k)?.edits ?? []));
  return { steps: [...steps], texts, edits: edits.slice(1) };
}
