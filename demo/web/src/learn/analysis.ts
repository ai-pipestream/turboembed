// One analysis of a text, as a run block makes it: the progressive call
// read to its end, and the layers of its typed answer by their ids. The
// blocks that draw sentences, tokens, views or chunks all start here.

import { Code, ConnectError } from "@connectrpc/connect";
import type { AnalyzePipelineRequest, AnalyzeProgressiveEvent, DocumentGraphResponse } from "../gen/turbo_analysis_pb.js";
import type { TypedAnnotation, TypedDocumentResult, TypedLayer } from "../gen/turbo_typed_annotations_pb.js";
import type { Context } from "./contract.js";

/**
 * Sends `request` to `AnalyzeDocumentProgressive` and reads the stream
 * to its end. Returns the `complete` event, which carries the final
 * graph and its typed projection: the one message a run block draws
 * and a recorded answer holds. `seen` is told every event as it
 * arrives, for a block that shows the stream itself.
 */
export async function analyzed(request: AnalyzePipelineRequest, ctx: Context, seen?: (event: AnalyzeProgressiveEvent) => void): Promise<AnalyzeProgressiveEvent> {
  let done: AnalyzeProgressiveEvent | undefined;
  for await (const event of ctx.clients.analysis.analyzeDocumentProgressive(request, { signal: ctx.signal })) {
    seen?.(event);
    if (event.event.case === "complete") done = event;
  }
  // A stream that ends with no final answer is a failed call, not a block that sent nothing.
  if (!done) throw new ConnectError("the stream ended without its final answer", Code.DataLoss);
  return done;
}

/** The final answer an event of the stream carries; an event of another kind is not one a block can draw. */
export function finalOf(event: AnalyzeProgressiveEvent): DocumentGraphResponse {
  if (event.event.case !== "complete") throw new Error("the answer is not the stream's final event");
  return event.event.value;
}

/** The typed projection of a final answer, which the request asks for with `typed_result`. */
export function typedOf(event: AnalyzeProgressiveEvent): TypedDocumentResult {
  const typed = finalOf(event).typed;
  if (!typed) throw new Error("the answer has no typed projection");
  return typed;
}

/** The layer `id` of a typed answer: its default instance, or the first when it has no default. Undefined when absent. */
export function layerOf(typed: TypedDocumentResult, id: string): TypedLayer | undefined {
  const all = typed.layers.filter((l) => l.id === id);
  return all.find((l) => l.instance === "") ?? all[0];
}

/** The annotations of layer `id`, in text order; a layer the answer lacks is a step that did not run. */
export function annotationsOf(typed: TypedDocumentResult, id: string): TypedAnnotation[] {
  const layer = layerOf(typed, id);
  if (!layer) throw new Error(`the answer has no ${id} layer`);
  return layer.annotations;
}

/** Where an annotation lies in its view: from the start of its first span to the end of its last. */
export function spanOf(a: TypedAnnotation): { start: number; end: number } {
  if (!a.spans.length) throw new Error("an annotation has no span");
  return { start: a.spans[0].start, end: a.spans[a.spans.length - 1].end };
}
