// Text recipes use the same generated request and reader as the live
// page. Check that a saved result actually maps its views and words.
import { isMessage, toBinary } from "@bufbuild/protobuf";
import { AnalyzePipelineRequestSchema } from "../gen/turbo_analysis_pb.js";
import { Sha256 } from "../sha256.js";
import { counts } from "../viz/units.js";
import { wordsOf } from "../viz/offsetstory.js";
import { annotationsOf, spanOf, typedOf } from "./analysis.js";
import type { Settings } from "./contract.js";
import { recordedEvents } from "./recorded-events.js";
import { offlineContext } from "./recording.js";
import { offsets, unitOfMode } from "./runs/offsets.js";
import { views } from "./runs/views.js";
import { viewDoc } from "./viewdoc.js";

export function textExercise(name: "views" | "offsets", settings: Settings) {
  const recipe = name === "views" ? views : offsets;
  const context = offlineContext();
  const request = recipe.request(settings, context);
  if (!isMessage(request, AnalyzePipelineRequestSchema)) throw Error("Expected a document request.");
  const id = new Sha256().update(toBinary(AnalyzePipelineRequestSchema, request)).hex();
  const requests = [request];
  async function decode(data: Uint8Array) {
    const [event] = await recordedEvents(data, requests);
    if (name === "views") {
      if (!viewDoc(event).words.length) throw Error("No words in the recorded view.");
    } else {
      const doc = typedOf(event);
      const spans = annotationsOf(doc, "turbo:tokens").map(spanOf);
      if (!wordsOf(counts(doc.rawText), unitOfMode(doc.offsets), spans)?.length) throw Error("Invalid recorded offsets.");
    }
    return event;
  }
  return {
    requests, decode,
    pair: (data: Uint8Array) => id + " " + new Sha256().update(data).hex(),
    async draw(box: HTMLElement, data: Uint8Array) {
      recipe.draw(box, await decode(data), request, context);
    },
  };
}
