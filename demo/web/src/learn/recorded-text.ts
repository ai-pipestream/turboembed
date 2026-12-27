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
import { tokens, tokenDoc, PIECES } from "./runs/tokens.js";
import { offlineContext, pin } from "./recording.js";
import { pairDoc } from "../viz/pairstory.js";
import { summaryLine } from "../viz/normstory.js";
import { el } from "../dom.js";
import { normalizedOf, normRequest } from "./normdoc.js";
import { docOf, figure, normalize, queriesOf, sameSteps } from "./runs/normalize.js";
import { pairs } from "./runs/pairs.js";
import { offsets, unitOfMode } from "./runs/offsets.js";
import { views } from "./runs/views.js";
import { viewDoc } from "./viewdoc.js";

const recipes = { views, offsets, normalize, pairs, tokens };
export type TextKind = keyof typeof recipes;

export function isTextKind(name: string): name is TextKind {
  return Object.hasOwn(recipes, name);
}

export function textExercise(name: TextKind, settings: Settings) {
  const recipe = recipes[name];
  const context = offlineContext();
  const raw = recipe.request(settings, context);
  if (!isMessage(raw, AnalyzePipelineRequestSchema)) throw Error("Expected a document request.");
  const request = raw;
  const queries = name === "normalize" ? queriesOf(settings) : [];
  const requests = [request];
  if (name === "normalize" && sameSteps(settings)) {
    requests.push(...queries.map((q) => normRequest(q, request.steps)));
  }
  const ids = requests.map((r) => new Sha256().update(toBinary(AnalyzePipelineRequestSchema, r)).hex());
  async function read(data: Uint8Array) {
    const [event, ...answers] = await recordedEvents(data, requests);
    if (name === "normalize") return { event, doc: docOf(request, event, queries, answers) };
    if (name === "tokens") {
      const { id, digest } = pin(request.model);
      const typed = typedOf(event);
      const bundle = typed.models.find((m) => m.annotator === PIECES)?.bundle;
      if (bundle?.id !== id || bundle.revision !== "1" || bundle.sha256 !== digest) {
        throw Error("Unexpected recorded subword model.");
      }
      const doc = tokenDoc(event, request.model);
      if (!doc.sentences.length || !doc.words.length || !doc.pieces.length) throw Error("Missing token rows.");
    } else if (name === "pairs") {
      pairDoc(normalizedOf(event, request.steps));
    } else if (name === "views") {
      if (!viewDoc(event).words.length) throw Error("No words in the recorded view.");
    } else {
      const doc = typedOf(event);
      const spans = annotationsOf(doc, "turbo:tokens").map(spanOf);
      if (!wordsOf(counts(doc.rawText), unitOfMode(doc.offsets), spans)?.length) throw Error("Invalid recorded offsets.");
    }
    return { event };
  }
  return {
    requests,
    decode: async (data: Uint8Array) => (await read(data)).event,
    pair: (data: Uint8Array) => [...ids, new Sha256().update(data).hex()].join(" "),
    async draw(box: HTMLElement, data: Uint8Array) {
      const { event, doc } = await read(data);
      if (doc) {
        box.replaceChildren(el("p", { class: "turbo-note turbo-where", text: summaryLine(doc) }), figure(doc));
      } else {
        recipe.draw(box, event, request, context);
      }
    },
  };
}
