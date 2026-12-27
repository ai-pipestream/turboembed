// The currency figure compares the response for signs alone with the
// response for the document. Keep every event of both calls, in order.
import { toBinary } from "@bufbuild/protobuf";
import { AnalyzePipelineRequestSchema } from "../gen/turbo_analysis_pb.js";
import { recordedEvents } from "./recorded-events.js";
import { Sha256 } from "../sha256.js";
import { typedOf } from "./analysis.js";
import type { Settings } from "./contract.js";
import { docOf, moneyRequest, withRates } from "./moneydoc.js";
import { askOf, CREDITS, figure, MOST_AMOUNTS, MOST_CHARS } from "./runs/money.js";
import { textOf } from "./viewdoc.js";

declare const RECORDED_FLOOD: string;
export function currencyExercise(settings: Settings) {
  const ask = askOf(settings);
  const sample = settings.one("sample");
  if (sample && sample !== "flood_levy.txt") throw Error("Unknown article.");
  const text = sample ? RECORDED_FLOOD : textOf(settings);
  if (!text || [...text].length > MOST_CHARS) throw Error("Invalid currency exercise.");
  const requests = [moneyRequest(text, ask)];
  if (ask.step !== "sign") requests.unshift(moneyRequest(text, { ...ask, step: "sign", home: "" }));
  const ids = requests.map((r) => new Sha256().update(toBinary(AnalyzePipelineRequestSchema, r)).hex());

  async function decode(data: Uint8Array) {
    const [plain, full] = (await recordedEvents(data, text, requests.length)).map(typedOf);
    if (full && ask.step === "converted") withRates(full);
    const doc = docOf(ask, text, plain, full);
    if (!doc.amounts.length || doc.amounts.length > MOST_AMOUNTS) throw Error("Invalid recorded amount count.");
    if (sample && ask.step === "converted") doc.told = true;
    return doc;
  }
  return {
    requests, decode,
    pair(data: Uint8Array) {
      return [...ids, new Sha256().update(data).hex()].join(" ");
    },
    async draw(box: HTMLElement, data: Uint8Array) {
      box.replaceChildren(figure(await decode(data), sample ? CREDITS[sample] : undefined));
    },
  };
}
