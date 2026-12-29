// The currency figure compares the response for signs alone with the
// response for the document. Keep every event of both calls, in order.
import { fromBinary, toBinary } from "@bufbuild/protobuf";
import { AnalyzePipelineRequestSchema, AnalyzeProgressiveEventSchema } from "../gen/turbo_analysis_pb.js";
import { ProcessingStatus, type TypedDocumentResult } from "../gen/turbo_typed_annotations_pb.js";
import { Sha256 } from "../sha256.js";
import { typedOf } from "./analysis.js";
import type { Settings } from "./contract.js";
import { docOf, moneyRequest, withRates } from "./moneydoc.js";
import { askOf, CREDITS, figure, MOST_AMOUNTS, MOST_CHARS } from "./runs/money.js";
import { textOf } from "./viewdoc.js";

declare const RECORDED_FLOOD: string;
export const MAX_STREAM = 256 * 1024;

// One gzip member per exercise. Each frame starts with its byte length
// and arrival time in microseconds from the start of the call (two
// little-endian u32s). A receipt ends a call and resets its clock.
async function inflate(data: Uint8Array): Promise<Uint8Array> {
  if (!data.length || data.length > 65536) throw Error("Invalid recording size.");
  const reader = new Blob([data.slice()]).stream().pipeThrough(new DecompressionStream("gzip")).getReader();
  const result = new Uint8Array(MAX_STREAM);
  let at = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return result.subarray(0, at);
      if (value.length > result.length - at) throw Error("The recorded stream is too large.");
      result.set(value, at);
      at += value.length;
    }
  } finally {
    await reader.cancel();
  }
}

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
    const bytes = await inflate(data);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    let at = 0;
    function call(): TypedDocumentResult {
      let complete: TypedDocumentResult | undefined;
      let last = 0;
      let expected = 0;
      for (let seq = 1; at + 8 <= bytes.length; seq++) {
        const size = view.getUint32(at, true);
        const time = view.getUint32(at + 4, true);
        at += 8;
        if (time < last || !size || size > bytes.length - at) throw Error("Broken stream frame.");
        last = time;
        const event = fromBinary(AnalyzeProgressiveEventSchema, bytes.subarray(at, at + size));
        at += size;
        if (Number(event.sequence) !== seq) throw Error("Missing or reordered event.");
        const part = event.event;
        if (seq === 1 && part.case === "started") {
          expected = part.value.stepIds.length;
        } else if (expected && seq <= expected + 1 && part.case === "layersReady") {
          continue;
        } else if (expected && seq === expected + 2 && part.case === "complete") {
          complete = typedOf(event);
        } else if (complete && part.case === "receipt" && part.value.status === ProcessingStatus.COMPLETE && complete.rawText === text) {
          return complete;
        } else {
          throw Error("Unexpected event in the currency recording.");
        }
      }
      throw Error("Incomplete currency recording.");
    }
    const plain = call();
    const full = requests.length === 2 ? call() : undefined;
    if (full && ask.step === "converted") withRates(full);
    if (at !== bytes.length) throw Error("Extra recorded events.");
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
