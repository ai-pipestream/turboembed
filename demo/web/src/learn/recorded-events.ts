import { fromBinary } from "@bufbuild/protobuf";
import { AnalyzeProgressiveEventSchema, type AnalyzeProgressiveEvent, type AnalyzePipelineRequest } from "../gen/turbo_analysis_pb.js";
import { ProcessingStatus } from "../gen/turbo_typed_annotations_pb.js";
import { finalOf, typedOf } from "./analysis.js";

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

export async function recordedEvents(data: Uint8Array, requests: readonly AnalyzePipelineRequest[]) {
  const bytes = await inflate(data);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 0;
  function call(request: AnalyzePipelineRequest): AnalyzeProgressiveEvent {
    let complete: AnalyzeProgressiveEvent | undefined;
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
        complete = event;
      } else if (complete && part.case === "receipt" && part.value.status === ProcessingStatus.COMPLETE) {
        const typed = typedOf(complete);
        const asked = request.typedResult;
        if (!asked || typed.view !== asked.view || typed.offsets !== asked.offsets ||
            finalOf(complete).sourceText !== request.text || (typed.view === 0 && typed.rawText !== request.text)) {
          throw Error("Unexpected event for this text, view or offset unit.");
        }
        return complete;
      } else {
        throw Error("Unexpected event in the recording.");
      }
    }
    throw Error("Incomplete recording.");
  }
  const results = requests.map(call);
  if (at !== bytes.length) throw Error("Extra recorded events.");
  return results;
}
