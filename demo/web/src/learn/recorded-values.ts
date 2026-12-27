// The ledger uses the whole stream. The calendar uses one query reply.
import { fromBinary, toBinary } from "@bufbuild/protobuf";
import { AnalyzePipelineRequestSchema } from "../gen/turbo_analysis_pb.js";
import { AnalyzeQueryRequestSchema, AnalyzeQueryResponseSchema } from "../gen/turbo_analyze_query_pb.js";
import { Sha256 } from "../sha256.js";
import { mentionsOf, valueDoc } from "../viz/valuestory.js";
import { parseIso, story } from "../viz/calendarstory.js";
import { typedOf } from "./analysis.js";
import type { Settings } from "./contract.js";
import { recordedEvents } from "./recorded-events.js";
import { LIMIT, offlineContext } from "./recording.js";
import { filterRequest, filters } from "./runs/filters.js";
import { values, valuesRequest } from "./runs/values.js";

function pairFor(bytes: Uint8Array) {
  const id = new Sha256().update(bytes).hex();
  return (data: Uint8Array) => id + " " + new Sha256().update(data).hex();
}

export function ledgerExercise(settings: Settings) {
  const request = valuesRequest(settings);
  async function decode(data: Uint8Array) {
    const [event] = await recordedEvents(data, request.text, 1);
    if (!mentionsOf(valueDoc(typedOf(event))).length) throw Error("Missing recorded values.");
    return event;
  }
  return {
    requests: [request], decode, pair: pairFor(toBinary(AnalyzePipelineRequestSchema, request)),
    async draw(box: HTMLElement, data: Uint8Array) {
      values.draw(box, await decode(data), request, offlineContext());
    },
  };
}

export function calendarExercise(settings: Settings) {
  const query = filterRequest(settings);
  function decode(data: Uint8Array) {
    if (!data.length || data.length > LIMIT) throw Error("Invalid recording size.");
    const answer = fromBinary(AnalyzeQueryResponseSchema, data);
    if (answer.query !== query.query || !answer.filters.length) throw Error("Missing or unrelated recorded filters.");
    story(answer, parseIso(query.referenceDateIso));
    return answer;
  }
  return {
    query, decode, pair: pairFor(toBinary(AnalyzeQueryRequestSchema, query)),
    draw(box: HTMLElement, data: Uint8Array) {
      filters.draw(box, decode(data), query, offlineContext());
    },
  };
}
