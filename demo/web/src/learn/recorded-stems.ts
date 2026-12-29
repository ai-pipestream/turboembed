// The text and its search both go through AnalyzeQuery. Keep the two
// protobufs in request order, each with its own varint length.
import { fromBinary, toBinary } from "@bufbuild/protobuf";
import { BinaryReader } from "@bufbuild/protobuf/wire";
import { AnalyzeQueryRequestSchema, AnalyzeQueryResponseSchema, type AnalyzeQueryRequest } from "../gen/turbo_analyze_query_pb.js";
import { Sha256 } from "../sha256.js";
import type { Settings } from "./contract.js";
import { LIMIT } from "./recording.js";
import { figure, languageOf, named, requestOf, stemsRequest, wordsOf } from "./runs/stems.js";

function words(reader: BinaryReader, request: AnalyzeQueryRequest) {
  const answer = fromBinary(AnalyzeQueryResponseSchema, reader.bytes());
  if (answer.query !== request.query || answer.offsets !== request.offsets) throw Error("Unexpected text or units in recorded stems.");
  const result = wordsOf(answer);
  const folded = answer.fields.find((f) => f.field === "folded")!.bm25Terms;
  const stems = answer.fields.find((f) => f.field === "stem")!.bm25Terms;
  if (!stems.length || stems.length !== folded.length || stems.some((t, i) => {
    const other = folded[i];
    return !t.term || !other.term || t.ordinal !== other.ordinal || t.spanStart !== other.spanStart || t.spanEnd !== other.spanEnd ||
      !t.surface || t.surface !== other.surface || request.query.slice(t.spanStart, t.spanEnd) !== t.surface;
  })) throw Error("Missing or mismatched recorded words.");
  return result;
}

export function stemExercise(settings: Settings) {
  const text = stemsRequest(settings);
  const language = languageOf(settings);
  const search = requestOf(settings.one("query")!.trim(), language);
  const queries = [text, search];
  const ids = queries.map((request) => new Sha256().update(toBinary(AnalyzeQueryRequestSchema, request)).hex());
  function decode(data: Uint8Array) {
    if (!data.length || data.length > LIMIT) throw Error("Invalid recording size.");
    const reader = new BinaryReader(data);
    const doc = {
      language: named(language), text: text.query, words: words(reader, text),
      query: search.query, asked: words(reader, search),
    };
    if (reader.pos !== reader.len) throw Error("Extra recorded words.");
    return doc;
  }
  return {
    queries, decode,
    pair: (data: Uint8Array) => [...ids, new Sha256().update(data).hex()].join(" "),
    draw(box: HTMLElement, data: Uint8Array) {
      box.replaceChildren(figure(decode(data)));
    },
  };
}
