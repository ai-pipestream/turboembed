// A score for a passage and one span, or an explicit abstention, inside it.
import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { AnalysisService } from "../../gen/turbo_analysis_pb.js";
import { RerankAndHighlightRequestSchema, RerankHighlightMode, type RerankAndHighlightRequest, type RerankAndHighlightResponse } from "../../gen/turbo_rerank_highlight_pb.js";
import { OffsetMode } from "../../gen/turbo_typed_annotations_pb.js";
import { answerReads, answerRows, answerStory, type Answered } from "../../viz/answerstory.js";
import { recipe } from "../contract.js";
import { rankFigure } from "../ranklist.js";

/** The reply checked against what was sent: every passage once, and each span the words it says it is. */
export function readings(request: RerankAndHighlightRequest, reply: RerankAndHighlightResponse): Answered[] {
  if (reply.query !== request.query || reply.offsets !== OffsetMode.CODE_POINT || reply.results.length !== request.candidates.length) {
    throw new Error("Wrong question, offsets or number of passages.");
  }
  const seen = new Set<number>();
  return reply.results.map((r) => {
    const i = r.inputIndex;
    const p = request.candidates[i];
    const score = r.calibratedProbability;
    if (!p || p.docId !== r.docId || seen.has(i) || !(score >= 0 && score <= 1)) throw new Error("Invalid passage or score.");
    seen.add(i);
    const base = { id: p.docId, input: i, text: p.text, score };
    if (r.qaAbstained && !r.highlights.length) return { ...base, span: null };
    if (r.qaAbstained || r.highlights.length !== 1) throw new Error("Expected an answer or an explicit abstention.");
    const { spanStart: start, spanEnd: end, surface } = r.highlights[0];
    const chars = [...p.text];
    if (start >= end || end > chars.length || chars.slice(start, end).join("") !== surface) throw new Error("The answer does not match this passage.");
    return { ...base, span: { start, end } };
  });
}

export const answers = recipe<RerankAndHighlightRequest, RerankAndHighlightResponse>({
  method: AnalysisService.method.rerankAndHighlight,
  lead: true,
  off: () => "",
  picks(settings, ctx) {
    const models = (task: string) => (ctx.served?.bundles ?? []).filter((b) => b.task === task).map((b) => ({ value: b.name, label: b.name }));
    return [
      { kind: "line", key: "query", label: "Question", value: settings.one("query") ?? "" },
      { kind: "choice", key: "model", label: "Reranker", options: models("TASK_RERANK") },
      { kind: "choice", key: "qa-model", label: "Answer model", options: models("TASK_EXTRACTIVE_QA") },
      { kind: "lines", key: "text", label: "One passage per line", values: settings.all("text") },
    ];
  },
  request(settings, ctx) {
    const query = (settings.one("query") ?? "").trim();
    const texts = settings.all("text");
    if (!query || [...query].length > 48 || !texts.length || texts.length > 5 || texts.some((t) => !t.trim() || [...t].length > 120)) {
      throw new Error("Give a question up to 48 characters and one to five passages of up to 120 each.");
    }
    const first = (task: string) => ctx.served?.bundles.find((b) => b.task === task)?.name;
    return create(RerankAndHighlightRequestSchema, {
      query, offsets: OffsetMode.CODE_POINT,
      rerankModel: settings.one("model") ?? first("TASK_RERANK") ?? "passages",
      qaModel: settings.one("qa-model") ?? first("TASK_EXTRACTIVE_QA") ?? "answers",
      highlightMode: RerankHighlightMode.EXTRACTIVE_QA, highlightTopK: texts.length, maxSnippetsPerCandidate: 1,
      candidates: texts.map((text, i) => ({ docId: "p" + (i + 1), text })),
    });
  },
  call: (request, ctx) => ctx.clients.analysis.rerankAndHighlight(request, { signal: ctx.signal }),
  draw(box, reply, request) {
    const items = readings(request, reply);
    box.replaceChildren(
      el("p", { class: "cx-query" }, "Question: ", el("q", { text: reply.query })),
      rankFigure({
        frames: answerStory(items),
        heads: ["#", "passage", "score"],
        label: "The passages, in the order of their score",
        plays: "A ranking, then an answer or none in each passage",
        idle: "Point at a passage to read its score and its answer.",
        reads: (i, frame) => answerReads(items, i, frame),
        caption: "Each passage, what the answer model pointed to in it, and its score",
        columns: ["passage", "text", "answer", "characters", "score"],
        rows: answerRows(items),
        numbers: 3,
      }),
    );
  },
});
