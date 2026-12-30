// A score for a passage and one span, or an explicit abstention, inside it.
import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { AnalysisService } from "../../gen/turbo_analysis_pb.js";
import { QueryTermFormProto } from "../../gen/turbo_analyze_query_pb.js";
import { RerankAndHighlightRequestSchema, RerankHighlightMode, type RerankAndHighlightRequest, type RerankAndHighlightResponse } from "../../gen/turbo_rerank_highlight_pb.js";
import { OffsetMode } from "../../gen/turbo_typed_annotations_pb.js";
import { recipe } from "../contract.js";
import { readIn } from "../readbar.js";
import { rowWalk } from "../rowwalk.js";

const questions = new WeakMap<RerankAndHighlightResponse, string>();

export function readings(request: RerankAndHighlightRequest, reply: RerankAndHighlightResponse) {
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
    const base = { id: p.docId, score };
    if (r.qaAbstained && !r.highlights.length) return { ...base, before: p.text, answer: "", after: "", label: "Abstained" };
    if (r.qaAbstained || r.highlights.length !== 1) throw new Error("Expected an answer or an explicit abstention.");
    const { spanStart: start, spanEnd: end, surface } = r.highlights[0];
    const chars = [...p.text];
    if (start >= end || end > chars.length || chars.slice(start, end).join("") !== surface) throw new Error("The answer does not match this passage.");
    return { ...base, before: chars.slice(0, start).join(""), answer: surface, after: chars.slice(end).join(""), label: `Answer ${start}..${end}` };
  });
}

export const answers = recipe<RerankAndHighlightRequest, RerankAndHighlightResponse>({
  method: AnalysisService.method.rerankAndHighlight,
  lead: true,
  off: () => "",
  calls: () => 2,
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
  async call(request, ctx) {
    const client = ctx.clients.analysis;
    const { fields } = await client.analyzeQuery({
      query: request.query, offsets: OffsetMode.CODE_POINT,
      fieldProfiles: [{ field: "words", language: "en", termForm: QueryTermFormProto.QUERY_TERM_FORM_FOLDED }],
    }, { signal: ctx.signal });
    const terms = fields.find((f) => f.field === "words")?.bm25Terms;
    if (!terms) throw new Error("Missing question terms.");
    const reply = await client.rerankAndHighlight(request, { signal: ctx.signal });
    questions.set(reply, terms.map((t) => t.term).join(" "));
    return reply;
  },
  draw(box, reply, request) {
    const items = readings(request, reply);
    const idle = "Point at a passage or use the arrow keys to read its answer.";
    const line = el("p", { class: "turbo-pointed", "aria-live": "polite", text: idle });
    const rows = items.map((item) => {
      const { id, before, answer, after, label, score } = item;
      const mark = answer ? el("mark", { text: answer }) : null;
      const bar = el("div", { class: "signals", "aria-hidden": "true" }, el("span", { style: `width:${score * 100}%` }));
      return el("tr", {}, el("th", { scope: "row", text: id }), el("td", {}, before, mark, after, bar,
        el("strong", { text: label })), el("td", { text: score.toFixed(5) }));
    });
    const head = el("thead", {}, el("tr", {}, ["Input", "Passage", "Score"].map((text) => el("th", { scope: "col", text }))));
    const scroll = el("div", { class: "turbo-scroll", role: "region", tabindex: "0", "aria-label": "Reranked passages" },
      el("table", { class: "turbo-matrix" }, head, el("tbody", {}, rows)));
    rowWalk(scroll, rows, (i) => {
      rows.forEach((row, k) => row.classList.toggle("lit", i === k));
      const r = i === null ? undefined : items[i];
      readIn(line, r ? `${r.id}. Score ${r.score.toFixed(5)}. ${r.label} ${r.answer}` : idle, idle);
    });
    const words = questions.get(reply);
    box.replaceChildren(el("div", { class: "search-lesson qa-lesson" },
      words === undefined ? null : el("p", { text: "Folded words: " + words }), line, scroll));
  },
});
