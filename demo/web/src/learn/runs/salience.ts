// Compare YAKE phrases and model vocabulary entries on the same passage.
// The river uses the counts in the projected chunks, not document weights.
import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { AnalysisService, AnalyzePipelineRequestSchema, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent, type ProjectChunksResponse } from "../../gen/turbo_analysis_pb.js";
import { LayerWireStatus, OffsetMode, type TypedDocumentResult } from "../../gen/turbo_typed_annotations_pb.js";
import { chunkText } from "../../tabs/chunktext.js";
import { linker } from "../../viz/link.js";
import { analyzed, finalOf, layerOf, spanOf, typedOf } from "../analysis.js";
import { recipe } from "../contract.js";
import { river } from "../figures/river.js";
import { readIn } from "../readbar.js";
import { rowWalk } from "../rowwalk.js";
import { textOf } from "../viewdoc.js";

const model = "opensearch-neural-sparse-encoding-v1";
const graphs = new WeakMap<AnalyzeProgressiveEvent, ProjectChunksResponse>();
type Place = { start: number; end: number };
type Row = { cells: string[]; places: Place[] };

function annotations(doc: TypedDocumentResult, id: string) {
  const layer = layerOf(doc, id);
  if (!layer || layer.status !== LayerWireStatus.OK) throw new Error(`Missing or incomplete ${id}.`);
  return layer.annotations;
}

function table(text: string, title: string, headings: string[], entries: Row[]) {
  const heading = el("h3", { text: title });
  if (!entries.length) return el("div", {}, heading, "No entries in this passage.");
  const passage = el("p", { class: "turbo-note", text });
  const idle = "Point at a row or use the arrow keys to find its words.";
  const reading = el("p", { class: "turbo-pointed", "aria-live": "polite", text: idle });
  const rows = entries.map((r) => el("tr", {}, r.cells.map((text, i) => i ? el("td", { text }) : el("th", { scope: "row", text }))));
  const head = el("thead", {}, el("tr", {}, headings.map((text) => el("th", { scope: "col", text }))));
  const scroll = el("div", { class: "turbo-scroll", tabindex: "0", role: "region", "aria-label": title },
    el("table", { class: "turbo-matrix" }, head, el("tbody", {}, rows)));
  rowWalk(scroll, rows, (k) => {
    rows.forEach((r, i) => r.classList.toggle("lit", i === k));
    const row = k === null ? undefined : entries[k];
    let from = 0;
    passage.replaceChildren();
    for (const p of row?.places ?? []) {
      passage.append(text.slice(from, p.start), el("mark", { text: text.slice(p.start, p.end) }));
      from = p.end;
    }
    passage.append(text.slice(from));
    readIn(reading, row ? row.cells.join(", ") + (row.places.length ? "." : ". The model added this term. It has no source span.") : idle, idle);
  });
  return el("div", {}, heading, passage, reading, scroll);
}

function counts(text: string, reply: ProjectChunksResponse): HTMLElement {
  const chunks = reply.projection?.points.filter((p) => p.level === 0) ?? [];
  if (!chunks.length) throw new Error("No chunks to draw.");
  const stacks = chunks.map((p) => {
    const s = reply.chunkTermStacks.find((stack) => stack.unit === p.item);
    if (!s || s.otherTermCount) throw new Error("Incomplete chunk counts. Try a shorter passage.");
    return s.segments;
  });
  const places = new Map<string, [number, number][]>();
  for (const s of stacks.flat()) {
    if (s.occStart.length !== s.frequency || s.occEnd.length !== s.frequency) throw new Error("Missing occurrences.");
    if (!places.has(s.term)) places.set(s.term, []);
    s.occStart.forEach((a, i) => places.get(s.term)!.push([a, s.occEnd[i]]));
  }
  const terms = [...places.keys()].sort((a, b) => places.get(b)!.length - places.get(a)!.length).slice(0, 8);
  if (!terms.length) return el("p", { text: "No words to draw." });
  const weights = terms.map((t) => stacks.map((s) => s.find((x) => x.term === t)?.frequency ?? 0));
  const link = linker();
  return el("div", { class: "atlas-level" }, el("h3", { text: "Word counts by chunk" }),
    river({ terms, weights, chunks, length: text.length, occurrences: (t) => places.get(t)!.length }, link),
    chunkText(text, chunks, link, (t) => places.get(t) ?? []));
}

export const salience = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  lead: true,
  off(settings, ctx) {
    if (settings.one("mode") !== "sparse" || ctx.served?.bundles.some((b) => b.name === model && b.sparseEmbeddings)) return "";
    return "The comparison needs the local OpenSearch sparse model. See Setting up below. You can run the keywords above without it.";
  },
  picks(settings) {
    return [
      { kind: "lines", key: "text", label: "Passage", values: settings.all("text"), whole: true },
      ...(settings.one("mode") === "sparse" ? [{ kind: "choice" as const, key: "model", label: "Model", options: [{ value: model, label: model }] }] : []),
    ];
  },
  request(settings) {
    const text = textOf(settings);
    if (!text.trim() || [...text].length > 600) throw new Error("Use 1 to 600 characters.");
    const mode = settings.one("mode") ?? "keywords";
    if (mode !== "keywords" && mode !== "sparse") throw new Error("Choose keywords or sparse.");
    const sparse = mode === "sparse";
    if (settings.one("model") && (!sparse || settings.one("model") !== model)) throw new Error("Unexpected model.");
    const steps = ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", "turbo-stem:terms", "turbo-keywords:yake"];
    if (sparse) {
      steps.unshift("turbo-structure:blocks");
      steps.push("turbo:structure-boundaries", "turbo:subwords", "turbo:chunker", "turbo:sparse", "turbo:level-builder", "turbo:chunk-vectors");
    }
    return create(AnalyzePipelineRequestSchema, {
      docId: "lesson", text, steps, model: sparse ? model : "", typedResult: { offsets: OffsetMode.UTF16 },
      ...(sparse ? { chunkBudget: { maxTokens: 12 } } : {}),
    });
  },
  calls: (r) => r.model ? 2 : 1,
  async call(request, ctx) {
    const event = await analyzed(request, ctx);
    if (request.model) {
      if (annotations(typedOf(event), "turbo:subwords").length > 510) throw new Error("Use at most 510 pieces.");
      graphs.set(event, await ctx.clients.analysis.projectChunks({
        graph: finalOf(event).graph, pcaDims: 2, maxStackSegments: 256, offsets: OffsetMode.UTF16,
      }, { signal: ctx.signal }));
    }
    return event;
  },
  draw(box, event, request) {
    const doc = typedOf(event);
    const { text } = request;
    const keywords = annotations(doc, "turbo:keywords").map((a) => {
      if (a.value.case !== "keyword" || !Number.isFinite(a.value.value.score)) throw new Error("Expected a keyword and score.");
      return { cells: [a.value.value.phrase, a.value.value.score.toFixed(4)], places: [spanOf(a)] };
    });
    const result = el("div", { class: "salience atlas-result" });
    const phrases = table(text, "YAKE in reading order", ["Phrase", "Score"], keywords);
    if (request.model) {
      const layers = annotations(doc, "turbo:sparse-terms<turbo:view>");
      const value = layers[0]?.value;
      if (layers.length !== 1 || value?.case !== "sparseTerms") throw new Error("Expected one document.");
      const all = [...value.value.entries].sort((a, b) => b.weight - a.weight || a.termId - b.termId);
      if (all.some((e) => Boolean(e.span) !== Boolean(e.occurrences.length) || !Number.isFinite(e.weight) || e.weight <= 0)) throw new Error("Incomplete occurrence data or invalid term weight.");
      const rows = all.slice(0, 12).map((e) => {
        const first = e.occurrences[0];
        // ID 100 in the pinned vocabulary groups different unknown pieces.
        const piece = !first ? "[added]" : e.termId === 100 ? "[UNK]" : text.slice(first.start, first.end);
        return { cells: [String(e.termId), e.weight.toFixed(4), piece, String(e.occurrences.length)], places: e.occurrences };
      });
      const graph = graphs.get(event);
      if (!graph) throw new Error("Missing chunk projection.");
      result.append(el("p", { class: "turbo-note", text: `${request.model}. ${all.length} terms, ${all.filter((e) => !e.span).length} added.` }),
        table(text, "Highest weights (up to 12)", ["ID", "Weight", "First piece", "Hits"], rows), counts(text, graph));
    }
    result.append(phrases);
    box.replaceChildren(result);
  },
});
