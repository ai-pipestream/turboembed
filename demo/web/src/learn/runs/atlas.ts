// One projection of the same graph, with a cosine matrix for each level.
import { el } from "../../dom.js";
import { AnalysisService, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent, type ProjectChunksResponse } from "../../gen/turbo_analysis_pb.js";
import { OffsetMode } from "../../gen/turbo_typed_annotations_pb.js";
import { chunkText, follow } from "../../tabs/chunktext.js";
import { linker } from "../../viz/link.js";
import { regions, riverTerms } from "../../viz/model.js";
import { analyzed, finalOf } from "../analysis.js";
import { atlasWalk } from "../atlaswalk.js";
import { recipe } from "../contract.js";
import { cutOff, cutPicks, cutRequest } from "../cutdoc.js";
import { similarityMatrix } from "../figures/matrix.js";
import { river } from "../figures/river.js";

const replies = new WeakMap<AnalyzeProgressiveEvent, ProjectChunksResponse[]>();
const count = new WeakMap<AnalyzePipelineRequest, number>();

/** The words and the scores of one level, each drawn when the reader opens it. */
function levelView(text: string, reply: ProjectChunksResponse, level: number, open: boolean[]): HTMLElement {
  const points = reply.projection!.points;
  const chunks = points.filter((p) => p.level === level);
  const units = points.filter((p) => p.level >= level);
  const doc = reply.documentTermStack!;
  const stacks = chunks.map((p) => reply.chunkTermStacks.find((s) => s.unit === p.item)!);
  const terms = riverTerms(doc.segments, doc.totalWeight, stacks.map((s) => ({ terms: s.segments, total: s.totalWeight })), 8, false);
  const weights = terms.map((t) => stacks.map((s) => s.segments.find((x) => x.term === t)?.weight ?? 0));
  const marks = (term: string) => {
    const segment = doc.segments.find((d) => d.term === term);
    return segment?.occStart.map((a, i): [number, number] => [a, segment.occEnd[i]]) ?? [];
  };
  const panel = (at: number, title: string, draw: () => HTMLElement[]): HTMLElement => {
    const body = el("div", {});
    const details = el("details", { class: "atlas-more" }, el("summary", { text: title }), body);
    details.addEventListener("toggle", () => {
      open[at] = details.open;
      if (details.open && !body.hasChildNodes()) body.append(...draw());
    });
    details.open = open[at];
    return details;
  };
  return el("div", { class: "atlas-level" },
    panel(0, `The words of ${chunks.length} chunks`, () => {
      const link = linker();
      const reader = chunkText(text, chunks, link, marks);
      follow(reader, link);
      return [river({ terms, weights, chunks, length: text.length, occurrences: (term) => marks(term).length }, link), reader];
    }),
    panel(1, `Every pair of ${chunks.length} chunks`, () => [similarityMatrix({ chunks, rows: chunks.map((_, i) => i), upper: reply.pairwise!.cosines, groups: regions(units, chunks).map((g) => g.members), text }, linker())]));
}

export const atlas = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  lead: true,
  off: cutOff,
  picks: cutPicks,
  request: (settings, ctx) => cutRequest(settings, ctx),
  calls: (request) => count.get(request) ?? 1,
  async call(request, ctx) {
    const event = await analyzed(request, ctx);
    const graph = finalOf(event).graph;
    const levels: ProjectChunksResponse[] = [];
    let last = 0;
    for (let level = 0; level <= last; level++) {
      const reply = await ctx.clients.analysis.projectChunks({
        graph, offsets: OffsetMode.UTF16, pcaDims: 2, maxStackSegments: 256, pairwise: { level, maxItems: 64 },
      }, { signal: ctx.signal });
      const points = reply.projection?.points ?? [];
      if (level === 0) {
        // A single parent covering the document has no pair to compare.
        const top = Math.max(0, ...points.map((p) => p.level));
        last = top && points.filter((p) => p.level === top).length === 1 ? top - 1 : top;
      }
      const chunks = points.filter((p) => p.level === level);
      const pairs = reply.pairwise;
      const n = chunks.length;
      if (n < 2 || n > 64) throw new Error("Use a document that gives two to 64 chunks at each level being compared.");
      if (!pairs || pairs.items.length !== n || chunks.some((p, i) => p.empty || p.item !== pairs.items[i]) ||
          pairs.cosines.length !== n * (n - 1) / 2 || !pairs.cosines.every(Number.isFinite)) {
        throw new Error("Each chunk needs a nonzero vector and a score against every other chunk.");
      }
      if (!reply.documentTermStack?.segments.length || chunks.some((p) => !reply.chunkTermStacks.some((s) => s.unit === p.item && !s.otherTermCount))) {
        throw new Error("Use words the term river can count and at most 256 distinct terms per chunk.");
      }
      levels.push(reply);
    }
    count.set(request, levels.length + 1);
    replies.set(event, levels);
    return event;
  },
  draw(box, event, request) {
    const levels = replies.get(event);
    if (!levels) throw new Error("The map needs the live projection.");
    const panel = el("div", {});
    const open = [false, false];
    const buttons = levels.map((reply, level) => {
      const n = reply.pairwise!.items.length;
      const button = el("button", { type: "button", text: `Level ${level} (${n} chunks)` });
      button.addEventListener("click", () => show(level));
      return button;
    });
    const show = (level: number): void => {
      buttons.forEach((b, i) => b.setAttribute("aria-pressed", String(level === i)));
      panel.replaceChildren(levelView(request.text, levels[level], level, open));
    };
    const controls = el("div", { class: "atlas-choose" }, ...buttons);
    if (levels.length === 1) controls.append("Only level zero has pairs here. Try two headings on lines starting with # and a space.");
    const [chunks, sections] = levels.map((reply, level) => ({ dots: reply.projection!.points.filter((p) => p.level === level), upper: reply.pairwise!.cosines }));
    const walk = atlasWalk({ text: request.text, chunks: chunks.dots, upper: chunks.upper, sections: sections ?? null });
    box.replaceChildren(el("div", { class: "atlas-result" }, walk, controls, panel));
    show(0);
  },
});
