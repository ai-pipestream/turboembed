// `turbo run blocks`: a page of Markdown sent to the structure step, and
// the blocks it found drawn as cards that come off the page, one level
// of their tree after another (learn/pageview.ts). The page is a sample
// text of the workbench, in a box where the reader can change it or put
// a page of their own. The graph's bytes are kept under the name that
// `save` gives, for the block after this one.

import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { AnalysisService, AnalyzePipelineRequestSchema, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent } from "../../gen/turbo_analysis_pb.js";
import { OffsetMode, type TypedAnnotation } from "../../gen/turbo_typed_annotations_pb.js";
import { pageOf, type BlockIn, type Page } from "../../viz/blocktree.js";
import { blockReads, blockRow, blockStory, CUT, HEADINGS, pageNote, tableSays } from "../../viz/blockstory.js";
import { layersOf } from "../../viz/pagelayers.js";
import { analyzed, annotationsOf, finalOf, spanOf, typedOf } from "../analysis.js";
import { recipe, textLines, type Settings } from "../contract.js";
import { keep } from "../desk.js";
import { howOf, narrated } from "../narrated.js";
import { familyOf, hueKey, pageView } from "../pageview.js";
import { rowWalk } from "../rowwalk.js";
import { loadSample, sampleFile, sampleText } from "../sampletexts.js";
import { unescaped } from "../viewdoc.js";

/** The step that reads the page. */
export const STEP = "turbo-structure:blocks";

/** How long a frame stays while the figure plays, and how long its move takes. */
const FRAME_MS = 3600;
const MOVE_MS = 1500;

/** What the reading line says while nothing is chosen. */
export const IDLE = "Point at a card to see what it is part of.";

/** The name a request's graph is kept under, which is no field of the request. */
const saves = new WeakMap<AnalyzePipelineRequest, string>();

/** The page a block's settings give: the reader's own lines, or else the sample text it names. */
export function pageText(settings: Settings): string {
  const lines = settings.all("text");
  const text = lines.length ? lines.map(unescaped).join("\n") : sampleText(sampleFile(settings));
  return text.replace(/\n+$/, "");
}

export const blocks = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  off: () => "",
  ready: (settings) => loadSample(sampleFile(settings)),
  picks: (settings) => [{ kind: "lines", key: "text", label: "The page, in Markdown. \\u{A} stands for a line break", values: textLines(pageText(settings)).map(unescaped), whole: true, lessonSource: true }],
  request(settings) {
    const request = create(AnalyzePipelineRequestSchema, { docId: "lesson", text: pageText(settings), steps: [STEP], typedResult: { view: 0, offsets: OffsetMode.UTF8 } });
    saves.set(request, settings.one("save") ?? "");
    return request;
  },
  call: (request, ctx) => analyzed(request, ctx),
  draw(box, answer, request) {
    const { graph } = finalOf(answer);
    const page = pageOf(request.text, annotationsOf(typedOf(answer), "turbo:structure").map(blockOf));
    const save = saves.get(request);
    if (save) keep(save, graph);
    box.replaceChildren(el("p", { class: "turbo-note", text: pageNote(page, graph.length) }), page.blocks.length ? figure(page) : "");
  },
});

/** A block of the structure layer. */
export function blockOf(a: TypedAnnotation): BlockIn {
  if (a.value.case !== "structure") throw new Error("the structure layer has an annotation of another kind");
  const { kind, parentIndex, depth } = a.value.value;
  return { kind, parent: parentIndex, depth, ...spanOf(a) };
}

let figures = 0;

/** The figure: the narration over the page, the clock and the slider that rotates it, the key, the reading line, then the table. */
function figure(page: Page): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const id = `pl-${++figures}`;
  const layers = layersOf(page);
  const frames = blockStory(page, layers);
  const view = pageView(page, layers, "The page and its blocks. The arrow keys walk them: Up goes to the block around the current one, Down into it.");

  const rowEls = page.blocks.map((b) => {
    const [n, kind, inside, depth, bytes, text] = blockRow(page, b);
    return el(
      "tr",
      {},
      el("th", { scope: "row", class: "num", text: n }),
      el("td", {}, el("span", { class: `pl-kind pl-${familyOf(b.kind)}`, style: `--in: ${b.level - 1}` }, el("code", { text: kind }))),
      el("td", { class: "num", text: inside }),
      el("td", { class: "num", text: depth }),
      el("td", { class: "num", text: bytes }),
      el("td", { text }),
    );
  });
  const table = el("table", { class: "turbo-matrix pl-rows", "aria-labelledby": `${id}-t` }, el("thead", {}, el("tr", {}, HEADINGS.map((h) => el("th", { scope: "col", text: h })))), el("tbody", {}, rowEls));
  const tableBox = el("div", { class: "turbo-scroll pl-scroll", tabindex: "0", role: "group", "aria-label": "The blocks, one per row" }, table);

  const told = narrated<number>(
    {
      frames,
      frameMs: FRAME_MS,
      moveMs: MOVE_MS,
      label: "The page and its blocks",
      idle: IDLE,
      readings: page.blocks.map((b) => blockReads(page, b.i)),
      reads: (i) => blockReads(page, i),
      show: (frame, ms) => view.show(frames[frame], ms),
      light(i) {
        view.light(i);
        rowEls.forEach((tr, k) => tr.classList.toggle("lit", k === i));
      },
    },
    reduced,
  );
  view.onPoint((i, by) => told.point(i, howOf(by)));
  rowWalk(tableBox, rowEls, (i, by) => told.point(i, howOf(by)));

  return el(
    "div",
    { class: "rc-figure" },
    el("div", { class: "turbo-stage pl-stage" }, told.says, view.root, el("div", { class: "pl-under" }, hueKey(page), view.turner), told.clock, told.line),
    layers.whole ? "" : el("p", { class: "turbo-note", text: CUT }),
    el("div", { class: "vt-tables" }, el("p", { class: "vt-caption", id: `${id}-t`, text: tableSays(page) }), tableBox),
  );
}
