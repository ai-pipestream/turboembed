// `turbo run filters`: a search query, and the day it is for the
// program that sends it, through `AnalyzeQuery`. Each value the server
// finds in the query becomes a filter a search engine can apply: the
// figure marks each one in the query with a chip under it saying what
// it is as a program would write it, and counts on a calendar, month by
// month, the days from today to the day a filter names. The filters
// are a table under it.

import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { AnalysisService } from "../../gen/turbo_analysis_pb.js";
import { AnalyzeQueryRequestSchema, type AnalyzeQueryRequest, type AnalyzeQueryResponse } from "../../gen/turbo_analyze_query_pb.js";
import { parseIso, story, TABLE_HEAD, type Story } from "../../viz/calendarstory.js";
import { calendarStage, IDLE } from "../calendar.js";
import { clock, readingTimes } from "../clock.js";
import { recipe, type Pick, type Settings } from "../contract.js";
import { rowWalk } from "../rowwalk.js";
import { readIn } from "../readbar.js";

/** How long a frame stays while the figure plays, and how long its move takes. */
const FRAME_MS = 3000;
const MOVE_MS = 1100;

/** The two boxes: the query, and today, which may be left empty. */
export function filterPicks(settings: Settings): Pick[] {
  return [
    { kind: "line", key: "query", label: "Query", value: settings.one("query") ?? "" },
    { kind: "line", key: "today", label: "Today, as YYYY-MM-DD (may be empty)", value: settings.one("today") ?? "", optional: true },
  ];
}

/** What the block says, and sends nothing, when Today is not written as a day. */
export const TODAY_SHAPE = "Today must be a day written as YYYY-MM-DD, such as 1872-10-02.";

/**
 * Whether `today` has the shape of a day: four digits, a hyphen, two
 * digits, a hyphen and two digits. Only the shape: `1872-13-02` has it,
 * and the server says what is wrong with it.
 */
export function shapedLikeDay(today: string): boolean {
  if (today.length !== 10) return false;
  for (let i = 0; i < 10; i++) {
    const c = today.charCodeAt(i);
    if (i === 4 || i === 7 ? c !== 0x2d : c < 0x30 || c > 0x39) return false;
  }
  return true;
}

/** The request a block's settings make: the query as typed, and today only when the box is not empty; a today not shaped like a day is refused before any send. */
export function filterRequest(settings: Settings): AnalyzeQueryRequest {
  const query = settings.one("query") ?? "";
  if (!query.trim()) throw new Error("there is no query: write one in the box");
  const today = (settings.one("today") ?? "").trim();
  if (today && !shapedLikeDay(today)) throw new Error(TODAY_SHAPE);
  return create(AnalyzeQueryRequestSchema, today ? { query, referenceDateIso: today } : { query });
}

export const filters = recipe<AnalyzeQueryRequest, AnalyzeQueryResponse>({
  method: AnalysisService.method.analyzeQuery,
  // Reading a query needs no model.
  off: () => "",
  picks: filterPicks,
  request: filterRequest,
  call: (request, ctx) => ctx.clients.analysis.analyzeQuery(request, { signal: ctx.signal }),
  draw(box, answer, request) {
    // The spans are bytes of the query as the server read it, which is the query sent.
    const s = story({ ...answer, query: answer.query || request.query }, parseIso(request.referenceDateIso));
    box.replaceChildren(el("p", { class: "turbo-note turbo-where", text: s.summary }), figure(s));
  },
});

/** The figure with its narration, clock, legend and reading line, then the table of the filters. */
function figure(s: Story): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const frames = s.frames;
  const says = el("p", { class: "turbo-says vc-says-now", role: "status" });
  // The narration keeps the room of its longest sentence, so nothing under it moves between frames.
  const sayBox = el("div", { class: "vc-says" }, [...new Set(frames.map((f) => f.says))].map((t) => el("p", { class: "vc-ghost", "aria-hidden": "true", text: t })), says);
  const pointed = el("p", { class: "turbo-pointed vc-pointed", "aria-live": "polite", text: IDLE });
  // Reserve the tallest row reading before the first hover or tap.
  // Otherwise a wrapped reading can push that row out from under the pointer.
  const readings = [IDLE, ...s.filters.map((f) => f.reads)].map((text) =>
    el("p", { class: "vc-reserve", "aria-hidden": "true", text }),
  );
  const stage = calendarStage(s, reduced);

  const rows = s.table.map((cells) => el("tr", {}, el("th", { scope: "row", text: cells[0] }), cells.slice(1).map((c, j) => el("td", { class: j === 0 || j >= 5 ? "cell" : undefined, text: c }))));
  const lightRows = (k: number | null): void => rows.forEach((r, i) => r.classList.toggle("lit", i === k));
  stage.onRead((k, line) => {
    lightRows(k);
    readIn(pointed, line, IDLE);
  });

  let at = 0;
  const ticker = clock(
    frames.length,
    (frame) => {
      // A frame one on from the one shown moves; any other is shown at once.
      const forward = frame === at + 1;
      at = frame;
      says.textContent = frames[at].says;
      stage.show(at, forward && !reduced);
    },
    { ms: FRAME_MS, times: readingTimes(frames.map((f) => f.says), FRAME_MS, MOVE_MS, 0), label: "Filters on a calendar", reduced, autoplay: true },
  );

  const table = el(
    "table",
    { class: "turbo-matrix vc-table" },
    el("caption", { text: "The filters, one per row." }),
    el("tr", {}, TABLE_HEAD.map((h) => el("th", { scope: "col", text: h }))),
    rows,
  );
  const tableBox = el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "The filters, one per row" }, s.table.length ? table : el("p", { class: "vc-none", text: "The server made no filter of this query." }));
  rowWalk(tableBox, rows, (k) => stage.point(k));
  return el("div", { class: "vc-run" }, el("div", { class: "vc-figure turbo-stage" }, sayBox, stage.root, ticker, stage.legend, readings, pointed), tableBox);
}
