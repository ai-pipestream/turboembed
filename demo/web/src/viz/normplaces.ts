// Where the picture of `run normalize` marks its text: the places the
// edits of a step stand at, and the places a query is found. Both are
// spans of the view a frame draws, so a mark made in one view can be
// carried to any other. No page: it is tested under Node.

import { editRows, onlyCase, type EditRow, type NormDoc, type NormFrame } from "./normstory.js";
import type { Span } from "./views.js";

/** What a reader can point at: a query, or with `hit` one of the places a frame has it, or an edit by its index among `editRows`. */
export type Focus = { query: number; hit?: number } | { edit: number };

/** One marked place of a frame. */
export interface Marked {
  focus: Focus;
  span: Span;
}

/** Whether two mean the same. A query without a place means any of its places. */
export const sameFocus = (a: Focus | null, b: Focus | null): boolean =>
  a === null || b === null ? a === b : "query" in a ? "query" in b && a.query === b.query && (a.hit ?? b.hit) === (b.hit ?? a.hit) : "edit" in b && a.edit === b.edit;

/** The places of a query in a frame: where the view drawn has it, or on the last frame where it was mapped back to. */
export function queryIn(doc: NormDoc, query: number, frame: NormFrame): Span[] {
  const q = doc.queries[query];
  return frame.back ? q.sent : q.hits[frame.view];
}

/**
 * The edits a frame marks: those of the step that made its view. The
 * text as sent has no step of its own, so its labels mark what the
 * steps will change, except for capital letters, which hide nothing.
 */
function editsIn(doc: NormDoc, rows: readonly EditRow[], frame: NormFrame): Marked[] {
  if (!frame.labels) return [];
  return rows.flatMap((e, edit) => {
    if (frame.view > 0) return e.view === frame.view ? [{ focus: { edit }, span: e.after }] : [];
    return onlyCase(e) ? [] : [{ focus: { edit }, span: e.sent }];
  });
}

/** Everything a frame marks, in the order the arrow keys walk it: by where it starts, the longer one first. */
export function markedIn(doc: NormDoc, frame: NormFrame, rows: readonly EditRow[] = editRows(doc)): Marked[] {
  const queries = doc.queries.flatMap((_, query) => queryIn(doc, query, frame).map((span, hit) => ({ focus: { query, hit }, span })));
  return [...queries, ...editsIn(doc, rows, frame)].sort((a, b) => a.span.start - b.span.start || b.span.end - a.span.end);
}

/** The smallest marked place that has a byte of `[at.start, at.end)`, or none: a cell can hold more than what is found in it. */
export function smallestAt(marked: readonly Marked[], at: Span): Focus | null {
  let best: Marked | null = null;
  for (const m of marked) {
    if (m.span.start >= at.end || m.span.end <= at.start) continue;
    if (!best || m.span.end - m.span.start < best.span.end - best.span.start) best = m;
  }
  return best?.focus ?? null;
}
