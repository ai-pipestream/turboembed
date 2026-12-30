// Where a span of one view of a document lies in another view. A view
// is a copy of the text that a normalizer made from its parent, and the
// answer carries, for each view, the edits that made it: which bytes of
// the parent became which bytes of the view. Outside the edits the two
// texts are byte for byte the same.
//
// This is a port of the library's own mapping (`Alignment::to_parent`,
// `to_child`, `span_to_parent`, `span_to_child` in
// analysis/core/src/text.rs, and the walk of `Document::map_span` in
// analysis/core/src/doc/project.rs). Offsets are UTF-8 bytes, as they
// are in the answer's mapping whatever unit its spans are in.

/** Bytes `[start, end)` of one view. */
export interface Span {
  start: number;
  end: number;
}

/** One edit: these bytes of the parent became these bytes of the view. A side may be empty, never both. */
export interface Edit {
  parent: Span;
  child: Span;
}

/** A run of `count` edits of equal widths, each starting where the one before ends on both sides, as the answer packs them (`EditRun`). */
export interface EditRun {
  parentStart: number;
  parentWidth: number;
  childStart: number;
  childWidth: number;
  count: number;
}

/** The edits a list of runs stands for, in text order. */
export function decode(runs: readonly EditRun[]): Edit[] {
  const out: Edit[] = [];
  for (const r of runs) {
    if (r.count < 1) throw new Error("an edit run holds no edit");
    if (r.parentWidth === 0 && r.childWidth === 0) throw new Error("an edit changes nothing");
    for (let k = 0; k < r.count; k++) {
      const p = r.parentStart + k * r.parentWidth;
      const c = r.childStart + k * r.childWidth;
      out.push({ parent: { start: p, end: p + r.parentWidth }, child: { start: c, end: c + r.childWidth } });
    }
  }
  return out;
}

/**
 * Which end of a span an offset is. A start that falls inside an edit
 * widens to the edit's start and an end to the edit's end, so a mapped
 * span covers everything the original covered.
 */
export type Side = "start" | "end";

function map(edits: readonly Edit[], x: number, side: Side, from: (e: Edit) => Span, to: (e: Edit) => Span): number {
  // How many edits end at or before `x` on the side it is read on (before `x` for an end).
  let k = 0;
  let hi = edits.length;
  while (k < hi) {
    const mid = (k + hi) >> 1;
    const end = from(edits[mid]).end;
    if (side === "start" ? end <= x : end < x) k = mid + 1;
    else hi = mid;
  }
  if (k < edits.length) {
    const f = from(edits[k]);
    const t = to(edits[k]);
    if (f.start < x && x <= f.end && !(side === "start" && x === f.end)) return side === "start" ? t.start : t.end;
  }
  if (k === 0) return x;
  const prev = edits[k - 1];
  return to(prev).end + (x - from(prev).end);
}

/** An offset of the view in the bytes of its parent. */
export function toParent(edits: readonly Edit[], x: number, side: Side): number {
  return map(edits, x, side, (e) => e.child, (e) => e.parent);
}

/** An offset of the parent in the bytes of the view. */
export function toChild(edits: readonly Edit[], x: number, side: Side): number {
  return map(edits, x, side, (e) => e.parent, (e) => e.child);
}

// An empty span at inserted or deleted bytes stays empty and lands before them.
const ordered = (start: number, end: number): Span => ({ start: Math.min(start, end), end });

/** A span of the view in the bytes of its parent. */
export function spanToParent(edits: readonly Edit[], s: Span): Span {
  return ordered(toParent(edits, s.start, "start"), toParent(edits, s.end, "end"));
}

/** A span of the parent in the bytes of the view. */
export function spanToChild(edits: readonly Edit[], s: Span): Span {
  return ordered(toChild(edits, s.start, "start"), toChild(edits, s.end, "end"));
}

/** One view of the answer's mapping: its number, its parent's (none for the source), its length in bytes and its edits. */
export interface View {
  view: number;
  parent?: number;
  instance: string;
  len: number;
  edits: Edit[];
}

function find(views: readonly View[], view: number): View {
  const v = views.find((x) => x.view === view);
  if (!v) throw new Error(`the answer has no view ${view}`);
  return v;
}

/** A view and its ancestors, the view first and the source last. */
function line(views: readonly View[], view: number): View[] {
  const out = [find(views, view)];
  while (out[out.length - 1].parent !== undefined) {
    if (out.length > views.length) throw new Error("the views of the answer do not form a tree");
    out.push(find(views, out[out.length - 1].parent as number));
  }
  return out;
}

/**
 * A span of view `from` in the bytes of view `to`: up from `from` to the
 * nearest view both descend from, then down to `to`, one view at a time.
 */
export function mapSpan(views: readonly View[], from: number, to: number, s: Span): Span {
  if (s.start < 0 || s.end < s.start || s.end > find(views, from).len) throw new Error(`bytes ${s.start} to ${s.end} are not a span of view ${from}`);
  const up = line(views, from);
  const down = line(views, to);
  const shared = up.findIndex((v) => down.some((d) => d.view === v.view));
  const top = up[shared].view;
  let out = s;
  for (const v of up.slice(0, shared)) out = spanToParent(v.edits, out);
  for (const v of down.slice(0, down.findIndex((d) => d.view === top)).reverse()) out = spanToChild(v.edits, out);
  return out;
}

/** A stretch of the text between two views: unchanged, or one place where they differ. */
export interface Mark {
  kind: "equal" | "replaced" | "inserted" | "deleted";
  /** Its bytes in the upper view. */
  upper: Span;
  /** Its bytes in the lower view. */
  lower: Span;
  /** The views whose edits made it, for a place that differs; empty for an unchanged stretch. */
  by: number[];
}

/**
 * The two texts side by side, from view `upper` down to view `lower`,
 * which must descend from it: every place where they differ, with the
 * unchanged stretches between. Edits of different views that touch the
 * same bytes are one place. The marks cover both texts end to end.
 */
export function marks(views: readonly View[], upper: number, lower: number): Mark[] {
  const path = line(views, lower);
  const at = path.findIndex((v) => v.view === upper);
  if (at < 0) throw new Error(`view ${lower} is not made from view ${upper}`);
  const changed: Mark[] = [];
  for (const v of path.slice(0, at)) {
    for (const e of v.edits) {
      changed.push({ kind: "replaced", upper: mapSpan(views, v.parent as number, upper, e.parent), lower: mapSpan(views, v.view, lower, e.child), by: [v.view] });
    }
  }
  changed.sort((a, b) => a.upper.start - b.upper.start || a.lower.start - b.lower.start || a.upper.end - b.upper.end);
  const merged: Mark[] = [];
  for (const m of changed) {
    const last = merged[merged.length - 1];
    const same = last && last.upper.start === m.upper.start && last.upper.end === m.upper.end && last.lower.start === m.lower.start && last.lower.end === m.lower.end;
    if (last && (same || m.upper.start < last.upper.end || m.lower.start < last.lower.end)) {
      last.upper = { start: Math.min(last.upper.start, m.upper.start), end: Math.max(last.upper.end, m.upper.end) };
      last.lower = { start: Math.min(last.lower.start, m.lower.start), end: Math.max(last.lower.end, m.lower.end) };
      for (const view of m.by) if (!last.by.includes(view)) last.by.push(view);
    } else {
      merged.push({ ...m, by: [...m.by] });
    }
  }
  const out: Mark[] = [];
  let [u, l] = [0, 0];
  const equal = (uEnd: number, lEnd: number): void => {
    if (uEnd - u !== lEnd - l) throw new Error("an unchanged stretch is not as long in one view as in the other");
    if (uEnd > u) out.push({ kind: "equal", upper: { start: u, end: uEnd }, lower: { start: l, end: lEnd }, by: [] });
  };
  for (const m of merged) {
    equal(m.upper.start, m.lower.start);
    const kind = m.upper.end === m.upper.start ? "inserted" : m.lower.end === m.lower.start ? "deleted" : "replaced";
    out.push({ ...m, kind, by: [...m.by].sort((a, b) => a - b) });
    [u, l] = [m.upper.end, m.lower.end];
  }
  equal(find(views, upper).len, find(views, lower).len);
  return out;
}
