// The entity figures: the entities as a graph (a node per entity, sized
// by its mentions, coloured by its kind, with the relations between
// them as labelled arrows), and mention strips (a row per entity, a
// mark at each mention along the document, under the chunks).

import { count, el } from "../../dom.js";
import { short } from "../../short.js";
import { layout, loops, sentenceAt, type Edge, type Entity, type Mention } from "../../viz/entities.js";
import { scale } from "../../viz/model.js";
import { figure, n, s } from "../../viz/svg.js";

const W = 640;
/** How many kinds have a colour of their own; the last slot is every other kind. */
export const KINDS = 8;

/** What the two entity figures draw from. */
export type Seen = { listParallel?: boolean; entities: Entity[]; mentions: Mention[]; edges: Edge[]; pairs: { from: number; to: number; count: number }[]; slots: Map<string, number>; text: string; sentences: { start: number; end: number }[]; chunks: { start: number; end: number }[] };

/**
 * The entities as a graph: a node per entity, sized by its mentions and
 * coloured by its kind, the relations between them as labelled arrows
 * (a loop for one between two mentions of one entity), and a dotted line between two mentioned in one sentence. `light`
 * tells every view which entity is pointed at, and `info` says it.
 */
export function constellation(v: Seen, info: HTMLElement, light: (e: number | null) => void, onLight: (l: (e: number | null) => void) => void): HTMLElement {
  const H = v.entities.length > 12 ? 420 : 320;
  // Relations between two nodes place them when there are any; otherwise what is mentioned together does.
  const joins = v.edges.filter((e) => e.from !== e.to);
  const at = layout(v.entities.length, joins.length ? joins : v.pairs, W, H, 46);
  const most = Math.max(...v.entities.map((e) => e.mentions.length));
  const size = (e: Entity): number => 7 + 13 * Math.sqrt(e.mentions.length / most);
  const svg = figure(W, H, `Entity graph: ${count(v.entities.length, "entity", "entities")}, ${count(v.edges.length, "relation")}`);
  svg.append(s("defs", {}, s("marker", { id: "arrow", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, s("path", { d: "M0 0 L10 5 L0 10 Z", class: "arrow" }))));
  const most2 = Math.max(1, ...v.pairs.map((p) => p.count));
  const dotted = v.pairs.map((p) => {
    const l = s("line", { x1: n(at[p.from][0]), y1: n(at[p.from][1]), x2: n(at[p.to][0]), y2: n(at[p.to][1]), class: "together", "stroke-width": n(1 + (2 * p.count) / most2) }, s("title", {}, `${v.entities[p.from].name} and ${v.entities[p.to].name}: together in ${count(p.count, "sentence")}`));
    svg.append(l);
    return l;
  });
  // Route multiple labels and reverse predictions between the same nodes on
  // separate curves, retaining the direction of each prediction.
  const pairKey = (e: Edge) => `${Math.min(e.from, e.to)}/${Math.max(e.from, e.to)}`;
  const totals = new Map<string, number>(), used = new Map<string, number>();
  for (const edge of v.edges) totals.set(pairKey(edge), (totals.get(pairKey(edge)) ?? 0) + 1);
  // With parallel edges the arrowheads fan out. Put the upper name
  // above its node to keep the incoming arrows visible.
  const above = (i: number): boolean => Boolean(v.listParallel) && at[i][1] < H / 2;
  const looped = v.entities.map((e, i) => {
    const names = v.edges.filter((x) => x.from === i && x.to === i).map((x) => x.kind);
    const others = [...joins, ...v.pairs].filter((x) => x.from === i || x.to === i).map((x) => at[x.from === i ? x.to : x.from]);
    return loops(at[i], size(e), names, others, W, H, !above(i), at.filter((_, j) => j !== i));
  });
  const lines = v.edges.map((e) => {
    const [ax, ay] = at[e.from];
    const [bx, by] = at[e.to];
    const d = Math.max(1, Math.hypot(bx - ax, by - ay));
    // From rim to rim, so the arrow head is not under the node.
    const [ra, rb] = [size(v.entities[e.from]) + 2, size(v.entities[e.to]) + 4];
    const key = pairKey(e), lane = used.get(key) ?? 0;
    used.set(key, lane + 1);
    const bend = (lane - ((totals.get(key) ?? 1) - 1) / 2) * 46 * (e.from < e.to ? 1 : -1);
    const cx = (ax + bx) / 2 - (by - ay) / d * bend, cy = (ay + by) / 2 + (bx - ax) / d * bend;
    const da = Math.max(1, Math.hypot(cx - ax, cy - ay)), db = Math.max(1, Math.hypot(cx - bx, cy - by));
    const x1 = ax + (cx - ax) * ra / da, y1 = ay + (cy - ay) * ra / da;
    const x2 = bx + (cx - bx) * rb / db, y2 = by + (cy - by) * rb / db;
    const loop = e.from === e.to ? looped[e.from][lane] : undefined;
    const p = loop?.curve.map(([x, y]) => `${n(x)},${n(y)}`);
    const g = s(
      "g",
      { class: "edge" },
      s("path", { d: p ? `M${p[0]} C${p[1]} ${p[2]} ${p[3]}` : `M${n(x1)},${n(y1)} Q${n(cx)},${n(cy)} ${n(x2)},${n(y2)}`, "marker-end": "url(#arrow)" }),
      v.listParallel && totals.get(key)! > 1 ? null : s("text", { x: n(loop ? loop.label[0] : (x1 + 2 * cx + x2) / 4), y: n(loop ? loop.label[1] : (y1 + 2 * cy + y2) / 4 - 4), class: "edge-name", "text-anchor": loop?.anchor ?? "middle" }, e.kind),
      s("title", {}, `${v.entities[e.from].name} ${e.kind} ${v.entities[e.to].name}${e.score === undefined ? "" : `, score ${e.score.toFixed(3)}`}${e.support > 1 ? `, found ${e.support} times` : ""}`),
    );
    svg.append(g);
    return g;
  });
  const nodes = v.entities.map((e, i) => {
    const [x, y] = at[i];
    const r = size(e);
    const labelY = above(i) ? y - r - 6 : y + r + 13;
    const g = s(
      "g",
      { class: "node", tabindex: 0, role: "button", "aria-label": `${e.name}, ${e.kind}, ${count(e.mentions.length, "mention")}` },
      s("circle", { cx: n(x), cy: n(y), r: n(Math.max(r, 16)), class: "hit" }),
      s("circle", { cx: n(x), cy: n(y), r: n(r), class: "mark", style: `fill: var(--m${v.slots.get(e.kind) ?? KINDS - 1})` }),
      s("text", { x: n(x), y: n(labelY), class: "label", "text-anchor": "middle" }, short(e.name, 24)),
    );
    g.addEventListener("mouseenter", () => light(i));
    g.addEventListener("focus", () => light(i));
    g.addEventListener("mouseleave", () => light(null));
    g.addEventListener("blur", () => light(null));
    svg.append(g);
    return g;
  });
  onLight((e) => {
    svg.classList.toggle("dim", e !== null);
    const near = new Set<number>(e === null ? [] : [e]);
    lines.forEach((l, k) => {
      const on = e !== null && (v.edges[k].from === e || v.edges[k].to === e);
      l.classList.toggle("lit", on);
      if (on) near.add(v.edges[k].from).add(v.edges[k].to);
    });
    dotted.forEach((l, k) => {
      const on = e !== null && (v.pairs[k].from === e || v.pairs[k].to === e);
      l.classList.toggle("lit", on);
      if (on) near.add(v.pairs[k].from).add(v.pairs[k].to);
    });
    nodes.forEach((g, i) => g.classList.toggle("lit", near.has(i)));
    if (e === null) return;
    const withThem = v.pairs.filter((x) => x.from === e || x.to === e).sort((a, b) => b.count - a.count).map((x) => v.entities[x.from === e ? x.to : x.from].name);
    const ent = v.entities[e];
    const told = v.edges.filter((x) => x.from === e || x.to === e).map((x) => `${v.entities[x.from].name} ${x.kind} ${v.entities[x.to].name}`);
    info.textContent = `${ent.name} (${ent.kind}), ${count(ent.mentions.length, "mention")}${told.length ? `: ${told.join("; ")}` : ""}${withThem.length ? `. In a sentence with ${withThem.join(", ")}` : ""}.`;
  });
  return el("div", { class: "scroll" }, svg);
}

/** Mention strips: a row per entity with a mark at each mention along the document, under the chunks. */
export function strips(v: Seen, info: HTMLElement, light: (e: number | null) => void, onLight: (l: (e: number | null) => void) => void): HTMLElement {
  const GUTTER = 150;
  const ROW = 18;
  const top = v.chunks.length ? 26 : 8;
  const H = top + v.entities.length * ROW + 6;
  const x = scale(0, Math.max(1, v.text.length), GUTTER, W - 12);
  const svg = figure(W, H, `Mention strips for ${count(v.entities.length, "entity", "entities")}`);
  if (v.chunks.length) {
    svg.append(s("text", { x: GUTTER - 8, y: 17, class: "row-name", "text-anchor": "end" }, "chunks"));
    v.chunks.forEach((c, i) => svg.append(s("rect", { x: n(x(c.start) + 1), y: 6, width: n(Math.max(1, x(c.end) - x(c.start) - 2)), height: 12, rx: 3, class: "band plain" }, s("title", {}, `Chunk ${i + 1}`))));
  }
  const rows = v.entities.map((e, i) => {
    const y = top + i * ROW;
    const g = s(
      "g",
      { class: "strip" },
      s("text", { x: GUTTER - 8, y: y + 12, class: "row-name", "text-anchor": "end" }, short(e.name, 22), s("title", {}, `${e.name} (${e.kind})`)),
      s("rect", { x: GUTTER, y: y + 2, width: W - 12 - GUTTER, height: ROW - 6, rx: 3, class: "barcode" }),
    );
    for (const mi of e.mentions) {
      const m = v.mentions[mi];
      const mark = s("rect", { x: n(Math.min(x(m.start), W - 16)), y: y + 1, width: n(Math.max(4, x(m.end) - x(m.start))), height: ROW - 4, rx: 2, class: "mention", tabindex: 0, role: "button", "aria-label": `${e.name} at ${m.start}`, style: `fill: var(--m${v.slots.get(e.kind) ?? KINDS - 1})` });
      const show = (): void => {
        light(i);
        info.replaceChildren(el("b", { text: `${e.name} (${e.kind})` }), ` at ${m.start}: `, el("span", { class: "quote", text: short(sentenceAt(v.text, v.sentences, m.start), 200) }));
      };
      mark.addEventListener("mouseenter", show);
      mark.addEventListener("focus", show);
      mark.addEventListener("mouseleave", () => light(null));
      mark.addEventListener("blur", () => light(null));
      g.append(mark);
    }
    svg.append(g);
    return g;
  });
  onLight((e) => rows.forEach((g, i) => g.classList.toggle("lit", i === e)));
  return el("div", { class: "scroll" }, svg);
}
