// The DocumentGraph wire inspector: where a document's binary graph
// spends its bytes (source, views, each layer's provenance and codec
// body), read in the page by graphwire.ts.

import { el, size } from "../../dom.js";
import { hex, walkGraph, type Part } from "../../graphwire.js";

function bar(p: Part, total: number): HTMLElement {
  const pct = total ? (100 * p.len) / total : 0;
  return el("span", { class: "share", title: `${pct.toFixed(1)}%` }, el("span", { style: `width: ${pct.toFixed(2)}%` }));
}

function tree(bytes: Uint8Array, p: Part, total: number): HTMLElement {
  const line = el(
    "span",
    { class: "wire", title: `bytes ${p.at}..${p.at + p.len}: ${hex(bytes, p)}` },
    el("b", { text: p.name }),
    p.value ? el("span", { class: "muted", text: ` ${p.value}` }) : "",
    el("span", { class: "size", text: size(p.len) }),
    bar(p, total),
  );
  if (!p.parts?.length) return el("div", { class: "leaf" }, line);
  return el("details", {}, el("summary", {}, line), el("div", { class: "kids" }, p.parts.map((c) => tree(bytes, c, total))));
}

/**
 * The parts of `graph` as a tree to open, each with its size and its
 * share of the whole. Throws a `WireError` for bytes that are no graph.
 */
export function wireTree(graph: Uint8Array): HTMLElement[] {
  const g = walkGraph(graph);
  const layers = g.parts?.find((p) => p.name === "layers")?.parts ?? [];
  const bodies = layers.reduce((n, l) => n + (l.parts?.find((p) => p.name === "body")?.len ?? 0), 0);
  return [
    el("p", { class: "muted", text: `${size(graph.length)} in all, ${size(bodies)} of it layer bodies. Open a part for its fields; hover for its offsets and first bytes.` }),
    el("div", { class: "kids top" }, (g.parts ?? []).map((p) => tree(graph, p, g.len))),
  ];
}
