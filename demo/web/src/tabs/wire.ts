// The DocumentGraph wire inspector in Analyze: the figure the lessons
// share (learn/figures/wire.ts) for the analyzed document's graph;
// RoundTripDocumentGraph to check the server re-exports the same bytes;
// and a graph file opened from disk, saved, or handed to the other panels.

import { latest } from "../latest.js";
import { busy } from "../act.js";
import { $, download, el, input, lazy, say, size } from "../dom.js";
import { doc, hasVectors, onDoc, presentLayers, setDoc } from "../doc.js";
import { WireError } from "../graphwire.js";
import { wireTree } from "../learn/figures/wire.js";
import { analysis, explain } from "../rpc.js";

const box = () => $("wire-out");
const note = () => $("wire-note");

function render(): void {
  const d = doc();
  if (!d) return void box().replaceChildren(el("p", { class: "muted", text: "Analyze a document or open a graph file." }));
  try {
    box().replaceChildren(...wireTree(d.graph));
  } catch (e) {
    const where = e instanceof WireError ? ` (byte ${e.at})` : "";
    box().replaceChildren(el("p", { class: "error", text: `${e instanceof Error ? e.message : String(e)}${where}` }));
  }
}

/** Sends the graph through RoundTripDocumentGraph and says whether the bytes came back the same. */
async function roundTrip(): Promise<void> {
  const d = doc();
  if (!d) return say(note(), "Analyze a document or open a graph file.", "error");
  try {
    const r = await analysis.roundTripDocumentGraph({ graph: d.graph });
    const same = r.graph.length === d.graph.length && r.graph.every((b, i) => b === d.graph[i]);
    say(note(), `The server re-exported ${size(r.graph.length)}, ${r.layers.length} layers and ${r.views.length} views: ${same ? "byte for byte the same" : "different bytes"}.`, same ? "" : "error");
  } catch (e) {
    say(note(), explain(e));
  }
}

/** Reads a graph file, has the server import it, and holds it for every panel. */
const freshImport = latest();
async function open(f: File, status: HTMLElement): Promise<void> {
  const current = freshImport();
  try {
    const graph = new Uint8Array(await f.arrayBuffer());
    const r = await analysis.roundTripDocumentGraph({ graph });
    if (!current()) return;
    setDoc({ graph, views: r.views, source: r.sourceText, vectors: hasVectors(r.layers), layers: presentLayers(r.layers) });
    say(status, `Opened ${f.name}: ${r.layers.length} layers, ${r.views.length} views.`);
  } catch (e) {
    if (current()) say(status, explain(e));
  }
}

export function init(): void {
  const again = lazy($("analyze-wire") as HTMLDetailsElement, render);
  onDoc(() => again());
  const go = $("wire-roundtrip") as HTMLButtonElement;
  go.addEventListener("click", () => void busy(go, roundTrip));
  for (const id of ["wire", "relationships"]) {
    const field = input(id + "-file");
    field.addEventListener("change", () => {
      const file = field.files?.[0];
      field.value = "";
      if (file) void open(file, $(id + "-note"));
    });
  }
  $("wire-save").addEventListener("click", () => {
    const d = doc();
    if (d) download("document.graph", [d.graph as Uint8Array<ArrayBuffer>], "application/octet-stream");
  });
}
