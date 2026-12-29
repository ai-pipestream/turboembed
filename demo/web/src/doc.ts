// The document the Analyze tab holds: its binary DocumentGraph bytes and
// views, shared by the panels that inspect it (window, X-Ray, annotation
// drawer, projection, wire inspector).

import { LayerWireStatus, type ViewInfo } from "./gen/turbo_typed_annotations_pb.js";

/**
 * `vectors`: whether the graph holds chunk or sentence vectors, so a panel knows before it asks.
 * `layers`: default-instance layer IDs that completed (`LayerWireStatus.OK`) on the graph.
 */
export type Doc = { graph: Uint8Array; views: ViewInfo[]; source: string; vectors: boolean; layers: Set<string> };

/** The layers ProjectChunks places and compares: vectors over the chunks, else over the sentences. */
const PLACED = ["turbo:embeddings<turbo:chunks>", "turbo:embeddings<turbo:sentences>"];

/**
 * Whether a graph's layer list holds vectors a projection can use: a
 * layer that ran, of the default instance (the one the server reads), with
 * at least one item. A skipped or failed step still lists its layer.
 */
export function hasVectors(layers: { layer: string; instance: string; status: LayerWireStatus; items: number }[]): boolean {
  return layers.some((l) => PLACED.includes(l.layer) && l.instance === "" && l.status === LayerWireStatus.OK && l.items > 0);
}

/**
 * Default-instance layer IDs that completed (`LayerWireStatus.OK`) on a
 * graph, matching the layers `FormatDocument` checks against `requiredLayers`.
 */
export function presentLayers(layers: { layer: string; instance: string; status: LayerWireStatus }[]): Set<string> {
  const out = new Set<string>();
  for (const l of layers) {
    if (l.instance === "" && l.status === LayerWireStatus.OK) out.add(l.layer);
  }
  return out;
}

let current: Doc | null = null;
const listeners: ((d: Doc | null) => void)[] = [];

/** The document now held, or null before the first analysis. */
export function doc(): Doc | null {
  return current;
}

/** Holds `d` and tells every panel; null clears it. */
export function setDoc(d: Doc | null): void {
  current = d;
  for (const l of listeners) l(d);
}

export function onDoc(l: (d: Doc | null) => void): void {
  listeners.push(l);
}
