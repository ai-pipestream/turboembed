// The served embedding models in the order the page offers them: the
// server's default (`default_embed_model` of Capabilities) first.

import type { BundleCapabilities, CapabilitiesResponse } from "./gen/turbo_analysis_pb.js";

type Served = Pick<CapabilitiesResponse, "bundles" | "defaultEmbedModel"> | null | undefined;

/** The served embedding bundles: the server's default first, then the others in the server's order. */
export function embedBundles(served: Served): BundleCapabilities[] {
  const all = (served?.bundles ?? []).filter((b) => b.task === "TASK_EMBED");
  const first = all.filter((b) => b.name === served?.defaultEmbedModel);
  return [...first, ...all.filter((b) => !first.includes(b))];
}

/** Their served names, in the same order: the first is the default. */
export function embedModels(served: Served): string[] {
  return embedBundles(served).map((b) => b.name);
}
