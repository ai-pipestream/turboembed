// The served embedding models as the page lists and offers them. The
// page picks none: a reader with more than one to choose from chooses.

import type { BundleCapabilities, CapabilitiesResponse } from "./gen/turbo_analysis_pb.js";

type Served = Pick<CapabilitiesResponse, "bundles"> | null | undefined;

/** What a model menu with more than one model to choose from starts on. */
export const ASK = "choose a model";

/** Every served TASK_EMBED bundle, in the server's order. */
export function embedBundles(served: Served): BundleCapabilities[] {
  return (served?.bundles ?? []).filter((b) => b.task === "TASK_EMBED");
}

/** The names of the served embedding models, in the server's order. */
export function embedModels(served: Served): string[] {
  return embedBundles(served).map((b) => b.name);
}

/** Why a block that embeds on `want`, or on the reader's choice, cannot run, or "" when it can. */
export function embedOff(want: string | undefined, served: Served): string {
  if (!served) return "";
  const names = embedModels(served);
  if (want && !names.includes(want)) return `The server does not serve the embedding model ${want}. Load it in the workbench's Models tab.`;
  return names.length ? "" : "No embedding model is loaded. Install and load one in the workbench's Models tab.";
}
