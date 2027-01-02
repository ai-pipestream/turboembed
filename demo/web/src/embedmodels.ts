// The served embedding models as the page lists, offers and takes them.
// The one a block runs on when nobody names one is the server's default,
// `default_embed_model` of Capabilities.

import type { BundleCapabilities, CapabilitiesResponse } from "./gen/turbo_analysis_pb.js";

type Served = Pick<CapabilitiesResponse, "bundles" | "defaultEmbedModel"> | null | undefined;

/** The server's default embedding bundle, if it has one. */
export function defaultEmbedBundle(served: Served): BundleCapabilities | undefined {
  return served?.bundles.find((b) => b.task === "TASK_EMBED" && b.name === served.defaultEmbedModel);
}

/** Every served TASK_EMBED bundle: the default first, then the others in the server's order. */
export function embedBundles(served: Served): BundleCapabilities[] {
  const [all, first] = [(served?.bundles ?? []).filter((b) => b.task === "TASK_EMBED"), defaultEmbedBundle(served)];
  return first ? [first, ...all.filter((b) => b !== first)] : all;
}

/** The names a block that names no model offers, its default first; none on a server without a default. */
export function embedModels(served: Served): string[] {
  return defaultEmbedBundle(served) ? embedBundles(served).map((b) => b.name) : [];
}

/** Why a block that embeds on `want`, or on the default, cannot run, or "" when it can. */
export function embedOff(want: string | undefined, served: Served): string {
  if (!served) return "";
  if (want) return embedBundles(served).some((b) => b.name === want) ? "" : `The server does not serve the embedding model ${want}. Load it in the workbench's Models tab.`;
  if (defaultEmbedBundle(served)) return "";
  const names = embedBundles(served).map((b) => b.name);
  if (!names.length) return "No embedding model is loaded. Install and load one in the workbench's Models tab.";
  return `The server names no default embedding model among those it serves (${names.join(", ")}). Load one that only embeds text in the workbench's Models tab, or update the server if it is older than this page.`;
}
