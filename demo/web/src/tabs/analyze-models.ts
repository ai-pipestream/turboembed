import type { BundleCapabilities } from "../gen/turbo_analysis_pb.js";

/** An open-span model selects the NER steps explicitly. Embedding models
 * serve versioned profiles or supply a vocabulary for the built-in steps. */
export function analyzeModels(served: BundleCapabilities[], required: string[]): string[] {
  return served.filter(model => {
    if (model.task === "TASK_OPEN_SPAN") return true;
    if (model.task !== "TASK_EMBED") return false;
    if (!required.includes("TASK_EMBED")) return !!(model.vocabulary?.stopwords || model.vocabulary?.glossary);
    if (required.includes("head.any") && !model.headSteps.length) return false;
    return !required.includes("embed.sparse") || model.sparseEmbeddings !== false;
  }).map(model => model.name);
}

/**
 * Output formats whose `requiredLayers` are all present on the active
 * document, or every listed format before a document has been analyzed.
 */
export function analyzeFormats<T extends { requiredLayers: string[] }>(
  formats: T[],
  present: ReadonlySet<string> | null,
): T[] {
  if (!present) return formats;
  return formats.filter((f) => f.requiredLayers.every((layer) => present.has(layer)));
}
