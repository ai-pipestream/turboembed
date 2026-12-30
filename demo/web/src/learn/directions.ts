// A zero vector has no direction. It cannot be ranked, even below
// positive scores, since a real candidate can have a negative score.
import { length } from "../viz/centroids.js";

export function requireDirections(raw: number[][], queryFirst = false): void {
  const i = raw.findIndex((v) => v.every((x) => x === 0));
  if (i < 0) return;
  const which = queryFirst && i === 0 ? "the query" : `sentence ${queryFirst ? i : i + 1}`;
  throw new Error(`the model returned a zero vector for ${which}. Its cosine is undefined. Edit that text or try another model.`);
}

/** The length note for the globe and the sum of products. */
export function vectorNote(model: string, on: string, raw: number[][]): string {
  const scaled = raw.some((v) => Math.abs(length(v) - 1) > 1e-3);
  const head = `${model} answered${on ? ` on ${on}` : ""}: ${raw.length} vectors of ${raw[0].length} numbers each`;
  return `${head}${scaled ? ", scaled here to length 1" : ", each of length 1"}.`;
}
