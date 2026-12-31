// The pairs a reader has compared in one `run embed` block, so that a new
// score stands beside the first one and does not replace it.
// learn/pairlist.ts draws them.

import { say, type Sentence } from "./sentence.js";

export interface PairRun {
  model: string;
  texts: readonly [string, string];
  cosine: number;
}

/** How many pairs stay on the page: the first, and the latest ones. */
const KEPT = 6;

const same = (a: PairRun, b: PairRun): boolean => a.model === b.model && a.texts[0] === b.texts[0] && a.texts[1] === b.texts[1];

/** `runs` with `next` at the end. A pair that was there already moves to the end, and the first one always stays first. */
export function added(runs: readonly PairRun[], next: PairRun): PairRun[] {
  if (!runs.length) return [next];
  const [first, ...rest] = runs;
  const others = rest.filter((r) => !same(r, next));
  return [first, ...(same(first, next) ? others : [...others, next]).slice(1 - KEPT)];
}

/** What changed from the first pair to the one just compared. */
export function compared(first: PairRun, now: PairRun): Sentence {
  if (same(first, now)) return say`This is your first pair again, with the same ${now.cosine.toFixed(3)}.`;
  const [a, b] = [0, 1].map((i) => first.texts[i] !== now.texts[i]);
  const scores = `${first.cosine.toFixed(3)} to ${now.cosine.toFixed(3)}`;
  if (!a && !b) return say`The sentences are the same and the model is another one. The score went from ${scores}, and each model has a scale of its own.`;
  const what = a && b ? "both sentences" : a ? "the first sentence" : "the second sentence";
  const other = first.model === now.model ? "" : " You changed the model too, so the two scores don't compare.";
  return say`You changed ${what}. The score went from ${scores}.${other}`;
}

/** Where a score stands on the drawn scale from -0.2 to 1, in percent. */
export const along = (cosine: number): number => Math.max(0, Math.min(1, (cosine + 0.2) / 1.2)) * 100;
