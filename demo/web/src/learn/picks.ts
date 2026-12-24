// Settings that are whole numbers, and the choice among some of them.

import type { Pick, Settings } from "./contract.js";

/** A whole number of at least 1 that a setting gives, or undefined when the block does not give it. */
export function countOf(settings: Settings, key: string): number | undefined {
  const given = settings.one(key);
  if (given === undefined) return undefined;
  const n = Number(given);
  if (!Number.isInteger(n) || n < 1) throw new Error(`${key} is ${given}, and it must be a whole number of at least 1`);
  return n;
}

/** A choice among `others` and the block's `own` value, from the smallest up. The block's own is chosen at first. */
export function choiceOf(key: string, label: string, own: string, others: number[], name: (v: string) => string): Pick {
  const values = [own, ...others.map(String).filter((v) => v !== own)].sort((a, b) => Number(a) - Number(b));
  return { kind: "choice", key, label, options: values.map((value) => ({ value, label: name(value) })), now: own };
}
