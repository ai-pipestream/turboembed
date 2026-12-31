// The pairs a reader has compared so far in a block, the first one on
// top (viz/pairruns.ts keeps them). Each score is also a point on one
// scale, so a drop looks like a drop.

import { el } from "../dom.js";
import { added, along, compared, type PairRun } from "../viz/pairruns.js";
import { worded } from "./worded.js";

/** What each block's answer box has shown on this page. */
const shown = new WeakMap<HTMLElement, PairRun[]>();

/** The list with `run` in it, or null while there is nothing to compare it with. */
export function pairList(box: HTMLElement, run: PairRun): HTMLElement | null {
  const runs = added(shown.get(box) ?? [], run);
  shown.set(box, runs);
  if (runs.length < 2) return null;
  const now = runs.findLastIndex((r) => r.model === run.model && r.texts[0] === run.texts[0] && r.texts[1] === run.texts[1]);
  const models = new Set(runs.map((r) => r.model)).size > 1;
  const rows = runs.map((r, i) =>
    el(
      "li",
      { class: i === now ? "pl-run pl-now" : "pl-run", "aria-current": i === now ? "true" : undefined },
      el("span", { class: "pl-texts" }, r.texts.map((text, k) => el("span", { class: i && text !== runs[0].texts[k] ? "pl-new" : undefined, text })), models ? el("small", { text: r.model }) : null),
      el("span", { class: "pl-scale", "aria-hidden": "true" }, el("i", { style: `left: ${along(r.cosine).toFixed(1)}%` })),
      el("b", { class: "pl-score", text: r.cosine.toFixed(3) }),
    ),
  );
  return el("div", { class: "pl-pairs" }, el("p", { class: "turbo-says", role: "status" }, worded(compared(runs[0], run))), el("ol", { class: "pl-list", "aria-label": "The pairs you compared, your first one on top" }, rows));
}
