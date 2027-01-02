// The model of a block that runs on one: the lesson's own, the only one
// that fits, or the one the reader chooses. A menu of several starts on
// none, and the block runs when the reader has chosen.

import type { CapabilitiesResponse } from "../gen/turbo_analysis_pb.js";
import { ASK } from "../embedmodels.js";
import type { Pick, Settings } from "./contract.js";
import { where } from "./devices.js";

/** The reader's choice among `names`, as the setting `key`. */
export function modelChoice(names: readonly string[], served: CapabilitiesResponse | null, key = "model", label = "Model"): Pick {
  return { kind: "choice", key, label, ask: ASK, options: names.map((name) => ({ value: name, label: [name, where(served, name)].filter(Boolean).join(" on ") })) };
}

/** The model the setting `key` names, or the only one of `names`. With several and no setting there is no request to make. */
export function modelIn(settings: Settings, names: readonly string[], key = "model"): string {
  const own = settings.one(key);
  if (own) return own;
  if (names.length > 1) throw new Error("Choose a model.");
  return names[0] ?? "";
}
