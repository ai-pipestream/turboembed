// One model served under several names, for the blocks that compare
// them: which names a block asks for, why it cannot run without them,
// which other models the server has more than once, the request to a
// name, and the devices the names run on.

import { create } from "@bufbuild/protobuf";
import { embedBundles } from "../embedmodels.js";
import { DeviceBackend, type CapabilitiesResponse } from "../gen/turbo_analysis_pb.js";
import { ModelInferRequestSchema, type ModelInferRequest } from "../gen/open_inference_grpc_pb.js";
import { words } from "../viz/piinames.js";
import { code, say, type Sentence } from "../viz/sentence.js";
import { together } from "../viz/tierstory.js";
import { textsInput } from "./book.js";
import type { Context, Pick as Choice, Settings } from "./contract.js";
import { backendName, where } from "./devices.js";

/** The most names a run takes: each has a watch, or a lane, of its own. */
export const MOST_NAMES = 4;

/** The served names in the setting `models`, separated by commas. The first is the one the others are compared with. */
export function namesOf(settings: Settings): string[] {
  const names = (settings.one("models") ?? "").split(",").map((n) => n.trim()).filter(Boolean);
  const again = names.find((n, i) => names.indexOf(n) !== i);
  if (again) throw new Error(`models has ${again} twice`);
  if (names.length < 2) throw new Error("models needs two served names or more, separated by commas");
  if (names.length > MOST_NAMES) throw new Error(`models has ${names.length} names, and this block compares at most ${MOST_NAMES}`);
  return names;
}

const GPUS = [DeviceBackend.CUDA, DeviceBackend.METAL, DeviceBackend.LEVELZERO];

/** Why this server has no GPU to run a model on, or "" when it has one. */
function noGpu(served: CapabilitiesResponse): string {
  const built = served.backends.filter((b) => b.linked && GPUS.includes(b.backend));
  if (!built.length) return "This server is built for the CPU alone. This lesson has the command that builds it for a GPU.";
  if (built.some((b) => b.devices)) return "";
  const failed = built.find((b) => b.probeFailure);
  return failed ? `The server cannot use the GPU through ${backendName(failed.backend)}: ${failed.probeFailure}` : "The server found no GPU on this machine.";
}

const both = (names: readonly string[]): string => (names.length < 2 ? names.join() : `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`);

/** Why a block that compares served names cannot run, or "" when it can. With `device: gpu` it needs a GPU as well. */
export function copiesOff(settings: Settings, ctx: Pick<Context, "served">): string {
  if (!ctx.served) return "";
  const gpu = settings.one("device") === "gpu" ? noGpu(ctx.served) : "";
  if (gpu) return gpu;
  const have = embedBundles(ctx.served).map((b) => b.name);
  const missing = namesOf(settings).filter((n) => !have.includes(n));
  return missing.length ? `The server has no embedding model under the ${missing.length > 1 ? "names" : "name"} ${both(missing)}. This lesson has the command that serves ${missing.length > 1 ? "them" : "it"}.` : "";
}

/** The models the server has under more than one name, each as its names in the server's order. */
export function groupsOf(ctx: Pick<Context, "served">): string[][] {
  const have = embedBundles(ctx.served).map((b) => b.name);
  const by = new Map<string, string[]>();
  for (const b of ctx.served?.bundles ?? []) {
    if (!b.model || !have.includes(b.name)) continue;
    const key = [b.model.id, b.model.revision, b.model.sha256].join("\n");
    by.set(key, [...(by.get(key) ?? []), b.name]);
  }
  return [...by.values()].filter((names) => names.length > 1).map((names) => names.slice(0, MOST_NAMES));
}

/** The choice of what to compare: the block's own names, then every other model that the server has under more than one name. */
export function copiesPick(settings: Settings, ctx: Pick<Context, "served">): Choice[] {
  const own = namesOf(settings);
  const others = groupsOf(ctx).filter((g) => !g.some((n) => own.includes(n)));
  return [{ kind: "choice", key: "models", label: "Models", options: [own, ...others].map((names) => ({ value: names.join(", "), label: both(names) })) }];
}

/** Whether the served names are one bundle: the server names a model by the checksum of its manifest. */
export function sameBundle(served: CapabilitiesResponse | null, names: readonly string[]): boolean {
  const sums = names.map((name) => served?.bundles.find((b) => b.name === name)?.model?.sha256);
  return sums.every((sum) => sum && sum === sums[0]);
}

/** The request for the vectors of `texts` from the served name `name`. */
export const textsRequest = (name: string, texts: readonly string[]): ModelInferRequest => create(ModelInferRequestSchema, { modelName: name, inputs: [textsInput(texts)] });

/** The devices that the served names run on: a sentence for each device, with the names on it. */
export function devicesOf(served: CapabilitiesResponse | null, names: readonly string[]): Sentence {
  const on = names.map((name) => where(served, name));
  const devices = [...new Set(on)].filter(Boolean);
  if (devices.length === 1) return say`${names.length === 2 ? "Both" : `All ${words(names.length)}`} run on one device: ${devices[0]}.`;
  return devices.flatMap((device, i) => {
    const here = names.filter((_, k) => on[k] === device).map((name) => say`${code(name)}`);
    return say`${i ? " " : ""}${together(here)} ${here.length === 1 ? "runs" : "run"} on ${device}.`;
  });
}
