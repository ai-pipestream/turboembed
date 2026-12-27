// The calls behind `run tiers` and `run trips`, against a made-up
// server: which served names a block compares, why it is off, which
// other models it offers, the order of the calls, and which of them are
// counted.

import assert from "node:assert/strict";
import { test } from "node:test";
import { create } from "@bufbuild/protobuf";
import { CapabilitiesResponseSchema, DeviceBackend, DeviceKind, Dtype, type CapabilitiesResponse } from "../src/gen/turbo_analysis_pb.js";
import type { ModelInferRequest } from "../src/gen/open_inference_grpc_pb.js";
import type { Context } from "../src/learn/contract.js";
import { copiesOff, copiesPick, devicesOf, groupsOf, namesOf, sameBundle } from "../src/learn/copies.js";
import { askedOf as tiersOf, tiers } from "../src/learn/runs/tiers.js";
import { askedOf as tripsOf, MOST_ROUNDS, ROUNDS, tripsRun, turns } from "../src/learn/runs/trips.js";
import { plain } from "../src/viz/sentence.js";
import { server, settings, textsOf } from "./bookfixture.js";

const CPU = { backend: DeviceBackend.CPU, kind: DeviceKind.CPU, deviceName: "Ryzen", computeDtype: Dtype.F32 };
const GPU = { backend: DeviceBackend.CUDA, kind: DeviceKind.GPU, deviceName: "RTX", computeDtype: Dtype.F16 };
const bundle = (name: string, sha256: string, execution = CPU, task = "TASK_EMBED") => ({ name, task, model: { id: `org/${sha256}`, revision: "1", sha256 }, execution });
const cpuBackend = { backend: DeviceBackend.CPU, linked: true, devices: 1 };

const PAIR = [bundle("small", "aa"), bundle("small-fast", "aa")];
const TAGGERS = [bundle("tag-cpu", "bb"), bundle("tag-gpu", "bb", GPU), bundle("tag-fast", "bb", GPU)];
const served = (bundles: ReturnType<typeof bundle>[], backends: object[] = [cpuBackend]): Pick<Context, "served"> => ({ served: create(CapabilitiesResponseSchema, { bundles, backends }) as CapabilitiesResponse });

const TEXTS = { text: ["a silver watch"], other: ["a silver coin"] };

test("the names are separated by commas, and there are two to four", () => {
  assert.deepEqual(namesOf(settings({ models: ["a, b"] })), ["a", "b"]);
  assert.deepEqual(namesOf(settings({ models: [" a ,b,, c,d "] })), ["a", "b", "c", "d"]);
  for (const few of [{}, { models: ["a"] }, { models: [" , "] }]) assert.throws(() => namesOf(settings(few as Record<string, string[]>)), /models needs two served names or more, separated by commas/);
  assert.throws(() => namesOf(settings({ models: ["a,b,c,d,e"] })), /models has 5 names, and this block compares at most 4/);
  assert.throws(() => namesOf(settings({ models: ["a,b,a"] })), /models has a twice/);
});

test("a block is off when a name is not served, and says which", () => {
  const off = (models: string, ctx = served(PAIR)) => copiesOff(settings({ models: [models] }), ctx);
  assert.equal(off("small, small-fast"), "");
  assert.equal(off("small, small-int8"), "The server has no embedding model under the name small-int8. This lesson has the command that serves it.");
  assert.equal(off("x, y, small, z"), "The server has no embedding model under the names x, y and z. This lesson has the command that serves them.");
  // A served name that makes no vectors is not one the block can use.
  assert.equal(off("small, ner", served([...PAIR, bundle("ner", "cc", CPU, "TASK_TAG")])), "The server has no embedding model under the name ner. This lesson has the command that serves it.");
  assert.equal(copiesOff(settings({ models: ["a, b"] }), { served: null }), "", "a server that did not answer is told of by the page itself");
});

test("a block for a GPU says first what the server lacks for one", () => {
  const off = (backends: object[], bundles = TAGGERS) => copiesOff(settings({ models: ["tag-cpu, tag-gpu"], device: ["gpu"] }), served(bundles, backends));
  const alone = "This server is built for the CPU alone. This lesson has the command that builds it for a GPU.";
  assert.equal(off([cpuBackend]), alone);
  assert.equal(off([cpuBackend, { backend: DeviceBackend.METAL, linked: false }], []), alone, "the names are looked for after that");
  assert.equal(off([cpuBackend, { backend: DeviceBackend.NPU, linked: true, devices: 1 }]), alone, "an NPU is not a GPU");
  assert.equal(off([cpuBackend, { backend: DeviceBackend.CUDA, linked: true, devices: 0 }]), "The server found no GPU on this machine.");
  assert.equal(off([cpuBackend, { backend: DeviceBackend.CUDA, linked: true, devices: 0, probeFailure: "the driver is too old" }]), "The server cannot use the GPU through CUDA: the driver is too old");
  const ready = [cpuBackend, { backend: DeviceBackend.CUDA, linked: true, devices: 1 }];
  assert.equal(off(ready), "");
  assert.equal(off(ready, PAIR), "The server has no embedding model under the names tag-cpu and tag-gpu. This lesson has the command that serves them.");
});

test("the reader can choose every other model that the server has more than once", () => {
  const ctx = served([...PAIR, bundle("alone", "dd"), ...TAGGERS, bundle("ner", "aa", CPU, "TASK_TAG"), { ...bundle("unknown", "ee"), model: undefined as never }]);
  assert.deepEqual(groupsOf(ctx), [["small", "small-fast"], ["tag-cpu", "tag-gpu", "tag-fast"]]);
  const pick = (models: string) => copiesPick(settings({ models: [models] }), ctx)[0];
  assert.deepEqual(pick("small, small-fast"), {
    kind: "choice",
    key: "models",
    label: "Models",
    options: [
      { value: "small, small-fast", label: "small and small-fast" },
      { value: "tag-cpu, tag-gpu, tag-fast", label: "tag-cpu, tag-gpu and tag-fast" },
    ],
  });
  // The block's own names come first, and their model is not offered a second time with another name in it.
  assert.deepEqual((pick("tag-cpu, tag-fast") as { options: { value: string }[] }).options.map((o) => o.value), ["tag-cpu, tag-fast", "small, small-fast"]);
  // More names than a picture has room for: the first four.
  assert.deepEqual(groupsOf(served(["1", "2", "3", "4", "5"].map((n) => bundle(n, "ff")))), [["1", "2", "3", "4"]]);
});

test("names are one model when the server gives them one checksum", () => {
  const { served: all } = served([...PAIR, ...TAGGERS]);
  assert.deepEqual([sameBundle(all, ["small", "small-fast"]), sameBundle(all, ["small", "tag-cpu"]), sameBundle(all, ["small", "nobody"]), sameBundle(null, ["small", "small-fast"])], [true, false, false, false]);
});

test("a sentence for each device, with the names that run on it", () => {
  const { served: all } = served([...PAIR, ...TAGGERS]);
  const on = (...names: string[]) => plain(devicesOf(all, names));
  assert.equal(on("small", "small-fast"), "Both run on one device: CPU, Ryzen.");
  assert.equal(on("small", "small-fast", "tag-cpu"), "All three run on one device: CPU, Ryzen.");
  assert.equal(on("tag-cpu", "tag-gpu", "tag-fast"), "tag-cpu runs on CPU, Ryzen. tag-gpu and tag-fast run on CUDA, RTX.");
  assert.equal(plain(devicesOf(null, ["small", "small-fast"])), "", "a server that does not say is not made to");
});

test("run tiers sends both sentences to each copy, one call after another", async () => {
  const { ctx, inferred } = server(["small", "small-fast"]);
  const want = settings({ models: ["small, small-fast"], ...TEXTS });
  const request = tiers.request(want, ctx) as ModelInferRequest;
  await tiers.call(request, ctx);
  assert.deepEqual(inferred.map((r) => [r.modelName, textsOf(r)]), [["small", ["a silver watch", "a silver coin"]], ["small-fast", ["a silver watch", "a silver coin"]]]);
  assert.equal(tiers.method.name, "ModelInfer");
  assert.deepEqual(tiers.picks!(want, ctx).map((p) => [p.kind, p.key]), [["choice", "models"], ["line", "text"], ["line", "other"]]);
});

test("run tiers wants two sentences, each on one line", () => {
  assert.deepEqual(tiersOf(settings({ models: ["a, b"], text: ["  a\n silver   watch "], other: ["a coin"] })).texts, ["a silver watch", "a coin"]);
  assert.throws(() => tiersOf(settings({ models: ["a, b"], text: [" "], other: ["a coin"] })), /there is no first sentence: write one in the box/);
  assert.throws(() => tiersOf(settings({ models: ["a, b"], text: ["a watch"] })), /there is no second sentence: write one in the box/);
});

test("every round of run trips starts with another copy, after one call to each that is not counted", async () => {
  assert.deepEqual([0, 1, 2, 3].map((round) => turns(["a", "b", "c"], round)), [[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 1, 2]]);
  const { ctx, inferred } = server(["small", "small-fast"]);
  const request = tripsRun.request(settings({ models: ["small, small-fast"], text: ["a watch"], rounds: ["3"] }), ctx) as ModelInferRequest;
  ctx.inference = { attempts: 0, completed: 0, retries: 0 };
  await tripsRun.call(request, ctx);
  const [s, f] = ["small", "small-fast"];
  assert.deepEqual(inferred.map((r) => r.modelName), [s, f, s, f, f, s, s, f]);
  assert.ok(inferred.every((r) => textsOf(r).join() === "a watch"));
  assert.deepEqual(ctx.inference, { attempts: inferred.length, completed: inferred.length, retries: 0 });
  assert.equal(tripsRun.method.name, "ModelInfer");
});

test("run trips has 20 rounds unless the block says otherwise, and at most 40", () => {
  const rounds = (given: string[]) => tripsOf(settings({ models: ["a, b"], text: ["a watch"], ...(given.length ? { rounds: given } : {}) })).rounds;
  assert.deepEqual([rounds([]), rounds(["7"]), rounds([String(MOST_ROUNDS)])], [ROUNDS, 7, 40]);
  assert.throws(() => rounds(["41"]), /rounds is 41, and a run has at most 40/);
  assert.throws(() => rounds(["0"]), /rounds is 0, and it must be a whole number of at least 1/);
  assert.throws(() => tripsOf(settings({ models: ["a, b"] })), /there is no sentence: write one in the box/);
});
