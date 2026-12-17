// A lesson's needs against what the server says it serves.

import { test } from "node:test";
import assert from "node:assert/strict";
import { create } from "@bufbuild/protobuf";
import { CapabilitiesResponseSchema } from "../src/gen/turbo_analysis_pb.js";
import { Code, ConnectError } from "@connectrpc/connect";
import { down, lacking, loading, missing, unmet } from "../src/learn/needs.js";

const served = create(CapabilitiesResponseSchema, {
  bundles: [
    { name: "potion-base-8M", task: "TASK_EMBED" },
    { name: "en-ewt", task: "TASK_EMBED", headSteps: ["turbo-tagger:dependencies"] },
  ],
  profiles: [{ name: "default", steps: ["turbo:chunker", "turbo:sentences"], requiredBundles: ["TASK_EMBED"] }],
  methods: ["/turbo.result.v1.AnalysisService/Capabilities", "/turbo.vocabulary.v1.VocabularyService/TrainVoronoiCentroids"],
});

test("a task is met by a loaded model that serves it", () => {
  assert.equal(unmet({ kind: "task", name: "embed" }, served, null), "");
  assert.match(unmet({ kind: "task", name: "embed" }, nothing, null), /^This lesson needs an embedding model\. .*Models tab/);
  assert.match(unmet({ kind: "task", name: "rerank" }, served, null), /^No loaded model supports the rerank task\. .*Models tab/);
});

// What a server with one dense model lists: every built-in profile,
// whatever is loaded, each with the bundles it needs to run.
const TEXT = ["turbo-structure:blocks", "turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped"];
const builtIn = [
  { name: "default-v1", steps: [...TEXT, "turbo:chunker", "turbo:chunk-vectors"], requiredBundles: ["TASK_EMBED"] },
  { name: "retrieval-v1", steps: [...TEXT, "turbo:chunker", "turbo:sparse", "turbo:chunk-vectors"], requiredBundles: ["TASK_EMBED", "embed.sparse"] },
  { name: "minimal-v1", steps: TEXT, requiredBundles: [] },
  { name: "annotate-v1", steps: [...TEXT, "turbo-tagger:heads"], requiredBundles: ["TASK_EMBED", "head.any"] },
];
const dense = create(CapabilitiesResponseSchema, { bundles: [{ name: "tiny-bert", task: "TASK_EMBED", sparseEmbeddings: false }], profiles: builtIn });
const nothing = create(CapabilitiesResponseSchema, { profiles: builtIn });
const sparse = create(CapabilitiesResponseSchema, { bundles: [{ name: "splade", task: "TASK_EMBED", sparseEmbeddings: true }], profiles: builtIn });
const parser = create(CapabilitiesResponseSchema, { bundles: [{ name: "en-ewt", task: "TASK_EMBED", headSteps: ["turbo-tagger:pos", "turbo-tagger:dependencies"] }], profiles: builtIn });

test("a profile is met when the server lists it and the models it needs are loaded", () => {
  assert.equal(unmet({ kind: "profile", name: "default-v1" }, dense, null), "");
  assert.equal(unmet({ kind: "profile", name: "minimal-v1" }, nothing, null), "", "a profile that needs no model runs on any server");
  assert.match(unmet({ kind: "profile", name: "legal" }, dense, null), /no profile named legal/);
  // Listed is not loaded: the server lists every profile it knows.
  assert.match(unmet({ kind: "profile", name: "retrieval-v1" }, dense, null), /^The profile retrieval-v1 needs an embedding model that gives learned sparse terms \(embed\.sparse\), and none is loaded\. .*Models tab/);
  assert.equal(unmet({ kind: "profile", name: "retrieval-v1" }, sparse, null), "");
  assert.match(unmet({ kind: "profile", name: "annotate-v1" }, dense, null), /needs a model with a task head \(head\.any\), and none/);
  assert.equal(unmet({ kind: "profile", name: "annotate-v1" }, parser, null), "");
  assert.match(unmet({ kind: "profile", name: "default-v1" }, nothing, null), /needs an embedding model \(TASK_EMBED\), and none/);
  assert.match(unmet({ kind: "profile", name: "retrieval-v1" }, nothing, null), /needs an embedding model \(TASK_EMBED\) and an embedding model that gives learned sparse terms \(embed\.sparse\), and none/);
});

test("a profile's own requirements are read as the server reads them", () => {
  const custom = (requiredBundles: string[], bundles: object[]) => create(CapabilitiesResponseSchema, { bundles, profiles: [{ name: "mine", steps: ["turbo:chunker"], requiredBundles }] });
  const of = (requiredBundles: string[], bundles: object[]) => lacking(custom(requiredBundles, bundles).profiles[0], custom(requiredBundles, bundles));
  assert.deepEqual(of(["head.dependencies"], [{ task: "TASK_EMBED", headSteps: ["turbo-tagger:pos"] }]), ["head.dependencies"]);
  assert.deepEqual(of(["head.dependencies"], [{ task: "TASK_EMBED", headSteps: ["turbo-tagger:dependencies"] }]), []);
  assert.deepEqual(of(["TASK_RERANK", "TASK_EMBED"], [{ task: "TASK_EMBED" }]), ["TASK_RERANK"]);
  // A model that does not say whether it gives sparse terms is not one that does.
  assert.deepEqual(of(["embed.sparse"], [{ task: "TASK_EMBED" }]), ["embed.sparse"]);
  // A requirement this page does not know is left to the call.
  assert.deepEqual(of(["cache.warm"], []), []);
  assert.match(unmet({ kind: "profile", name: "mine" }, custom(["TASK_EXTRACTIVE_QA", "head.pos"], []), null), /needs a model with the extractive qa task \(TASK_EXTRACTIVE_QA\) and a model with the pos head \(head\.pos\), and none/);
});

test("a step a profile lists is met when that profile's models are loaded", () => {
  assert.equal(unmet({ kind: "step", name: "turbo:chunker" }, dense, null), "");
  assert.match(unmet({ kind: "step", name: "turbo:sparse" }, dense, null), /^This operation needs the profile retrieval-v1, and that profile's models are not loaded: it needs an embedding model that gives learned sparse terms \(embed\.sparse\)\. It needs the step turbo:sparse\./);
  assert.equal(unmet({ kind: "step", name: "turbo:sparse" }, sparse, null), "");
  // One profile that can run the step is enough.
  assert.equal(unmet({ kind: "step", name: "turbo-sentdetect:rules" }, nothing, null), "");
  assert.match(unmet({ kind: "step", name: "turbo:chunker" }, nothing, null), /^This operation needs the profile default-v1, and that profile's models are not loaded: it needs an embedding model \(TASK_EMBED\)\. It needs the step turbo:chunker\./);
});

test("a head step is met by a loaded model that has the head, and by nothing else", () => {
  assert.equal(unmet({ kind: "step", name: "turbo-tagger:dependencies" }, parser, null), "");
  assert.match(unmet({ kind: "step", name: "turbo-tagger:lemmas" }, parser, null), /^None of the loaded models supports this operation\. It needs the step turbo-tagger:lemmas\. .*Models tab/);
  // `turbo-tagger:heads` is every head a model has: a profile lists it, and a plain embedding model has none.
  assert.match(unmet({ kind: "step", name: "turbo-tagger:heads" }, dense, null), /^None of the loaded models supports this operation\. It needs the step turbo-tagger:heads\./);
  assert.equal(unmet({ kind: "step", name: "turbo-tagger:heads" }, parser, null), "");
  assert.match(unmet({ kind: "step", name: "turbo:gliner" }, dense, null), /^None of the loaded models supports this operation\. It needs the step turbo:gliner\./);
});

test("a step the server may run with no model is not held back", () => {
  // The default pipeline's steps are in no profile's list and no model's:
  // the page cannot tell them from an unknown step, so the call answers.
  for (const name of ["turbo-keywords:yake", "turbo-stem:terms", "turbo:made-up"]) {
    assert.equal(unmet({ kind: "step", name }, dense, null), "", name);
  }
});

test("a write needs the server to answer the method and the bridge to forward it", () => {
  const write = { kind: "write", name: "turbo.vocabulary.v1.VocabularyService/TrainVoronoiCentroids" };
  const forwarded = [`/${write.name}`];
  assert.equal(unmet(write, served, forwarded), "");
  assert.match(unmet(write, served, []), /does not forward turbo\.vocabulary\.v1\.VocabularyService\/TrainVoronoiCentroids.*--workbench-allow/);
  // The bridge's allowlist is what is missing. Whether a call also needs
  // --admin is the server's to say, in its own refusal.
  assert.ok(!unmet(write, served, []).includes("--admin"));
  // A bridge that did not say is not a refusal: the call itself answers.
  assert.equal(unmet(write, served, null), "");
  const absent = { kind: "write", name: "turbo.training.v1.TrainingService/StartTraining" };
  assert.match(unmet(absent, served, [`/${absent.name}`]), /^This server cannot run turbo\.training\.v1\.TrainingService\/StartTraining\. The running build does not include that call\.$/);
});

test("a write is named by its method alone, as the lessons write it, or by its whole path", () => {
  const short = { kind: "write", name: "TrainVoronoiCentroids" };
  const path = "/turbo.vocabulary.v1.VocabularyService/TrainVoronoiCentroids";
  assert.equal(unmet(short, served, [path]), "");
  // The hint names the whole path the flag takes.
  assert.match(unmet(short, served, []), /does not forward TrainVoronoiCentroids.*--workbench-allow turbo\.vocabulary\.v1\.VocabularyService\/TrainVoronoiCentroids \(/);
  assert.match(unmet({ kind: "write", name: "StartTraining" }, served, [path]), /^This server cannot run StartTraining\. The running build does not include that call\.$/);
  // A method is its whole name: Centroids is not TrainVoronoiCentroids.
  assert.match(unmet({ kind: "write", name: "Centroids" }, served, [path]), /^This server cannot run Centroids\. The running build does not include that call\.$/);
  assert.equal(unmet({ kind: "write", name: path }, served, [path]), "", "a leading slash is the same path");
});

test("a server that names no methods is not read as one that answers none", () => {
  const old = create(CapabilitiesResponseSchema, {});
  const write = { kind: "write", name: "a.B/C" };
  assert.equal(unmet(write, old, ["/a.B/C"]), "");
});

test("with no answer from the server every need is unmet for the one reason", () => {
  const needs = [
    { kind: "task", name: "embed" },
    { kind: "step", name: "turbo:chunker" },
  ];
  assert.deepEqual(missing(needs, null, null), ["The server did not answer, so this lesson's calls cannot run. Start turbo-kserve and load the page again."]);
});

test("unmet needs come in the lesson's order, each reason once, met ones left out", () => {
  const needs = [
    { kind: "task", name: "embed" },
    { kind: "profile", name: "legal" },
    { kind: "task", name: "rerank" },
    { kind: "profile", name: "legal" },
  ];
  const why = missing(needs, served, null);
  assert.equal(why.length, 2);
  assert.match(why[0], /legal/);
  assert.match(why[1], /rerank/);
});

test("a kind this page does not know is said, not passed", () => {
  assert.equal(unmet({ kind: "gpu", name: "any" }, served, null), 'This lesson has an unrecognized requirement "gpu any".');
});

test("why there is no answer: a workbench that asks for its token is not a server that is down", () => {
  assert.match(down(new ConnectError("a bearer token is required", Code.Unauthenticated)), /^This workbench requires a bearer token\. Enter it in the Bearer token box/);
  const gone = down(new ConnectError("connection refused", Code.Unavailable));
  assert.match(gone, /^The workbench couldn't check which models and features are available\. The server is not reachable/);
  // The reason stands for every need.
  assert.deepEqual(missing([{ kind: "task", name: "embed" }, { kind: "profile", name: "default" }], null, null, gone), [gone]);
});

test("a server that is still loading is said to be, with whether the page asks again", () => {
  assert.equal(loading(true), "The server is still loading its models. The Run button will be available when the required models are ready.");
  assert.equal(loading(false), "The server is still loading its models. Refresh this page once the models have loaded.");
});

test("a task with a hyphen is the server's task with an underscore", () => {
  const qa = create(CapabilitiesResponseSchema, { bundles: [{ name: "roberta-squad", task: "TASK_EXTRACTIVE_QA" }] });
  assert.equal(unmet({ kind: "task", name: "extractive-qa" }, qa, null), "");
  assert.equal(unmet({ kind: "task", name: "extractive_qa" }, qa, null), "");
});

test("a write named by its method alone is the method the server answers, forwarded by that path", () => {
  const two = create(CapabilitiesResponseSchema, { methods: ["/a.S1/Train"] });
  const write = { kind: "write", name: "Train" };
  assert.match(unmet(write, two, ["/b.S2/Train"]), /does not forward Train.*--workbench-allow a\.S1\/Train/);
  assert.equal(unmet(write, two, ["/a.S1/Train"]), "");
});
