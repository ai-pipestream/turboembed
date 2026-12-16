// A lesson's needs against what the server says it serves.

import { test } from "node:test";
import assert from "node:assert/strict";
import { create } from "@bufbuild/protobuf";
import { CapabilitiesResponseSchema } from "../src/gen/turbo_analysis_pb.js";
import { Code, ConnectError } from "@connectrpc/connect";
import { down, missing, unmet } from "../src/learn/needs.js";

const served = create(CapabilitiesResponseSchema, {
  bundles: [
    { name: "potion-base-8M", task: "TASK_EMBED" },
    { name: "en-ewt", task: "TASK_EMBED", headSteps: ["turbo-tagger:dependencies"] },
  ],
  profiles: [{ name: "default", steps: ["turbo:chunker", "turbo:sentences"] }],
  methods: ["/turbo.result.v1.AnalysisService/Capabilities", "/turbo.vocabulary.v1.VocabularyService/TrainVoronoiCentroids"],
});

test("a task is met by a loaded model that serves it", () => {
  assert.equal(unmet({ kind: "task", name: "embed" }, served, null), "");
  assert.match(unmet({ kind: "task", name: "rerank" }, served, null), /^No model with the rerank task is loaded\. .*Models tab/);
});

test("a profile is met by its name alone", () => {
  assert.equal(unmet({ kind: "profile", name: "default" }, served, null), "");
  assert.match(unmet({ kind: "profile", name: "legal" }, served, null), /no profile named legal/);
});

test("a step is met by a profile that runs it or by a loaded model's head", () => {
  assert.equal(unmet({ kind: "step", name: "turbo:chunker" }, served, null), "");
  assert.equal(unmet({ kind: "step", name: "turbo-tagger:dependencies" }, served, null), "");
  assert.match(unmet({ kind: "step", name: "turbo:rerank" }, served, null), /provides the step turbo:rerank/);
});

test("a write needs the server to answer the method and the bridge to forward it", () => {
  const write = { kind: "write", name: "turbo.vocabulary.v1.VocabularyService/TrainVoronoiCentroids" };
  const forwarded = [`/${write.name}`];
  assert.equal(unmet(write, served, forwarded), "");
  assert.match(unmet(write, served, []), /does not forward turbo\.vocabulary\.v1\.VocabularyService\/TrainVoronoiCentroids.*--workbench-allow/);
  // A bridge that did not say is not a refusal: the call itself answers.
  assert.equal(unmet(write, served, null), "");
  const absent = { kind: "write", name: "turbo.training.v1.TrainingService/StartTraining" };
  assert.match(unmet(absent, served, [`/${absent.name}`]), /does not answer turbo\.training\.v1\.TrainingService\/StartTraining/);
});

test("a write is named by its method alone, as the lessons write it, or by its whole path", () => {
  const short = { kind: "write", name: "TrainVoronoiCentroids" };
  const path = "/turbo.vocabulary.v1.VocabularyService/TrainVoronoiCentroids";
  assert.equal(unmet(short, served, [path]), "");
  // The hint names the whole path the flag takes.
  assert.match(unmet(short, served, []), /does not forward TrainVoronoiCentroids.*--workbench-allow turbo\.vocabulary\.v1\.VocabularyService\/TrainVoronoiCentroids \(/);
  assert.match(unmet({ kind: "write", name: "StartTraining" }, served, [path]), /does not answer StartTraining/);
  // A method is its whole name: Centroids is not TrainVoronoiCentroids.
  assert.match(unmet({ kind: "write", name: "Centroids" }, served, [path]), /does not answer Centroids/);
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
  assert.equal(unmet({ kind: "gpu", name: "any" }, served, null), 'This page does not know the need "gpu any".');
});

test("why there is no answer: a workbench that asks for its token is not a server that is down", () => {
  assert.match(down(new ConnectError("a bearer token is required", Code.Unauthenticated)), /^This workbench asks for its token\. Enter it in the Bearer token box/);
  const gone = down(new ConnectError("connection refused", Code.Unavailable));
  assert.match(gone, /^This lesson's calls cannot run: the page could not ask the server what it serves\. The server is not reachable/);
  // The reason stands for every need.
  assert.deepEqual(missing([{ kind: "task", name: "embed" }, { kind: "profile", name: "default" }], null, null, gone), [gone]);
});
