// The page's registry and manual/blocks.md name the same live blocks:
// a block a lesson may write has code behind it, and code nobody may
// write is not shipped. The Rust side (`turbo-manual check`) holds the
// lessons to the same table.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { path } from "../src/learn/contract.js";
import { FIGURES, RUNS, names } from "../src/learn/registry.js";

// build-web.sh runs the tests from the repository root.
const TABLE = new TextDecoder().decode(readFileSync("manual/blocks.md"));

/** The table's rows as [block, settings]: `run embed` and the keys it reads, `+` dropped. */
function rows(): [string, string[]][] {
  const out: [string, string[]][] = [];
  for (const line of TABLE.split("\n")) {
    const cells = line.split("|").map((c) => c.trim());
    const block = /^`((?:run|figure) [a-z0-9-]+)`$/.exec(cells[1] ?? "");
    if (block) out.push([block[1], [...(cells[2] ?? "").matchAll(/`([a-z0-9_-]+)\+?`/g)].map((m) => m[1])]);
  }
  return out;
}

test("the table has rows, and the reader of it finds them", () => {
  assert.ok(rows().length > 0, "manual/blocks.md lists no block");
  assert.deepEqual(rows().find(([b]) => b === "run embed"), ["run embed", ["model", "text"]]);
});

test("every block of the table has code, and every block with code is in the table", () => {
  assert.deepEqual(names(), rows().map(([b]) => b).sort());
});

test("a name is a run or a figure, never both", () => {
  for (const name of Object.keys(RUNS)) assert.ok(!(name in FIGURES), `${name} is a run block and a figure`);
});

test("a run block calls a method of a generated service", () => {
  for (const [name, recipe] of Object.entries(RUNS)) {
    assert.match(path(recipe.method), /^\/[a-z0-9_.]+\.[A-Za-z]+\/[A-Z][A-Za-z]+$/, name);
    // A block that calls a stream reads it to its end and draws its final message (learn/analysis.ts).
    assert.ok(["unary", "server_streaming"].includes(recipe.method.methodKind), `${name}: the bridge forwards unary and server-streaming calls`);
  }
});

test("run values is registered, calls AnalyzeDocumentProgressive and lets the reader change its text", () => {
  const recipe = RUNS.values;
  assert.ok(recipe, "run values has no recipe");
  assert.equal(path(recipe.method), "/turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive");
  assert.deepEqual(rows().find(([b]) => b === "run values"), ["run values", ["text"]]);
});

test("run filters is registered, calls the unary AnalyzeQuery and reads a query and today", () => {
  const recipe = RUNS.filters;
  assert.ok(recipe, "run filters has no recipe");
  assert.equal(path(recipe.method), "/turbo.result.v1.AnalysisService/AnalyzeQuery");
  assert.equal(recipe.method.methodKind, "unary");
  assert.deepEqual(rows().find(([b]) => b === "run filters"), ["run filters", ["query", "today"]]);
});

test("run roundtrip is registered, calls the unary RoundTripDocumentGraph and reads a graph and a change", () => {
  const recipe = RUNS.roundtrip;
  assert.ok(recipe, "run roundtrip has no recipe");
  assert.equal(path(recipe.method), "/turbo.result.v1.AnalysisService/RoundTripDocumentGraph");
  assert.equal(recipe.method.methodKind, "unary");
  assert.ok(recipe.watch, "run roundtrip draws a refusal, so it watches its call");
  assert.deepEqual(rows().find(([b]) => b === "run roundtrip"), ["run roundtrip", ["graph", "change"]]);
});

test("run export is registered, calls the unary FormatDocument and reads a graph and a format", () => {
  const recipe = RUNS.export;
  assert.ok(recipe, "run export has no recipe");
  assert.equal(path(recipe.method), "/turbo.result.v1.AnalysisService/FormatDocument");
  assert.equal(recipe.method.methodKind, "unary");
  assert.ok(recipe.ready, "run export lists the server's formats before it is brought up");
  assert.deepEqual(rows().find(([b]) => b === "run export"), ["run export", ["graph", "format"]]);
});

test("run graph is registered, calls AnalyzeDocumentProgressive and reads a model, a budget, a name to save under and the text", () => {
  const recipe = RUNS.graph;
  assert.ok(recipe, "run graph has no recipe");
  assert.equal(path(recipe.method), "/turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive");
  assert.equal(recipe.method.methodKind, "server_streaming");
  assert.deepEqual(rows().find(([b]) => b === "run graph"), ["run graph", ["model", "max-tokens", "save", "text"]]);
});

test("run models is registered, calls the unary ListModelCatalog and reads a sample, a question and its models", () => {
  const recipe = RUNS.models;
  assert.ok(recipe, "run models has no recipe");
  assert.equal(path(recipe.method), "/turbo.training.v1.TurboCatalogService/ListModelCatalog");
  assert.equal(recipe.method.methodKind, "unary");
  assert.deepEqual(rows().find(([b]) => b === "run models"), ["run models", ["text", "question", "model"]]);
});

test("run money is registered, calls AnalyzeDocumentProgressive and reads a text, a step, a currency, a country and a date", () => {
  const recipe = RUNS.money;
  assert.ok(recipe, "run money has no recipe");
  assert.equal(path(recipe.method), "/turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive");
  assert.equal(recipe.method.methodKind, "server_streaming");
  assert.deepEqual(rows().find(([b]) => b === "run money"), ["run money", ["convert-from", "sample", "step", "target-currency", "home-country", "publication-date", "text"]]);
});
