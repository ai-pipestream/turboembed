// The parts of the `run centroids`, `run kmeans`, `run cosine` and
// `run nearest` blocks that need no page: the temperature slider's
// scale, the mean cosine an average's length tells, a whole-number
// setting, the comparison of seeds, and the requests `run cosine` and
// `run nearest` send and the blocks they refuse.

import { test } from "node:test";
import assert from "node:assert/strict";
import type { Context, Settings } from "../src/learn/contract.js";
import { DIAL_STEP, THRESHOLD, TEMPERATURE, between, dial, temperatureAt } from "../src/learn/runs/centroids.js";
import { compare, whole } from "../src/learn/runs/kmeans.js";
import { answered as cosineNote, cosine, paired, topsCaption } from "../src/learn/runs/cosine.js";
import { answered as nearestNote, nearest, sentences } from "../src/learn/runs/nearest.js";
import { HIGH, LOW, cuts, failedSays, highest } from "../src/learn/runs/cuts.js";
import { countLine, cutsLine, solveRun } from "../src/learn/runs/solve.js";
import { cutOff, cutPicks, cutRequest } from "../src/learn/cutdoc.js";
import { budgetOf, solve, unitsOf } from "../src/viz/cuts.js";
import type { ModelInferRequest } from "../src/gen/open_inference_grpc_pb.js";
import { lengthFrom } from "../src/viz/circle.js";
import { kmeans } from "../src/viz/kmeans.js";

const near = (got: number, want: number, eps: number, what = "") => assert.ok(Math.abs(got - want) <= eps, `${what} ${got} is not ${want} within ${eps}`);

/** A small seeded generator, so every run draws the same numbers. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** The temperature slider runs over these places. */
const PLACES = Array.from({ length: 101 }, (_, i) => i);

test("the temperature slider runs from 0.01 to 1", () => {
  assert.equal(temperatureAt(0), 0.01);
  assert.equal(temperatureAt(100), 1);
  assert.equal(dial(0.01), 0);
  assert.equal(dial(1), 100);
  assert.equal(temperatureAt(50), 0.1);
  assert.equal(dial(0.1), 50);
  // The block opens with a temperature and a threshold the sliders can show.
  assert.equal(temperatureAt(dial(TEMPERATURE)), TEMPERATURE);
  assert.ok(THRESHOLD >= 0 && THRESHOLD <= 0.6);
});

test("the slider moves evenly by ratio, and a temperature it shows dials back to itself", () => {
  for (const place of PLACES.slice(1)) assert.ok(temperatureAt(place) >= temperatureAt(place - 1), `place ${place}`);
  // Every temperature the slider shows, dialled and read again, is the same temperature.
  for (const place of PLACES) {
    const t = temperatureAt(place);
    assert.equal(temperatureAt(dial(t)), t, `place ${place}, temperature ${t}`);
  }
  // A place read as a temperature and dialled again lands on that place or
  // its neighbour: the temperature is shown to two figures, which near the
  // bottom of each decade cannot tell two places apart.
  for (const place of PLACES) assert.ok(Math.abs(dial(temperatureAt(place)) - place) <= 1, `place ${place}`);
  // Each place a decade apart is ten times the temperature.
  near(temperatureAt(100) / temperatureAt(50), 10, 1e-12);
});

test("no two stops of the slider show the same temperature", () => {
  const stops = PLACES.filter((place) => place % DIAL_STEP === 0);
  const shown = stops.map(temperatureAt);
  assert.equal(new Set(shown).size, stops.length);
  // A stop read as a temperature dials back to that stop, and the opening temperature is a stop.
  for (const place of stops) assert.ok(Math.abs(dial(temperatureAt(place)) - place) <= 1, `place ${place}`);
  assert.equal(dial(TEMPERATURE) % DIAL_STEP, 0);
  assert.equal(stops[0], 0);
  assert.equal(stops[stops.length - 1], 100);
});

test("between undoes lengthFrom, and gives the lesson's number", () => {
  for (const n of [2, 3, 4, 10]) {
    for (const pair of [-1 / (n - 1), -0.05, 0, 0.2727, 0.5, 0.9, 1]) near(between(n, lengthFrom(n, pair)), pair, 1e-12, `n ${n}, pair ${pair}`);
  }
  near(between(4, 0.6742), 0.2727, 1e-4);
  // An average of length 1 means every pair agrees.
  near(between(5, 1), 1, 1e-12);
});

const settings = (values: Record<string, string>): Settings => ({
  one: (key) => values[key],
  all: (key) => (key in values ? [values[key]] : []),
});

test("whole reads a whole number, or gives the default when the block does not say", () => {
  assert.equal(whole(settings({}), "k", 3, 1), 3);
  assert.equal(whole(settings({ k: "5" }), "k", 3, 1), 5);
  assert.equal(whole(settings({ k: " 7 " }), "k", 3, 1), 7);
  assert.equal(whole(settings({ seed: "0" }), "seed", 1, 0), 0);
  assert.equal(whole(settings({ seed: "9007199254740991" }), "seed", 1, 0), Number.MAX_SAFE_INTEGER);
});

test("whole refuses what is not a whole number of at least the least, naming the key", () => {
  for (const bad of ["", " ", "-1", "2.5", "1e3", "0x10", "three", "+4", "9007199254740993"]) {
    assert.throws(() => whole(settings({ k: bad }), "k", 3, 1), (e: unknown) => e instanceof Error && e.message.startsWith("k must be a whole number of at least 1") && e.message.includes(`"${bad}"`));
  }
  assert.throws(() => whole(settings({ k: "0" }), "k", 3, 1), /k must be a whole number of at least 1, not "0"/);
  assert.throws(() => whole(settings({ restarts: "1" }), "restarts", 50, 2), /restarts must be a whole number of at least 2/);
});

test("compare runs seeds 1 to restarts, and the best is the largest mean cosine, reached by the seeds within 1e-9 of it", () => {
  const rand = mulberry32(8);
  const rows = Array.from({ length: 15 }, (_, i) => Array.from({ length: 6 }, (_, d) => (Math.floor(d / 2) === i % 3 ? 1 : 0) + rand() - 0.5));
  for (const [k, restarts] of [[1, 3], [2, 12], [3, 20], [5, 9]]) {
    const { outcomes, best, reach } = compare(rows, k, restarts);
    assert.deepEqual(outcomes.map((o) => o.seed), Array.from({ length: restarts }, (_, i) => i + 1));
    outcomes.forEach((o) => {
      const run = kmeans(rows, k, o.seed);
      assert.equal(o.meanCosine, run.meanCosine);
      assert.deepEqual(o.counts, run.counts);
      assert.equal(o.iterations, run.passes.length);
    });
    assert.equal(best, Math.max(...outcomes.map((o) => o.meanCosine)));
    assert.deepEqual(reach, outcomes.filter((o) => best - o.meanCosine < 1e-9).map((o) => o.seed));
    assert.ok(reach.length >= 1);
    assert.ok(reach.includes(outcomes.reduce((a, b) => (b.meanCosine > a.meanCosine ? b : a)).seed));
  }
  // With one cluster every seed reaches the same end.
  assert.deepEqual(compare(rows, 1, 4).reach, [1, 2, 3, 4]);
});

/** A context for a recipe that reads only what the server serves. */
const servedCtx = (names: string[]) => ({ served: { bundles: names.map((name) => ({ name, task: "TASK_EMBED" })) } }) as unknown as Context;
const lines = (values: Record<string, string[]>): Settings => ({ one: (key) => values[key]?.[0], all: (key) => values[key] ?? [] });

test("run cosine sends its two lines to ModelInfer on the model it names, else the first served", () => {
  const two = ["A tall, well-dressed gentleman.", "Mr. Fogg is a tall gentleman."];
  const named = cosine.request(lines({ model: ["potion-multilingual-128M"], text: two }), servedCtx(["potion-base-8M", "potion-multilingual-128M"])) as ModelInferRequest;
  assert.equal(named.modelName, "potion-multilingual-128M");
  assert.equal(named.inputs.length, 1);
  assert.equal(named.inputs[0].name, "texts");
  assert.equal(named.inputs[0].datatype, "BYTES");
  assert.deepEqual(named.inputs[0].shape, [2n]);
  assert.deepEqual((named.inputs[0].contents?.bytesContents ?? []).map((b) => new TextDecoder().decode(b)), two);
  const first = cosine.request(lines({ text: two }), servedCtx(["potion-base-8M", "potion-multilingual-128M"])) as ModelInferRequest;
  assert.equal(first.modelName, "potion-base-8M");
  assert.equal(cosine.method.name, "ModelInfer");
  // The reader may choose the model only when the block names none.
  assert.deepEqual(cosine.picks(lines({ text: two }), servedCtx(["potion-base-8M"])).map((p) => p.kind + " " + p.key), ["choice model", "lines text"]);
  assert.deepEqual(cosine.picks(lines({ model: ["potion-base-8M"], text: two }), servedCtx(["potion-base-8M"])).map((p) => p.label), ["Two sentences, one per line"]);
  assert.deepEqual(cosine.tab?.(lines({ text: two }), servedCtx([])), { tab: "embed", label: "Embed", fields: { "embed-texts": two.join("\n") } });
});

test("run cosine says why it cannot run: a model not served, or none at all", () => {
  assert.equal(cosine.off(lines({}), servedCtx(["potion-base-8M"])), "");
  assert.equal(cosine.off(lines({ model: ["nope"] }), servedCtx(["potion-base-8M"])), "The server does not serve the embedding model nope. Load it in the workbench's Models tab.");
  assert.equal(cosine.off(lines({}), servedCtx([])), "No embedding model is loaded. Install and load one in the workbench's Models tab.");
  // A server that did not answer Capabilities is not refused here: the call will say.
  assert.equal(cosine.off(lines({}), { served: null } as unknown as Context), "");
});

test("run cosine draws exactly two vectors of one width, and refuses anything else in a plain sentence", () => {
  const why = /This example compares two sentences\. Put exactly two lines in the box\.$/;
  paired([[1, 0], [0, 1]]);
  for (const bad of [[], [[1, 0]], [[1, 0], [0, 1], [1, 1]], [[1, 0], [0, 1, 0]], [[], []]]) assert.throws(() => paired(bad), why);
  // One line or three is refused when the request is made, so nothing is sent.
  const served = servedCtx(["potion-base-8M"]);
  for (const text of [["one"], ["one", "two", "three"], []]) assert.throws(() => cosine.request(lines({ text }), served), why);
  assert.deepEqual((cosine.request(lines({ text: ["one", "two"] }), served) as ModelInferRequest).inputs[0].shape, [2n]);
});


test("run nearest sends the query first and then every text to ModelInfer, in one call", () => {
  const query = "A tall, well-dressed gentleman with fine manners and a calm face.";
  const texts = ["Mr. Fogg is a tall, handsome gentleman.", "Passepartout is a cheerful French servant.", "The Mongolia is an iron steamer."];
  const served = servedCtx(["potion-base-8M", "potion-multilingual-128M"]);
  const named = nearest.request(lines({ model: ["potion-multilingual-128M"], query: [query], text: texts }), served) as ModelInferRequest;
  assert.equal(named.modelName, "potion-multilingual-128M");
  assert.equal(named.inputs.length, 1);
  assert.equal(named.inputs[0].name, "texts");
  assert.equal(named.inputs[0].datatype, "BYTES");
  assert.deepEqual(named.inputs[0].shape, [4n]);
  assert.deepEqual((named.inputs[0].contents?.bytesContents ?? []).map((b) => new TextDecoder().decode(b)), [query, ...texts]);
  assert.equal((nearest.request(lines({ query: [query], text: texts }), served) as ModelInferRequest).modelName, "potion-base-8M");
  assert.equal(nearest.method.name, "ModelInfer");
  // A query box of more than one line is refused before anything is sent, as the program refuses a second --query; a blank line is not a line.
  assert.throws(() => nearest.request(lines({ query: [query, "A second line."], text: texts }), served), /^Error: Write the description on one line\.$/);
  assert.throws(() => sentences(lines({ query: ["One.", "", "Two."], text: texts })), /^Error: Write the description on one line\.$/);
  assert.deepEqual((nearest.request(lines({ query: [query, "", "  "], text: texts }), served) as ModelInferRequest).inputs[0].shape, [4n]);
  assert.deepEqual(sentences(lines({ query: [`  ${query} `], text: [" a ", "", "b"] })), { query, texts: ["a", "b"] });
  // The reader may choose the model only when the block names none.
  assert.deepEqual(nearest.picks(lines({ query: [query], text: texts }), servedCtx(["potion-base-8M"])).map((p) => `${p.kind} ${p.key} ${p.label}`), [
    "choice model Model",
    "lines query The sentence to match",
    "lines text Sentences to rank, one per line",
  ]);
  assert.deepEqual(nearest.picks(lines({ model: ["potion-base-8M"], query: [query], text: texts }), served).map((p) => p.key), ["query", "text"]);
  assert.deepEqual(nearest.tab?.(lines({ query: [query], text: texts }), served), { tab: "embed", label: "Embed", fields: { "embed-texts": [query, ...texts].join("\n") } });
});

test("run nearest refuses, in a plain sentence, a block with no query or no text", () => {
  const served = servedCtx(["potion-base-8M"]);
  for (const query of [[], [""], ["   "]]) {
    assert.throws(() => nearest.request(lines({ query, text: ["A sentence."] }), served), /^Error: there is no sentence to match: write one in the first box$/);
  }
  for (const text of [[], [""], [" ", ""]]) {
    assert.throws(() => nearest.request(lines({ query: ["A query."], text }), served), /^Error: there are no sentences to rank: write one or more in the second box, one per line$/);
  }
});

test("run nearest says why it cannot run: a model not served, or none at all", () => {
  assert.equal(nearest.off(lines({}), servedCtx(["potion-base-8M"])), "");
  assert.equal(nearest.off(lines({ model: ["nope"] }), servedCtx(["potion-base-8M"])), "The server does not serve the embedding model nope. Load it in the workbench's Models tab.");
  assert.equal(nearest.off(lines({}), servedCtx([])), "No embedding model is loaded. Install and load one in the workbench's Models tab.");
  assert.equal(nearest.off(lines({}), { served: null } as unknown as Context), "");
});

test("run solve is wired to the chunking blocks' shared request, refusal and picks", () => {
  const text = ["One sentence. Two sentences.", "A second paragraph."];
  const settings = lines({ text, "max-tokens": ["64"] });
  const ctx = servedCtx(["potion-base-8M"]);
  assert.equal(solveRun.method.name, "AnalyzeDocumentProgressive");
  assert.equal(solveRun.off, cutOff);
  assert.equal(solveRun.picks, cutPicks);
  const sent = solveRun.request(settings, ctx) as ReturnType<typeof cutRequest>;
  const shared = cutRequest(settings, ctx);
  assert.equal(sent.text, shared.text);
  assert.equal(sent.profile, shared.profile);
  assert.equal(sent.model, shared.model);
  assert.equal(sent.chunkBudget?.maxTokens, 64);
  assert.ok(sent.typedResult);
  assert.throws(() => solveRun.request(lines({}), ctx), /there is no text to split/);
});

test("run solve's lines under its table name the splits, the candidate chunks and the ways to split", () => {
  const tokens = [15, 13, 16, 16, 7, 12, 14, 17, 7, 15, 13, 10, 8, 13, 14, 12, 11];
  const u = unitsOf(tokens, tokens.map((_, i) => (i === 3 || i === 7 || i === 11 ? 400 : 1000)));
  const at = (max: number) => solve(u, budgetOf(max));
  assert.equal(cutsLine(at(64)), "Split after sentences 4, 8 and 12: total cost 3106.");
  assert.equal(countLine(at(64), 47146n), "70 candidate chunks compared. 47,146 ways to split the text within the budget.");
  assert.equal(cutsLine(at(140)), "Split after sentence 8: total cost 948.");
  assert.equal(cutsLine(at(8192)), "One chunk for the whole text: total cost 898.");
  assert.equal(countLine(at(8192), 2n ** 44n), "153 candidate chunks compared. More than a million million ways to split the text within the budget.");
});

test("run cuts sends its paragraphs, joined by a blank line, with its budget and the typed result asked", () => {
  const text = ["One sentence. Two sentences.", "A second paragraph."];
  const ctx = servedCtx(["potion-base-8M", "potion-multilingual-128M"]);
  assert.equal(cuts.method.name, "AnalyzeDocumentProgressive");
  assert.equal(cuts.off, cutOff);
  assert.equal(cuts.picks, cutPicks);
  assert.equal(cuts.tab, undefined);
  const sent = cuts.request(lines({ text, "max-tokens": ["59"] }), ctx) as ReturnType<typeof cutRequest>;
  assert.equal(sent.profile, "default-v1");
  assert.equal(sent.text, "One sentence. Two sentences.\n\nA second paragraph.");
  assert.equal(sent.chunkBudget?.maxTokens, 59);
  assert.ok(sent.typedResult);
  assert.equal(sent.model, "potion-base-8M");
  assert.equal((cuts.request(lines({ text, model: ["potion-multilingual-128M"] }), ctx) as ReturnType<typeof cutRequest>).model, "potion-multilingual-128M");
  // With no budget the block splits to 64 tokens.
  assert.equal((cuts.request(lines({ text }), ctx) as ReturnType<typeof cutRequest>).chunkBudget?.maxTokens, 64);
});

test("run cuts refuses an empty box and a budget that is not a whole number, before any call", () => {
  const ctx = servedCtx(["potion-base-8M"]);
  assert.throws(() => cuts.request(lines({}), ctx), /there is no text to split: write one or more paragraphs in the box, one on each line/);
  for (const bad of ["0", "-3", "6.5", "many"]) assert.throws(() => cuts.request(lines({ text: ["A sentence."], "max-tokens": [bad] }), ctx), /must be a whole number of at least 1/);
  assert.equal(cuts.off(lines({ model: ["nope"] }), ctx), "The server does not serve the embedding model nope. Load it in the workbench's Models tab.");
  assert.equal(cuts.off(lines({}), servedCtx([])), "No embedding model is loaded. Install and load one in the workbench's Models tab.");
  assert.equal(cuts.off(lines({}), ctx), "");
});

test("run cuts' budget slider stops at the model's window, and a failed ask says why in plain words", () => {
  const served = (limit: number) => ({ bundles: [{ name: "m", task: "TASK_EMBED", contextLimit: limit }] }) as unknown as Context["served"];
  assert.equal(highest(served(0), "m"), HIGH);
  assert.equal(highest(served(128), "m"), 128);
  assert.equal(highest(served(8192), "m"), HIGH);
  assert.equal(highest(served(4), "m"), LOW);
  assert.equal(highest(null, "m"), HIGH);
  assert.equal(failedSays(new Error("no route")), "The call failed: no route");
});

// `run views`: the request its settings make, and the settings it refuses before any call.
import { CLEAN as VIEWS_CLEAN, FOLD as VIEWS_FOLD, WORDS as VIEWS_WORDS, foldPick as viewsFoldPick, normalizersOf as viewsNormalizersOf, textOf as viewsTextOf, unescaped as viewsUnescaped } from "../src/learn/viewdoc.js";
import { andMore as viewsAndMore, CHANGE_ROWS as VIEWS_CHANGE_ROWS, IDLE as VIEWS_IDLE, ORDER as VIEWS_ORDER, WORD_ROWS as VIEWS_WORD_ROWS, views as viewsRun, wordsCaption as viewsWordsCaption, wordOrder as viewsWordOrder } from "../src/learn/runs/views.js";
import { OffsetMode as ViewsOffsetMode } from "../src/gen/turbo_typed_annotations_pb.js";

const viewSettings = (values: Record<string, string[]>): Settings => ({ one: (key) => values[key]?.[0], all: (key) => values[key] ?? [] });

test("run views sends the normalization steps, then the words, and asks for the answer on the last view in bytes", () => {
  const ctx = {} as Context;
  const plain = viewsRun.request(viewSettings({ text: ["Passe\\u{AD}par\\u{AD}tout", "Fogg"] }), ctx) as unknown as { text: string; steps: string[]; typedResult?: { view: number; offsets: number } };
  assert.equal(plain.text, "Passe\u00adpar\u00adtout\nFogg");
  assert.deepEqual(plain.steps, [VIEWS_CLEAN, VIEWS_WORDS]);
  assert.equal(plain.typedResult?.view, 1);
  assert.equal(plain.typedResult?.offsets, ViewsOffsetMode.UTF8);
  const folded = viewsRun.request(viewSettings({ text: ["Fogg"], fold: ["yes"] }), ctx) as unknown as { steps: string[]; typedResult?: { view: number } };
  assert.deepEqual(folded.steps, [VIEWS_CLEAN, VIEWS_FOLD, VIEWS_WORDS]);
  assert.equal(folded.typedResult?.view, 2);
  const named = viewsRun.request(viewSettings({ text: ["Fogg"], step: ["turbo:normalize:nfc", "turbo:normalize:invisible"], fold: ["no"] }), ctx) as unknown as { steps: string[]; typedResult?: { view: number } };
  assert.deepEqual(named.steps, ["turbo:normalize:nfc", "turbo:normalize:invisible", VIEWS_WORDS]);
  assert.equal(named.typedResult?.view, 2);
  // Case folding asked twice runs once.
  assert.deepEqual(viewsNormalizersOf(viewSettings({ step: [VIEWS_FOLD], fold: ["yes"] })), [VIEWS_FOLD]);
  assert.equal(viewsRun.off(viewSettings({}), ctx), "");
});

test("run views refuses an empty box and a fold that is not yes or no, in plain words", () => {
  assert.throws(() => viewsTextOf(viewSettings({})), /there is no text: write a line or more in the box/);
  assert.throws(() => viewsNormalizersOf(viewSettings({ fold: ["maybe"] })), /fold is maybe, and it must be yes or no/);
  // An escape that is no character stays as it was written.
  assert.equal(viewsUnescaped("a\\u{D800}b\\u{110000}"), "a\\u{D800}b\\u{110000}");
  // The lesson's own fold setting is the choice the page starts on.
  const pick = viewsFoldPick(viewSettings({ fold: ["yes"] }));
  assert.equal(pick.kind === "choice" && pick.options[0].value, "yes");
});

test("run views lists the words written differently first, and says how many there are", () => {
  const word = (text: string, sent: string) => ({ text, sent, lower: { start: 0, end: 0 }, upper: { start: 0, end: 0 } });
  const doc = { words: [word("a", "a"), word("fi", "\ufb01"), word("b", "b"), word("c", "c\u00ad")] } as unknown as Parameters<typeof viewsWordOrder>[0];
  assert.deepEqual(viewsWordOrder(doc), [1, 3, 0, 2]);
  assert.equal(viewsWordsCaption(doc), "4 words. 2 are written differently in the text you sent.");
});

test("run views stands its narration first, the clock under the panels, and the reading line right above the card", () => {
  assert.deepEqual([...VIEWS_ORDER], ["vt-says-box", "vt-pair", "turbo-clock", "vt-legend", "vt-reads-box", "vt-card"]);
  // The narration, the panels and the clock come before anything that waits for the reader.
  assert.ok(VIEWS_ORDER.indexOf("turbo-clock") < VIEWS_ORDER.indexOf("vt-legend"));
  assert.equal(VIEWS_ORDER.indexOf("vt-reads-box") + 1, VIEWS_ORDER.indexOf("vt-card"));
  assert.equal(VIEWS_IDLE, "Point at a word in either text to see where it is in the other.");
});

test("run views cuts both tables at 60 rows and says how many it leaves out", () => {
  assert.equal(VIEWS_CHANGE_ROWS, 60);
  assert.equal(VIEWS_WORD_ROWS, 60);
  assert.equal(viewsAndMore(960, VIEWS_CHANGE_ROWS, "more change", "more changes"), "and 900 more changes");
  assert.equal(viewsAndMore(61, VIEWS_CHANGE_ROWS, "more change", "more changes"), "and 1 more change");
  assert.equal(viewsAndMore(60, VIEWS_CHANGE_ROWS, "more change", "more changes"), null);
  assert.equal(viewsAndMore(4000, VIEWS_WORD_ROWS, "more word", "more words"), "and 3940 more words");
});

// `run offsets`: the request for each unit, the reader's choice with the lesson's unit first, and the refusal of a unit it does not know.
import { noteOf as offsetsNoteOf, offsets as offsetsRun, unitOf as offsetsUnitOf, unitOfMode as offsetsUnitOfMode } from "../src/learn/runs/offsets.js";
import { OffsetMode as OffsetsMode } from "../src/gen/turbo_typed_annotations_pb.js";
import type { AnalyzePipelineRequest as OffsetsRequest } from "../src/gen/turbo_analysis_pb.js";
import { counts as offsetsCounts } from "../src/viz/units.js";

test("run offsets asks for the words of its text, on the text as sent, in the unit it names", () => {
  const text = "Fogg paid £2,000 for Kiouni 🐘. フォッグ氏は象を買った。";
  const ctx = {} as Context;
  const asked: [string | undefined, OffsetsMode][] = [[undefined, OffsetsMode.UTF16], ["utf16", OffsetsMode.UTF16], ["utf8", OffsetsMode.UTF8], ["code-point", OffsetsMode.CODE_POINT]];
  for (const [unit, mode] of asked) {
    const r = offsetsRun.request(lines(unit ? { text: [text], offsets: [unit] } : { text: [text] }), ctx) as OffsetsRequest;
    assert.equal(r.docId, "lesson");
    assert.equal(r.text, text);
    assert.deepEqual(r.steps, ["turbo-tokenize:uax29-untyped"]);
    assert.equal(r.typedResult?.view, 0);
    assert.equal(r.typedResult?.offsets, mode);
  }
  assert.equal(offsetsRun.method.name, "AnalyzeDocumentProgressive");
  assert.equal(offsetsRun.off(lines({ text: [text] }), ctx), "");
  // Two lines are one text, joined by a line break, and an escape stands for its character.
  assert.equal((offsetsRun.request(lines({ text: ["a\\u{AD}b", "c"] }), ctx) as OffsetsRequest).text, "a\u00adb\nc");
  // The choice starts on the lesson's own unit.
  const pick = (unit?: string) => offsetsRun.picks(lines(unit ? { text: [text], offsets: [unit] } : { text: [text] }), ctx).map((p) => (p.kind === "choice" ? `${p.key}: ${p.options.map((o) => `${o.value}=${o.label}`).join(" ")}` : p.key));
  assert.deepEqual(pick(), ["text", "offsets: utf16=UTF-16 units utf8=UTF-8 bytes code-point=code points"]);
  assert.deepEqual(pick("code-point"), ["text", "offsets: code-point=code points utf16=UTF-16 units utf8=UTF-8 bytes"]);
  assert.equal(offsetsUnitOfMode(OffsetsMode.CODE_POINT), "codePoint");
  // The line above the figure, with the text's lengths from its own counts.
  const c = offsetsCounts(text);
  assert.equal(offsetsNoteOf(c, "utf16", 14), "The server answered in UTF-16 units: 14 words in 44 UTF-16 units of text (71 bytes, 43 code points).");
  assert.equal(offsetsNoteOf(c, "utf8", 14), "The server answered in UTF-8 bytes: 14 words in 71 UTF-8 bytes of text (44 UTF-16 units, 43 code points).");
  assert.equal(offsetsNoteOf(c, "codePoint", 1), "The server answered in code points: 1 word in 43 code points of text (71 bytes, 44 UTF-16 units).");
});

test("run offsets refuses, in plain words, a unit it does not know, before anything is sent", () => {
  assert.throws(() => offsetsRun.request(lines({ text: ["a"], offsets: ["utf32"] }), {} as Context), /^Error: offsets is utf32, and it must be utf16, utf8 or code-point$/);
  assert.throws(() => offsetsUnitOf(lines({ offsets: ["UTF16"] })), /must be utf16, utf8 or code-point/);
  assert.throws(() => offsetsRun.request(lines({ offsets: ["utf8"] }), {} as Context), /there is no text/);
});

import { create as tokensCreate } from "@bufbuild/protobuf";
import { modelName as tokensModelName, tokens as tokensRun } from "../src/learn/runs/tokens.js";
import { OffsetMode as TokensMode, TypedDocumentResultSchema as TokensTypedSchema } from "../src/gen/turbo_typed_annotations_pb.js";
import type { AnalyzePipelineRequest as TokensRequest } from "../src/gen/turbo_analysis_pb.js";

test("run tokens asks for the sentences, the words and the pieces of its text, for the model it names, else the first served, in UTF-8 bytes", () => {
  const ctx = servedCtx(["potion-base-8M", "potion-multilingual-128M"]);
  const text = ["Mr. Phileas Fogg lived at No. 7, Saville Row.", "His new servant"];
  const named = tokensRun.request(lines({ model: ["potion-multilingual-128M"], text }), ctx) as TokensRequest;
  assert.equal(named.docId, "lesson");
  assert.equal(named.text, text.join("\n"));
  assert.deepEqual(named.steps, ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", "turbo:subwords"]);
  assert.equal(named.model, "potion-multilingual-128M");
  assert.equal(named.typedResult?.view, 0);
  assert.equal(named.typedResult?.offsets, TokensMode.UTF8);
  assert.equal((tokensRun.request(lines({ text }), ctx) as TokensRequest).model, "potion-base-8M");
  assert.equal(tokensRun.method.name, "AnalyzeDocumentProgressive");
});

test("run tokens offers the served models, the block's own first, and says why it cannot run", () => {
  const ctx = servedCtx(["potion-base-8M", "potion-multilingual-128M"]);
  const choice = (values: Record<string, string[]>) => tokensRun.picks(lines(values), ctx).flatMap((p) => (p.kind === "choice" ? [p.options.map((o) => o.value)] : []));
  assert.deepEqual(choice({ model: ["potion-multilingual-128M"], text: ["a"] }), [["potion-multilingual-128M", "potion-base-8M"]]);
  assert.deepEqual(choice({ text: ["a"] }), [["potion-base-8M", "potion-multilingual-128M"]]);
  assert.equal(tokensRun.off(lines({ model: ["potion-base-8M"] }), ctx), "");
  assert.equal(tokensRun.off(lines({ model: ["nope"] }), ctx), "The server does not serve the embedding model nope. Load it in the workbench's Models tab.");
  assert.equal(tokensRun.off(lines({}), servedCtx([])), "No embedding model is loaded. Install and load one in the workbench's Models tab.");
  assert.equal(tokensRun.off(lines({ model: ["nope"] }), { served: null } as unknown as Context), "");
});

test("run tokens names the model from the answer's own record of the pieces, else from the request", () => {
  const typed = tokensCreate(TokensTypedSchema, {
    models: [
      { modelRef: "m0", annotator: "turbo-sentdetect:rules" },
      { modelRef: "m2", annotator: "turbo:subwords", bundle: { id: "minishlab/potion-base-8M" } },
    ],
    layers: [{ id: "turbo:subwords", modelRefs: ["m2"] }],
  });
  assert.equal(tokensModelName(typed, "asked"), "potion-base-8M");
  assert.equal(tokensModelName(tokensCreate(TokensTypedSchema, {}), "potion-multilingual-128M"), "potion-multilingual-128M");
});

test("the notes over the answers say which vectors came back as zeros, and never that a vector of zeros was scaled", () => {
  const one = [0.6, 0.8];
  const zero = [0, 0];
  const long = [3, 4];
  const parts = { query: "A gentleman.", texts: ["Mr. Fogg.", "\u200b", "The Mongolia."] };
  assert.equal(nearestNote("m", "", parts, [one, one, one, one]), "m answered: 4 vectors of 2 numbers each, each of length 1.");
  assert.equal(nearestNote("m", "CPU", parts, [one, long, one, one]), "m answered on CPU: 4 vectors of 2 numbers each, scaled here to length 1.");
  const said = nearestNote("m", "", parts, [one, one, zero, one]);
  assert.equal(said, `m answered: 4 vectors of 2 numbers each. The sentence "\u200b" came back as all zeros: the model found nothing in it to read, so its cosine to the query is 0.000. The others are of length 1.`);
  assert.ok(!said.includes("scaled"), said);
  assert.equal(nearestNote("m", "", parts, [zero, long, one, one]), "m answered: 4 vectors of 2 numbers each. The query came back as all zeros: the model found nothing in it to read, so its cosine to every sentence is 0.000. The others are scaled here to length 1.");
  assert.match(nearestNote("m", "", parts, [one, zero, zero, one]), /: 4 vectors of 2 numbers each\. 2 sentences came back as all zeros: the model found nothing in them to read, so their cosines are 0\.000\. The others are of length 1\.$/);
  assert.equal(cosineNote("m", "", [one, one]), "m answered: 2 vectors of 2 numbers each, each of length 1.");
  assert.equal(cosineNote("m", "", [long, one]), "m answered: 2 vectors of 2 numbers each, scaled here to length 1.");
  assert.equal(cosineNote("m", "", [one, zero]), "m answered: 2 vectors of 2 numbers each. Sentence 2 came back as all zeros: the model found nothing in it to read. So every product is 0, and the cosine is 0.000. The other is of length 1.");
  assert.equal(cosineNote("m", "", [zero, long]), "m answered: 2 vectors of 2 numbers each. Sentence 1 came back as all zeros: the model found nothing in it to read. So every product is 0, and the cosine is 0.000. The other is scaled here to length 1.");
  assert.equal(cosineNote("m", "", [zero, zero]), "m answered: 2 vectors of 2 numbers each. Both sentences came back as all zeros: the model found nothing in them to read. So every product is 0, and the cosine is 0.000.");
});

test("the caption of the table of products says what the table holds", () => {
  assert.equal(topsCaption(5, 5), "The five largest products and the five most negative.");
  // The same sentence twice: no product is negative.
  assert.equal(topsCaption(5, 0), "The five largest products. No product is negative.");
  assert.equal(topsCaption(2, 1), "The two largest products and the most negative.");
  assert.equal(topsCaption(1, 3), "The largest product and the three most negative.");
  assert.equal(topsCaption(0, 4), "The four most negative products. No product is positive.");
  assert.equal(topsCaption(0, 1), "The most negative product. No product is positive.");
  assert.equal(topsCaption(0, 0), "Every product is 0.");
});

// `run stream`: the request, the picks, and why it cannot run. The
// sample texts come from the block's loader, which these tests replace with their own data.
import { samples as streamSamples } from "../src/learn/sampletexts.js";
import { countOf as streamCount } from "../src/learn/picks.js";
import { stream as streamRun, arrivalOf as streamArrival, endOf as streamEnd } from "../src/learn/runs/stream.js";
import type { AnalyzePipelineRequest as StreamRequest, AnalyzeProgressiveEvent as StreamEvent } from "../src/gen/turbo_analysis_pb.js";
import { create as streamCreate } from "@bufbuild/protobuf";
import { AnalyzeProgressiveEventSchema as StreamEventSchema } from "../src/gen/turbo_analysis_pb.js";
import { Code as StreamCode, ConnectError as StreamError } from "@connectrpc/connect";
import type { Pick as StreamPick } from "../src/learn/contract.js";

const optionsOf = (p: StreamPick) => (p.kind === "choice" ? p.options : []);

const STREAM_TEXTS: Record<string, string> = {
  "catalog.json": '[{"title":"Company relationships","file":"company.txt"},{"title":"Alice’s Adventures in Wonderland","file":"alice_in_wonderland.txt"}]',
  "texts/company.txt": "Steve Jobs founded Apple. Tim Cook runs it.",
  "texts/alice_in_wonderland.txt": "Alice was beginning to get very tired.",
};
const streamLoad = async (path: string): Promise<Response> => {
  if (!(path in STREAM_TEXTS)) throw new Error("Could not load sample data (HTTP 404).");
  return new Response(STREAM_TEXTS[path]);
};

test("run stream: before its catalog is loaded it says so, and its request says the sample is not loaded", () => {
  const ctx = servedCtx(["potion-base-8M"]);
  assert.equal(streamRun.off(lines({ sample: ["company.txt"] }), ctx), "This page has no sample texts to send: they come with the workbench.");
  assert.throws(() => streamRun.request(lines({ sample: ["company.txt"] }), ctx), /^Error: the sample text company\.txt is not loaded yet$/);
});

test("run stream sends the chosen sample's text with the profile and the model named, else the first served", async () => {
  const saved = streamSamples.load;
  streamSamples.load = streamLoad;
  try {
    const ctx = servedCtx(["potion-base-8M", "potion-multilingual-128M"]);
    await streamRun.ready?.(lines({ sample: ["company.txt"] }), ctx);
    await streamRun.ready?.(lines({ sample: ["alice_in_wonderland.txt"] }), ctx);
    const sent = streamRun.request(lines({ sample: ["company.txt"] }), ctx) as StreamRequest;
    assert.equal(sent.text, STREAM_TEXTS["texts/company.txt"]);
    assert.equal(sent.docId, "lesson");
    assert.equal(sent.profile, "default-v1");
    assert.equal(sent.model, "potion-base-8M");
    const named = streamRun.request(lines({ sample: ["alice_in_wonderland.txt"], model: ["potion-multilingual-128M"] }), ctx) as StreamRequest;
    assert.equal(named.text, STREAM_TEXTS["texts/alice_in_wonderland.txt"]);
    assert.equal(named.model, "potion-multilingual-128M");
    assert.throws(() => streamRun.request(lines({ sample: ["constitution.txt"] }), ctx), /the sample text constitution\.txt is not loaded yet/);
  } finally {
    streamSamples.load = saved;
  }
});

test("run stream's picks: the sample first, the model when none is named, then a cancel or a deadline with the block's own value chosen", () => {
  const ctx = servedCtx(["potion-base-8M", "potion-multilingual-128M"]);
  const picks = (values: Record<string, string[]>) => streamRun.picks(lines(values), ctx);
  const plain = picks({ sample: ["alice_in_wonderland.txt"] });
  assert.deepEqual(plain.map((p) => `${p.kind} ${p.key} ${p.label}`), ["choice sample Text", "choice model Model"]);
  const sample = plain[0];
  assert.deepEqual(optionsOf(sample).map((o) => o.value), ["alice_in_wonderland.txt", "company.txt"]);
  assert.deepEqual(optionsOf(sample).map((o) => o.label), ["Alice’s Adventures in Wonderland", "Company relationships"]);
  assert.deepEqual(picks({ sample: ["company.txt"], model: ["potion-base-8M"] }).map((p) => p.key), ["sample"]);
  const cancel = picks({ sample: ["company.txt"], model: ["potion-base-8M"], "stop-after": ["4"] })[1];
  assert.equal(cancel.label, "Cancel");
  assert.deepEqual(optionsOf(cancel), [
    { value: "2", label: "after event 2" },
    { value: "4", label: "after event 4" },
    { value: "6", label: "after event 6" },
    { value: "8", label: "after event 8" },
  ]);
  assert.equal(cancel.kind === "choice" && cancel.now, "4");
  const own = picks({ sample: ["company.txt"], model: ["potion-base-8M"], "stop-after": ["3"] })[1];
  assert.deepEqual(optionsOf(own).map((o) => o.value), ["2", "3", "4", "6", "8"]);
  assert.equal(own.kind === "choice" && own.now, "3");
  const deadline = picks({ sample: ["company.txt"], model: ["potion-base-8M"], "deadline-ms": ["50"] })[1];
  assert.equal(deadline.label, "Deadline");
  assert.deepEqual(optionsOf(deadline), [
    { value: "1", label: "1 ms" },
    { value: "20", label: "20 ms" },
    { value: "50", label: "50 ms" },
    { value: "100", label: "100 ms" },
    { value: "200", label: "200 ms" },
    { value: "1000", label: "1,000 ms" },
  ]);
  assert.deepEqual(picks({ sample: ["company.txt"], "stop-after": ["4"], "deadline-ms": ["150"] }).map((p) => p.key), ["sample", "model", "stop-after", "deadline-ms"]);
});

test("run stream refuses a cancel or a deadline that is not a whole number of at least 1, before any call", () => {
  const ctx = servedCtx(["potion-base-8M"]);
  for (const bad of ["0", "-2", "2.5", "four", ""]) {
    assert.throws(() => streamRun.request(lines({ sample: ["company.txt"], "stop-after": [bad] }), ctx), new RegExp(`^Error: stop-after is ${bad}, and it must be a whole number of at least 1$`));
    assert.throws(() => streamRun.request(lines({ sample: ["company.txt"], "deadline-ms": [bad] }), ctx), new RegExp(`^Error: deadline-ms is ${bad}, and it must be a whole number of at least 1$`));
  }
  assert.equal(streamCount(lines({ "stop-after": ["4"] }), "stop-after"), 4);
  assert.equal(streamCount(lines({}), "stop-after"), undefined);
});

test("run stream says why it cannot run: a model not served, or none at all", () => {
  assert.equal(streamRun.off(lines({ sample: ["company.txt"] }), servedCtx(["potion-base-8M"])), "");
  assert.equal(streamRun.off(lines({ sample: ["company.txt"], model: ["nope"] }), servedCtx(["potion-base-8M"])), "The server does not serve the embedding model nope. Load it in the workbench's Models tab.");
  assert.equal(streamRun.off(lines({ sample: ["company.txt"] }), servedCtx([])), "No embedding model is loaded. Install and load one in the workbench's Models tab.");
  assert.equal(streamRun.off(lines({}), { served: null } as unknown as Context), "");
});

test("run stream keeps what the picture needs of an event, and the length of its graph, not the graph", () => {
  const ready = streamCreate(StreamEventSchema, {
    sequence: 4n,
    event: { case: "layersReady", value: { completedStep: "turbo:structure-boundaries", stage: 1, durationUs: 572n, layers: [{ layer: "turbo:boundaries", items: 1393 }], graph: new Uint8Array(549039) } },
  }) as StreamEvent;
  assert.deepEqual(streamArrival(ready, 243.7), { kind: "layers_ready", seq: 4, at: 243.7, step: "turbo:structure-boundaries", stage: 1, durationUs: 572, layers: [{ id: "turbo:boundaries", items: 1393 }], graph: 549039 });
  const receipt = streamCreate(StreamEventSchema, { sequence: 12n, event: { case: "receipt", value: { status: 1, requestedSteps: ["a", "b"], executedSteps: ["a", "b"] } } }) as StreamEvent;
  assert.deepEqual(streamArrival(receipt, 1357.2), { kind: "receipt", seq: 12, at: 1357.2, status: "COMPLETE", requested: 2, executed: 2 });
  const started = streamCreate(StreamEventSchema, { sequence: 1n, event: { case: "started", value: { stepIds: ["a", "b"] } } }) as StreamEvent;
  assert.deepEqual(streamArrival(started, 141), { kind: "started", seq: 1, at: 141, plan: ["a", "b"] });
});

test("run stream tells how a call that threw ended: cancelled by the page, the reader's Stop, its deadline, or a failure it does not show", () => {
  const late = new StreamError("the operation timed out", StreamCode.DeadlineExceeded);
  assert.deepEqual(streamEnd(late, false, false, 150), { how: "deadline", error: "the operation timed out" });
  assert.equal(streamEnd(late, false, false, undefined), null);
  assert.deepEqual(streamEnd(new StreamError("This operation was aborted", StreamCode.Canceled), true, false, undefined), { how: "cancelled" });
  assert.deepEqual(streamEnd(new StreamError("This operation was aborted", StreamCode.Canceled), false, true, 150), { how: "stopped" });
  assert.equal(streamEnd(new StreamError("no such model", StreamCode.NotFound), false, false, 150), null);
});

// `run values`: the request its text makes, and the empty box it refuses before any call.
import { ORDER as VALUES_ORDER, STEPS as VALUES_STEPS, values as valuesRun, valuesPick } from "../src/learn/runs/values.js";
import { OffsetMode as ValuesOffsetMode } from "../src/gen/turbo_typed_annotations_pb.js";

test("run values sends the text with the six value steps in order, and asks for the answer on view 0 in UTF-8 bytes", () => {
  const ctx = {} as Context;
  const request = valuesRun.request(lines({ text: ["London, 2 October 1872.", "He left tonight at 8.45 p.m."] }), ctx) as unknown as { docId: string; text: string; steps: string[]; typedResult?: { view: number; offsets: number } };
  assert.equal(request.docId, "lesson");
  assert.equal(request.text, "London, 2 October 1872.\nHe left tonight at 8.45 p.m.");
  assert.deepEqual(request.steps, ["turbo-numeric:numbers", "turbo-numeric:money", "turbo-numeric:quantities", "turbo-numeric:temporal", "turbo-numeric:document-date", "turbo-grammar:times"]);
  assert.deepEqual([...VALUES_STEPS], request.steps);
  assert.equal(request.typedResult?.view, 0);
  assert.equal(request.typedResult?.offsets, ValuesOffsetMode.UTF8);
  assert.equal(valuesRun.method.name, "AnalyzeDocumentProgressive");
  assert.equal(valuesRun.off(lines({}), ctx), "");
  const pick = valuesPick(lines({ text: ["a", "b"] }));
  assert.deepEqual(pick.kind === "lines" ? [pick.key, pick.values] : null, ["text", ["a", "b"]]);
});

test("run values refuses an empty box in a plain sentence, as the other text blocks do, and stands its parts in the order of the design", () => {
  assert.throws(() => valuesRun.request(lines({}), {} as Context), /there is no text: write a line or more in the box/);
  assert.deepEqual([...VALUES_ORDER], ["vt-says-box", "vl-stage", "turbo-clock", "vl-legend", "vt-reads-box"]);
});

// `run filters`: the request its two boxes make, with and without today, and the empty query it refuses.
import { filterPicks, filterRequest, filters as filtersRun } from "../src/learn/runs/filters.js";
import { fieldRows as filterFieldRows } from "../src/learn/call.js";
import { AnalyzeQueryRequestSchema as FiltersRequestSchema } from "../src/gen/turbo_analyze_query_pb.js";

test("run filters sends the query as typed, and today as reference_date_iso only when its box is not empty", () => {
  const ctx = {} as Context;
  const query = "bets over £10,000 that end in 80 days";
  const withToday = filtersRun.request(lines({ query: [query], today: ["1872-10-02"] }), ctx) as unknown as { query: string; referenceDateIso: string; offsets: number; defaultLanguage: string };
  assert.equal(withToday.query, query);
  assert.equal(withToday.referenceDateIso, "1872-10-02");
  // Nothing else is set.
  assert.equal(withToday.offsets, 0);
  assert.equal(withToday.defaultLanguage, "");
  const none = filterRequest(lines({ query: [query] }));
  assert.equal(none.referenceDateIso, "");
  assert.equal(filterRequest(lines({ query: [query], today: ["  "] })).referenceDateIso, "");
  // A day not written as YYYY-MM-DD is refused before any send; one with the shape is sent, and the server says what is wrong with it.
  for (const bad of ["2 October 1872", "1872-10-2", "18721002", "1872/10/02", "1872-10-02x", "١872-10-02"]) {
    assert.throws(() => filterRequest(lines({ query: [query], today: [bad] })), { message: "Today must be a day written as YYYY-MM-DD, such as 1872-10-02." });
  }
  assert.equal(filterRequest(lines({ query: [query], today: ["1872-13-02"] })).referenceDateIso, "1872-13-02");
  assert.equal(filterRequest(lines({ query: [query], today: [" 1872-10-02 "] })).referenceDateIso, "1872-10-02");
  // "Show the call" lists the field as not set when the box is empty.
  const shown = (r: ReturnType<typeof filterRequest>) => Object.fromEntries(filterFieldRows(FiltersRequestSchema, r).map(([name, , value]) => [name, value]));
  assert.equal(shown(none).reference_date_iso, "not set");
  assert.equal(shown(none).query, `"${query}"`);
  assert.equal(shown(filterRequest(lines({ query: [query], today: ["1872-10-02"] }))).reference_date_iso, '"1872-10-02"');
  assert.equal(filtersRun.method.name, "AnalyzeQuery");
  assert.equal(filtersRun.off(lines({}), ctx), "");
});

test("run filters has two one-line boxes, today's may be empty, and refuses an empty query before any call", () => {
  assert.deepEqual(
    filterPicks(lines({ query: ["q"], today: ["1872-10-02"] })).map((p) => (p.kind === "line" ? [p.key, p.value, p.optional ?? false] : p.kind)),
    [
      ["query", "q", false],
      ["today", "1872-10-02", true],
    ],
  );
  for (const query of [[], [""], ["   "]]) assert.throws(() => filterRequest(lines({ query, today: ["1872-10-02"] })), /^Error: there is no query: write one in the box$/);
});

// `run roundtrip` and `run export`: the graph the first block kept, sent as it is or with one bit flipped, and the run refused before any send.
import { keep as deskKeep, clear as deskClear, missing as deskMissing } from "../src/learn/desk.js";
import { refusalOf as roundtripRefusal, roundtrip as roundtripRun, roundtripPicks } from "../src/learn/runs/roundtrip.js";
import { exportRun } from "../src/learn/runs/export.js";
import { fieldRows as graphFieldRows } from "../src/learn/call.js";
import { DocumentGraphRequestSchema as RoundtripSchema, FormatDocumentRequestSchema as ExportSchema, type DocumentGraphRequest as RoundtripRequest, type FormatDocumentRequest as ExportRequest } from "../src/gen/turbo_analysis_pb.js";
import { Code as GraphCode, ConnectError as GraphError } from "@connectrpc/connect";
import { GRAPH as LESSON_GRAPH } from "./graphfixture.js";

const liveCtx = { source: { kind: "live" } } as Context;

test("run roundtrip and run export refuse to run before the first block, with the desk's sentence, and send nothing", () => {
  deskClear();
  const missing = "Run the first block of this lesson first. This block sends what that block saves as journey.graph.";
  assert.equal(deskMissing("journey.graph"), missing);
  assert.throws(() => roundtripRun.request(lines({ graph: ["journey.graph"] }), liveCtx), { message: missing });
  assert.throws(() => roundtripRun.request(lines({ graph: ["journey.graph"], change: ["x"] }), liveCtx), { message: missing });
  assert.throws(() => exportRun.request(lines({ graph: ["journey.graph"], format: ["tsv"] }), liveCtx), { message: missing });
  // A recorded answer needs nothing kept.
  const recorded = { source: { kind: "recorded", bytes: async () => new Uint8Array() } } as unknown as Context;
  assert.equal((roundtripRun.request(lines({ graph: ["journey.graph"] }), recorded) as unknown as RoundtripRequest).graph.length, 0);
  assert.equal(roundtripRun.off(lines({}), liveCtx), "");
  assert.equal(exportRun.off(lines({}), liveCtx), "");
});

test("run roundtrip sends the kept graph to RoundTripDocumentGraph, with one bit of byte change flipped", () => {
  deskClear();
  deskKeep("journey.graph", LESSON_GRAPH);
  const plain = roundtripRun.request(lines({ graph: ["journey.graph"] }), liveCtx) as unknown as RoundtripRequest;
  assert.equal(roundtripRun.method.name, "RoundTripDocumentGraph");
  assert.deepEqual([...plain.graph], [...LESSON_GRAPH]);
  const shown = Object.fromEntries(graphFieldRows(RoundtripSchema, plain as never).map(([name, , value]) => [name, value]));
  assert.equal(shown.graph, "11591 bytes");
  const changed = roundtripRun.request(lines({ graph: ["journey.graph"], change: ["100"] }), liveCtx) as unknown as RoundtripRequest;
  assert.equal(changed.graph.length, 11591);
  assert.equal(changed.graph[100], LESSON_GRAPH[100] ^ 1);
  assert.equal(changed.graph.filter((b, i) => b !== LESSON_GRAPH[i]).length, 1);
  // The kept graph itself is not changed.
  assert.equal(String.fromCharCode(LESSON_GRAPH[100]), "s");
  for (const ok of ["0", "11590", " 4 "]) assert.equal((roundtripRun.request(lines({ graph: ["journey.graph"], change: [ok] }), liveCtx) as unknown as RoundtripRequest).graph.length, 11591);
  assert.deepEqual(roundtripPicks(lines({})).map((p) => (p.kind === "line" ? [p.key, p.label, p.value, p.optional] : p.kind)), [["change", "Change byte", "", true]]);
  deskClear();
});

test("run roundtrip refuses, before any send, a Change byte that is no number, negative or past the end", () => {
  deskClear();
  deskKeep("journey.graph", LESSON_GRAPH);
  for (const bad of ["x", "-1", "11591", "99999", "2.5"]) {
    assert.throws(() => roundtripRun.request(lines({ graph: ["journey.graph"], change: [bad] }), liveCtx), { message: "Change byte must be a whole number from 0 to 11590." });
  }
  deskClear();
});

test("run roundtrip draws a refusal of INVALID_ARGUMENT with the server's words; any other failure is a failure", () => {
  const refused = new GraphError("TURBO_E_INVALID_ARGUMENT: document graph: malformed document graph: not a document graph (bad magic)", GraphCode.InvalidArgument);
  assert.equal(roundtripRefusal(refused), "document graph: malformed document graph: not a document graph (bad magic)");
  assert.equal(roundtripRefusal(new GraphError("no", GraphCode.Unavailable)), null);
  assert.equal(roundtripRefusal(new Error("no")), null);
});

test("run export sends the kept graph to FormatDocument for the document lesson, in the block's format, tsv when it names none", () => {
  deskClear();
  deskKeep("journey.graph", LESSON_GRAPH);
  const request = exportRun.request(lines({ graph: ["journey.graph"], format: ["markdown"] }), liveCtx) as unknown as ExportRequest;
  assert.equal(exportRun.method.name, "FormatDocument");
  assert.deepEqual([request.docId, request.formatId, request.graph.length, request.offsets], ["lesson", "markdown", 11591, 0]);
  assert.equal((exportRun.request(lines({ graph: ["journey.graph"] }), liveCtx) as unknown as ExportRequest).formatId, "tsv");
  const shown = Object.fromEntries(graphFieldRows(ExportSchema, request as never).map(([name, , value]) => [name, value]));
  assert.deepEqual([shown.doc_id, shown.graph, shown.format_id], ['"lesson"', "11591 bytes", '"markdown"']);
  // With no list from the server, the block's own format is the one choice, which the page does not show.
  const picks = exportRun.picks(lines({ format: ["tsv"] }), liveCtx);
  assert.deepEqual(picks.map((p) => (p.kind === "choice" ? [p.key, p.label, p.options] : p.kind)), [["format", "Format", [{ value: "tsv", label: "tsv" }]]]);
  deskClear();
});

import { graph as graphRun, graphRequest, inputOf as graphInputOf } from "../src/learn/runs/graph.js";
import { DocumentGraphResponseSchema as GraphAnswerSchema, type AnalyzePipelineRequest as GraphAsk } from "../src/gen/turbo_analysis_pb.js";
import { LayerWireStatus as GraphStatus, OffsetMode as GraphOffsets } from "../src/gen/turbo_typed_annotations_pb.js";
import { create as graphCreate } from "@bufbuild/protobuf";

test("run graph sends its paragraphs, joined by an empty line, through default-v1 with the typed result asked in UTF-8 bytes on the text as sent", () => {
  const text = ["# Round the world in eighty days", "Mr. Phileas Fogg left London on 2 October 1872 with one servant and one bag."];
  const ctx = servedCtx(["potion-base-8M", "potion-multilingual-128M"]);
  assert.equal(graphRun.method.name, "AnalyzeDocumentProgressive");
  assert.equal(graphRun.off, cutOff);
  assert.equal(graphRun.picks, cutPicks);
  const sent = graphRun.request(lines({ text, "max-tokens": ["48"], save: ["journey.graph"] }), ctx) as GraphAsk;
  assert.equal(sent.docId, "lesson");
  assert.equal(sent.profile, "default-v1");
  assert.equal(sent.text, `${text[0]}\n\n${text[1]}`);
  assert.equal(sent.model, "potion-base-8M");
  assert.equal(sent.chunkBudget?.maxTokens, 48);
  assert.equal(sent.typedResult?.view, 0);
  assert.equal(sent.typedResult?.offsets, GraphOffsets.UTF8);
  // The model the block names, and the budget left out when the block gives none.
  const named = graphRequest(lines({ text, model: ["potion-multilingual-128M"] }), ctx);
  assert.equal(named.model, "potion-multilingual-128M");
  assert.equal(named.chunkBudget, undefined);
  // `save` is no field of the request.
  assert.deepEqual(graphRequest(lines({ text, save: ["journey.graph"] }), ctx), graphRequest(lines({ text }), ctx));
});

test("run graph refuses an empty box and a budget that is not a whole number before any call, and says why it cannot run", () => {
  const ctx = servedCtx(["potion-base-8M"]);
  assert.throws(() => graphRequest(lines({}), ctx), /there is no text to analyze: write one paragraph or more in the box, one per line/);
  for (const bad of ["0", "-3", "6.5", "many"]) assert.throws(() => graphRequest(lines({ text: ["A sentence."], "max-tokens": [bad] }), ctx), /must be a whole number of at least 1/);
  assert.equal(graphRun.off(lines({}), servedCtx([])), "No embedding model is loaded. Install and load one in the workbench's Models tab.");
  assert.equal(graphRun.off(lines({ model: ["nope"] }), ctx), "The server does not serve the embedding model nope. Load it in the workbench's Models tab.");
  assert.deepEqual(graphRun.picks(lines({ text: ["One."] }), ctx).map((p) => [p.kind, p.key, p.label]), [["lines", "text", "The text, one paragraph per line"], ["choice", "model", "Model"]]);
});

test("run graph reads the layers of the final answer, with the model that wrote each, and the graph's length", () => {
  const answer = graphCreate(GraphAnswerSchema, {
    graph: new Uint8Array(11591),
    layers: [
      { layer: "turbo:sentences", status: GraphStatus.OK, annotator: "turbo-sentdetect:rules", version: "3", items: 8 },
      { layer: "turbo:subwords", status: GraphStatus.OK, annotator: "turbo:subwords", version: "0", model: { id: "minishlab/potion-base-8M" }, items: 87 },
    ],
    typed: { rawText: "A text." },
  });
  const input = graphInputOf(answer, "sent");
  assert.equal(input.text, "A text.");
  assert.equal(input.graphBytes, 11591);
  assert.deepEqual(input.layers.map((l) => [l.layer, l.annotator, l.version, l.model, l.items]), [
    ["turbo:sentences", "turbo-sentdetect:rules", "3", "", 8],
    ["turbo:subwords", "turbo:subwords", "0", "minishlab/potion-base-8M", 87],
  ]);
  // A projection with no text of its own is over the text sent.
  assert.equal(graphInputOf(graphCreate(GraphAnswerSchema, { typed: {} }), "sent").text, "sent");
  assert.throws(() => graphInputOf(graphCreate(GraphAnswerSchema, {}), "sent"), /the answer has no typed projection/);
});

import { Code as ModelsCode, ConnectError as ModelsError } from "@connectrpc/connect";
import { models as modelsRun, modelsRequest, rowsFor as modelsRows, WRITE_PATHS as MODELS_WRITES } from "../src/learn/runs/models.js";
import type { AnalyzePipelineRequest as ModelsSample } from "../src/gen/turbo_analysis_pb.js";
import { OffsetMode as ModelsOffsets } from "../src/gen/turbo_typed_annotations_pb.js";
import { BUILT_IN_STEPS as MODELS_STEPS } from "../src/viz/modelfinds.js";
import { timed as modelsTimed } from "../src/learn/modellog.js";
import { RUNNING, STOPPED, type LogRow as ModelsRow } from "../src/viz/modelstory.js";
import { builtIn as modelsSample, lessonSetting as modelsSetting } from "./modelfixture.js";

/**
 * A context whose clients answer the four reads of `run models`, each call
 * noted in `sent`. It has no other call, so a run that made one would fail.
 */
function modelsCtx(sent: [string, unknown][], catalog: () => Promise<unknown>): Context {
  const note = <T>(name: string, value: T) => async (request: unknown): Promise<T> => (sent.push([name, request]), value);
  return {
    signal: new AbortController().signal,
    served: null,
    forwarded: null,
    source: { kind: "live" },
    clients: {
      catalog: {
        listModelCatalog: async (request: unknown) => (sent.push(["ListModelCatalog", request]), catalog()),
        listLicenceAcceptances: note("ListLicenceAcceptances", { user: "reader", admin: true, accepted: [] }),
      },
      analysis: {
        capabilities: note("Capabilities", { bundles: [], devices: [] }),
        async *analyzeDocumentProgressive(request: unknown) {
          sent.push(["AnalyzeDocumentProgressive", request]);
          yield { event: { case: "complete", value: { typed: modelsSample() } } };
        },
      },
    },
  } as unknown as Context;
}

/** The settings of the block as the lesson writes it. */
const modelsLesson = lines({ text: modelsSetting("text"), question: modelsSetting("question"), model: modelsSetting("model") });

test("run models has the lesson's sample and question in boxes, and its request asks for the whole catalog", () => {
  const request = modelsRequest(modelsLesson);
  assert.equal(request.user, "");
  assert.equal(request.kind, "");
  assert.equal(modelsRun.off(modelsLesson, {} as Context), "");
  assert.deepEqual(modelsRun.picks(modelsLesson, {} as Context), [
    { kind: "lines", key: "text", label: "Sample", values: modelsSetting("text") },
    { kind: "line", key: "question", label: "Question", value: "How much money did he bet?", optional: true },
  ]);
});

test("run models refuses a setting it cannot read, before any call", () => {
  const with_ = (over: Record<string, string[]>): Settings => lines({ text: modelsSetting("text"), model: modelsSetting("model"), ...over });
  assert.throws(() => modelsRequest(with_({ model: [] })), /This block has no model line\./);
  assert.throws(() => modelsRequest(with_({ model: [modelsSetting("model")[0], "just-an-id"] })), /Model line 2, just-an-id, has no kind\./);
  assert.throws(() => modelsRequest(with_({ text: [] })), /There is no sample\./);
  assert.ok(modelsRequest(with_({ question: [] })), "a block may have no question");
});

test("run models sends a sample of several lines as one text, as its program's --text is", async () => {
  const sent: [string, unknown][] = [];
  const settings = lines({ text: ["  One line. ", "", "Another."], model: modelsSetting("model") });
  await modelsRun.call(modelsRequest(settings) as never, modelsCtx(sent, async () => ({ entries: [] })));
  assert.equal((sent[3][1] as ModelsSample).text, "One line. Another.");
});

test("run models reads the catalog, the agreements, what is served and the sample, in that order, and changes nothing", async () => {
  const sent: [string, unknown][] = [];
  await modelsRun.call(modelsRequest(modelsLesson) as never, modelsCtx(sent, async () => ({ entries: [] })));
  assert.deepEqual(sent.map(([call]) => call), ["ListModelCatalog", "ListLicenceAcceptances", "Capabilities", "AnalyzeDocumentProgressive"]);
  const sample = sent[3][1] as ModelsSample;
  assert.equal(sample.text, modelsSetting("text")[0]);
  assert.deepEqual(sample.steps, MODELS_STEPS);
  assert.equal(sample.typedResult?.offsets, ModelsOffsets.UTF8);
  assert.deepEqual(Object.values(MODELS_WRITES), [
    "/turbo.training.v1.TurboCatalogService/RecordLicenceAcceptance",
    "/turbo.training.v1.TurboCatalogService/InstallModel",
    "/turbo.result.v1.AnalysisService/LoadBundle",
  ]);
});

test("run models takes a server without a catalog as an answer, and any other failure as the run's", async () => {
  const sent: [string, unknown][] = [];
  const none = modelsCtx(sent, async () => {
    throw new ModelsError("TURBO_E_UNSUPPORTED: no model catalog: start the server with --catalog-dir", ModelsCode.Unimplemented);
  });
  const answer = await modelsRun.call(modelsRequest(modelsLesson) as never, none);
  assert.equal((answer as unknown as { entries: unknown[] }).entries.length, 0);
  // Nothing is asked of a catalog that is not there, and the sample is still read by the steps that need no model.
  assert.deepEqual(sent.map(([call]) => call), ["ListModelCatalog", "Capabilities", "AnalyzeDocumentProgressive"]);
  const down = modelsCtx([], async () => {
    throw new ModelsError("down", ModelsCode.Unavailable);
  });
  await assert.rejects(modelsRun.call(modelsRequest(modelsLesson) as never, down), /down/);
});

test("run models has a row for each of the four calls Run makes, and a second Run adds its own", async () => {
  const ctx = modelsCtx([], async () => ({ entries: [] }));
  await modelsRun.call(modelsRequest(modelsLesson) as never, ctx);
  const four = [
    ["ListModelCatalog", "Run", "0 entries"],
    ["ListLicenceAcceptances", "Run", "reader has agreed to nothing yet"],
    ["Capabilities", "Run", "serving no model"],
    ["AnalyzeDocumentProgressive", "Run", "3 sentences, 3 places, 2 dates, 1 amount of money"],
  ];
  const said = (): unknown[] => modelsRows(ctx.clients).map((r) => [r.call, r.for, r.answer]);
  assert.deepEqual(said(), four);
  await modelsRun.call(modelsRequest(modelsLesson) as never, ctx);
  assert.deepEqual(said(), [...four, ...four]);
  assert.deepEqual(modelsRows(modelsCtx([], async () => ({ entries: [] })).clients), [], "another page's clients have their own rows");
});

test("run models has a row for a call from the moment it goes out, and fills it in when the call is over", async () => {
  const rows: ModelsRow[] = [];
  /** What the rows said each time one was drawn: the call and its answer. */
  const drawn: string[] = [];
  const draw = (): void => void drawn.push(rows.map((r) => `${r.call}: ${r.answer}`).join("; "));
  const add = (row: ModelsRow): (() => void) => {
    rows.push(row);
    draw();
    return draw;
  };
  let done = (_: number): void => undefined;
  const slow = modelsTimed(add, "InstallModel", "Embeddings", () => new Promise<number>((r) => (done = r)), (n) => `${n} messages`);
  assert.deepEqual(rows, [{ call: "InstallModel", for: "Embeddings", answer: RUNNING, ms: null, failed: false }]);
  // A call that is sent later and answered sooner is the later row.
  await modelsTimed(add, "RecordLicenceAcceptance", "Lemmas", async () => "reader", (user) => `recorded for ${user}`);
  done(11);
  assert.equal(await slow, 11);
  assert.deepEqual(drawn, [
    "InstallModel: still running",
    "InstallModel: still running; RecordLicenceAcceptance: still running",
    "InstallModel: still running; RecordLicenceAcceptance: recorded for reader",
    "InstallModel: 11 messages; RecordLicenceAcceptance: recorded for reader",
  ]);
  assert.ok(rows.every((r) => r.ms !== null && r.ms >= 0 && !r.failed));
});

test("run models keeps the row of a call that failed, and of one the page stopped itself", async () => {
  const rows: ModelsRow[] = [];
  const failing = (e: Error): Promise<unknown> =>
    modelsTimed(
      (row) => {
        rows.push(row);
        return () => undefined;
      },
      "LoadBundle",
      "Lemmas",
      async () => Promise.reject(e),
      () => "never",
    );
  const refused = new ModelsError("TURBO_E_OUT_OF_MEMORY: no room", ModelsCode.ResourceExhausted);
  assert.equal(await failing(refused).catch((e: unknown) => e), refused, "the caller gets the failure itself");
  await assert.rejects(failing(new ModelsError("the reader pressed Stop", ModelsCode.Canceled)), /pressed Stop/);
  assert.deepEqual(rows.map((r) => [r.failed, r.ms !== null]), [[true, true], [false, true]]);
  assert.match(rows[0].answer, /RESOURCE_EXHAUSTED/);
  assert.equal(rows[1].answer, STOPPED);
});
