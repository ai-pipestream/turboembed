// What the lesson "Precision tiers and GPU acceleration" says, held to
// the models themselves. Its two copies of potion-base-8M are served
// from the bundle in the folder that TURBO_E2E_LESSON_BUNDLES names, as
// for the other lessons. The half about a GPU is held on the server at
// TURBO_MANUAL_GPU_SERVER, a gRPC address: one that was started on a
// machine with a GPU by the lesson's own command. Each half is skipped
// without its variable. No round trip is held to a number, since it is
// the machine's.

import assert from "node:assert/strict";
import { test } from "node:test";
import { createClient } from "@connectrpc/connect";
import { createConnectTransport } from "@connectrpc/connect-web";
import { chromium, type Locator, type Page } from "playwright";
import { GRPCInferenceService } from "../src/gen/open_inference_grpc_pb.js";
import { textsRequest } from "../src/learn/copies.js";
import { vectorsOf } from "../src/vectors.js";
import { apart, degreesOf } from "../src/viz/watch.js";
import { answered, DESK, FAST, LESSON, MODEL, onLesson, picture, stackOf, tableBox, TAGGERS, whereOf } from "./copies-page.js";
import { htmlTable, lessonText, lineBoxes, narrations, open, openLesson, pick, run, shownCommand, typedCommand } from "./lesson-page.js";
import { Stack } from "./stack.js";

const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";
const DEVICE = process.env.TURBO_E2E_DEVICE ?? "0";
const BIN = process.env.TURBO_E2E_BIN ?? "";
const GPU = process.env.TURBO_MANUAL_GPU_SERVER;
const { says } = LESSON;
/** The model under both of its names, as the lesson's first command serves it. The folder is written out, since bench/tests/tree/manual.rs looks for its name here and in the workflow that makes it. */
const COPIES = [`bundle=${BUNDLES}/potion-base-8M,device=${DEVICE},sessions=2`, `name=${FAST},bundle=${BUNDLES}/potion-base-8M,device=${DEVICE},sessions=2,precision=PRECISION_FASTEST`];

const [WATCH, COIN] = ["text", "other"].map((key) => (LESSON.runs[0].lines.get(key) ?? [])[0]);
const CAT = "The cat sat on the mat.";
const HUGE = "He pulled a huge silver watch out of his pocket.";
const BET = "Phileas Fogg bet half his fortune on a trip around the world.";

/** The vectors of the lesson's sentence and the four others, from each served name of `names`: the page is not asked. */
async function vectors(url: string, names: readonly string[]): Promise<number[][][]> {
  const inference = createClient(GRPCInferenceService, createConnectTransport({ baseUrl: url, useBinaryFormat: true }));
  const texts = [WATCH, COIN, HUGE, CAT, BET];
  const out: number[][][] = [];
  for (const name of names) out.push(vectorsOf(await inference.modelInfer(textsRequest(name, texts)), texts.length));
  return out;
}

/** The most that a score between the first sentence and another one changes when one of the two vectors comes from the copy `other` and not from `first`. */
function mixed(first: number[][], other: number[][]): number {
  let most = 0;
  for (let i = 1; i < first.length; i++) {
    const { cosine } = apart(first[0], first[i]);
    for (const [a, b] of [[first[0], other[i]], [other[0], first[i]]]) most = Math.max(most, Math.abs(apart(a, b).cosine - cosine));
  }
  return most;
}

test("the watches and the table show the numbers of the lesson", { skip: !BUNDLES }, async () => {
  const { url } = await stackOf({ models: COPIES });
  await onLesson(url, DESK, async (_page, { tiers }) => {
    await run(tiers);
    const said = await narrations(tiers);
    assert.deepEqual(said.slice(2), [
      `The vector from ${FAST} is 0.49° away from the first. Look at the small dial, where the hand turns 60 times as far.`,
      `Now the second sentence. Its vector from ${MODEL} is 24.16° away from the first.`,
      "The two copies are 0.49° apart. The two sentences are 24.16° apart, 49 times as far.",
    ]);
    says("**The two copies are 0.49° apart.**");
    says("**The two sentences are 24.16° apart**, 49 times as far.");
    // Six degrees are a minute on a watch, and Passepartout's was four minutes slow.
    says("That one word moves the minute hand by four minutes, as much as Passepartout's watch was slow.");
    assert.equal(Math.round(24.16 / 6), 4);
    const cosines = (await htmlTable(tableBox(tiers).locator("table"))).map((row) => row[1]);
    assert.deepEqual(cosines, ["1.000000", "0.999964", "0.912425", "0.912282"]);
    assert.equal((Number(cosines[2]) - Number(cosines[3])).toFixed(6), "0.000143");
    says("The two sentences score 0.912425 with the float32 copy and 0.912282 with the int8 copy. That's a difference of 0.000143 for this pair.");
    for (const angle of ["0.49°", "24.16°"]) assert.ok(LESSON.captions[0].includes(angle), LESSON.captions[0]);
    // What the lesson's table says of the tiers is what the server says of the copies.
    assert.deepEqual(await picture(tiers).locator(".tw-runs").allTextContents(), ["CPU, float32", "CPU, int8", "sentence 2"]);
    assert.deepEqual(LESSON.table("Serve one model twice").map((row) => row[2]), ["float32", "int8", "float32"]);
  });
});

test("the sentences the lesson has the reader try are as far away as it says", { skip: !BUNDLES }, async () => {
  const { url } = await stackOf({ models: COPIES });
  const tries: [sentence: string, away: string, says: string][] = [
    [CAT, "85.26°", "`The cat sat on the mat.` is 85.26° away."],
    [HUGE, "52.69°", "make the second sentence `He pulled a huge silver watch out of his pocket.` It says the same as the first, but it's further away than the coin: 52.69°."],
  ];
  await onLesson(url, DESK, async (_page, { tiers }) => {
    for (const [sentence, away, words] of tries) {
      says(words);
      await lineBoxes(tiers).nth(1).fill(sentence);
      await run(tiers);
      const said = await narrations(tiers);
      assert.ok(said[3].endsWith(` is ${away} away from the first.`), said[3]);
    }
  });
});

test("copies of one model can be mixed: no score of the lesson's five sentences changes by more than it says", { skip: !BUNDLES }, async () => {
  const { url } = await stackOf({ models: COPIES });
  says("We scored the first sentence of this lesson against four others that way. No score changed by more than 0.0002, and with float32 and int8 none by more than 0.001.");
  const [plain, fast] = await vectors(url, [MODEL, FAST]);
  const most = mixed(plain, fast);
  assert.ok(most > 0 && most <= 0.001, `a score changes by ${most}`);
});

/** Compare the terminal layout independently of the timings. The Rust tests in copies.rs check the exact verdicts. */
function shape(out: string): string {
  return out
    .replace(/(\S+) and (\S+) took the same time in all \d+ rounds, as far as this program's clock can tell\. No round had a winner\./, "$1 was back before $2.")
    .replace(/, and in \d+ they took the same time\. The sign test counts \d+ rounds?\b/, "")
    .replace(/was back (before|after) (\S+) in (?:all|\d+ of) \d+ rounds\b/, "was back before $2")
    .replace(/A tossed coin.*/, "")
    .replace(/\d[\d.]*/g, "0")
    .replace(/ {2,}/g, "  ")
    .trimEnd();
}

test("the terminal comparison allows ties, including a clock with no winner", () => {
  const normal = shape("b was back before a in 10 of 20 rounds. A tossed coin can do that too, so these round trips don't tell the two copies apart.");
  for (const [ties, counted] of [[1, "19 rounds"], [19, "1 round"]]) {
    const verdict = `b was back before a in 1 of 20 rounds, and in ${ties} they took the same time. The sign test counts ${counted}. A tossed coin can do that too, so these round trips don't tell the two copies apart.`;
    assert.equal(shape(verdict), normal);
    assert.notEqual(shape(verdict.replace("sign test", "other test")), normal);
  }
  assert.equal(shape("b and a took the same time in all 20 rounds, as far as this program's clock can tell. No round had a winner."), normal);
});

test("the commands of the lesson, and those its blocks show, print what the lesson prints but for the round trips", { skip: !BUNDLES }, async () => {
  const stack = await stackOf({ models: COPIES });
  const [commands, printed] = ["sh", "text"].map((language) => LESSON.fences("Optional: run it from a terminal", language));
  await onLesson(stack.url, DESK, async (_page, { tiers, trips }) => {
    for (const command of [commands[0].trimEnd(), await shownCommand(tiers)]) assert.equal(await typedCommand(command, "tiers", stack.grpc, BIN), printed[0]);
    // The round trips are the machine's, so this printout is held to the lesson's by its shape.
    for (const command of [commands[1].trimEnd(), await shownCommand(trips)]) assert.equal(shape(await typedCommand(command, "trips", stack.grpc, BIN)), shape(printed[1]));
  });
});

async function checkTrips(trips: Locator): Promise<void> {
  await run(trips);
  const rows = await htmlTable(tableBox(trips).locator("table"));
  for (const [name, ...times] of rows) {
    const [median, shortest, longest] = times.slice(0, 3).map((time) => {
      assert.match(time, /^(?:under )?\d+(?:\.\d{1,2})? ms$/);
      // The page shows a zero clock reading as less than its shortest positive tick.
      return time.startsWith("under ") ? 0 : parseFloat(time);
    });
    assert.ok(shortest <= median && median <= longest, `${name}: ${times.join(", ")}`);
  }
  const before = Number(rows[1][4].split(" of ")[0]);
  const flags = await picture(trips).locator(".tr-flag.yes").count();
  assert.equal(flags, before);
  const last = (await narrations(trips)).at(-1) ?? "";
  const same = await picture(trips).locator(".tr-flag.same").count();
  if (same === 20) {
    assert.equal(before, 0);
    assert.match(last, /took the same time in all 20 rounds, as far as this browser's clock can tell\. No round had a winner\.$/);
    return;
  }
  const rounds = last.includes("was back after") ? 20 - before - same : before;
  assert.ok(last.includes(rounds === 20 ? "in all 20 rounds" : `in ${rounds} of 20 rounds`), last);
}

test("on the real server the trains' table and verdict fit together", { skip: !BUNDLES }, async () => {
  const { url } = await stackOf({ models: COPIES });
  await onLesson(url, DESK, (_page, { trips }) => checkTrips(trips));
});

for (const tied of [true, false]) {
  test(tied ? "the clock gives all trips the same time" : "the first pair takes less than one tick", { skip: !BUNDLES }, async () => {
    const { url } = await stackOf({ models: COPIES });
    await onLesson(url, DESK, async (_page, { trips }) => {
      await checkTrips(trips);
      assert.equal(await picture(trips).locator(".tr-flag.same").count(), tied ? 20 : 1);
      if (!tied) assert.equal((await htmlTable(tableBox(trips).locator("table")))[0][2], "under 2.0 ms");
    }, async (page) => {
      await answered(page, (name, n) => ({ ms: tied ? 2 : n === 1 ? 0 : name === MODEL ? 2 : 3 }));
    });
  });
}

test("three of the seven scores in Embeddings and similarity change by 0.001 with the int8 copy, and the order stays", { skip: !BUNDLES }, async () => {
  says(`choose \`${FAST}\` in the **Model** menu. Three of the seven scores in its first block change, each by 0.001, and the order stays the same.`);
  const { url } = await stackOf({ models: COPIES });
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, DESK, errors);
    const path = "/learn/vectors/embeddings-and-similarity";
    const block = (await openLesson(page, url, path, lessonText(path).runs.length))("nearest");
    const scored = async (model: string): Promise<[string, number][]> => {
      await pick(block, model);
      await run(block);
      return (await htmlTable(block.locator(".turbo-answer table").first())).map((row): [string, number] => [row[1], Number(row[2])]);
    };
    const [plain, fast] = [await scored(MODEL), await scored(FAST)];
    assert.equal(plain.length, 7);
    assert.deepEqual(fast.map((r) => r[0]), plain.map((r) => r[0]), "the order stays");
    assert.deepEqual(fast.map((r, i) => Math.round(Math.abs(r[1] - plain[i][1]) * 1000)).sort(), [0, 0, 0, 0, 1, 1, 1]);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

/** The lesson's half for a GPU on the server that TURBO_MANUAL_GPU_SERVER names, with a demo of this test's own in front of it. */
async function onGpu(body: (page: Page, blocks: { gpuTiers: Locator; gpuTrips: Locator }, url: string) => Promise<void>): Promise<void> {
  const stack = await Stack.start({ running: GPU });
  try {
    await onLesson(stack.url, DESK, (page, blocks) => body(page, blocks, stack.url));
  } finally {
    await stack.close();
  }
}

test("a float32 copy on a GPU is a fraction of a degree off, and a float16 copy no more than the lesson allows", { skip: !GPU }, async () => {
  await onGpu(async (_page, { gpuTiers }, url) => {
    await run(gpuTiers);
    assert.deepEqual(await picture(gpuTiers).locator(".tw-runs").allTextContents(), ["CPU, float32", "GPU, float32", "GPU, float16", "sentence 2"]);
    const all = await vectors(url, TAGGERS);
    const away = (copy: number): number => apart(all[0][0], all[copy][0]).degrees;
    says("For float32, TurboEmbed's own tests want at least 0.9999, an angle of 0.81°.");
    assert.ok(away(1) < 0.81 && away(2) < 2.56, `the copies are ${away(1)}° and ${away(2)}° off`);
    says("If a GPU makes the vectors of your index in float16, a CPU can make those of the queries in float32.");
    assert.ok(mixed(all[0], all[2]) <= 0.0002, `a score changes by ${mixed(all[0], all[2])}`);
    // The digits are those of one card, which the lesson names.
    says("the pictures and the numbers come from an NVIDIA RTX 4080 SUPER.");
    if (!(await whereOf(gpuTiers)).includes("RTX 4080 SUPER")) return;
    const said = await narrations(gpuTiers);
    assert.ok(said[2].includes(" is 0.000061° away from the first, far too little"), said[2]);
    assert.ok(said[3].includes(" is 0.10° away from the first. Look at the small dial"), said[3]);
    assert.equal(said[5], "No copy is more than 0.10° from the first. The two sentences are 7.01° apart, 70 times as far.");
    says("its vector is 0.000061° away: no hand moves for that.");
    says("It is 0.10° away. The sentence with the coin is 7.01° away, 70 times as far.");
    for (const angle of ["0.000061°", "0.10°,", "7.01°"]) assert.ok(LESSON.captions[2].includes(angle), LESSON.captions[2]);
  });
});

test("the GPU comparison only makes a claim about these sentences", () => {
  says("It puts these sentences fairly close together: even `The cat sat on the mat.` is only 23.25° away.");
});

test("the model of the GPU half puts these sentences fairly close together", { skip: !GPU }, async () => {
  const stack = await Stack.start({ running: GPU });
  try {
    const [cpu] = await vectors(stack.url, [TAGGERS[0]]);
    const [first, ...others] = cpu;
    const far = others.map((other) => apart(first, other).degrees);
    // The four others are the coin, the huge watch, the cat and the bet.
    assert.equal(degreesOf(Math.max(...far)), degreesOf(far[2]), "the cat is the furthest of them");
    assert.equal(degreesOf(far[2]), "23.25°");
  } finally {
    await stack.close();
  }
});

test("the two sums that the lesson has the reader type come out as it says", () => {
  const sums = (/```js\n([^`]+)```/.exec(LESSON.text)?.[1] ?? "").trim().split("\n").map((line) => line.split("//").map((part) => part.trim()));
  assert.deepEqual(sums.map(([sum]) => String(new Function(`return ${sum}`)())), sums.map(([, result]) => result));
  assert.equal(new Set(sums.map(([, result]) => result)).size, 2, "the order of the additions changes the result");
});

test("the size of the model for a GPU is the one that Loading models gives", () => {
  const [, name, size] = lessonText("/learn/start/loading-models").text.split("\n").filter((l) => l.startsWith("| Part of speech |")).map((l) => l.split("|").slice(1, 4).map((c) => c.trim()))[0];
  assert.equal(name, "`turbo-en-masc-pos-modernbert-base-2`");
  says(`the server downloads it first, ${size}.`);
  says(`The model for this part is ${name}, the one that tags parts of speech in [Loading models](../start/loading-models.md).`);
});
