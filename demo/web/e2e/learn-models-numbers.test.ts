// The lesson "Loading models" held to its numbers. Most are the tree's
// own catalog: a stack of each test's own with the built-in index, a
// catalog folder, the test's user and no --zoo or --admin, so it lists
// all 52 entries with their real sizes and licences and cannot install
// anything. Every number, table and sentence the lesson states about
// what the reader sees is read off the page (or off the catalog's answer
// on the network, or off the block's Rust program), and each is also
// found in the lesson's own text, so neither can change alone: when a
// number in the lesson stops being what the page shows, the test that
// holds it fails and says which. The start command is held to the calls
// the buttons really send, on the test catalog (models-page.ts).
//
// The last test installs the real embedding model, offline: the tree's
// index with every address rewritten to one that nothing answers, a
// file:// store of the four files of potion-base-8M from the folder
// TURBO_E2E_LESSON_BUNDLES names (each checked against the index first),
// and a proxy that nothing answers as a second lock. Without the folder
// that test is skipped, as learn.test.ts skips its own.

import assert from "node:assert/strict";
import { after, test } from "node:test";
import { fromBinary } from "@bufbuild/protobuf";
import type { Locator, Page } from "playwright";
import { ModelInferResponseSchema } from "../src/gen/open_inference_grpc_pb.js";
import { InstallModelUpdateSchema, type CatalogEntry } from "../src/gen/turbo_training_pb.js";
import { vectorsOf } from "../src/vectors.js";
import { answers, envelopes, options, sent, shownCommand, typedCommand } from "./lesson-page.js";
import {
  ALLOWED,
  bars,
  built,
  card,
  CATALOG,
  catalogAnswers,
  catalogStack,
  DESK,
  drop,
  folded,
  goButton,
  holdFiles,
  IDS,
  installCard,
  LESSON,
  logRows,
  MODELS,
  NO_PROXY,
  num,
  onFresh,
  onLesson,
  POTION,
  reaches,
  realCatalog,
  runBlock,
  serving,
  testCatalog,
  agreeCard,
  USER,
} from "./models-page.js";
import { Stack } from "./stack.js";

// A folder of the real bundles the lessons name, each under its model's name.
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";
const BIN = process.env.TURBO_E2E_BIN ?? "";
/** Where the blocks' Rust programs are built: `examples/` under the runner's binaries, unless named apart. */
const EXAMPLES = process.env.TURBO_E2E_EXAMPLES ?? BIN;
const says = LESSON.says;
const MIB = 1_048_576;
const bare = (s: string): string => s.replaceAll("`", "");
const CATALOG_FILE = testCatalog();
after(() => drop(CATALOG_FILE));

/** The lesson's table of the four cards: title, id, size, its own licence, what it asks you to agree to. */
const TABLE = LESSON.table("Before any download", 1).map((r) => r.map(bare));
/** The first card's files and their bytes, under "What a click does". */
const FILES = LESSON.table("What a click does").map(([path, bytes]) => [bare(path), num(bytes)] as [string, number]);
/** What the lesson says all four take together. */
const ALL = /these four are ([\d.]+ GiB) together/.exec(LESSON.prose)?.[1] ?? "";
/** The bytes the lesson says the first card fetched and verified. */
const FIRST = num(/admitted, with ([\d,]+) bytes to fetch/.exec(LESSON.prose)?.[1] ?? "");

/** A size as this test writes it: KiB and MiB to one decimal, GiB to two. */
function sized(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < MIB) return `${(n / 1024).toFixed(1)} KiB`;
  if (n < 1024 * MIB) return `${(n / MIB).toFixed(1)} MiB`;
  return `${(n / (1024 * MIB)).toFixed(2)} GiB`;
}

/** The stack with the tree's own catalog that cannot install, the lesson open on it, and the catalog as the page got it. */
async function onCatalog(body: (page: Page, block: Locator, entries: CatalogEntry[], stack: Stack) => Promise<void>): Promise<void> {
  const stack = await Stack.start({ user: USER, env: NO_PROXY });
  try {
    await onLesson(stack, DESK, async (page, block) => {
      const catalog = catalogAnswers(page);
      await runBlock(block);
      await body(page, block, await catalog.read(), stack);
    });
  } finally {
    await stack.close();
  }
}

const entryOf = (entries: CatalogEntry[], id: string): CatalogEntry => {
  const e = entries.find((x) => x.id === id);
  if (!e) throw new Error(`the catalog has no ${id}`);
  return e;
};

// ---------------------------------------------------------------------
// Before any download

test("the lesson's table of the four cards is the catalog's and the cards': title, id, size, its own licence and what it asks", async () => {
  await onCatalog(async (_page, block, entries) => {
    assert.deepEqual(TABLE.map((r) => r[1]), IDS, "the table names the block's four ids, in its order");
    for (const [title, id, size, licence, asks] of TABLE) {
      const e = entryOf(entries, id);
      const c = card(block, id);
      assert.equal(await c.locator("h3.ms-title").textContent(), title);
      assert.equal(sized(Number(e.totalBytes)), size, `${id} takes ${size}, by the catalog's bytes`);
      assert.equal(e.licence, licence, `${id} is under ${licence}`);
      // The lesson and the cards write CC BY-SA 4.0; the catalog writes CC-BY-SA-4.0.
      assert.deepEqual(e.terms.map((t) => t.licence), asks === "nothing" ? [] : [asks.replace(/^CC BY-SA /, "CC-BY-SA-")], `what ${id} asks`);
      const asked = asks === "nothing" ? "nothing to agree to" : `asks you to agree to ${asks}`;
      assert.equal(await folded(c.locator(".ms-facts")), `${id} \u00b7 ${size} in ${e.files.length} files \u00b7 its own licence: ${licence} \u00b7 ${asked}`);
    }
  });
});

test("the catalog has 52 entries, the four take 1.77 GiB, each of the last three is close to 600 MiB, 18 entries are not for commercial use and none of the four, and the first card names 7,342 cities", async () => {
  await onCatalog(async (_page, block, entries) => {
    says("The catalog has 52 entries, and these four are 1.77 GiB together.");
    assert.equal(entries.length, 52);
    assert.equal((await logRows(block))[0][3], "52 entries");
    assert.equal(ALL, "1.77 GiB");
    const total = IDS.reduce((t, id) => t + Number(entryOf(entries, id).totalBytes), 0);
    assert.equal(sized(total), ALL, `the four take ${total} bytes`);
    says("A MiB is 1,048,576 bytes, a little more than a million, and a GiB is 1,024 MiB.");
    says("Each is close to 600 MiB");
    for (const id of IDS.slice(1)) {
      const mib = Number(entryOf(entries, id).totalBytes) / MIB;
      assert.ok(mib > 550 && mib < 650, `${id} is ${mib.toFixed(1)} MiB`);
    }
    says("None of the four here is of this kind. The catalog has 18 of them.");
    assert.equal(entries.filter((e) => e.licenceClass === "CLASS_LOCAL_ONLY").length, 18);
    for (const id of IDS) assert.notEqual(entryOf(entries, id).licenceClass, "CLASS_LOCAL_ONLY", id);
    says("a list of 7,342 cities");
    assert.match((await built(block).locator("p.ms-what").textContent()) ?? "", /a list of 7,342 cities /);
  });
});

// ---------------------------------------------------------------------
// What a click does

test("What a click does: the first card's four files and their bytes are the catalog's, in its order, 30,981,519 in all, and eleven messages are two for each file and three more", async () => {
  await onCatalog(async (_page, block, entries) => {
    const e = entryOf(entries, IDS[0]);
    assert.deepEqual(e.files.map((f) => [f.path, Number(f.size)]), FILES, "the lesson's table is the catalog's list of files");
    const sum = FILES.reduce((t, [, b]) => t + b, 0);
    assert.equal(sum, FIRST);
    assert.equal(FIRST, 30_981_519);
    assert.equal(Number(e.totalBytes), FIRST);
    says("For the **Embeddings** card that was eleven messages. One said the install was admitted, with 30,981,519 bytes to fetch.");
    says("Each of the four files then got two, one when it was requested and one when it had arrived");
    says("One more said that all 30,981,519 bytes were verified, and the last message named the folder the model is in.");
    assert.equal(FILES.length, 4);
    assert.equal(2 * FILES.length + 3, 11, "eleven messages: admitted, two for each file, verified, and the folder");
    // "Where it comes from" lists the same files with the same bytes.
    assert.deepEqual(
      await card(block, IDS[0]).locator("details.ms-from .ms-files li").allTextContents(),
      FILES.map(([p, b]) => `${p}, ${sized(b)} (${b.toLocaleString("en-US")} bytes)`),
    );
  });
});

test("Start a server with a catalog: the --workbench-allow paths of the lesson's command are exactly the calls the buttons send that change the server", async () => {
  await onFresh(CATALOG_FILE, DESK, async (page, block, stack) => {
    await runBlock(block);
    const paths: string[] = [];
    page.on("request", (r) => r.method() === "POST" && paths.push(new URL(r.url()).pathname));
    // An install, an agreement, then a load after a restart: every kind of click.
    await installCard(block, IDS[0]);
    await agreeCard(block, IDS[2]);
    await stack.stopServer();
    await stack.startServer();
    await runBlock(block);
    await installCard(block, IDS[0]);
    // What changes the server is all but the calls that list, describe or run a model.
    const writes = [...new Set(paths.filter((p) => !/\/(List\w+|Capabilities|Describe\w*|ModelInfer|Analyze\w+)$/.test(p)))].sort();
    assert.deepEqual(writes, [...ALLOWED].sort(), `the buttons send ${writes.join(", ")}`);
    assert.equal(ALLOWED.length, 3);
    says("The three calls on this page that change the server. The page forwards these and no other call that changes it");
  });
});

// ---------------------------------------------------------------------
// Optional: run it from a terminal

test("Optional: run it from a terminal: the lesson's command passes the block's settings, and the program prints the lesson's block", async () => {
  const [command] = LESSON.fences("Optional: run it from a terminal", "sh");
  const [printed] = LESSON.fences("Optional: run it from a terminal", "text");
  const flat = command.replace(/\\\n\s*/g, "").trim();
  const passed = (c: string): [string, string][] => options(c.slice(c.indexOf(" -- ") + 4));
  assert.deepEqual(passed(flat).filter(([k]) => k === "model").map(([, v]) => v.split(" ")[0].split("=")[0]), IDS, "the command names the block's four ids, in order");
  await onCatalog(async (_page, block, _entries, stack) => {
    // The block's own command, under "The same call in Rust", passes the same settings.
    const shown = await shownCommand(block);
    const short = (all: [string, string][]): [string, string][] => all.map(([k, v]) => [k, k === "model" ? v.split(" ").slice(0, 2).join(" ") : v]);
    assert.deepEqual(short(passed(shown)), short(passed(flat)), `the block's command: ${shown}`);
    assert.equal(await typedCommand(flat, "models", stack.grpc, EXAMPLES), printed, "the program prints what the lesson shows");
  });
});

// ---------------------------------------------------------------------
// The first card, really installed, offline

test("the real embedding model, installed offline: the lesson's four files and eleven messages, its scores for both questions, and vectors of 256 numbers", { skip: !BUNDLES }, async () => {
  const c = realCatalog(`${BUNDLES}/potion-base-8M`);
  try {
    const stack = await catalogStack(c);
    try {
      await onLesson(stack, DESK, async (page, block) => {
        const streams = answers(page, `${CATALOG}/InstallModel`);
        const infers = answers(page, "ModelInfer");
        await runBlock(block);
        assert.equal((await logRows(block))[0][3], "52 entries");
        const names = sent(page);

        const first = card(block, IDS[0]);
        await goButton(first).click();
        await reaches(block, IDS[0], "loaded", 120_000);
        assert.deepEqual(names, ["InstallModel", "LoadBundle", "ModelInfer"]);
        assert.deepEqual(await bars(first).locator(".ms-path").allTextContents(), FILES.map(([p]) => p));
        assert.deepEqual(await bars(first).locator(".ms-size").allTextContents(), FILES.map(([, b]) => sized(b)));
        const stream = envelopes(await streams[0]).map((m) => fromBinary(InstallModelUpdateSchema, m));
        assert.equal(stream.length, 11);
        const row = (await logRows(block)).find((r) => r[1] === "InstallModel");
        assert.equal(row?.[3], `11 messages, ${FIRST.toLocaleString("en-US")} bytes verified`);
        assert.equal(await folded(serving(block)), `Serving now: ${MODELS[0].name}.`);
        const installed = stream[stream.length - 1].update;
        assert.equal(installed.case, "installed");
        if (installed.case !== "installed") return;
        holdFiles(installed.value.dir, c.entry(POTION));

        const scores = (): Promise<string[]> => first.locator("table.ms-scores .ms-cos").allTextContents();
        const line = first.locator("section.ms-result p.ms-line");
        const table = LESSON.table("Install the first model");
        assert.deepEqual(table.map((r) => r[1]), ["0.128", "0.675", "0.058"]);
        assert.deepEqual(await scores(), table.map((r) => r[1]), "the lesson's table of scores");
        says("Sentence 2 is the one about the bet, and it scores highest.");
        assert.equal(await line.textContent(), '"How much money did he bet?" is closest to sentence 2.');
        says("The model turns the question and each of the three sentences into a vector of 256 numbers");
        assert.equal((await logRows(block)).at(-1)?.[3], "4 vectors of 256 numbers");
        const vectors = vectorsOf(fromBinary(ModelInferResponseSchema, await infers[0]), 4);
        assert.deepEqual(vectors.map((v) => v.length), [256, 256, 256, 256]);

        // Another question, as the lesson invites under "Where to go next".
        says("Type **Who was waiting in India?** into the box above the sample and click **Run**. The scores are now 0.076, 0.053 and 0.444. Sentence 3 wins");
        await block.locator(".turbo-lines input").fill("Who was waiting in India?");
        await runBlock(block);
        await first.locator("section.ms-result").waitFor();
        assert.deepEqual(await scores(), ["0.076", "0.053", "0.444"]);
        assert.equal(await line.textContent(), '"Who was waiting in India?" is closest to sentence 3.');
      });
    } finally {
      await stack.close();
    }
  } finally {
    drop(c);
  }
});
