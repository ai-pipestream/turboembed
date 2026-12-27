// The centroids lesson held to its numbers, on the real models it names
// (docs/manual.md, Writing rules): a stack of each test's own serves
// potion-base-8M and potion-multilingual-128M from the folder
// TURBO_E2E_LESSON_BUNDLES names, and every number the lesson states
// about a block is read off the page, or off the block's Rust program,
// or off the server's own trainer. When a number in the lesson stops
// being true, the test that holds it fails and says which. Without the
// folder these tests are skipped, as learn.test.ts skips its own.

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { test } from "node:test";
import { create, fromBinary, toBinary } from "@bufbuild/protobuf";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { ModelInferRequestSchema, ModelInferResponseSchema } from "../src/gen/open_inference_grpc_pb.js";
import { TrainVoronoiCentroidsRequestSchema, VoronoiCentroidArtifactDescriptorSchema } from "../src/gen/turbo_vocabulary_pb.js";
import { vectorsOf } from "../src/vectors.js";
import { counter, fences, hiddenNumbers, lesson, LESSON_TEXT, markdownTable, narration, open, pick, PROSE, run, scrubber, seek, verdicts } from "./centroids-page.js";
import { press, status } from "./lesson-page.js";
import { Stack } from "./stack.js";

// A folder of the real bundles the lessons name, each under its model's name.
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";
const DEVICE = process.env.TURBO_E2E_DEVICE ?? "0";
const BIN = process.env.TURBO_E2E_BIN ?? "";
const SHOTS = process.env.TURBO_E2E_SHOTS ?? "";
/** The model the lesson's numbers are written for. */
const MODEL = "potion-base-8M";
const MODELS = [`bundle=${BUNDLES}/potion-base-8M,device=${DEVICE},sessions=2`, `bundle=${BUNDLES}/potion-multilingual-128M,device=${DEVICE},sessions=2`];
const TRAIN = "/turbo.vocabulary.v1.TurboVocabularyService/TrainVoronoiCentroids";

/** Asserts that the lesson's prose says `words`, line breaks aside. */
function says(words: string): void {
  assert.ok(PROSE.includes(words), `the lesson does not say: ${words}`);
}

/** A real stack, a browser and the lesson open on it with the first block's model picked; closed after `body`. */
async function onLesson(body: (page: Page, blocks: Awaited<ReturnType<typeof lesson>>, stack: Stack) => Promise<void>, options: { admin?: boolean; allow?: string[] } = {}): Promise<void> {
  const stack = await Stack.start({ models: MODELS, ...options });
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 1280, height: 900 }, errors);
    const blocks = await lesson(page, stack.url);
    // Two models are served, so the blocks that name none offer both: the lesson says to choose potion-base-8M.
    assert.deepEqual(await blocks.first.locator("select option").evaluateAll((os) => os.map((o) => (o as HTMLOptionElement).value)), [MODEL, "potion-multilingual-128M"]);
    await pick(blocks.first, MODEL);
    await pick(blocks.kmeans, MODEL);
    says("If a **Model** menu appears, choose `potion-base-8M` to follow the numbers in this lesson.");
    await body(page, blocks, stack);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
    await stack.close();
  }
}

/**
 * What the command a block shows prints, typed into a shell as a reader
 * would: the built example stands in for `cargo run`, and the test's own
 * server for the lesson's.
 */
function typed(shown: string, example: string, server: string): Promise<string> {
  const start = `cargo run -p turbo-manual-examples --example ${example} --`;
  assert.ok(shown.startsWith(start), shown);
  const line = `"${BIN}/examples/${example}"${shown.slice(start.length)} --server ${server}`;
  return new Promise((resolve, reject) => {
    const child = spawn("sh", ["-c", line], { stdio: ["ignore", "pipe", "pipe"] });
    const [out, err] = [[] as string[], [] as string[]];
    const text = new TextDecoder();
    child.stdout?.on("data", (d) => out.push(text.decode(d)));
    child.stderr?.on("data", (d) => err.push(text.decode(d)));
    child.once("exit", (code) => (code === 0 ? resolve(out.join("")) : reject(new Error(`${line}: exit ${code}: ${err.join("")}`))));
  });
}

/** The model's own vectors for `texts`, one each, by ModelInfer on the same stack. */
async function embedded(stack: Stack, texts: string[]): Promise<number[][]> {
  const encoder = new TextEncoder();
  const request = create(ModelInferRequestSchema, {
    modelName: MODEL,
    inputs: [{ name: "texts", datatype: "BYTES", shape: [BigInt(texts.length)], contents: { bytesContents: texts.map((t) => encoder.encode(t)) } }],
  });
  const inferred = await fetch(`${stack.url}/inference.GRPCInferenceService/ModelInfer`, {
    method: "POST",
    headers: { "content-type": "application/proto", "connect-protocol-version": "1" },
    body: toBinary(ModelInferRequestSchema, request),
  });
  assert.equal(inferred.status, 200, `ModelInfer answered HTTP ${inferred.status}`);
  return vectorsOf(fromBinary(ModelInferResponseSchema, new Uint8Array(await inferred.arrayBuffer())), texts.length);
}

/** The values a command passes, each `'...'` in it, in order. */
const quoted = (command: string): string[] => [...command.matchAll(/'([^']*)'/g)].map((m) => m[1]);

/** The command under "The same call in Rust" of a block. */
async function command(block: Locator): Promise<string> {
  const call = block.locator("details.turbo-call");
  if (!(await call.evaluate((d) => (d as HTMLDetailsElement).open))) await call.locator("summary").click();
  return (await call.locator(".turbo-rust p code").textContent()) ?? "";
}

/** The k-means block's summary of the seeds compared, after pressing Compare. */
async function compared(kmeans: Locator): Promise<string> {
  await kmeans.locator("button.turbo-seed-many").click();
  const note = kmeans.locator(".turbo-seeds p.turbo-note");
  await note.waitFor();
  return (await note.textContent()) ?? "";
}

const caption = (kmeans: Locator): Locator => kmeans.locator("table.turbo-cells caption");

test("the first block's tables are the lesson's tables, cell for cell, on potion-base-8M", { skip: !BUNDLES }, async () => {
  await onLesson(async (page, { first }) => {
    await run(first);
    assert.match((await first.locator(".turbo-where").textContent()) ?? "", /^potion-base-8M answered on CPU.*: 18 vectors of 256 numbers each, each of length 1\.$/);
    says("The model's ball has 256 dimensions.");
    // Read the scores: a row for each new sentence.
    const lessonRows = markdownTable("Read the scores");
    const pageRows = await verdicts(first);
    assert.equal(pageRows.length, lessonRows.length);
    assert.deepEqual(await hiddenNumbers(first), [], "every new sentence's number can be read on the globe");
    lessonRows.forEach((want, i) => {
      const got = pageRows[i];
      assert.deepEqual([got.text, ...got.cosines, got.label, got.probability], want, `row ${i + 1} of the table under "Read the scores"`);
    });
    // See why the average is shorter: a row for each centroid.
    const centroids = await first.locator(".turbo-centroids table.turbo-matrix").nth(1).locator("tr").evaluateAll((rows) =>
      rows.slice(1).map((r) => [r.querySelector("th")?.textContent ?? "", ...[...r.querySelectorAll("td")].slice(0, 3).map((c) => c.textContent ?? "")]),
    );
    assert.deepEqual(centroids, markdownTable("See why the average is shorter"), `the table under "See why the average is shorter"`);
    if (SHOTS) await first.screenshot({ path: `${SHOTS}/learn-centroids-real.png` });
    assert.equal(await page.locator("li.lesson-need.unmet").count(), 0);
  });
});

test("every number the lesson's prose states about the first block is on the page", { skip: !BUNDLES }, async () => {
  await onLesson(async (_page, { first }, stack) => {
    await run(first);
    // The average of the sea examples, in the narration of frame 2.
    await seek(first, 1);
    const average = (await narration(first).textContent()) ?? "";
    assert.match(average, /^Add the 4 vectors of sea and divide by 4\. The average lies inside the globe: its length is 0\.674, not 1/);
    says("It lands inside the globe, 0.674 of the way from the centre to the surface.");
    says("Every example has length 1, yet the sea average has length 0.674.");
    // The formula of the next section, with the sea examples' own figures.
    assert.equal(((1 + 3 * 0.273) / 4).toFixed(3), "0.455");
    assert.equal(Math.sqrt((1 + 3 * 0.273) / 4).toFixed(3), "0.674");
    says("So `(1 + 3 × 0.273) / 4` is 0.455, and its square root is 0.674.");
    // The waves sentence: 0.320 for sea against 0.036 for money.
    const rows = await verdicts(first);
    assert.deepEqual([rows[0].cosines[0], rows[0].cosines[2]], ["0.320", "0.036"]);
    says("still scores 0.320 for sea against 0.036 for money.");
    // The ship sentence's average cosine with the four money examples, 0.322, and the elephant's cosine with
    // the example it is closest to, the buffalo, 0.135: from the model's own vectors, which have length 1.
    const setting = async (name: string): Promise<string[]> => ((await first.getAttribute(`data-set-${name}`)) ?? "").split("\n");
    const examples = (await setting("example")).map((line) => line.slice(line.indexOf(":") + 1).trim());
    const vectors = await embedded(stack, [...examples, ...(await setting("text"))]);
    const cosine = (i: number, j: number): number => vectors[i].reduce((sum, x, d) => sum + x * vectors[j][d], 0);
    assert.equal(vectors.length, 18);
    assert.equal(((cosine(15, 8) + cosine(15, 9) + cosine(15, 10) + cosine(15, 11)) / 4).toFixed(3), "0.322");
    const elephant = examples.map((_, i) => cosine(17, i));
    const closest = elephant.indexOf(Math.max(...elephant));
    assert.deepEqual([examples[closest], elephant[closest].toFixed(3)], ["A herd of buffalo stopped the train for three hours.", "0.135"]);
    says("Even the example it is closest to, the herd of buffalo that stopped the train, has a cosine of only 0.135 with it.");
    const own = await first.locator("details.turbo-more table tr").evaluateAll((trs) => trs.slice(1).map((r) => r.querySelector("td.cell")?.textContent ?? ""));
    assert.equal(own.length, 12);
    says("The sentence about the ship Fogg bought averages 0.322 with the four money examples, and 0.322 / 0.714 = 0.451, its cosine in the first table.");
    assert.equal((0.322 / 0.714).toFixed(3), "0.451");
    // The fourth row: sea second at 0.200, money at 0.451, the highest cosine of the table.
    assert.deepEqual([rows[3].cosines[0], rows[3].cosines[2]], ["0.200", "0.451"]);
    const highest = Math.max(...rows.flatMap((r) => r.cosines.map(Number)));
    assert.equal(highest.toFixed(3), "0.451");
    says("sea is its second choice at 0.200. Money wins with 0.451, the highest cosine in the table");
    // The softmax of the waves sentence, worked by hand from the cosines the page shows.
    const powers = rows[0].cosines.map((c) => Math.exp(Number(c) / 0.1).toFixed(1));
    assert.deepEqual(powers, ["24.5", "7.2", "1.4"]);
    assert.equal(powers.reduce((sum, p) => sum + Number(p), 0).toFixed(1), "33.1");
    assert.equal((24.5 / 33.1).toFixed(2), "0.74");
    assert.equal(rows[0].probability, "0.739");
    says("e to the power 3.20 is 24.5, e to the 1.97 is 7.2 and e to the 0.36 is 1.4. They add up to 33.1, so the probability of sea is 24.5 / 33.1, or 0.74. The table shows 0.739");
    // The sledge: 0.801 for sea, and wrong.
    assert.deepEqual([rows[4].label, rows[4].probability], ["sea", "0.801"]);
    says("The sledge has 0.801 for sea, and it is wrong.");
    // The elephant: 0.136 for rail, hardly ahead of sea at 0.116, and a probability of 0.474.
    assert.deepEqual([rows[5].cosines[1], rows[5].cosines[0], rows[5].label, rows[5].probability], ["0.136", "0.116", "no label", "0.474"]);
    says("Its best cosine is 0.136, for rail, hardly ahead of sea at 0.116.");
    says("The elephant's 0.474 for rail looks like a weak vote for rail.");
    // The page starts the threshold at 0.15 and the temperature at 0.1.
    assert.deepEqual(await first.locator(".turbo-dials output").allTextContents(), ["0.1", "0.15"]);
    says("The page starts the threshold at 0.15.");
    // Temperature at its lowest and at its highest: the waves sentence's probability.
    const heat = first.locator(".turbo-dials input[type=range]").nth(0);
    await heat.fill("0");
    assert.equal(await first.locator(".turbo-dials output").nth(0).textContent(), "0.01");
    assert.equal((await verdicts(first))[0].probability, "1.000");
    await heat.fill("100");
    assert.equal(await first.locator(".turbo-dials output").nth(0).textContent(), "1");
    assert.equal((await verdicts(first))[0].probability, "0.379");
    says("At 0.01 the waves sentence's probability for sea is 1.000. At 1 it is 0.379, barely more than a third.");
    await heat.fill("50");
    assert.equal(await first.locator(".turbo-dials output").nth(0).textContent(), "0.1");
    // Threshold at 0.25: the wager sentence, at 0.238, loses its label, and the others keep theirs.
    const labels = rows.map((r) => r.label);
    await first.locator(".turbo-dials input[type=range]").nth(1).fill("0.25");
    const raised = await verdicts(first);
    assert.equal(raised[2].label, "no label");
    assert.equal(raised[2].cosines[2], "0.238");
    assert.deepEqual(raised.map((r) => r.label), labels.map((l, i) => (i === 2 ? "no label" : l)));
    says("Move the **Threshold** slider to 0.25 and the wager sentence, at 0.238, loses its label too.");
    // At the threshold's top, 0.6, no sentence keeps a label: the highest cosine of the table is 0.451.
    await first.locator(".turbo-dials input[type=range]").nth(1).fill("0.6");
    assert.deepEqual((await verdicts(first)).map((r) => r.label), rows.map(() => "no label"));
    await first.locator(".turbo-dials input[type=range]").nth(1).fill("0");
    assert.equal((await verdicts(first)).filter((r) => r.label === "no label").length, 0, "at a threshold of 0 every sentence has a label");
    // With runners in place of with sails, the sledge is rail, at 0.250.
    const texts = first.locator("textarea").nth(1);
    const lines = await texts.inputValue();
    assert.ok(lines.includes("A sledge with sails carried them"));
    await texts.fill(lines.replace("with sails", "with runners"));
    await run(first);
    const runners = (await verdicts(first))[4];
    assert.equal(runners.text, "A sledge with runners carried them across the snow to Omaha.");
    assert.deepEqual([runners.label, runners.cosines[1]], ["rail", "0.250"]);
    says("Replace `with sails` by `with runners` and click **Run**: the row changes to rail, at 0.250.");
  });
});

test("the k-means block with seed 4 plays the run the lesson tells, and the seeds compare as it says", { skip: !BUNDLES }, async () => {
  await onLesson(async (_page, { kmeans }) => {
    await run(kmeans);
    assert.equal(await counter(kmeans).textContent(), "Frame 1 of 11");
    assert.equal(await scrubber(kmeans).getAttribute("max"), "10");
    // Seed 4 starts on the train leaving Bombay, the Rangoon dropping anchor and the crew burning the masts.
    await seek(kmeans, 1);
    await kmeans.locator(".turbo-globe svg g.pin").nth(2).waitFor();
    const starts = await kmeans.locator(".turbo-globe svg g.pin").evaluateAll((gs) => gs.map((g) => g.getAttribute("aria-label") ?? ""));
    assert.deepEqual(starts.map((s) => /starts at "(.*)"$/.exec(s)?.[1]), [
      "The train left Bombay station at eight in the evening.",
      "The Rangoon dropped anchor in Hong Kong harbour.",
      "The crew burned the masts and cabins to keep up steam.",
    ]);
    says("Seed 4 starts on the train leaving Bombay, the Rangoon dropping anchor and the crew burning the masts");
    // Iteration 1 assigns 12, 8 and 4; iteration 7 moves only the Rangoon sentence; iteration 8 changes nothing.
    await seek(kmeans, 2);
    assert.match((await narration(kmeans).textContent()) ?? "", /That makes clusters of 12, 8 and 4\.$/);
    says("Iteration 1 assigns 12, 8 and 4 sentences to the three centroids.");
    await seek(kmeans, 9);
    assert.match((await narration(kmeans).textContent()) ?? "", /^Iteration 7: the centroids moved, so one sentence is now nearer another centroid and changes cluster: "The Rangoon dropped anchor/);
    says("In iteration 7 the Rangoon sentence itself is the last to leave it for the ships.");
    await seek(kmeans, 10);
    const last = (await narration(kmeans).textContent()) ?? "";
    assert.match(last, /^Iteration 8 changes nothing, so the run stops\. Clusters of 9, 7 and 8; mean cosine 0\.584: /);
    says("Iteration 8 changes nothing, so the run stops with clusters of 9, 7 and 8 sentences.");
    says("The run ends with a **mean cosine** of 0.584.");
    // The clusters: the banknotes sit with the trains in cell_0 at 0.332, the lowest cosine of the table.
    assert.match((await caption(kmeans).textContent()) ?? "", /^Seed 4: clusters of 9, 7 and 8, mean cosine 0\.584, after 8 iterations\./);
    const cells = await kmeans.locator("table.turbo-cells tr:has(td)").evaluateAll((rows) => rows.map((r) => [...r.children].map((c) => c.textContent ?? "")));
    assert.equal(cells.length, 24);
    const banknotes = cells.find((r) => r[2] === "He packed the banknotes into a carpet bag.");
    assert.deepEqual(banknotes, ["cell_0", "0.332", "He packed the banknotes into a carpet bag."]);
    assert.equal(Math.min(...cells.map((r) => Number(r[1]))).toFixed(3), "0.332");
    assert.deepEqual(cells.filter((r) => r[0] === "cell_0").map((r) => r[2]).slice(0, 2), ["The train left Bombay station at eight in the evening.", "The railway ended in the jungle, fifty miles short of Allahabad."]);
    says("`He packed the banknotes into a carpet bag.` sits with the trains at a cosine of 0.332, the lowest in the table.");
    // Compare seeds 1 to 50: only seed 46 reaches the best, 0.588; the lowest is 0.495, at seed 42.
    const three = await compared(kmeans);
    assert.match(three, /^Of the 50 seeds, 1 reaches the best mean cosine, 0\.588: seed 46\. The lowest is 0\.495\./);
    says("Only seed 46 reaches the best figure, 0.588.");
    const lowest = await kmeans.locator(".turbo-seeds details table tr").evaluateAll((rows) => rows.slice(1).map((r) => [...r.children].map((c) => c.textContent ?? "")));
    const least = lowest.reduce((a, b) => (Number(b[1]) < Number(a[1]) ? b : a));
    assert.deepEqual(least.slice(0, 2), ["42", "0.495"]);
    says("Seed 42 is the lowest at 0.495");
    assert.equal(await kmeans.locator(".turbo-seed-bars button.turbo-seed.best").count(), 1);
    // Seed 46's bar: clusters of 8, 8 and 8.
    await kmeans.locator(".turbo-seed-bars button.turbo-seed").nth(45).click();
    assert.match((await caption(kmeans).textContent()) ?? "", /^Seed 46: clusters of 8, 8 and 8, mean cosine 0\.588/);
    says("Click its bar: the clusters are 8, 8 and 8");
    const cells46 = await kmeans.locator("table.turbo-cells tr:has(td)").evaluateAll((rows) => rows.map((r) => [...r.children].map((c) => c.textContent ?? "")));
    const banknotes46 = cells46.find((r) => r[2] === "He packed the banknotes into a carpet bag.")?.[0];
    const money46 = cells46.find((r) => r[2] === "The judge set bail at a thousand pounds each.")?.[0];
    assert.equal(banknotes46, money46, "with seed 46 the banknotes are among the money");
    // Four clusters and two: the best mean cosine over the 50 seeds.
    const clusterBox = kmeans.locator(".turbo-seed-row input[type=number]").nth(1);
    const best = async (k: string): Promise<string> => {
      await clusterBox.fill(k);
      return /the best mean cosine, (\d\.\d{3})/.exec(await compared(kmeans))?.[1] ?? "";
    };
    assert.equal(await best("4"), "0.625");
    assert.match((await caption(kmeans).textContent()) ?? "", /clusters of \d+, \d+, \d+ and \d+/);
    await clusterBox.fill("0");
    await kmeans.locator("button.turbo-seed-many").click();
    assert.match((await kmeans.locator(".turbo-seed-row .turbo-error").textContent()) ?? "", /Clusters is a whole number/);
    assert.equal(await kmeans.locator(".turbo-seed").count(), 0);
    assert.equal(await best("2"), "0.513");
    says("The best mean cosine over the 50 seeds is 0.513 for two clusters, 0.588 for three and 0.625 for four.");
  });
});

test("the lesson's Rust programs print what the lesson says they print", { skip: !BUNDLES }, async () => {
  await onLesson(async (_page, { first, kmeans }, stack) => {
    // The centroids program with the first block's own settings: the lesson's command, and its output exactly.
    const shown = await command(first);
    const [lessonCommand] = fences("Optional: run it from a terminal", "sh");
    assert.deepEqual(quoted(shown).filter((v) => v !== MODEL).sort(), quoted(lessonCommand).sort(), "the lesson's command passes what the block's does");
    assert.ok(shown.endsWith(` --model '${MODEL}'`) && lessonCommand.includes(`--model ${MODEL} `));
    const printed = await typed(shown, "centroids", stack.grpc);
    const [centroidsOut, kmeansOut] = fences("Optional: run it from a terminal", "text");
    assert.equal(printed, centroidsOut, "the centroids program prints what the lesson shows");
    // The k-means program with the k-means block's settings: its last two lines are the lesson's two.
    const kmeansCommand = await command(kmeans);
    assert.match(kmeansCommand, /^cargo run -p turbo-manual-examples --example kmeans -- --k '3' --seed '4' --restarts '50' --text /);
    const lines = (await typed(kmeansCommand, "kmeans", stack.grpc)).trimEnd().split("\n");
    assert.deepEqual(lines.slice(-2), kmeansOut.trimEnd().split("\n"), "the k-means program's last two lines");
    assert.equal(lines.filter((l) => l.includes("He packed the banknotes")).length, 1);
  });
});

test("the multilingual block's table is the lesson's, and potion-base-8M points the French wager nowhere", { skip: !BUNDLES }, async () => {
  await onLesson(async (_page, { first, languages }) => {
    assert.equal(await languages.getAttribute("data-turbo-live"), "on");
    assert.equal(await languages.locator("select").count(), 0, "the block names its model");
    await run(languages);
    assert.match((await languages.locator(".turbo-where").textContent()) ?? "", /^potion-multilingual-128M answered on CPU/);
    const want = markdownTable("Optional: label sentences in other languages");
    const got = await verdicts(languages);
    assert.equal(got.length, want.length);
    assert.deepEqual(await hiddenNumbers(languages), [], "every new sentence's number can be read on the globe");
    want.forEach((row, i) => {
      const g = got[i];
      // The lesson shortens a long sentence with "...": it is matched by its beginning.
      const text = row[0].endsWith(" ...") && g.text.startsWith(row[0].slice(0, -4)) ? row[0] : g.text;
      assert.deepEqual([text, ...g.cosines, g.label, g.probability], row, `row ${i + 1} of the table under "Optional: label sentences in other languages"`);
    });
    says("The Japanese train scores 0.518 for rail and the Chinese typhoon 0.465 for sea, both higher than any cosine in the first table.");
    // The wager pasted into the first block, on potion-base-8M.
    const wager = (await languages.getAttribute("data-set-text"))?.split("\n")[0] ?? "";
    assert.match(wager, /^Je parie vingt mille livres/);
    await first.locator("textarea").nth(1).fill(wager);
    await run(first);
    assert.match((await first.locator(".turbo-where").textContent()) ?? "", /^potion-base-8M answered/);
    const french = await verdicts(first);
    assert.equal(french.length, 1);
    assert.deepEqual(french[0].cosines, ["0.006", "-0.030", "-0.007"]);
    says("Its cosines are 0.006, -0.030 and -0.007.");
  });
});

test("the server's own trainer answers TrainVoronoiCentroids for the 24 sentences with seed 4 as the lesson quotes", { skip: !BUNDLES }, async () => {
  await onLesson(
    async (_page, { kmeans }, stack) => {
      // The 24 sentences of the k-means block, through ModelInfer on the same stack.
      const texts = ((await kmeans.getAttribute("data-set-text")) ?? "").split("\n");
      assert.equal(texts.length, 24);
      const vectors = await embedded(stack, texts);
      // The header as the lesson writes it, then one batch of every vector.
      const [header] = fences("Optional: train centroids on the server", "json");
      const h = (JSON.parse(header) as { header: { model_id: string; dim: number; num_centroids: number; seed: number; tag_set_name: string; temperature: number } }).header;
      assert.equal(h.dim, vectors[0].length);
      const frame = (message: Uint8Array): Uint8Array => {
        const out = new Uint8Array(5 + message.length);
        new DataView(out.buffer).setUint32(1, message.length, false);
        out.set(message, 5);
        return out;
      };
      const messages = [
        create(TrainVoronoiCentroidsRequestSchema, { frame: { case: "header", value: { modelId: h.model_id, dim: h.dim, numCentroids: h.num_centroids, seed: BigInt(h.seed), tagSetName: h.tag_set_name, temperature: h.temperature } } }),
        create(TrainVoronoiCentroidsRequestSchema, { frame: { case: "batch", value: { values: vectors.flat() } } }),
      ].map((m) => frame(toBinary(TrainVoronoiCentroidsRequestSchema, m)));
      const body = new Uint8Array(messages.reduce((n, m) => n + m.length, 0));
      messages.reduce((at, m) => (body.set(m, at), at + m.length), 0);
      const trained = await fetch(`${stack.url}/upload${TRAIN}`, { method: "PUT", headers: { "content-type": "application/octet-stream" }, body });
      assert.equal(trained.status, 200, `TrainVoronoiCentroids answered HTTP ${trained.status}: ${trained.headers.get("grpc-message")}`);
      const answer = fromBinary(VoronoiCentroidArtifactDescriptorSchema, new Uint8Array(await trained.arrayBuffer()));
      // The answer the lesson quotes, as grpcurl prints it.
      const quotedAnswer = JSON.parse(fences("Optional: train centroids on the server", "json")[1]) as { modelId: string; dim: number; numCentroids: number; sampleCount: string; meanCosine: number; clusterCounts: string[] };
      assert.deepEqual(answer.clusterCounts.map(String), quotedAnswer.clusterCounts);
      assert.deepEqual(quotedAnswer.clusterCounts, ["9", "7", "8"]);
      assert.equal(answer.meanCosine, quotedAnswer.meanCosine);
      assert.equal(answer.meanCosine.toFixed(3), "0.584", "the 0.584 the page reaches");
      assert.deepEqual([answer.modelId, answer.dim, answer.numCentroids, String(answer.sampleCount)], [quotedAnswer.modelId, quotedAnswer.dim, quotedAnswer.numCentroids, quotedAnswer.sampleCount]);
      says("`clusterCounts` and `meanCosine` are the clusters of 9, 7 and 8 and the 0.584 you watched the page reach.");
    },
    { admin: true, allow: [TRAIN] },
  );
});

test("a zero vector names the example or the new sentence and leaves no prediction", { skip: !BUNDLES }, async () => {
  await onLesson(async (_page, { first }) => {
    const examples = first.locator("textarea").nth(0);
    const texts = first.locator("textarea").nth(1);
    await examples.fill("sea: boats\nsea: フォッグ\nrail: trains");
    await texts.fill("boats");
    await press(first);
    assert.match((await status(first).textContent()) ?? "", /example 2 has no direction/);
    await examples.fill("sea: boats\nrail: trains");
    await texts.fill("フォッグ");
    await press(first);
    assert.match((await status(first).textContent()) ?? "", /new sentence 1 has no direction/);
    assert.equal(await first.locator(".turbo-answer table").count(), 0);
  });
});
