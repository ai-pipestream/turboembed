// The lesson "Embeddings and similarity" held to its numbers, on the
// real models it names (docs/manual.md, Writing rules): a stack of each
// test's own serves potion-base-8M and potion-multilingual-128M from the
// folder TURBO_E2E_LESSON_BUNDLES names, and every number the lesson
// states about a block is read off the page, or off the block's Rust
// program, or off the server's own ModelMetadata. Each is also found in
// the lesson's text, so neither can change alone: when a number in the
// lesson stops being true, the test that holds it fails and says which.
// Without the folder these tests are skipped, as learn.test.ts skips its
// own.

import assert from "node:assert/strict";
import { test } from "node:test";
import { create, fromBinary, toBinary } from "@bufbuild/protobuf";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { ModelMetadataRequestSchema, ModelMetadataResponseSchema } from "../src/gen/open_inference_grpc_pb.js";
import { boxes, htmlTable, lessonText, narration, narrations, offered, open, openLesson, pick, pointed, press, quoted, run, seek, shownCommand, status, typedCommand, type Find } from "./lesson-page.js";
import { Stack } from "./stack.js";

// A folder of the real bundles the lessons name, each under its model's name.
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";
const DEVICE = process.env.TURBO_E2E_DEVICE ?? "0";
const BIN = process.env.TURBO_E2E_BIN ?? "";
const SHOTS = process.env.TURBO_E2E_SHOTS ?? "";
/** The model the lesson's numbers are written for, and the one its last part adds. */
const MODEL = "potion-base-8M";
const MULTI = "potion-multilingual-128M";
const MODELS = [`bundle=${BUNDLES}/potion-base-8M,device=${DEVICE},sessions=2`, `bundle=${BUNDLES}/potion-multilingual-128M,device=${DEVICE},sessions=2`];
const PATH = "/learn/vectors/embeddings-and-similarity";
const LESSON = lessonText(PATH);
const says = LESSON.says;
/** The frames of the cosine figure: the bars, the products, eight groups, the cosine, the sorted products. */
const COSINE_FRAMES = 12;

interface Blocks {
  nearest: Locator;
  cosine: Locator;
  embed: Locator;
  languages: Locator;
}

/** A real stack, a browser and the lesson open on it with potion-base-8M picked wherever a block offers a choice; closed after `body`. */
async function onLesson(body: (page: Page, blocks: Blocks, stack: Stack) => Promise<void>): Promise<void> {
  const stack = await Stack.start({ models: MODELS });
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 1280, height: 900 }, errors);
    const find: Find = await openLesson(page, stack.url, PATH, 4);
    const blocks = { nearest: find("nearest", 0), cosine: find("cosine"), embed: find("embed"), languages: find("nearest", 1) };
    // Two models are served, so the blocks that name none offer both: the lesson says to choose potion-base-8M.
    for (const block of [blocks.nearest, blocks.cosine, blocks.embed]) {
      assert.deepEqual(await offered(block), [MODEL, MULTI]);
      await pick(block, MODEL);
    }
    says("If a **Model** menu appears, choose `potion-base-8M` to follow the numbers in this lesson.");
    await body(page, blocks, stack);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
    await stack.close();
  }
}

/** The ranking table of a `run nearest` block: rank, sentence, cosine and angle per row. */
const ranking = (block: Locator): Promise<string[][]> => htmlTable(block.locator("table.turbo-nearest-table"));
/** The note over a block's answer that names the model and the vectors. */
const note = async (block: Locator): Promise<string> => (await block.locator(".turbo-answer .turbo-where").textContent()) ?? "";
/** The settings of the lesson's `turbo run` blocks, in order: each line `key: value`. */
const SETTINGS = [...LESSON.text.matchAll(/```turbo run \S+\n([\s\S]*?)```/g)].map((m) => m[1].split("\n").filter(Boolean));
const valuesOf = (block: number, key: string): string[] => SETTINGS[block].filter((l) => l.startsWith(`${key}: `)).map((l) => l.slice(key.length + 2));
const QUERY = valuesOf(0, "query")[0];
const TEXTS = valuesOf(0, "text");
const FOGG = TEXTS.findIndex((t) => t.startsWith("Mr. Fogg"));
const MONGOLIA = TEXTS.findIndex((t) => t.startsWith("The Mongolia"));
/** The row of a ranking whose sentence starts with `start`: rank, sentence, cosine, angle. */
const row = (rows: string[][], start: string): string[] => rows.find((r) => r[1].startsWith(start)) ?? [];

/** The two counts the products frame gives: how many are positive, and how many negative. */
function counts(said: string): [number, number] {
  const m = /(\d+) products? (?:is|are) positive, .* and (\d+) (?:is|are) negative\.$/.exec(said);
  if (!m) throw new Error(`the products frame does not give its counts: ${said}`);
  return [Number(m[1]), Number(m[2])];
}

/** Replaces a `run nearest` block's query, runs it and gives its ranking. */
async function ask(block: Locator, query: string): Promise<string[][]> {
  await boxes(block).nth(0).fill(query);
  await run(block);
  return ranking(block);
}

/** Replaces the cosine block's two lines, runs it and gives every frame's narration and the eight parts. */
async function summed(cosine: Locator, lines?: string[]): Promise<{ said: string[]; parts: string[][] }> {
  if (lines) await boxes(cosine).fill(lines.join("\n"));
  await run(cosine);
  assert.match(await note(cosine), /^potion-base-8M answered( on .*)?: 2 vectors of 256 numbers each, each of length 1\.$/);
  const said = await narrations(cosine);
  assert.equal(said.length, COSINE_FRAMES);
  return { said, parts: await htmlTable(cosine.locator("table.turbo-sum-parts")) };
}

/** The matrix of the embed block, row by row. */
const matrix = (embed: Locator): Promise<string[][]> =>
  embed.locator("table.turbo-matrix tr").evaluateAll((trs) => trs.slice(1).map((r) => [...r.querySelectorAll("td.cell")].map((c) => c.textContent ?? "")));

test("the first block's ranking is the lesson's table, cell for cell, on potion-base-8M, and its frames say the lesson's angles", { skip: !BUNDLES }, async () => {
  await onLesson(async (_page, { nearest }) => {
    await run(nearest);
    assert.match(await note(nearest), /^potion-base-8M answered( on .*)?: 8 vectors of 256 numbers each, each of length 1\.$/);
    says("gets eight vectors back, each a list of 256 numbers.");
    says("Each of these eight vectors is **normalized**: it has length 1, which means that the squares of its 256 numbers add up to 1.");
    // One dimension is the angle from the top; the side is a summary of the rest.
    const width = Number(/: 8 vectors of (\d+) numbers each/.exec(await note(nearest))?.[1]);
    says(`Which side of the globe a dot is on is only a rough summary of the other ${width - 1} dimensions`);
    const rows = await ranking(nearest);
    assert.deepEqual(rows, LESSON.table("Read the ranking"), `the table under "Read the ranking"`);
    // The frames where Fogg and the Mongolia land.
    await seek(nearest, 1 + FOGG);
    assert.match((await narration(nearest).textContent()) ?? "", /^"Mr\. Fogg is a tall, .*" lands 41\.6° from the query: cosine 0\.748\.$/);
    // On the 0.75 circle: the cosine the table shows rounds to the circle the globe labels 0.75.
    const labels = nearest.locator(".turbo-globe .ring-label");
    // The circles come in one after the other.
    await labels.nth(3).waitFor({ state: "attached" });
    const circles = await labels.allTextContents();
    assert.deepEqual(circles, ["0.75", "0.5", "0.25", "0"]);
    const foggCosine = row(rows, "Mr. Fogg")[2];
    assert.equal(Number(foggCosine).toFixed(2), circles[0]);
    says(`The Fogg sentence lands 41.6° away, just outside the ${circles[0]} circle: its cosine is ${foggCosine}.`);
    await seek(nearest, 1 + MONGOLIA);
    assert.match((await narration(nearest).textContent()) ?? "", /^"The Mongolia is an iron steamer of 2,800 tons\." lands 94\.3° from the query, beyond the widest circle: cosine -0\.076\.$/);
    says("The Mongolia lands 94.3° away, just beyond the widest one.");
    // The last frame and the prose name the same ranks.
    await seek(nearest, TEXTS.length + 1);
    assert.match((await narration(nearest).textContent()) ?? "", /^The nearest is "Mr\. Fogg .*" at 0\.748\. The next is "Passepartout .*" at 0\.273, and the other 5 are at 0\.174 or less\.$/);
    const [fogg, passepartout, mongolia, strand] = [row(rows, "Mr. Fogg"), row(rows, "Passepartout"), row(rows, "The Mongolia"), row(rows, "James Strand")];
    assert.deepEqual([fogg[0], fogg[2]], ["1", "0.748"]);
    says("Mr. Fogg is first at 0.748, far ahead of everyone else.");
    assert.deepEqual([passepartout[0], passepartout[2]], ["2", "0.273"]);
    says("Passepartout is second at 0.273");
    assert.deepEqual([mongolia[0], mongolia[2]], [String(TEXTS.length), "-0.076"]);
    says("The Mongolia is last at -0.076.");
    assert.deepEqual([strand[0], strand[2]], ["5", "0.071"]);
    says("Now look at rank 5. In Verne's story James Strand is the robber. His sentence scores 0.071");
    // The circles the frames and the lesson name.
    assert.match((await narrations(nearest))[0], /Every point on a circle has the same cosine to the query: 0\.75, 0\.5, 0\.25 and, on the widest, 0\.$/);
    says("Every point on a circle has the same cosine to the query: 0.75, 0.5, 0.25 and, on the widest, 0.");
    if (SHOTS) await nearest.screenshot({ path: `${SHOTS}/learn-similarity-nearest-real.png` });
  });
});

test("on the finished globe the pointer on the middle of each of the seven dots reads that dot's sentence and lights that dot's row", { skip: !BUNDLES }, async () => {
  await onLesson(async (page, { nearest }) => {
    await run(nearest);
    await seek(nearest, TEXTS.length + 1);
    // The globe turns to the last frame's view; then nothing moves.
    await page.mouse.move(2, 2);
    await page.waitForTimeout(2500);
    says("Point at a dot to read its sentence, or at a row of the table to find its dot.");
    says("**The ranking.** The dots are numbered, nearest first.");
    const dots = nearest.locator(".turbo-globe svg g.dot");
    assert.equal(await dots.count(), TEXTS.length);
    const seen = new Set<string>();
    for (let i = 0; i < TEXTS.length; i++) {
      const dot = dots.nth(i);
      const box = await dot.locator("circle.mark").boundingBox();
      if (!box) throw new Error(`dot ${i + 1} has no mark on the page`);
      await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
      const label = (await dot.getAttribute("aria-label")) ?? "";
      const tag = ((await dot.locator("text.tag").textContent()) ?? "").trim();
      const sentence = TEXTS.find((t) => label.includes(t)) ?? "";
      assert.ok(sentence, `dot ${i + 1} reads no sentence of the block: ${label}`);
      assert.equal((await pointed(nearest).textContent()) ?? "", label, `the pointer on the middle of the dot tagged ${tag}`);
      assert.ok(label.startsWith(`Rank ${tag} of ${TEXTS.length}: `), label);
      assert.match((await dot.getAttribute("class")) ?? "", /(^| )lit( |$)/, `the dot tagged ${tag} is lit`);
      const lit = await nearest.locator("table.turbo-nearest-table tr.lit").evaluateAll((rows) => rows.map((r) => [...r.children].map((c) => (c.textContent ?? "").trim())));
      assert.equal(lit.length, 1, `one row is lit for the dot tagged ${tag}`);
      assert.deepEqual([lit[0][0], lit[0][1]], [tag, sentence], `the row of the dot tagged ${tag}`);
      seen.add(sentence);
    }
    assert.equal(seen.size, TEXTS.length, "every dot read once");
  });
});

test("without `cheerful` Passepartout drops to 0.170 and third place, just behind the clergyman's 0.174", { skip: !BUNDLES }, async () => {
  await onLesson(async (_page, { nearest }) => {
    says("One word puts him there. `cheerful` says what a man is like");
    says("Delete it from his sentence and click **Run**: he drops to 0.170 and third place, just behind the clergyman's 0.174.");
    const texts = boxes(nearest).nth(1);
    const lines = (await texts.inputValue()).split("\n");
    assert.deepEqual(lines, TEXTS);
    const edited = lines.map((l) => (l.startsWith("Passepartout") ? l.replace("cheerful ", "") : l));
    assert.equal(edited.filter((l, i) => l !== lines[i]).length, 1, "one word out of one sentence");
    await texts.fill(edited.join("\n"));
    await run(nearest);
    const rows = await ranking(nearest);
    const [passepartout, clergyman] = [row(rows, "Passepartout"), row(rows, "The Reverend")];
    assert.deepEqual([passepartout[0], passepartout[1], passepartout[2]], ["3", "Passepartout is a French servant with tousled brown hair.", "0.170"]);
    assert.deepEqual([clergyman[0], clergyman[2]], ["2", "0.174"]);
    // The others keep the lesson's cosines.
    assert.deepEqual([row(rows, "Mr. Fogg")[0], row(rows, "Mr. Fogg")[2]], ["1", "0.748"]);
  });
});

test("asked who robbed the Bank of England, the first block puts James Strand first at 0.697 and Mr. Fogg last at 0.033", { skip: !BUNDLES }, async () => {
  await onLesson(async (_page, { nearest }) => {
    const query = "Who robbed the Bank of England?";
    says(`replace the description with \`${query}\` and click **Run**.`);
    const rows = await ask(nearest, query);
    assert.deepEqual(rows[0].slice(1, 3), ["James Strand robbed the Bank of England and was arrested in Edinburgh.", "0.697"]);
    assert.deepEqual(rows[rows.length - 1].slice(1, 3), [TEXTS[FOGG], "0.033"]);
    says("James Strand is first at 0.697 and Mr. Fogg last at 0.033.");
  });
});

test("the cosine block adds 187 positive products to 0.778 and 69 negative ones to -0.029, in the lesson's eight parts", { skip: !BUNDLES }, async () => {
  await onLesson(async (page, { cosine }) => {
    const { said, parts } = await summed(cosine);
    assert.deepEqual(valuesOf(1, "text"), [QUERY, TEXTS[FOGG]], "the description and the Fogg sentence");
    says("256 bars for its 256 numbers");
    assert.equal(said[1], "Multiply the two numbers in each dimension. 187 products are positive, where the two numbers have the same sign, and 69 are negative.");
    // "The other 69": the two counts the frame gives make up every dimension the first frame names.
    assert.equal(counts(said[1]).reduce((a, b) => a + b), Number(/^Each sentence came back as (\d+) numbers\./.exec(said[0])?.[1]));
    says("Here 187 products are positive and add up to 0.778. The other 69 are negative and take away 0.029. What is left is the cosine, 0.748");
    assert.deepEqual(parts, LESSON.table("Add up one cosine"), `the table under "Add up one cosine"`);
    says("The first 32 dimensions add 0.355, almost half of the total, and the last 32 add 0.010.");
    assert.ok(Number(parts[0][1]) < Number(parts[7][2]) / 2 && Number(parts[0][1]) > 0.45 * Number(parts[7][2]), `${parts[0][1]} is almost half of ${parts[7][2]}`);
    // The middle column, each row rounded on its own, adds up to 0.749 while the total reads 0.748.
    const middle = parts.reduce((s, p) => s + Math.round(Number(p[1]) * 1000), 0) / 1000;
    says(`Each row is rounded on its own, which is why the eight numbers in the middle column add up to ${middle.toFixed(3)} and the total reads ${parts[7][2]}.`);
    assert.deepEqual([middle.toFixed(3), parts[7][2]], ["0.749", "0.748"]);
    assert.equal(said[10], "All 256 products add up to 0.748. That sum is the cosine of the two sentences.");
    assert.ok(LESSON.captions[1].endsWith("to their cosine of 0.748."), LESSON.captions[1]);
    says("Where does 0.748 come from? From one sum.");
    // The sorted frame: the 14 largest make half, and the negative ones take away 0.029.
    assert.equal(said[11], "The same products, largest first. The 14 largest alone add up to half of 0.748. The 69 negative ones take away 0.029.");
    // The remaining dimensions: the width the first frame names less the count the sorted frame names.
    const width = Number(/^Each sentence came back as (\d+) numbers\./.exec(said[0])?.[1]);
    const largest = Number(/The (\d+) largest alone/.exec(said[11])?.[1]);
    says(`The ${largest} largest products together make half of the cosine, and the other half is spread over the remaining ${width - largest} dimensions.`);
    assert.deepEqual([width, largest, width - largest], [256, 14, 242]);
    // The largest product, first in the table of the largest.
    const tops = await htmlTable(cosine.locator("table.turbo-sum-tops"));
    assert.deepEqual(tops[0], ["13", "0.247", "0.236", "0.058"]);
    says("The largest is in dimension 13, where 0.247 times 0.236 is 0.058.");
    // The 187 positive products are the first 187 in the sorted order: the strip's reading there gives what they add.
    await seek(cosine, COSINE_FRAMES - 1);
    const strip = cosine.locator("svg.turbo-sum-strip");
    await strip.focus();
    await page.keyboard.press("Home");
    for (let i = 0; i < 5; i++) await page.keyboard.press("PageUp");
    for (let i = 0; i < 26; i++) await page.keyboard.press("ArrowRight");
    assert.equal(await strip.getAttribute("aria-valuenow"), "187");
    const at187 = (await pointed(cosine).textContent()) ?? "";
    assert.match(at187, /^Dimension \d+: .* = 0\.\d{3}\. The total up to here is 0\.778\.$/, "the 187 positive products add 0.778");
    await page.keyboard.press("End");
    const atEnd = (await pointed(cosine).textContent()) ?? "";
    assert.match(atEnd, /The total up to here is 0\.748\.$/, "all 256 add up to the cosine");
    // Two rounded numbers differ from their rounded sum by 0.001, as the lesson says these do: 0.778 less 0.029 against 0.748, each read off the page.
    const thousandths = (text: string, pattern: RegExp): number => Math.round(Number(pattern.exec(text)?.[1]) * 1000);
    const [positive, away, cosineRead] = [thousandths(at187, /up to here is (-?\d\.\d{3})\.$/), thousandths(said[11], /take away (\d\.\d{3})\.$/), thousandths(atEnd, /up to here is (-?\d\.\d{3})\.$/)];
    assert.deepEqual([positive, away, cosineRead], [778, 29, 748]);
    assert.equal(positive - away - cosineRead, 1);
    says("(The page shows three decimals, so two rounded numbers can differ from their rounded sum by 0.001, as these do.)");
  });
});

test("the cosine block with the description on both lines has no negative product and adds up to 1.000", { skip: !BUNDLES }, async () => {
  await onLesson(async (_page, { cosine }) => {
    says("put the description on both lines and click **Run**. Every product is now a number times itself, so none is negative, and they add up to 1.000.");
    const { said, parts } = await summed(cosine, [QUERY, QUERY]);
    assert.equal(said[1], "Multiply the two numbers in each dimension. 256 products are positive, where the two numbers have the same sign, and 0 are negative.");
    assert.equal(parts[7][2], "1.000");
    assert.equal(said[10], "All 256 products add up to 1.000. That sum is the cosine of the two sentences.");
    assert.ok(!said[11].includes("negative"), said[11]);
  });
});

test("the cosine block with the Mongolia sentence second adds 126 positive products to 0.296 and 130 negative ones to -0.372, leaving -0.076", { skip: !BUNDLES }, async () => {
  await onLesson(async (_page, { cosine }) => {
    const mongolia = "The Mongolia is an iron steamer of 2,800 tons.";
    says(`Now replace the second sentence with \`${mongolia}\` and click **Run**.`);
    const { said, parts } = await summed(cosine, [QUERY, mongolia]);
    assert.equal(said[1], "Multiply the two numbers in each dimension. 126 products are positive, where the two numbers have the same sign, and 130 are negative.");
    assert.equal(said[11], "The same products, largest first. The positive ones add 0.296 and the negative ones take away 0.372, which leaves -0.076.");
    assert.equal(parts[7][2], "-0.076");
    says("This time 126 products are positive and add 0.296, and 130 are negative and take away 0.372. They almost cancel, and -0.076 is left.");
    // "About as many dimensions as they disagree": the two counts make up every dimension.
    assert.equal(counts(said[1]).reduce((a, b) => a + b), Number(/^Each sentence came back as (\d+) numbers\./.exec(said[0])?.[1]));
  });
});

test("the embed block's first row is the lesson's, and port and harbour, dawn and sunrise score as it says", { skip: !BUNDLES }, async () => {
  await onLesson(async (_page, { embed }) => {
    await run(embed, ".turbo-answer table.turbo-matrix");
    assert.match(await note(embed), /^potion-base-8M answered/);
    const rows = await matrix(embed);
    assert.equal(rows.length, 5);
    assert.deepEqual(rows[0], ["1.000", "0.565", "0.931", "1.000", "-0.091"]);
    says("With `potion-base-8M` the first row reads 1.000, 0.565, 0.931, 1.000 and -0.091.");
    says("**Other words, 0.565.**");
    says("**With `not`, 0.931.**");
    says("**Another order, 1.000.**");
    says("**Something else, -0.091.**");
    await boxes(embed).fill("port\nharbour\ndawn\nsunrise");
    await run(embed, ".turbo-answer table.turbo-matrix");
    const words = await matrix(embed);
    assert.deepEqual([words[0][1], words[2][3]], ["0.567", "0.450"]);
    says("on their own, `port` and `harbour` score 0.567, and `dawn` and `sunrise` 0.450.");
  });
});

test("the multilingual block puts Mr. Fogg first for Verne's French and for every language of the lesson's table, and the English description gives him 0.851", { skip: !BUNDLES }, async () => {
  await onLesson(async (_page, { languages }) => {
    assert.equal(await languages.getAttribute("data-turbo-live"), "on");
    assert.equal(await languages.locator("select").count(), 0, "the block names its model");
    assert.deepEqual(valuesOf(3, "text"), TEXTS, "the seven English sentences from the top of the page");
    await run(languages);
    assert.match(await note(languages), /^potion-multilingual-128M answered( on .*)?: 8 vectors of 256 numbers each, each of length 1\.$/);
    const french = await ranking(languages);
    assert.deepEqual(french[0].slice(1, 3), [TEXTS[FOGG], "0.483"]);
    assert.deepEqual(french[1].slice(1, 3), ["Sir Francis Cromarty is a brigadier-general on his way back to his brigade.", "0.253"]);
    says("Mr. Fogg is first again, at 0.483, with Sir Francis Cromarty next at 0.253.");
    // Each query of the table: Mr. Fogg first with the table's cosine, and the table's Next second.
    const table = LESSON.table("Optional: match across languages");
    assert.equal(table.length, 5);
    const gaps: [string, number][] = [];
    for (const [language, query, fogg, next] of table) {
      const rows = await ask(languages, query);
      assert.deepEqual([rows[0][1], rows[0][2], rows[1][2]], [TEXTS[FOGG], fogg, next], `the ${language} query`);
      gaps.push([language, Number(fogg) - Number(next)]);
    }
    // In Spanish only just: its lead is the smallest of the table.
    assert.equal(gaps.reduce((a, b) => (b[1] < a[1] ? b : a))[0], "Spanish");
    says("Mr. Fogg is nearest every time, in Spanish only just.");
    // The English description: 0.851, more than any other language gives him.
    const english = await ask(languages, QUERY);
    assert.deepEqual(english[0].slice(1, 3), [TEXTS[FOGG], "0.851"]);
    says("Scores across languages run lower than scores within one: with this model the English description from the top of the page gives Mr. Fogg 0.851.");
    for (const fogg of ["0.483", ...table.map((r) => r[2])]) assert.ok(Number(fogg) < 0.851, `${fogg} is not lower than 0.851`);
  });
});

test("Verne's French description on potion-base-8M puts Passepartout first at 0.238 and Mr. Fogg second at 0.149", { skip: !BUNDLES }, async () => {
  await onLesson(async (_page, { nearest, languages }) => {
    const french = await boxes(languages).nth(0).inputValue();
    assert.equal(french, valuesOf(3, "query")[0]);
    says("Paste Verne's French description as its query, choose `potion-base-8M` and click **Run**.");
    const rows = await ask(nearest, french);
    assert.match(await note(nearest), /^potion-base-8M answered/);
    assert.deepEqual(rows[0].slice(1, 3), ["Passepartout is a cheerful French servant with tousled brown hair.", "0.238"]);
    assert.deepEqual(rows[1].slice(1, 3), [TEXTS[FOGG], "0.149"]);
    says("Passepartout is first at 0.238 and Mr. Fogg second at 0.149.");
  });
});

test("the lesson's two Rust programs print what the lesson says they print", { skip: !BUNDLES }, async () => {
  await onLesson(async (_page, { nearest, cosine }, stack) => {
    const heading = "Optional: run it from a terminal";
    const [nearestCommand, cosineCommand] = LESSON.fences(heading, "sh");
    const [nearestOut, cosineOut] = LESSON.fences(heading, "text");
    for (const [block, example, lessonCommand, out] of [
      [nearest, "nearest", nearestCommand, nearestOut],
      [cosine, "cosine", cosineCommand, cosineOut],
    ] as [Locator, string, string, string][]) {
      // The block's own command with potion-base-8M picked: what the lesson's passes, and the lesson's output exactly.
      const shown = await shownCommand(block);
      assert.deepEqual(quoted(shown).filter((v) => v !== MODEL).sort(), quoted(lessonCommand).sort(), `the lesson's ${example} command passes what the block's does`);
      assert.ok(shown.endsWith(` --model '${MODEL}'`) && lessonCommand.includes(`--model ${MODEL} `), `${shown}\n${lessonCommand}`);
      assert.equal(await typedCommand(shown, example, stack.grpc, BIN), out, `the ${example} program prints what the lesson shows`);
    }
  });
});

test("ModelMetadata for potion-base-8M has the three properties the lesson quotes", { skip: !BUNDLES }, async () => {
  const stack = await Stack.start({ models: MODELS });
  try {
    // The call through the stack's own Connect proxy, in binary protobuf, as the page makes its calls.
    const answered = await fetch(`${stack.url}/inference.GRPCInferenceService/ModelMetadata`, {
      method: "POST",
      headers: { "content-type": "application/proto", "connect-protocol-version": "1" },
      body: toBinary(ModelMetadataRequestSchema, create(ModelMetadataRequestSchema, { name: MODEL })),
    });
    assert.equal(answered.status, 200, `ModelMetadata answered HTTP ${answered.status}`);
    const meta = fromBinary(ModelMetadataResponseSchema, new Uint8Array(await answered.arrayBuffer()));
    says("To ask the model about itself, install `grpcurl` and call `ModelMetadata`.");
    assert.ok(LESSON.fences("Optional: run it from a terminal", "sh")[2].includes(`{"name": "${MODEL}"}`));
    // The lesson's quote, as grpcurl prints each property: `"key": "value",`.
    const quote = LESSON.fences("Optional: run it from a terminal", "text")[2];
    const lines = quote.trimEnd().split("\n");
    assert.equal(lines.length, 3);
    for (const line of lines) {
      const m = /^"([^"]+)": "([^"]*)",$/.exec(line);
      if (!m) throw new Error(`the lesson's quote has a line that is not a property: ${line}`);
      assert.equal(meta.properties[m[1]], m[2], `the property ${m[1]}`);
    }
    assert.deepEqual(lines, ['"model_info.dim": "256",', '"model_info.normalize": "NORMALIZE_L2",', '"model_info.pooling": "POOLING_MEAN",']);
  } finally {
    await stack.close();
  }
});

test("an unknown text cannot win against a real negative score or appear in a cosine table", { skip: !BUNDLES }, async () => {
  await onLesson(async (_page, { nearest, cosine, embed }) => {
    const unknown = "フォッグ";
    const ship = "The Mongolia is an iron steamer of 2,800 tons.";
    const refuse = async (block: Locator, which: string) => {
      await press(block);
      assert.ok((await status(block).textContent())?.includes(`zero vector for ${which}. Its cosine is undefined.`));
      assert.equal(await block.locator(".turbo-answer table, .turbo-answer svg").count(), 0);
    };
    await boxes(nearest).nth(1).fill(`${unknown}\n${ship}`);
    await refuse(nearest, "sentence 1");
    await boxes(nearest).nth(1).fill(ship);
    await run(nearest);
    assert.equal((await ranking(nearest))[0][2], "-0.076");
    await boxes(nearest).first().fill(unknown);
    await refuse(nearest, "the query");
    for (const block of [cosine, embed]) {
      await boxes(block).fill(`${ship}\n${unknown}`);
      await refuse(block, "sentence 2");
    }
  });
});
