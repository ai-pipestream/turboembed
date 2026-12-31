// The numbers of the lesson "Quantization", on the real model it names:
// this file's stack serves potion-base-8M from the folder
// TURBO_E2E_LESSON_BUNDLES names. What the lesson says and its tables
// are read from its Markdown. Each number is worked out here a second
// time, from the vectors and the codes the server answers with and with
// this file's own arithmetic, and then read from the page and from what
// the two programs print. Without the folder these tests are skipped.

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Locator } from "playwright";
import type { Forms, Ranges } from "../src/viz/codes.js";
import { boxes, htmlTable, narrations, press, run, seek, shownCommand, typedCommand } from "./lesson-page.js";
import { ALICE, candidates, cat, chips, direct, LESSON, menu, MODEL, noteOf, onLesson, places, PRIDE, QUERIES, reading, results, ruler, tabs, TEXT, type Direct } from "./quant-page.js";
import { Stack } from "./stack.js";

// A folder of the real bundles the lessons name, each under its model's name.
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";
const BIN = process.env.TURBO_E2E_BIN ?? "";
const DEVICE = process.env.TURBO_E2E_DEVICE ?? "0";
const MODELS = [`bundle=${BUNDLES}/potion-base-8M,device=${DEVICE},sessions=2`];
const DESK = { width: 1280, height: 900, reducedMotion: "reduce" } as const;
const says = LESSON.says;

const grouped = (n: number): string => String(n).replace(/\B(?=(\d{3})+$)/g, ",");
const mean = (list: readonly number[]): number => list.reduce((a, b) => a + b, 0) / list.length;
const f4 = (v: number): string => v.toFixed(4);

function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let [dot, aa, bb] = [0, 0, 0];
  for (let d = 0; d < a.length; d++) [dot, aa, bb] = [dot + a[d] * b[d], aa + a[d] * a[d], bb + b[d] * b[d]];
  return dot / Math.sqrt(aa * bb);
}

/** In how many dimensions two rows of bits differ. */
function differ(a: Uint8Array, b: Uint8Array): number {
  let n = 0;
  for (let i = 0; i < a.length; i++) for (let x = a[i] ^ b[i]; x; x >>= 1) n += x & 1;
  return n;
}

/** The rows from the best score on: the highest, or with -1 the lowest. Equal ones stay in the book's order. */
const order = (scores: readonly number[], sign = 1): number[] => scores.map((_, i) => i).sort((a, b) => sign * (scores[b] - scores[a]) || a - b);

/** The lowest and the highest value of every dimension of `vectors`. */
function rangesOf(vectors: readonly Float32Array[]): Ranges {
  const every = (pick: (...of: number[]) => number): Float32Array => Float32Array.from(vectors[0], (_, d) => pick(...vectors.map((v) => v[d])));
  return { low: every(Math.min), high: every(Math.max) };
}

const step = (r: Ranges, d: number): number => Math.fround(Math.fround(r.high[d] - r.low[d]) / 255) || 1;
/** A row of int8 codes read back: the middle of each step, and the highest value for the code 127. */
const back = (codes: Int8Array, r: Ranges): number[] => [...codes].map((c, d) => (c === 127 || r.low[d] === r.high[d] ? r.high[d] : r.low[d] + (c + 128.5) * step(r, d)));
/** Which dimensions of `v` are outside the ranges. */
const past = (v: Float32Array, r: Ranges): number[] => [...v].flatMap((x, d) => (x < r.low[d] || x > r.high[d] ? [d] : []));

/** The sentences of a book, in its order, and `m` of them from its first to its end, evenly apart. */
const spread = <T>(all: readonly T[], m: number): T[] => Array.from({ length: Math.min(m, all.length) }, (_, i) => all[Math.floor((i * all.length) / Math.min(m, all.length))]);

/** What each search answers with for one query: the rows of the book, the nearest first. */
interface Orders {
  float32: number[];
  int8: number[];
  binary: number[];
  /** The first `n` by binary, in the order of their float32 vectors. */
  rescored(n: number): number[];
}

interface Book {
  sentences: string[];
  ranges: Ranges;
  /** The three forms of the sentences and, after them, of the queries. */
  forms: Forms;
  orders: Orders[];
}

/** Searches a book for `queries` as the page does, with int8 calibrated on `calibrate` of its sentences. */
async function searched(ask: Direct, file: string, queries: readonly string[], calibrate = 100): Promise<Book> {
  const sentences = await ask.sentences(file);
  const ranges = rangesOf(await ask.vectors(spread(sentences, calibrate)));
  const forms = await ask.forms([...sentences, ...queries], ranges);
  const n = sentences.length;
  const read = forms.int8.map((codes) => back(codes, ranges));
  const orders = queries.map((_, q) => {
    const by = forms.float32.slice(0, n).map((v) => cosine(forms.float32[n + q], v));
    const binary = order(forms.binary.slice(0, n).map((b) => differ(forms.binary[n + q], b)), -1);
    return {
      float32: order(by),
      int8: order(read.slice(0, n).map((v) => cosine(read[n + q], v))),
      binary,
      rescored: (some: number) => binary.slice(0, some).sort((a, b) => by[b] - by[a] || a - b),
    };
  });
  return { sentences, ranges, forms, orders };
}

/** How many of the ten nearest by float32 are among the first ten of `rows`. */
const found = (o: Orders, rows: readonly number[]): number => o.float32.slice(0, 10).filter((i) => rows.slice(0, 10).includes(i)).length;
/** The place of a row in an order, counted from 1. */
const placeIn = (rows: readonly number[], i: number): number => rows.indexOf(i) + 1;
/** Where Project Gutenberg's licence starts among the sentences of a book: after the line that ends the book. */
const licence = (sentences: readonly string[]): number => sentences.findIndex((s) => s.includes("END OF THE PROJECT GUTENBERG EBOOK"));
const recalls = (block: Locator): Promise<string[][]> => htmlTable(block.locator(".rc-table").first());

test("the size of each number, vector, book and ten million sentences", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (_page, { recall }, stack) => {
    const { sentences, forms } = await searched(direct(stack), ALICE, QUERIES);
    says("the server split Lewis Carroll's book and the licence at its end into 1,393 sentences, and the model made a vector of 256 numbers for each of them");
    assert.deepEqual([sentences.length, forms.float32[0].length], [1393, 256]);
    assert.ok(licence(sentences) > 0 && licence(sentences) < sentences.length - 100, "the licence is the end of the file");
    const bytes = [forms.float32[0].byteLength, forms.int8[0].byteLength, forms.binary[0].byteLength];
    says("Each number is a **float32**, which takes 32 bits, or 4 bytes. That makes 1,024 bytes for the vector of one sentence and 1,426,432 for the index.");
    const inAll = bytes.map((b) => grouped(b * sentences.length));
    const ten = (b: number): string => (b * 1e7 >= 1e9 ? `${(b / 100).toFixed(2)} GB` : `${b * 10} MB`);
    assert.deepEqual(
      LESSON.table("Make the vectors smaller"),
      ["float32", "int8", "binary"].map((name, k) => [name, ["4 bytes", "1 byte", "1 bit"][k], `${grouped(bytes[k])} bytes`, `${inAll[k]} bytes`, ten(bytes[k])]),
    );
    says("Ten million sentences, as many as in seven thousand books of this length, take 10 GB.");
    assert.equal(Math.floor(1e7 / sentences.length / 1000), 7);
    says("The square of the cat that held one vector holds four of them as int8, and 32 as binary.");
    assert.deepEqual(bytes.map((b) => bytes[0] / b), [1, 4, 32]);

    await run(recall);
    assert.match(await noteOf(recall), new RegExp(`^Alice’s Adventures in Wonderland and ${QUERIES.length} queries, as vectors of 256 dimensions from ${MODEL} on .+\\. The int8 ranges come from 100 sentences\\.$`));
    assert.deepEqual((await tabs(recall)).slice(0, 3).map((t) => t[1]), inAll.map((b) => `${b} bytes`));
    says("The cat is that index, and each of its squares is 1,024 bytes.");
    assert.match((await recall.locator(".rc-unit-key").textContent()) ?? "", /1,024 bytes/);
    assert.equal((await cat(recall)).all, sentences.length);
    says("The grid has the first 100 places of the search you're looking at");
    assert.equal((await places(recall)).cells, 100);
  });
});

test("the recall of the five queries, in the lesson, on the page and worked out here", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (_page, { recall }, stack) => {
    const { orders, sentences } = await searched(direct(stack), ALICE, QUERIES);
    const counts = orders.map((o) => [found(o, o.int8), found(o, o.binary), found(o, o.rescored(40))]);
    const rows = [...counts.map((c, q) => [QUERIES[q], ...c.map((n) => (n / 10).toFixed(2))]), ["average", ...[0, 1, 2].map((k) => (mean(counts.map((c) => c[k])) / 10).toFixed(2))]];
    assert.deepEqual(LESSON.table("Count what is still found"), rows);
    await run(recall);
    assert.deepEqual(await recalls(recall), rows);

    says("For `a cat that can disappear`, int8 finds all ten, a recall@10 of 1.00. Binary finds six, which is 0.60.");
    assert.deepEqual(counts[0], [10, 6, 10]);
    says("Five queries with ten sentences each make fifty to find. int8 misses one of them with a quarter of the bytes. Binary misses 21,");
    assert.deepEqual([0, 1].map((k) => 50 - counts.reduce((sum, c) => sum + c[k], 0)), [1, 21]);
    says("but it has only 32 bytes for each sentence, and most sentences of the book are longer than that as text.");
    const long = sentences.filter((s) => new TextEncoder().encode(s).length > 32).length;
    assert.ok(long > sentences.length / 2, `${long} of ${sentences.length} sentences are longer than 32 bytes`);

    says("The tenth sentence for the cat is `(Dinah was the cat.)`.");
    const tenth = orders[0].float32[9];
    assert.equal(sentences[tenth], "(Dinah was the cat.)");
    says("int8 finds her too");
    assert.ok(orders[0].int8.slice(0, 10).includes(tenth));
  });
});

test("where binary has the sentences it misses, and what more candidates find", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (_page, { recall }, stack) => {
    const { orders, sentences } = await searched(direct(stack), ALICE, QUERIES);
    const [first] = orders;
    says("The four sentences that binary misses haven't gone far.");
    const missed = first.float32.slice(0, 10).filter((i) => placeIn(first.binary, i) > 10);
    assert.equal(missed.length, 4);
    says("The furthest is `“All right,” said the Cat; and this time it vanished quite slowly…`. It is fourth by float32 and in place 39 by binary, which is still near the top of 1,393. The second table below the picture has the places of all ten.");
    const slowly = first.float32[3];
    assert.ok(sentences[slowly].startsWith("“All right,” said the Cat; and this time it vanished quite slowly"), sentences[slowly]);
    assert.equal(placeIn(first.binary, slowly), 39);
    assert.ok(missed.every((i) => placeIn(first.binary, i) <= 39), "it is the furthest of the four");

    await run(recall);
    const nearest = await htmlTable(recall.locator(".rc-nearest"));
    assert.deepEqual(nearest.map((r) => [r[3], r[5]].map((place) => Number(place.replaceAll(",", "")))), first.float32.slice(0, 10).map((i) => [placeIn(first.int8, i), placeIn(first.binary, i)]));

    says("and for the cat it finds all ten sentences again");
    says("That's 40,960 bytes, or 40 squares of the cat: its eyes.");
    assert.equal((await tabs(recall))[3][1], "+ 40,960 bytes");
    const { eye, pupil } = await cat(recall);
    assert.equal(eye + pupil, 40);

    says("The average is 0.80 with 20 candidates, 0.88 with 40 and 0.94 with 70, and with 100 it's still 0.94.");
    const average = (n: number): string => (mean(orders.map((o) => found(o, o.rescored(n)))) / 10).toFixed(2);
    for (const [n, want] of [[20, "0.80"], [40, "0.88"], [70, "0.94"], [100, "0.94"]] as [number, string][]) {
      assert.equal(average(n), want, `${n} candidates, worked out here`);
      await candidates(recall, n);
      const rows = await recalls(recall);
      assert.equal(rows[rows.length - 1][3], want, `${n} candidates, on the page`);
    }
    says("The three sentences that are missing then all belong to `who stole the tarts`. Binary has them in places 109, 312 and 367, but none of them mentions a tart. The four that do are its first four.");
    const far = orders.map((o) => o.float32.slice(0, 10).map((i) => placeIn(o.binary, i)).filter((p) => p > 100).sort((a, b) => a - b));
    assert.deepEqual(far, [[], [], [], [], [109, 312, 367]]);
    const tarts = orders[4].float32.slice(0, 10).filter((i) => /tart/i.test(sentences[i]));
    assert.deepEqual(tarts.map((i) => placeIn(orders[4].binary, i)).sort((a, b) => a - b), [1, 2, 3, 4]);
    await menu(recall, "Query").selectOption("4");
    assert.equal(await recall.locator(".rc-further").textContent(), "3 more after place 100");
  });
});

test("what the picture of the search says in each frame", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (page, { recall }) => {
    await run(recall);
    assert.deepEqual(await narrations(recall), [
      "The float32 vectors of 1,393 sentences take 1,426,432 bytes. The list has the 10 nearest to the query.",
      "As int8, each number takes one byte instead of four. The search still finds the same 10 sentences.",
      "As binary, each number takes one bit. Only the grin is left, and the search finds 6 of the 10.",
      "The search now takes 40 candidates instead of 10. All 10 are among them.",
      "Rescoring compares the 40 candidates again by their float32 vectors, and finds the same 10 sentences.",
    ]);
    assert.deepEqual((await tabs(recall)).map((t) => t.slice(0, 3)), [
      ["float32", "1,426,432 bytes", "finds 10 of 10"],
      ["int8", "356,608 bytes", "finds 10 of 10"],
      ["binary", "44,576 bytes", "finds 6 of 10"],
      ["rescored", "+ 40,960 bytes", "finds 10 of 10"],
    ]);
    says("differs from the query in 71 of 256 bits");
    await seek(recall, 2);
    const [, second] = await results(recall);
    assert.deepEqual(second.slice(0, 2).concat(second[3]), [1, true, "71"]);
    await recall.locator(".rc-list tbody tr").nth(1).hover();
    assert.match((await reading(recall).textContent()) ?? "", /^“You’ll see me there,” said the Cat, and vanished\. .* 71 of 256 bits differ, place 2 by binary\.$/);
    await page.mouse.move(1, 1);
  });
});

test("dimension 1, dimension 105 and the other values outside their range", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (page, { quantize }, stack) => {
    const { ranges, forms, sentences } = await searched(direct(stack), ALICE, [TEXT]);
    const at = sentences.length;
    const [value, codes] = [forms.float32[at], forms.int8[at]];
    const read = back(codes, ranges);

    says("The dots in the picture are 100 sentences of the book. In dimension 1 they go from -0.5496 to 0.2234.");
    assert.deepEqual([f4(ranges.low[0]), f4(ranges.high[0])], ["-0.5496", "0.2234"]);
    says("The range is divided into 255 steps, each 0.0030 wide, and the steps are numbered from -128 to 126. The query has -0.1659 in dimension 1. That is in step -2, so its int8 code is -2. To read a code back, take the middle of its step: here -0.1661, which is off by 0.0002.");
    assert.deepEqual([f4(step(ranges, 0)), f4(value[0]), codes[0], f4(read[0]), f4(Math.abs(read[0] - value[0]))], ["0.0030", "-0.1659", -2, "-0.1661", "0.0002"]);
    says("In dimension 105 the query has 0.1152, and none of the 100 sentences has more than 0.0861 there. Such a value gets the code at the nearest end. Here that's 127, the one code that no step has, and it's read back as 0.0861. That happens to 9 of the 256 values. Even so, the cosine between the vector and what you read back is 0.9988.");
    assert.deepEqual([f4(value[104]), f4(ranges.high[104]), codes[104], f4(read[104])], ["0.1152", "0.0861", 127, "0.0861"]);
    const out = past(value, ranges);
    assert.equal(out.length, 9);
    for (const d of out) assert.equal(codes[d], value[d] > ranges.high[d] ? 127 : -128, `dimension ${d + 1} has the code at the nearest end`);
    assert.equal(cosine(value, read).toFixed(4), "0.9988");
    says("-2 is -0.1661 in dimension 1 and 0.0308 in dimension 2");
    assert.deepEqual([0, 1].map((d) => f4(ranges.low[d] + (-2 + 128.5) * step(ranges, d))), ["-0.1661", "0.0308"]);

    await run(quantize);
    assert.match(await noteOf(quantize), /^One vector of 256 dimensions from potion-base-8M on .+\. The ranges for int8 come from 100 sentences of Alice’s Adventures in Wonderland\.$/);
    assert.deepEqual(await narrations(quantize), [
      "This is the vector of “a cat that can disappear”. It has 256 numbers, and in float32 each of them takes 4 bytes.",
      "Take dimension 1. In the 100 calibration sentences its lowest value is -0.5496 and its highest is 0.2234. That is its range.",
      "The range is divided into 255 steps, numbered from -128 up. -0.1659 is in step -2, and that number is its int8 code.",
      "Read back, -2 stands for the middle of its step, -0.1661. The error is 0.0002.",
      "Every dimension has a range of its own. Read back, the 256 codes give a vector whose cosine with the float32 vector is 0.9988.",
      "9 of the 256 values are outside their range. The worst is dimension 105: 0.1152 is above 0.0861, so it gets the highest code, 127, and reads back as 0.0861.",
      "Binary gives each number one bit: 1 when it is above zero, and 0 when it isn't. The 256 bits take 32 bytes.",
    ]);
    // The table has every dimension as it is worked out here, and marks the same nine.
    assert.deepEqual(
      (await htmlTable(quantize.locator(".qz-table"))).map((r) => [r[0], r[1].replace(/ [▲▼]$/, ""), r[2], r[3], r[4], r[7]]),
      [...value].map((v, d) => [String(d + 1), f4(v), f4(ranges.low[d]), f4(ranges.high[d]), String(codes[d]), v > 0 ? "1" : "0"]),
    );
    assert.deepEqual((await htmlTable(quantize.locator(".qz-table"))).flatMap((r, d) => (/[▲▼]$/.test(r[1]) ? [d] : [])), out);
    await quantize.locator(".qz-view").focus();
    for (const key of ["Home", ...Array<string>(6).fill("PageUp"), ...Array<string>(8).fill("ArrowRight")]) await page.keyboard.press(key);
    assert.equal((await ruler(quantize)).now, 105);
    assert.equal(await reading(quantize).textContent(), "Dimension 105: 0.1152 is above its range, -0.2146 to 0.0861. Its code is 127, which reads back as 0.0861. Its bit is 1.");
    assert.deepEqual((await chips(quantize)).map((c) => c[1]), ["0.1152", "127", "0.0861", "1"]);
  });
});

test("the average recall of int8 for each of the four calibrations", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (_page, { recall }, stack) => {
    const ask = direct(stack);
    const table = LESSON.table("Calibrate on your own texts");
    assert.deepEqual(table.map((r) => r[0]), ["2 sentences", "10 sentences", "100 sentences", "1,000 sentences"]);
    for (const [name, want] of table) {
      const size = Number(name.replace(/\D/g, ""));
      const { orders, ranges, forms, sentences } = await searched(ask, ALICE, QUERIES, size);
      const int8 = orders.map((o) => found(o, o.int8));
      assert.equal((mean(int8) / 10).toFixed(2), want, `calibrated on ${name}, worked out here`);
      await menu(recall, "Calibrate int8 on").selectOption(String(size));
      await press(recall);
      await recall.locator(".turbo-clock").waitFor();
      const rows = await recalls(recall);
      assert.equal(rows[rows.length - 1][1], want, `calibrated on ${name}, on the page`);
      if (size !== 2) continue;
      says("Two sentences are far too few. For `a cat that can disappear`, 193 of the 256 values are then outside their range, the cosine between the vector and what you read back falls from 0.9988 to 0.4995, and int8 finds less than binary does.");
      const cat = [forms.float32[sentences.length], back(forms.int8[sentences.length], ranges)] as const;
      assert.deepEqual([past(cat[0], ranges).length, cosine(...cat).toFixed(4)], [193, "0.4995"]);
      assert.ok(int8[0] < found(orders[0], orders[0].binary), `for the cat int8 finds ${int8[0]}`);
      assert.ok(mean(int8) < mean(orders.map((o) => found(o, o.binary))), "and so it does on average");
    }
  });
});

test("what goes wrong when codes are compared as they are, or a query is quantized with other ranges", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (_page, _blocks, stack) => {
    const ask = direct(stack);
    const { orders, ranges, forms, sentences } = await searched(ask, ALICE, QUERIES);
    const n = sentences.length;
    const average = (by: (q: number, i: number) => number): string => (mean(orders.map((o, q) => found(o, order(sentences.map((_, i) => by(q, i)))))) / 10).toFixed(2);
    says("If you compare the codes as they are, the average recall of the five queries falls from 0.98 to 0.78.");
    assert.equal(average((q, i) => cosine(forms.int8[n + q], forms.int8[i])), "0.78");
    says("With ranges made from the five queries, and the book's ranges to read them, the average recall is 0.72.");
    const own = rangesOf(forms.float32.slice(n));
    const other = await ask.forms(QUERIES, own);
    const [read, rows] = [other.int8.map((c) => back(c, ranges)), forms.int8.slice(0, n).map((c) => back(c, ranges))];
    assert.equal(average((q, i) => cosine(read[q], rows[i])), "0.72");
    const right = other.int8.map((c) => back(c, own));
    says("With each side read by its own ranges it's 0.98.");
    assert.equal(average((q, i) => cosine(right[q], rows[i])), "0.98");
  });
});

test("the bits that differ, and what the signs alone say", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (_page, _blocks, stack) => {
    const { forms, sentences } = await searched(direct(stack), ALICE, [TEXT]);
    const n = sentences.length;
    const [value, bits] = [forms.float32[n], forms.binary[n]];
    const all = forms.binary.slice(0, n).map((b) => differ(bits, b));
    says("`“You’ll see me there,” said the Cat, and vanished.` differs from the query in 71 of 256 bits. The median sentence of the book differs in 124, about as many as if you had tossed a coin for each bit.");
    assert.equal(all[sentences.indexOf("“You’ll see me there,” said the Cat, and vanished.")], 71);
    assert.equal([...all].sort((a, b) => a - b)[(n - 1) / 2], 124);
    const signs = [...value].map((_, d) => ((bits[d >> 3] >> (7 - (d % 8))) & 1 ? 1 : -1));
    assert.deepEqual(signs, [...value].map((v) => (v > 0 ? 1 : -1)), "A number above zero becomes 1 and any other becomes 0");
    says("A number above zero becomes 1 and any other becomes 0");
    says("Write 1 for every bit that is 1 and -1 for every 0, and that vector has a cosine of 0.797 with the query's float32 vector. The int8 codes had 0.9988.");
    assert.equal(cosine(signs, value).toFixed(3), "0.797");
    says("The two vectors have 32 bytes each.");
    assert.equal(signs.length / 64, 4);
    says("The first eight bits, 00110001, are the first byte of the binary vector.");
    assert.equal(bits[0].toString(2).padStart(8, "0"), "00110001");
  });
});

test("the first sentence of Pride and Prejudice is third by float32 and 41st by binary, so 50 candidates have it and 40 do not", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (_page, { recall }, stack) => {
    says("In the first block, choose *Pride and Prejudice* and search for `a rich man who needs a wife`. The famous first sentence of the novel is third by float32, but binary has it in place 41, one too far for 40 candidates. Press **Back** to the frame with the slider and move it one step to get it back.");
    const query = "a rich man who needs a wife";
    const { orders, sentences } = await searched(direct(stack), PRIDE, [query]);
    const famous = sentences.findIndex((s) => s.startsWith("It is a truth universally acknowledged"));
    assert.deepEqual([placeIn(orders[0].float32, famous), placeIn(orders[0].binary, famous)], [3, 41]);

    await menu(recall, "Text").selectOption(PRIDE);
    await boxes(recall).fill(query);
    await run(recall);
    const has = async (): Promise<boolean> => (await results(recall)).some((r) => r[2].startsWith("It is a truth universally acknowledged"));
    const third = (await htmlTable(recall.locator(".rc-nearest")))[2];
    assert.ok(third[1].startsWith("It is a truth universally acknowledged"), third[1]);
    assert.equal(third[5], "41");
    assert.equal(await has(), false, "40 candidates do not have it");
    await candidates(recall, 50);
    await seek(recall, 4);
    assert.equal(await has(), true, "50 candidates have it");
  });
});

test("a query for money finds the licence at the end of the file and nothing of the book", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (_page, { recall }, stack) => {
    says("Try `money` too: *Alice* has hardly any, so all ten answers come from the licence.");
    const { orders, sentences } = await searched(direct(stack), ALICE, ["money"]);
    const ten = orders[0].float32.slice(0, 10);
    assert.ok(ten.every((i) => i >= licence(sentences)), ten.map((i) => sentences[i]).join("\n"));
    await boxes(recall).fill("money");
    await run(recall);
    assert.deepEqual((await htmlTable(recall.locator(".rc-nearest"))).map((r) => r[1]), ten.map((i) => sentences[i]));
  });
});

test("the two commands of the lesson, and those the blocks show, print what the lesson prints", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (_page, { recall, quantize }, stack: Stack) => {
    const [printed, commands] = [LESSON.fences("Optional: run it from a terminal", "text"), LESSON.fences("Optional: run it from a terminal", "sh").map((c) => c.trimEnd())];
    assert.deepEqual([printed.length, commands.length], [2, 2]);
    for (const [block, example, k] of [[recall, "recall", 0], [quantize, "quantize", 1]] as [Locator, string, number][]) {
      assert.equal(await typedCommand(commands[k], example, stack.grpc, BIN), printed[k], `the lesson's ${example} command`);
      assert.equal(await typedCommand(await shownCommand(block), example, stack.grpc, BIN), printed[k], `the command the ${example} block shows`);
    }
  });
});
