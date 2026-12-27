// The lesson "Streaming analysis" held to its numbers, on the real model
// it names (docs/manual.md, Writing rules): a stack of each test's own
// serves potion-base-8M from the folder TURBO_E2E_LESSON_BUNDLES names,
// and every number the lesson states about what the reader sees is read
// off the page, off the block's Rust program, or off one call of the
// test's own. Each is also found in the lesson's text, so neither can
// change alone: when a number in the lesson stops being true, the test
// that holds it fails and says which. Without the folder these tests are
// skipped.
//
// Times and the order of two steps of one stage vary from run to run:
// nothing here holds a time, and an order only as far as the stages make
// it (stream-page.ts).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { createClient } from "@connectrpc/connect";
import { createConnectTransport } from "@connectrpc/connect-web";
import type { Locator } from "playwright";
import { toBinary } from "@bufbuild/protobuf";
import { AnalysisService, AnalyzeProgressiveEventSchema } from "../src/gen/turbo_analysis_pb.js";
import { OffsetMode, type TypedAnnotation } from "../src/gen/turbo_typed_annotations_pb.js";
import { options, shownCommand, typedCommand } from "./lesson-page.js";
import { agrees, CATALOG, caption, DEADLINE, endSentence, fileBytes, whoseWords, eventRows, filled, inStageOrder, LESSON, menu, MODEL, onLesson, PICTURES, pictureRows, PROFILE, runStream, SAMPLES, sampleText, TERMINAL, type EventRow } from "./stream-page.js";

// A folder of the real bundles the lessons name, each under its model's name.
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";
const DEVICE = process.env.TURBO_E2E_DEVICE ?? "0";
const BIN = process.env.TURBO_E2E_BIN ?? "";
const MODELS = [`bundle=${BUNDLES}/potion-base-8M,device=${DEVICE},sessions=2`];
const says = LESSON.says;
const TWELVE = "One request, twelve messages";
const STAGES = "Steps that run at the same time";
const EARLY = "Each step sends the whole document so far";
const ALICE = SAMPLES[0];

/** A lesson's cell with its backticks taken off. */
const plain = (cell: string): string => cell.replaceAll("`", "");
/** A size the page shows, `525.0 KB` or `1.9 MB`, in bytes, as far as its one decimal says. */
function sizeOf(text: string): number {
  const m = /^([\d.]+) (bytes?|KB|MB|GB)$/.exec(text.trim());
  if (!m) throw new Error(`not a size: ${text}`);
  const unit: Record<string, number> = { byte: 1, bytes: 1, KB: 1e3, MB: 1e6, GB: 1e9 };
  return Number(m[1]) * unit[m[2]];
}

/** Runs the whole stream on a block and gives the table under its picture. */
async function wholeTable(block: Locator): Promise<EventRow[]> {
  await runStream(block);
  const rows = await eventRows(block);
  assert.equal(rows.length, 12);
  inStageOrder(rows, "the whole stream");
  return rows;
}

test("One request, twelve messages: 1, 9, 1 and 1 events of the four kinds, and what each of the nine steps wrote, cell for cell", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { whole }) => {
    const rows = await wholeTable(whole);
    says("The call is `AnalyzeDocumentProgressive`");
    says("It takes nine steps to analyze a whole book");
    says("The text is all of Lewis Carroll's *Alice's Adventures in Wonderland*.");
    const kinds = LESSON.table(TWELVE, 0);
    assert.deepEqual(
      kinds.map((r) => plain(r[0])),
      ["started", "layers_ready", "complete", "receipt"],
    );
    for (const [kind, many] of kinds.map((r) => [plain(r[0]), Number(r[1])] as const)) {
      assert.equal(rows.filter((r) => r.kind === kind).length, many, `the lesson says ${many} ${kind}`);
    }
    assert.equal(
      kinds.reduce((s, r) => s + Number(r[1]), 0),
      12,
    );
    says("the plan: the names of all 9 steps, before any of them has run");
    assert.equal(rows[0].wrote, "the plan, 9 steps");
    const wrote = LESSON.table(TWELVE, 1);
    assert.equal(wrote.length, 9);
    for (const [step, layer, what] of wrote.map((r) => r.map(plain))) {
      const row = rows.find((r) => r.kind === "layers_ready" && r.step === step);
      if (!row) throw new Error(`no layers_ready for ${step}`);
      const count = /^([\d,]+) /.exec(what)?.[1] ?? "";
      assert.equal(row.wrote, `${layer} ${count}`, `${step}: the lesson says ${layer} ${count}`);
    }
    assert.equal(rows[10].wrote, "9 layers");
    assert.equal(rows[11].wrote, "status COMPLETE, 9 of 9 steps ran");
  });
});

test("One request, twelve messages: what the lesson says the layers hold is in the finished document: paragraphs, one boundary cost a sentence, 416 names and the six places among them, passages and the whole book", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, _blocks, _errors, stack) => {
    const text = sampleText(ALICE);
    const client = createClient(AnalysisService, createConnectTransport({ baseUrl: stack.url, useBinaryFormat: true }));
    let layers = new Map<string, TypedAnnotation[]>();
    for await (const { event } of client.analyzeDocumentProgressive({ docId: "lesson", text, profile: PROFILE, model: MODEL, typedResult: { view: 0, offsets: OffsetMode.UTF8 } })) {
      if (event.case === "complete") layers = new Map((event.value.typed?.layers ?? []).map((l) => [l.id, l.annotations]));
    }
    const bytes = new TextEncoder().encode(text);
    const span = (a: TypedAnnotation): [number, number] => [Number(a.spans[0].start), Number(a.spans[a.spans.length - 1].end)];
    const words = (a: TypedAnnotation): string => new TextDecoder().decode(bytes.subarray(...span(a)));
    const layer = (id: string): TypedAnnotation[] => layers.get(id) ?? [];
    says("867 blocks, 860 of them paragraphs");
    const blocks = layer("turbo:structure");
    assert.equal(blocks.length, 867);
    assert.equal(blocks.filter((a) => a.value.case === "structure" && a.value.value.kind === "paragraph").length, 860);
    says("1,393 boundary costs, one for the end of each sentence");
    const ends = new Set(layer("turbo:sentences").map((a) => span(a)[1]));
    const costs = layer("turbo:boundaries");
    assert.equal(costs.length, 1393);
    assert.equal(ends.size, 1393);
    assert.ok(costs.every((a) => ends.has(span(a)[1])), "every boundary cost ends where a sentence ends");
    // The names: most of them the girl's, which the list of cities has too, and a score that tells the six places from the rest.
    says("416 names, 6 of them places");
    const score = (a: TypedAnnotation): string => (a.probability ?? NaN).toFixed(2);
    const names = layer("turbo:entities").map((a) => ({ kind: a.value.case === "entity" ? a.value.value.kind : "", word: words(a).replace(/\s+/g, " "), at: span(a)[0], score: score(a) }));
    assert.equal(names.length, 416);
    says("The step `turbo-geo:names` looks words up in a list of 7,342 cities, and `Alice` is on it, a city in Texas. That's why 402 of its 416 names are `Alice`.");
    const alice = names.filter((n) => n.word.toLowerCase() === "alice");
    assert.equal(alice.length, 402);
    says("Look at the **score** on a location. It tells how often a name used in the same way was a place in texts where people had marked the places.");
    assert.ok(names.every((n) => Number(n.score) > 0 && Number(n.score) < 1), "every name has a score between 0 and 1");
    says("Nearly every `Alice` in the book scores 0.15, because it's also a first name and nothing next to it points to a place. In the texts used to write the rules, 73 of 478 such names were places.");
    assert.equal(alice.filter((n) => n.score === "0.15").length, 401);
    // The count behind that score, as the reference gives it.
    const counted = /^\| also a first name, with no evidence \|.*\| (\d+) of (\d+) \| 0\.15 \|$/m.exec(new TextDecoder().decode(readFileSync("docs/grpc-analysis.md")));
    if (!counted) throw new Error("docs/grpc-analysis.md no longer has the count behind the score of a first name");
    assert.deepEqual(counted.slice(1), ["73", "478"]);
    assert.equal(Math.round((100 * Number(counted[1])) / Number(counted[2])), 15, counted[0]);
    says("In *Alice, Texas* it would score 0.94.");
    for (const [said, scored] of [["Alice, Texas", "0.94"], ["Alice was beginning to get very tired.", "0.15"]] as const) {
      let found: string[] = [];
      for await (const { event } of client.analyzeDocumentProgressive({ docId: "lesson", text: said, steps: ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", "turbo-geo:names"], typedResult: { view: 0, offsets: OffsetMode.UTF8 } })) {
        if (event.case === "complete") found = (event.value.typed?.layers.find((l) => l.id === "turbo:entities")?.annotations ?? []).map(score);
      }
      assert.deepEqual(found, [scored], said);
    }
    says("To keep the places, take the locations that score 0.80 or more. This book has six such mentions. Five are in one sentence, in which Alice mixes up London, Paris and Rome. The sixth, Salt Lake City, is in the licence at the end of the file.");
    assert.equal(names.find((n) => n.word.toLowerCase() === "miss alice")?.kind, "person");
    const six = names.filter((n) => n.kind === "location" && Number(n.score) >= 0.8).sort((a, b) => a.at - b.at);
    assert.deepEqual(six.map((n) => n.word).sort(), ["London", "Paris", "Paris", "Rome", "Rome", "Salt Lake City"]);
    const mixed = layer("turbo:sentences").map(span).filter(([from, to]) => six.some((n) => n.at >= from && n.at < to));
    assert.deepEqual(mixed.map(([from, to]) => six.filter((n) => n.at >= from && n.at < to).length), [5, 1]);
    assert.ok(bytes.length - six[5].at < 20_000 && new TextDecoder().decode(bytes.subarray(0, six[5].at)).includes("END OF THE PROJECT GUTENBERG EBOOK"));
    // And none of the others is a place: the girl, Mary Ann, a David in the credits, orange marmalade and a sentence that starts with "Same".
    const others = names.filter((n) => !six.includes(n)).map((n) => n.word.toLowerCase());
    assert.deepEqual(others.filter((w) => w !== "alice").sort(), ["david", "mary", "mary", "mary", "mary", "miss alice", "orange", "same"]);
    const list = new TextDecoder().decode(readFileSync("analysis/geo/data/naturalearth-populated-places.txt")).split("\n").filter((l) => l && !l.startsWith("#"));
    assert.equal(list.length, 7342);
    const places = list.map((l) => l.split(";"));
    assert.deepEqual(
      places.filter((f) => f[2] === "Alice").map((f) => [f[6], f[7]].join(" ")),
      ["US Texas"],
    );
    // The chunks and the outline: the whole book, and the same eight passages in both.
    says("9 chunks: 8 passages, and one for the whole book");
    const chunks = layer("turbo:chunks").flatMap((a) => (a.value.case === "chunk" ? [{ at: span(a).join(".."), ...a.value.value }] : []));
    const passages = chunks.filter((c) => c.level === 0);
    assert.deepEqual([chunks.length, passages.length], [9, 8]);
    assert.deepEqual(
      chunks.filter((c) => c.level === 1).map((c) => [c.sentenceStart, c.sentenceEnd]),
      [[0, 1393]],
      "the ninth chunk is every sentence of the book",
    );
    says("9 entries of an outline: the book and its 8 passages");
    const outline = layer("turbo:levels").flatMap((a) => (a.value.case === "levelUnit" ? [{ at: span(a).join(".."), kind: a.value.value.kind }] : []));
    assert.deepEqual(
      outline.map((u) => u.kind),
      ["document", ...passages.map(() => "chunk")],
    );
    assert.deepEqual(
      outline.slice(1).map((u) => u.at),
      passages.map((c) => c.at),
      "the outline's passages are the chunks",
    );
    says("9 vectors, one for each chunk");
    assert.equal(layer("turbo:embeddings<turbo:chunks>").length, 9);
  });
});

test("Steps that run at the same time: the stage of each step is the lesson's, and the rows follow the plan", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { whole }) => {
    const rows = await wholeTable(whole);
    const stages = LESSON.table(STAGES);
    assert.deepEqual(
      stages.map((r) => r[0]),
      ["0", "1", "2", "3", "4"],
    );
    const named: string[] = [];
    for (const [stage, steps] of stages) {
      for (const step of steps.split(", ").map(plain)) {
        named.push(step);
        const row = rows.find((r) => r.step === step);
        assert.equal(row?.stage, stage, `the lesson puts ${step} in stage ${stage}`);
      }
    }
    assert.equal(new Set(named).size, 9, "the table names each of the nine steps once");
    says("The rows of the picture follow the plan, and the number on a row's mark is the order in which its event arrived.");
    const drawn = await pictureRows(whole);
    assert.deepEqual(
      drawn.slice(1, 10).map((r) => r.name),
      LESSON.table(TWELVE, 1).map((r) => plain(r[0])),
    );
  });
});

test("Each step sends the whole document so far: its size when each stage has reported and after the last step, what the words and the subwords add, and the sum of the copies", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { whole }, _errors, stack) => {
    const rows = await wholeTable(whole);
    const steps = rows.filter((r) => r.kind === "layers_ready");
    const stageSteps = new Map(LESSON.table(STAGES).map(([stage, list]) => [stage, list.split(", ").map(plain)]));
    const sizes = LESSON.table(EARLY);
    assert.equal(sizes.length, 4);
    // What the words and the subwords add: one call of the test's own, each step's copy against the copy before it.
    const client = createClient(AnalysisService, createConnectTransport({ baseUrl: stack.url, useBinaryFormat: true }));
    const added = new Map<string, number>();
    const copies: number[] = [];
    let before = 0;
    for await (const event of client.analyzeDocumentProgressive({ docId: "lesson", text: sampleText(ALICE), profile: PROFILE, model: MODEL })) {
      if (event.event.case !== "layersReady") continue;
      const size = event.event.value.graph.length;
      added.set(event.event.value.completedStep, size - before);
      copies.push(size);
      before = size;
    }
    const words = /the ([\d,]+) words add about (\d+) KB and the ([\d,]+) subwords about (\d+) KB/.exec(LESSON.prose);
    if (!words) throw new Error("the lesson no longer says what the words and the subwords add");
    const tens = (bytes: number): number => Math.round(bytes / 1e4) * 10;
    assert.equal(tens(added.get("turbo-tokenize:uax29-untyped") ?? 0), Number(words[2]), `the words add ${added.get("turbo-tokenize:uax29-untyped")} bytes`);
    assert.equal(tens(added.get("turbo:subwords") ?? 0), Number(words[4]), `the subwords add ${added.get("turbo:subwords")} bytes`);
    assert.ok(rows.some((r) => r.wrote === `turbo:tokens ${words[1]}`), `the lesson's ${words[1]} words`);
    assert.ok(rows.some((r) => r.wrote === `turbo:subwords ${words[3]}`), `the lesson's ${words[3]} subwords`);
    // The example table assumes stage order. Use the measured increments to replay it.
    // A live run may already have some of the next stage when the last step of this one reports.
    const bytesOf = (steps: string[]): number => steps.reduce((n, step) => n + (added.get(step) ?? NaN), 0);
    const close = (bytes: number, cell: string): boolean => Math.abs(bytes - sizeOf(cell)) <= (cell.endsWith(" MB") ? 50_000 : 50);
    for (const [when, size] of sizes) {
      const stage = /^both steps of stage (\d)$/.exec(when)?.[1];
      const through = when === "the last step" ? 4 : Number(stage);
      assert.ok(Number.isInteger(through), when);
      const reported = [...stageSteps].filter(([k]) => Number(k) <= through).flatMap(([, ids]) => ids);
      assert.ok(close(bytesOf(reported), size), `${when}: ${bytesOf(reported)} bytes, expected ${size}`);
    }
    // The two first steps share the original graph's bytes, assigned to whichever reported first.
    const seen: string[] = [];
    for (const row of steps) {
      seen.push(row.step);
      if (stageSteps.get("0")?.every((s) => seen.includes(s))) assert.ok(close(bytesOf(seen), row.doc), `${row.step}: ${row.doc}, ${bytesOf(seen)} bytes`);
    }
    // Two example orders, not bounds on every schedule.
    says("If the boundary costs come before the words and the names before the subwords, the nine copies add up to about 11 MB.");
    says("Put the words before the costs and leave the names until last and it can take over 12 MB, for a book of 170.6 KB.");
    const sumOf = (order: string[]): number => order.reduce(([at, all], step) => [at + (added.get(step) ?? NaN), all + at + (added.get(step) ?? NaN)], [0, 0])[1];
    const [first, last] = [["turbo-structure:blocks", "turbo-sentdetect:rules"], ["turbo:chunker"]];
    const late = sumOf([...first, "turbo:structure-boundaries", "turbo-tokenize:uax29-untyped", "turbo-geo:names", "turbo:subwords", ...last, "turbo:level-builder", "turbo:chunk-vectors"]);
    const early = sumOf([...first, "turbo-tokenize:uax29-untyped", "turbo:structure-boundaries", "turbo:subwords", ...last, "turbo:chunk-vectors", "turbo:level-builder", "turbo-geo:names"]);
    assert.equal(Math.round(late / 1e6), 11);
    assert.ok(early > 12e6, String(early));
    assert.equal(copies.length, 9);
    const captionText = ((await caption(whole).textContent()) ?? "").trim();
    const shown = /add up to ([\d.]+ [KMG]B), for a text of ([\d.]+ KB)\./.exec(captionText);
    if (!shown) throw new Error(`the caption gives no sum: ${captionText}`);
    assert.equal(shown[2], "170.6 KB");
    // The caption's sum is this run's: the nine copies of the table, as far as their one decimal says.
    const tableSum = steps.reduce((s, r) => s + sizeOf(r.doc), 0);
    assert.ok(Math.abs(tableSum - sizeOf(shown[1])) <= 0.5e6, `the table's copies add up to about ${tableSum} bytes and the caption says ${shown[1]}`);
    says("The line above the table gives the sum for your run.");
  });
});

test("Cancel a call and Give a call a deadline: the page shows the words the lesson quotes", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { cancel, deadline }) => {
    says("In the browser the call ends with the status `canceled`.");
    await runStream(cancel);
    assert.equal(await filled(cancel), 4);
    says("Four rows are filled and the rest stay empty.");
    assert.ok((await endSentence(cancel)).includes("The call ended with the status canceled,"));
    says("When the deadline ends the call, the status is `deadline_exceeded`.");
    says("If that is the first to notice, the message is `the operation timed out`.");
    says("The last frame of the picture tells you whose message reached the page.");
    await menu(deadline, "Deadline").selectOption("1");
    await runStream(deadline);
    const end = await endSentence(deadline);
    says("It keeps a timer too, and its message is `Connect deadline exceeded`.");
    says("Its message is `gRPC deadline exceeded`.");
    // Check the source of the message that reached the page.
    whoseWords(end);
    // The block's own deadline, run as a reader runs it a few times: every end that came at the deadline quotes one
    // of the messages the lesson names, with its source.
    await menu(deadline, "Deadline").selectOption(String(DEADLINE));
    const heard: string[] = [];
    for (let i = 0; i < 12; i++) {
      await runStream(deadline);
      const end = await endSentence(deadline);
      if (end.startsWith("All 12 events arrived, ")) heard.push("complete");
      else heard.push(whoseWords(end).words);
      await agrees(deadline, DEADLINE);
    }
    assert.equal(heard.length, 12, heard.join(", "));
  });
});

test("Cancel a call and Give a call a deadline: Pride and Prejudice is more than four times as long as the book, its twelve events bring more than 50 MB, each step's event is several megabytes, and the third picture's count is this book's", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { whole }, _errors, stack) => {
    const pride = CATALOG.find((x) => x.title === "Pride and Prejudice")?.file ?? "";
    says("it is more than four times as long, and its twelve events bring more than 50 MB into your browser.");
    assert.ok(fileBytes(pride) > 4 * fileBytes(ALICE), `${pride} is ${fileBytes(pride)} bytes and ${ALICE} ${fileBytes(ALICE)}`);
    const options_ = await menu(whole, "Text").locator("option").allTextContents();
    assert.ok(options_.includes("Pride and Prejudice"), options_.join(", "));
    const client = createClient(AnalysisService, createConnectTransport({ baseUrl: stack.url, useBinaryFormat: true }));
    let bytes = 0;
    let events = 0;
    const copies: number[] = [];
    const wrote = new Map([["started", "9 steps"]]);
    for await (const message of client.analyzeDocumentProgressive({ docId: "lesson", text: sampleText(pride), profile: PROFILE, model: MODEL })) {
      bytes += toBinary(AnalyzeProgressiveEventSchema, message).length;
      events++;
      if (message.event.case !== "layersReady") continue;
      const { completedStep, graph, layers } = message.event.value;
      copies.push(graph.length);
      wrote.set(completedStep, layers.map((l) => `${l.layer} ${l.items.toLocaleString("en-US")}`).join(", "));
    }
    assert.equal(events, 12);
    assert.ok(bytes > 50e6, `the twelve events carry ${bytes} bytes`);
    // The deadline's block sends this book, and its picture is a run of it.
    says("This block sends the longer book, *Pride and Prejudice*,");
    assert.equal(SAMPLES[2], pride);
    says("while it is busy reading an event of several megabytes, its timer has to wait.");
    assert.equal(copies.length, 9);
    assert.ok(Math.min(...copies) > 2e6, `the nine copies are ${copies.join(", ")} bytes`);
    const labels = PICTURES[2].filled.filter(([, label]) => label);
    assert.deepEqual(labels, labels.map(([row]) => [row, wrote.get(row)]), "what the third picture says beside its marks");
  });
});

/** The event lines of a printout of the stream program: number, kind, step, stage and what it wrote, with the time cut off. */
interface Printed {
  seq: number;
  kind: string;
  step: string;
  stage: string;
  wrote: string;
  line: string;
}
function printedEvents(lines: string[]): Printed[] {
  return lines
    .slice(3)
    .filter((l) => /^\s*\d+\s+\d+\s+\w/.test(l))
    .map((line) => {
      const seq = Number(line.slice(6, 10));
      const kind = line.slice(12, 24).trim();
      if (kind !== "layers_ready") return { seq, kind, step: line.slice(26), stage: "", wrote: "", line };
      return { seq, kind, step: line.slice(26, 54).trim(), stage: line.slice(56, 61).trim(), wrote: line.slice(71).trim(), line };
    });
}

test("Optional: run it from a terminal: the lesson's command passes what the block does, and prints what the lesson shows in all that does not vary, also with --stop-after 4", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { whole }, _errors, stack) => {
    const [command] = LESSON.fences(TERMINAL, "sh");
    const [shownOut] = LESSON.fences(TERMINAL, "text");
    // The block's own command passes the lesson's values.
    // The program's own options, after cargo's `--`.
    const programs = (line: string): Map<string, string> => new Map(options(line.replaceAll("\\\n", " ").split(" -- ")[1] ?? ""));
    const fromBlock = programs(await shownCommand(whole));
    const fromLesson = programs(command);
    assert.deepEqual([...fromLesson.keys()].sort(), ["model", "sample"]);
    for (const [key, value] of fromLesson) assert.equal(fromBlock.get(key), value, `--${key}`);
    const out = await typedCommand(command.trimEnd(), "stream", stack.grpc, BIN);
    const [lessonLines, printedLines] = [shownOut.split("\n"), out.split("\n")];
    // The header line, the blank line and the headings, word for word.
    assert.deepEqual(printedLines.slice(0, 3), lessonLines.slice(0, 3));
    assert.match(printedLines[0], /^sent alice_in_wonderland\.txt: \d+ bytes, profile default-v1, model potion-base-8M$/);
    const [want, got] = [printedEvents(lessonLines), printedEvents(printedLines)];
    assert.equal(got.length, 12);
    assert.equal(want.length, 12);
    assert.deepEqual(
      got.map((e) => e.seq),
      want.map((e) => e.seq),
    );
    // The two lines of a stage may change places; each step's stage and what it wrote may not.
    const key = (e: Printed): string => `${e.kind} | ${e.kind === "layers_ready" ? e.step : ""} | ${e.stage} | ${e.wrote}`;
    assert.deepEqual(got.map(key).sort(), want.map(key).sort());
    assert.deepEqual(
      [got[0], got[11]].map((e) => e.line.slice(8)),
      [want[0], want[11]].map((e) => e.line.slice(8)),
      "the plan and the receipt, but for the time",
    );
    // The graph includes the device name. Compare the terminal with this server,
    // and keep the byte count of the published run tied to its own example.
    assert.equal(want[10].step, "9 layers, a document of 1870850 bytes");
    const client = createClient(AnalysisService, createConnectTransport({ baseUrl: stack.url, useBinaryFormat: true }));
    const completed: string[] = [];
    for await (const { event } of client.analyzeDocumentProgressive({ docId: "lesson", text: sampleText(ALICE), profile: PROFILE, model: MODEL })) {
      if (event.case === "complete") completed.push(event.value.layers.length + " layers, a document of " + event.value.graph.length + " bytes");
    }
    assert.deepEqual(completed, [got[10].step]);
    assert.equal(got[10].line.slice(8, 26), want[10].line.slice(8, 26));
    const asRows = (es: Printed[]): EventRow[] => es.map((e, i) => ({ seq: e.seq, arrived: `${i} ms`, kind: e.kind, step: e.step, stage: e.stage, wrote: e.wrote, ran: "", doc: "", key: "", cells: new Map() }));
    inStageOrder(asRows(got), "the program's lines");
    inStageOrder(asRows(want), "the lesson's lines");
    const last = (lines: string[]): string => lines.filter(Boolean).at(-1) ?? "";
    assert.match(last(printedLines), /^12 events in \d+ ms$/);
    assert.match(last(lessonLines), /^12 events in \d+ ms$/);
    assert.equal(printedLines[printedLines.length - 1], "", "the printout ends with a line break");
    // --stop-after 4: four events, and the program cancels the call.
    says("Add `--stop-after 4`, and the program cancels the call after the fourth event, as the second block does.");
    const cut = await typedCommand(`${command.trimEnd()} --stop-after 4`, "stream", stack.grpc, BIN);
    const cutLines = cut.split("\n");
    assert.deepEqual(cutLines.slice(0, 3), lessonLines.slice(0, 3));
    assert.deepEqual(
      printedEvents(cutLines).map((e) => e.seq),
      [1, 2, 3, 4],
    );
    assert.match(last(cutLines), /^cancelled after 4 events, at \d+ ms$/);
    const finished = (await typedCommand(`${command.trimEnd()} --stop-after 12`, "stream", stack.grpc, BIN)).split("\n");
    assert.equal(printedEvents(finished).at(-1)?.kind, "receipt");
    assert.match(last(finished), /^12 events in \d+ ms$/);
  });
});

test("Where to go next: the two-sentence text gives twelve events, a cancel after 2, 6 and 8 fills that many rows, and a deadline of 1 ms fills none", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { whole, cancel, deadline }) => {
    says("In the first block, choose *Company relationships*, a text of two sentences, and run it. All twelve events arrive almost together.");
    await menu(whole, "Text").selectOption("company.txt");
    await runStream(whole);
    assert.equal((await eventRows(whole)).filter((r) => r.seq !== null).length, 12);
    assert.equal(await filled(whole), 12);
    says("In the second block, cancel after event 2, then after 6, then after 8, and watch how many rows fill.");
    for (const after of [2, 6, 8]) {
      await menu(cancel, "Cancel").selectOption(String(after));
      await runStream(cancel);
      assert.equal(await filled(cancel), after, `cancelled after event ${after}`);
    }
    says("In the third block, choose a deadline of 1 ms. If the call ends before the plan arrives, no row fills.");
    await menu(deadline, "Deadline").selectOption("1");
    await runStream(deadline);
    assert.equal(await filled(deadline), 0);
    assert.deepEqual(
      (await pictureRows(deadline)).map((r) => r.name),
      ["started"],
      "the plan never arrived, so the picture has only its first row",
    );
  });
});
