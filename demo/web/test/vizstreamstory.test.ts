// The story of the `run stream` figure, from one run written out by
// hand: what the page sent, the twelve events of one analysis of
// Alice's Adventures in Wonderland, and each way a call can end. Every
// sentence is held word for word, because the sentence is the lesson.

import { test } from "node:test";
import assert from "node:assert/strict";
import {
  arrivalSays,
  axisOf,
  bytesOf,
  captionOf,
  settled,
  emptySays,
  endSays,
  framesOf,
  group,
  legendOf,
  ms,
  noteOf,
  outOfTurn,
  promised,
  reservedSays,
  rowSays,
  rowsOf,
  runTime,
  sentSays,
  stagesOf,
  statusOf,
  tableOf,
  whoSaid,
  type Arrival,
  type End,
  type Run,
  type Sent,
} from "../src/viz/streamstory.js";

const PLAN = [
  "turbo-structure:blocks",
  "turbo-sentdetect:rules",
  "turbo-tokenize:uax29-untyped",
  "turbo:structure-boundaries",
  "turbo-geo:names",
  "turbo:subwords",
  "turbo:chunker",
  "turbo:level-builder",
  "turbo:chunk-vectors",
];

const step = (seq: number, at: number, name: string, stage: number, durationUs: number, layer: string, items: number, graph: number): Arrival => ({ kind: "layers_ready", seq, at, step: name, stage, durationUs, layers: [{ id: layer, items }], graph });

/**
 * A run on the development server with potion-base-8M. The sizes are
 * the page's own: the text as `Response.text()` gives it, without the
 * byte order mark (170,566 bytes), and the document copies a run of
 * that text reports. The times and run times are one run's; they vary.
 */
const EVENTS: Arrival[] = [
  { kind: "started", seq: 1, at: 141.0, plan: PLAN },
  step(2, 184.0, "turbo-structure:blocks", 0, 22873, "turbo:structure", 867, 524968),
  step(3, 223.3, "turbo-sentdetect:rules", 0, 89614, "turbo:sentences", 1393, 541860),
  step(4, 243.7, "turbo:structure-boundaries", 1, 572, "turbo:boundaries", 1393, 549030),
  step(5, 345.4, "turbo-tokenize:uax29-untyped", 1, 32829, "turbo:tokens", 29948, 1028428),
  step(6, 523.3, "turbo-geo:names", 2, 102058, "turbo:entities", 476, 1042963),
  step(7, 707.9, "turbo:subwords", 2, 202629, "turbo:subwords", 40921, 1861801),
  step(8, 901.3, "turbo:chunker", 3, 80286, "turbo:chunks", 9, 1862446),
  step(9, 966.9, "turbo:level-builder", 4, 161, "turbo:levels", 9, 1862923),
  step(10, 1112.5, "turbo:chunk-vectors", 4, 164450, "turbo:embeddings<turbo:chunks>", 9, 1872624),
  { kind: "complete", seq: 11, at: 1340.7, layers: PLAN.map((_, i) => ({ id: `l${i}`, items: 1 })), graph: 1872624 },
  { kind: "receipt", seq: 12, at: 1357.2, status: "COMPLETE", requested: 9, executed: 9 },
];

const SENT: Sent = { title: "Alice’s Adventures in Wonderland", bytes: 170566, profile: "default-v1", model: "potion-base-8M" };

/** The same run with the second stage reported the other way round: turbo:subwords before turbo-geo:names. */
const SWAPPED: Arrival[] = EVENTS.map((a) =>
  a.seq === 6 ? step(6, 455.8, "turbo:subwords", 2, 126729, "turbo:subwords", 40921, 1847266) : a.seq === 7 ? step(7, 523.3, "turbo-geo:names", 2, 127197, "turbo:entities", 476, 1861801) : a,
);

const runOf = (n: number, end: End | null, sent: Partial<Sent> = {}): Run => ({ sent: { ...SENT, ...sent }, arrivals: EVENTS.slice(0, n), end });
const whole = runOf(12, { how: "complete", at: 1357.2 });

test("the formats: times, a step's run time, sizes and counts", () => {
  assert.equal(ms(84), "84 ms");
  assert.equal(ms(1340.7), "1,341 ms");
  assert.equal(ms(0.2), "0 ms");
  assert.equal(runTime(25700), "25.7 ms");
  assert.equal(runTime(22873), "22.9 ms");
  assert.equal(runTime(164450), "164.5 ms");
  assert.equal(runTime(572), "0.6 ms");
  assert.equal(runTime(1234567), "1,234.6 ms");
  assert.equal(bytesOf(222), "222 bytes");
  assert.equal(bytesOf(1), "1 byte");
  assert.equal(bytesOf(524968), "525.0 KB");
  assert.equal(bytesOf(170566), "170.6 KB");
  assert.equal(bytesOf(1872624), "1.9 MB");
  assert.equal(bytesOf(999960), "1.0 MB");
  assert.equal(group(29948), "29,948");
  assert.equal(group(11147124), "11,147,124");
  assert.equal(group(999), "999");
});

test("the axis ends on a round number just beyond the time, with four to six ticks", () => {
  assert.deepEqual(axisOf(90), { end: 100, ticks: [0, 25, 50, 75, 100] });
  assert.deepEqual(axisOf(1359), { end: 1500, ticks: [0, 500, 1000, 1500] });
  assert.deepEqual(axisOf(61000), { end: 75000, ticks: [0, 25000, 50000, 75000] });
  for (const t of [1, 7, 150, 151, 999, 2000, 4103, 123456]) {
    const a = axisOf(t);
    assert.ok(a.end >= t, `${t}`);
    assert.ok(a.ticks.length >= 4 && a.ticks.length <= 6, `${t}: ${a.ticks}`);
    assert.equal(a.ticks[a.ticks.length - 1], a.end);
  }
});

test("every frame of the example run, word for word", () => {
  const says = framesOf(whole).map((f) => f.says);
  assert.deepEqual(says, [
    "The page sent one request with all of Alice’s Adventures in Wonderland, 170,566 bytes. It names the profile default-v1 and the model potion-base-8M.",
    "Event 1 arrived after 141 ms: the plan. It names 9 steps, and the server sends it before any of them runs.",
    "Event 2 arrived after 184 ms: turbo-structure:blocks has finished. It ran for 22.9 ms and wrote 867 annotations to turbo:structure.",
    "Event 3 arrived after 223 ms: turbo-sentdetect:rules has finished. It ran for 89.6 ms and wrote 1,393 annotations to turbo:sentences.",
    "Event 4 arrived after 244 ms: turbo:structure-boundaries has finished. It ran for 0.6 ms and wrote 1,393 annotations to turbo:boundaries. The plan lists it after turbo-tokenize:uax29-untyped, which has not reported yet. Neither needs the other, so neither waits.",
    "Event 5 arrived after 345 ms: turbo-tokenize:uax29-untyped has finished. It ran for 32.8 ms and wrote 29,948 annotations to turbo:tokens.",
    "Event 6 arrived after 523 ms: turbo-geo:names has finished. It ran for 102.1 ms and wrote 476 annotations to turbo:entities.",
    "Event 7 arrived after 708 ms: turbo:subwords has finished. It ran for 202.6 ms and wrote 40,921 annotations to turbo:subwords.",
    "Event 8 arrived after 901 ms: turbo:chunker has finished. It ran for 80.3 ms and wrote 9 annotations to turbo:chunks.",
    "Event 9 arrived after 967 ms: turbo:level-builder has finished. It ran for 0.2 ms and wrote 9 annotations to turbo:levels.",
    "Event 10 arrived after 1,113 ms: turbo:chunk-vectors has finished. It ran for 164.5 ms and wrote 9 annotations to turbo:embeddings<turbo:chunks>.",
    "Event 11 arrived after 1,341 ms: the finished document, with all 9 layers.",
    "Event 12 arrived after 1,357 ms: the receipt. Its status is COMPLETE: all 9 steps ran.",
    "All 12 events arrived, the last one after 1,357 ms. The first step reported after 184 ms, long before the finished document at 1,341 ms.",
  ]);
  const frames = framesOf(whole);
  assert.deepEqual(frames.map((f) => f.filled), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12]);
  assert.deepEqual(frames.map((f) => f.kind), ["sent", ...EVENTS.map(() => "arrival"), "end"]);
  assert.equal(frames[0].at, 0);
  assert.equal(frames[13].at, 1357.2);
  // A run still going has no end frame.
  assert.equal(framesOf(runOf(3, null)).length, 4);
});

test("the out-of-turn sentence is on event 4 only", () => {
  const out = EVENTS.map((_, i) => outOfTurn(whole, i));
  assert.deepEqual(out, ["", "", "", "turbo-tokenize:uax29-untyped", "", "", "", "", "", "", "", ""]);
});

test("one layer, two layers and none, one step and one annotation", () => {
  const run = (a: Arrival): Run => ({ sent: SENT, arrivals: [{ kind: "started", seq: 1, at: 10, plan: ["x"] }, a], end: null });
  const two: Arrival = { kind: "layers_ready", seq: 2, at: 20, step: "x", stage: 0, durationUs: 1500, layers: [{ id: "turbo:a", items: 5 }, { id: "turbo:b", items: 1 }], graph: 10 };
  assert.equal(arrivalSays(run(two), 1), "Event 2 arrived after 20 ms: x has finished. It ran for 1.5 ms and wrote 2 layers: turbo:a (5 annotations) and turbo:b (1 annotation).");
  assert.equal(arrivalSays(run({ ...two, layers: [] }), 1), "Event 2 arrived after 20 ms: x has finished. It ran for 1.5 ms and wrote no layer.");
  assert.equal(arrivalSays(run({ ...two, layers: [{ id: "turbo:a", items: 1 }] }), 1), "Event 2 arrived after 20 ms: x has finished. It ran for 1.5 ms and wrote 1 annotation to turbo:a.");
  assert.equal(arrivalSays(run(two), 0), "Event 1 arrived after 10 ms: the plan. It names 1 step, and the server sends it before that step runs.");
});

test("a failed step: its sentence, the steps that will not run, and the events promised", () => {
  const failed: Arrival = { kind: "step_failed", seq: 5, at: 300, step: "turbo:chunker", stage: 3, durationUs: 100, failure: "MESSAGE", skipped: ["turbo:level-builder", "turbo:chunk-vectors"] };
  const run: Run = { sent: SENT, arrivals: [...EVENTS.slice(0, 4), failed], end: null };
  assert.equal(arrivalSays(run, 4), 'Event 5 arrived after 300 ms: turbo:chunker failed. The server says: "MESSAGE". 2 steps that needed it will not run: turbo:level-builder and turbo:chunk-vectors.');
  assert.equal(arrivalSays({ ...run, arrivals: [...EVENTS.slice(0, 4), { ...failed, skipped: [] }] }, 4), 'Event 5 arrived after 300 ms: turbo:chunker failed. The server says: "MESSAGE".');
  assert.equal(arrivalSays({ ...run, arrivals: [...EVENTS.slice(0, 4), { ...failed, skipped: ["turbo:levels"] }] }, 4), 'Event 5 arrived after 300 ms: turbo:chunker failed. The server says: "MESSAGE". 1 step that needed it will not run: turbo:levels.');
  assert.equal(promised(run), 10);
  const rows = rowsOf(run);
  const skipped = rows.filter((r) => r.skipped).map((r) => r.name);
  assert.deepEqual(skipped, ["turbo:level-builder", "turbo:chunk-vectors"]);
  assert.equal(rowSays(run, rows, rows.findIndex((r) => r.name === "turbo:chunk-vectors"), false), "turbo:chunk-vectors will not run: turbo:chunker, which it needed, failed.");
  assert.equal(rows.find((r) => r.name === "turbo:chunker")?.arrival, 4);
});

test("a receipt says how many steps ran: all of them, or some", () => {
  const receipt = (status: string, executed: number, requested: number): string => arrivalSays({ sent: SENT, arrivals: [{ kind: "receipt", seq: 5, at: 40, status, executed, requested }], end: null }, 0);
  assert.equal(receipt("COMPLETE", 9, 9), "Event 5 arrived after 40 ms: the receipt. Its status is COMPLETE: all 9 steps ran.");
  assert.equal(receipt("CANCELLED", 3, 9), "Event 5 arrived after 40 ms: the receipt. Its status is CANCELLED: 3 of the 9 steps ran.");
  assert.equal(receipt("CANCELLED", 0, 9), "Event 5 arrived after 40 ms: the receipt. Its status is CANCELLED: 0 of the 9 steps ran.");
  assert.equal(receipt("COMPLETE", 1, 1), "Event 5 arrived after 40 ms: the receipt. Its status is COMPLETE: 1 of the 1 step ran.");
});

test("the end frame for each way a call ends", () => {
  assert.equal(endSays(runOf(4, { how: "cancelled", at: 243.7 }, { cancelAfter: 4 })), "The page cancelled the call after event 4, 244 ms after sending it. The call ended with the status canceled, and 8 of the 12 events never arrived.");
  assert.equal(endSays(runOf(6, { how: "stopped", at: 523.3 })), "You stopped the call after event 6, 523 ms after the page sent it. The call ended with the status canceled, and 6 of the 12 events never arrived.");
  assert.equal(endSays(runOf(0, { how: "stopped", at: 20 })), "You stopped the call before any event arrived, 20 ms after the page sent it. The call ended with the status canceled, so the page never learned the plan.");
  const deadline = (error: string, at = 166.2, n = 3): string => endSays(runOf(n, { how: "deadline", at, error }, { deadline: 150 }));
  assert.equal(deadline("the operation timed out"), 'The call ended at 166 ms, 16 ms after its deadline of 150 ms, with 3 events read. Its status is deadline_exceeded, and the message "the operation timed out" comes from this page\'s own timer. 9 of the 12 events never arrived.');
  assert.equal(deadline("Connect deadline exceeded", 150.9), 'The call ended at 151 ms, 1 ms after its deadline of 150 ms, with 3 events read. Its status is deadline_exceeded, and the message "Connect deadline exceeded" comes from the workbench\'s timer. 9 of the 12 events never arrived.');
  assert.equal(deadline("gRPC deadline exceeded"), 'The call ended at 166 ms, 16 ms after its deadline of 150 ms, with 3 events read. Its status is deadline_exceeded, and the message "gRPC deadline exceeded" comes from the server. 9 of the 12 events never arrived.');
  assert.equal(deadline("something else"), 'The call ended at 166 ms, 16 ms after its deadline of 150 ms, with 3 events read. Its status is deadline_exceeded, with the message "something else". 9 of the 12 events never arrived.');
  // The timer that fires between the receipt and the stream's end: nothing is missing.
  assert.equal(deadline("the operation timed out", 151, 12), 'The call ended at 151 ms, 1 ms after its deadline of 150 ms, with 12 events read. Its status is deadline_exceeded, and the message "the operation timed out" comes from this page\'s own timer. All 12 events had arrived by then.');
  // Not a whole millisecond late, or a timer that rounds the other way: at its deadline.
  for (const at of [150.4, 149.6]) {
    assert.equal(deadline("Connect deadline exceeded", at), 'The call ended at 150 ms, at its deadline of 150 ms, with 3 events read. Its status is deadline_exceeded, and the message "Connect deadline exceeded" comes from the workbench\'s timer. 9 of the 12 events never arrived.');
  }
  assert.equal(endSays(runOf(1, { how: "deadline", at: 166.2, error: "the operation timed out" }, { deadline: 150 })), 'The call ended at 166 ms, 16 ms after its deadline of 150 ms, with 1 event read. Its status is deadline_exceeded, and the message "the operation timed out" comes from this page\'s own timer. 11 of the 12 events never arrived.');
  assert.equal(endSays(runOf(0, { how: "deadline", at: 1.6, error: "the operation timed out" }, { deadline: 1 })), 'The call ended at 2 ms, 1 ms after its deadline of 1 ms, with no event read. Its status is deadline_exceeded, and the message "the operation timed out" comes from this page\'s own timer. No event arrived, so the page never learned the plan.');
  const all = "All 12 events arrived, the last one after 1,357 ms. The first step reported after 184 ms, long before the finished document at 1,341 ms.";
  assert.equal(endSays(runOf(12, whole.end, { deadline: 2000 })), `${all} The deadline of 2,000 ms was never reached.`);
  assert.equal(endSays(runOf(12, whole.end, { deadline: 1357 })), `${all} The deadline of 1,357 ms was never reached.`);
  assert.equal(endSays(runOf(12, whole.end, { deadline: 1350 })), `${all} That is past the deadline of 1,350 ms: the last events were already on their way when the time was up.`);
  assert.equal(endSays(runOf(12, whole.end, { cancelAfter: 20 })), `${all} The page was to cancel the call after event 20, and there was none.`);
  // A server that closes the stream early, and one that sends nothing.
  assert.equal(endSays(runOf(5, { how: "complete", at: 345.4 })), "The server ended the call after 5 events, 345 ms after the page sent it: 7 of the 12 events never arrived.");
  assert.equal(endSays(runOf(0, { how: "complete", at: 30 })), "The call ended after 30 ms. No event arrived, so the page never learned the plan.");
  // A short text: the first step is not long before the answer, and the sentence does not say it is.
  const quick: Run = { sent: SENT, arrivals: EVENTS.map((a) => ({ ...a, at: 20 + a.seq })), end: { how: "complete", at: 33 } };
  assert.equal(endSays(quick), "All 12 events arrived, the last one after 33 ms. The first step reported after 22 ms, before the finished document at 31 ms.");
});

test("who said a deadline passed, by the error's text", () => {
  assert.equal(whoSaid("the operation timed out"), "this page's own timer");
  assert.equal(whoSaid("Connect deadline exceeded"), "the workbench's timer");
  assert.equal(whoSaid("gRPC deadline exceeded"), "the server");
  assert.equal(whoSaid("deadline"), "");
});

test("the sent sentence and the note name a deadline and a cancel", () => {
  const sent = "The page sent one request with all of Alice’s Adventures in Wonderland, 170,566 bytes. It names the profile default-v1 and the model potion-base-8M.";
  assert.equal(sentSays({ ...SENT, deadline: 150 }), `${sent} The call has a deadline of 150 ms.`);
  assert.equal(sentSays({ ...SENT, cancelAfter: 4 }), `${sent} The page will cancel the call after event 4.`);
  const note = "One call to AnalyzeDocumentProgressive with 170,566 bytes of text. Each event of the answer is drawn on the time axis as it arrives.";
  assert.equal(noteOf(SENT), note);
  assert.equal(noteOf({ ...SENT, deadline: 150 }), `${note} The call has a deadline of 150 ms.`);
  assert.equal(noteOf({ ...SENT, cancelAfter: 4 }), `${note} The page cancels it after event 4.`);
});

test("the status line for each end", () => {
  assert.equal(statusOf(whole), "12 events in 1,357 ms, measured in this browser. That includes the trip through the workbench.");
  assert.equal(statusOf(runOf(4, { how: "cancelled", at: 243.7 }, { cancelAfter: 4 })), "The page cancelled the call after 4 events, as this block asks.");
  assert.equal(statusOf(runOf(1, { how: "cancelled", at: 141 }, { cancelAfter: 1 })), "The page cancelled the call after 1 event, as this block asks.");
  assert.equal(statusOf(runOf(6, { how: "stopped", at: 523.3 })), "Stopped after 6 events.");
  assert.equal(statusOf(runOf(0, { how: "stopped", at: 20 })), "Stopped before any event.");
  assert.equal(statusOf(runOf(3, { how: "deadline", at: 150.2, error: "the operation timed out" }, { deadline: 150 })), "The call ended at its deadline of 150 ms, after 3 events.");
  assert.equal(statusOf(runOf(3, { how: "deadline", at: 166.2, error: "the operation timed out" }, { deadline: 150 })), "The call ended 16 ms after its deadline of 150 ms, after 3 events.");
  assert.equal(statusOf(runOf(0, { how: "deadline", at: 1.2, error: "the operation timed out" }, { deadline: 1 })), "The call ended at its deadline of 1 ms, before any event.");
  assert.equal(statusOf(runOf(3, null)), "");
});

test("the rows: started alone before the plan, then every promised event in plan order", () => {
  assert.deepEqual(rowsOf(runOf(0, null)).map((r) => r.key), ["started"]);
  const after = rowsOf(runOf(1, null));
  assert.deepEqual(after.map((r) => r.name), ["started", ...PLAN, "complete", "receipt"]);
  assert.equal(after[0].arrival, 0);
  assert.ok(after.slice(1).every((r) => r.arrival === undefined && r.stage === undefined && r.promised));
  // Event 4 fills the row of turbo:structure-boundaries, which the plan lists fourth: rows are in plan order, marks are numbered by arrival.
  const four = rowsOf(runOf(4, null));
  assert.deepEqual(four.map((r) => r.arrival), [0, 1, 2, undefined, 3, undefined, undefined, undefined, undefined, undefined, undefined, undefined]);
  assert.deepEqual(stagesOf(four), [
    { stage: 0, first: 1, last: 2 },
    { stage: 1, first: 4, last: 4 },
  ]);
  assert.deepEqual(stagesOf(rowsOf(whole)).map((s) => [s.stage, s.first, s.last]), [
    [0, 1, 2],
    [1, 3, 4],
    [2, 5, 6],
    [3, 7, 7],
    [4, 8, 9],
  ]);
  // A step the plan did not promise gets a row at its arrival, after the plan's steps.
  const extra: Run = { sent: SENT, arrivals: [...EVENTS.slice(0, 3), step(4, 250, "turbo:extra", 1, 10, "turbo:x", 2, 600000)], end: null };
  const rows = rowsOf(extra);
  assert.deepEqual(rows.map((r) => r.name), ["started", ...PLAN, "turbo:extra", "complete", "receipt"]);
  assert.equal(rows[10].promised, false);
  assert.equal(rows[10].arrival, 3);
});

test("an empty row reads as not yet while the call runs, and as never once it has ended", () => {
  const run = runOf(4, { how: "cancelled", at: 243.7 }, { cancelAfter: 4 });
  const rows = rowsOf(run);
  const chunker = rows.findIndex((r) => r.name === "turbo:chunker");
  assert.equal(rowSays(run, rows, chunker, true), "turbo:chunker has not reported: the call ended before its event arrived.");
  assert.equal(rowSays(run, rows, chunker, false), "turbo:chunker has not reported yet.");
  assert.equal(rowSays(run, rows, 4, true), framesOf(run)[4].says);
  assert.equal(emptySays(rows[10], true), "The finished document has not arrived: the call ended before it arrived.");
  assert.equal(emptySays(rows[11], false), "The receipt has not arrived yet.");
  assert.equal(emptySays(rowsOf(runOf(0, null))[0], false), "The plan has not arrived yet.");
});

test("the table: the events in the order they arrived, then the ones that never did", () => {
  const t = tableOf(whole);
  assert.equal(t.length, 12);
  assert.deepEqual(t[0], { key: "started", seq: "1", arrived: "141 ms", event: "started", step: "", stage: "", wrote: "the plan, 9 steps", ran: "", doc: "", missing: false });
  assert.deepEqual(t[3], { key: "step:turbo:structure-boundaries", seq: "4", arrived: "244 ms", event: "layers_ready", step: "turbo:structure-boundaries", stage: "1", wrote: "turbo:boundaries 1,393", ran: "0.6 ms", doc: "549.0 KB", missing: false });
  assert.equal(t[1].doc, "525.0 KB");
  assert.equal(t[4].doc, "1.0 MB");
  assert.equal(t[6].doc, "1.9 MB");
  assert.equal(t[10].wrote, "9 layers");
  assert.equal(t[11].wrote, "status COMPLETE, 9 of 9 steps ran");
  const cut = tableOf(runOf(4, { how: "cancelled", at: 243.7 }, { cancelAfter: 4 }));
  assert.equal(cut.length, 12);
  assert.deepEqual(cut.slice(4).map((r) => [r.arrived, r.event, r.step, r.missing]), [
    ["never arrived", "layers_ready", "turbo-tokenize:uax29-untyped", true],
    ["never arrived", "layers_ready", "turbo-geo:names", true],
    ["never arrived", "layers_ready", "turbo:subwords", true],
    ["never arrived", "layers_ready", "turbo:chunker", true],
    ["never arrived", "layers_ready", "turbo:level-builder", true],
    ["never arrived", "layers_ready", "turbo:chunk-vectors", true],
    ["never arrived", "complete", "", true],
    ["never arrived", "receipt", "", true],
  ]);
  // While the call runs, only what arrived.
  assert.equal(tableOf(runOf(4, null)).length, 4);
});

test("the captions, and the nine copies of the document add up to 11.1 MB in one order and 12.0 MB in the other", () => {
  const sumOf = (events: Arrival[]): number => events.reduce((s, a) => s + (a.kind === "layers_ready" ? (a.graph ?? 0) : 0), 0);
  assert.equal(sumOf(EVENTS), 11147043);
  const ran = " The column run time is how long each step ran on the server.";
  assert.equal(captionOf(whole), "Every event, in the order it arrived. The 9 copies of the document in the steps' events add up to 11.1 MB, for a text of 170.6 KB." + ran);
  // Each copy is the document as it stands when its step reports, so the sum depends on the order the steps report in.
  assert.equal(sumOf(SWAPPED), 11951346);
  assert.equal(captionOf({ sent: SENT, arrivals: SWAPPED, end: whole.end }), "Every event, in the order it arrived. The 9 copies of the document in the steps' events add up to 12.0 MB, for a text of 170.6 KB." + ran);
  assert.equal(captionOf(runOf(6, { how: "stopped", at: 176.4 })), "The 6 events that arrived before the call ended at 176 ms, then the 6 that never did." + ran);
  assert.equal(captionOf(runOf(4, { how: "cancelled", at: 243.7 }, { cancelAfter: 4 })), "The 4 events that arrived before the call ended at 244 ms, then the 8 that never did." + ran);
  // Every event in, and the timer's end after them; a server that closed the stream early; and one that sent nothing.
  assert.equal(captionOf(runOf(12, { how: "deadline", at: 1360, error: "the operation timed out" }, { deadline: 1350 })), "The 12 events that arrived before the call ended at 1,360 ms, in the order they arrived." + ran);
  assert.equal(captionOf(runOf(5, { how: "complete", at: 345.4 })), "The 5 events that arrived before the call ended at 345 ms, then the 7 that never did." + ran);
  assert.equal(captionOf(runOf(0, { how: "complete", at: 30 })), "No event arrived before the call ended at 30 ms.");
  // The plan alone has no step's run time to explain.
  assert.equal(captionOf(runOf(1, { how: "cancelled", at: 141 }, { cancelAfter: 1 })), "The 1 event that arrived before the call ended at 141 ms, then the 11 that never did.");
  assert.equal(captionOf(runOf(3, { how: "deadline", at: 166.2, error: "the operation timed out" }, { deadline: 150 })), "The 3 events that arrived before the call ended at 166 ms, then the 9 that never did." + ran);
  assert.equal(captionOf(runOf(0, { how: "deadline", at: 1.2, error: "the operation timed out" }, { deadline: 1 })), "No event arrived before the call ended at 1 ms.");
  assert.equal(captionOf(runOf(1, null)), "The 1 event that has arrived so far, in the order it arrived.");
  assert.equal(captionOf(runOf(4, null)), "The 4 events that have arrived so far, in the order they arrived." + ran);
});

test("a Stop or a cancel after the receipt leaves the call complete, and a complete call ended with its last event", () => {
  assert.deepEqual(settled({ how: "stopped", at: 1400 }, whole), { how: "complete", at: 1357.2 });
  assert.deepEqual(settled({ how: "cancelled", at: 1400 }, whole), { how: "complete", at: 1357.2 });
  assert.deepEqual(settled({ how: "complete", at: 1400 }, whole), { how: "complete", at: 1357.2 });
  assert.deepEqual(settled({ how: "complete", at: 30 }, runOf(0, null)), { how: "complete", at: 30 });
  assert.deepEqual(settled({ how: "stopped", at: 900 }, runOf(11, null)), { how: "stopped", at: 900 });
  assert.deepEqual(settled({ how: "stopped", at: 20 }, runOf(0, null)), { how: "stopped", at: 20 });
  const late = { how: "deadline", at: 1400, error: "the operation timed out" } as const;
  assert.deepEqual(settled(late, whole), late);
  assert.equal(statusOf({ ...whole, end: settled({ how: "stopped", at: 1400 }, whole) }), statusOf(whole));
});

test("the legend holds only what the picture holds at the frame", () => {
  assert.deepEqual(legendOf(runOf(0, null)), ["empty"]);
  assert.deepEqual(legendOf(runOf(1, null)), ["started", "empty"]);
  assert.deepEqual(legendOf(runOf(4, null)), ["started", "layers_ready", "empty"]);
  assert.deepEqual(legendOf(runOf(4, { how: "cancelled", at: 243.7 }, { cancelAfter: 4 })), ["started", "layers_ready", "empty"]);
  assert.deepEqual(legendOf(whole), ["started", "layers_ready", "complete", "receipt"]);
  // A replay at an earlier frame of the whole run.
  assert.deepEqual(legendOf(whole, 11), ["started", "layers_ready", "complete", "empty"]);
  assert.deepEqual(legendOf(runOf(0, { how: "deadline", at: 1.2, error: "the operation timed out" }, { deadline: 1 })), ["empty"]);
  const failed: Arrival = { kind: "step_failed", seq: 5, at: 300, step: "turbo:chunker", stage: 3, durationUs: 100, failure: "MESSAGE", skipped: [] };
  assert.deepEqual(legendOf({ sent: SENT, arrivals: [...EVENTS.slice(0, 4), failed], end: null }), ["started", "layers_ready", "step_failed", "empty"]);
});

test("the narration keeps room for its longest sentence", () => {
  const longest = (sent: Sent): number => Math.max(...reservedSays(sent).map((s) => s.length));
  // Every sentence of the example run, and every end of it, fits in the room kept.
  const ends: Run[] = [whole, runOf(12, whole.end, { deadline: 150 }), runOf(4, { how: "cancelled", at: 243.7 }, { cancelAfter: 4 }), runOf(6, { how: "stopped", at: 523.3 }), runOf(0, { how: "stopped", at: 40 })];
  for (const run of ends) for (const f of framesOf(run)) assert.ok(f.says.length <= longest(run.sent), f.says);
  const timed = { ...SENT, deadline: 150 };
  for (const error of ["the operation timed out", "Connect deadline exceeded", "gRPC deadline exceeded"]) {
    for (const f of framesOf(runOf(3, { how: "deadline", at: 166.2, error }, { deadline: 150 }))) assert.ok(f.says.length <= longest(timed), f.says);
  }
  // A block with a deadline keeps room for the deadline's ends, and one without does not need it.
  assert.ok(reservedSays(timed).some((s) => s.includes("deadline_exceeded")));
  assert.ok(!reservedSays(SENT).some((s) => s.includes("deadline_exceeded")));
  assert.ok(reservedSays({ ...SENT, cancelAfter: 4 }).some((s) => s.startsWith("The page cancelled the call")));
});
