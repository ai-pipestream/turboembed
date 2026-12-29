// The frames, tables and lines of the `run values` figure
// (viz/valuestory.ts) with no page: the lesson's own text as the
// development server read it, the text without its dateline, and the
// text with `2,800 t` for `2,800 tons`, annotation for annotation, with the
// mention rule, every cell of both tables, every frame's sentence, the
// ledger's values, the reading line and the summary lines.

import { test } from "node:test";
import assert from "node:assert/strict";
import { create } from "@bufbuild/protobuf";
import { TypedDocumentResultSchema } from "../src/gen/turbo_typed_annotations_pb.js";
import {
  IDLE,
  kindsOf,
  ledgerValue,
  mentionReads,
  mentionRow,
  mentionsCaption,
  mentionsOf,
  movesForward,
  annotationRows,
  annotationsCaption,
  story,
  summaryLine,
  valueDoc,
  written,
  type DocDate,
  type Annotation,
  type ValueDoc,
} from "../src/viz/valuestory.js";

export const LINES = [
  "London, 2 October 1872. Mr. Phileas Fogg has bet £20,000 that he will go round the world and be back in 80 days.",
  "He left tonight at 8.45 p.m. with one bag and 20,000 pounds in bank notes.",
  "The steamer Mongolia, of 2,800 tons, has 138 hr for the 1,310 mi from Suez to Aden and is due at Bombay on 22 October.",
  "A reward of £2,000 and 5% of the sum is offered for the thief who took £55,000 from the Bank of England.",
];

export const LESSON_ANNOTATIONS: Annotation[] = [
  {start: 8, end: 9, value: {case: "number", coefficient: "2", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "2"}},
  {start: 18, end: 22, value: {case: "number", coefficient: "1872", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "1872"}},
  {start: 51, end: 57, value: {case: "number", coefficient: "20000", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "20000"}},
  {start: 105, end: 107, value: {case: "number", coefficient: "80", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "80"}},
  {start: 133, end: 137, value: {case: "number", coefficient: "845", scale: 2, multiplier: "one", marker: "none", notation: "latin-us", plainValue: "8.45"}},
  {start: 160, end: 166, value: {case: "number", coefficient: "20000", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "20000"}},
  {start: 214, end: 219, value: {case: "number", coefficient: "2800", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "2800"}},
  {start: 230, end: 233, value: {case: "number", coefficient: "138", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "138"}},
  {start: 245, end: 250, value: {case: "number", coefficient: "1310", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "1310"}},
  {start: 296, end: 298, value: {case: "number", coefficient: "22", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "22"}},
  {start: 322, end: 327, value: {case: "number", coefficient: "2000", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "2000"}},
  {start: 332, end: 333, value: {case: "number", coefficient: "5", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "5"}},
  {start: 382, end: 388, value: {case: "number", coefficient: "55000", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "55000"}},
  {start: 49, end: 57, value: {case: "money", currency: "GBP", coefficient: "20000", plainAmount: "20000"}},
  {start: 160, end: 173, value: {case: "money", currency: "GBP", coefficient: "20000", plainAmount: "20000"}},
  {start: 320, end: 327, value: {case: "money", currency: "GBP", coefficient: "2000", plainAmount: "2000"}},
  {start: 380, end: 388, value: {case: "money", currency: "GBP", coefficient: "55000", plainAmount: "55000"}},
  {start: 230, end: 236, value: {case: "quantity", unit: "hr", coefficient: "138", plainValue: "138"}},
  {start: 245, end: 253, value: {case: "quantity", unit: "mi", coefficient: "1310", plainValue: "1310"}},
  {start: 332, end: 334, value: {case: "quantity", unit: "%", coefficient: "5", plainValue: "5", isPercent: true}},
  {start: 8, end: 22, value: {case: "temporal", granularity: "DAY", origin: "ABSOLUTE", iso: "1872-10-02", year: 1872, period: 10, day: 2}},
  {start: 102, end: 112, value: {case: "temporal", granularity: "DAY", origin: "RELATIVE", iso: "1872-12-21", year: 1872, period: 12, day: 21}},
  {start: 8, end: 22, value: {case: "time", kind: "date", grain: "day", start: "-3068841600", timex: "1872-10-02"}},
  {start: 102, end: 112, value: {case: "time", kind: "date", grain: "day", start: "-3061929600", timex: "1872-12-21"}},
  {start: 122, end: 142, value: {case: "time", kind: "datetime", grain: "minute", start: "-3068766900", timex: "1872-10-02T20:45"}},
  {start: 230, end: 236, value: {case: "time", kind: "duration", grain: "hour", durationMs: "496800000", timex: "PT138H"}},
  {start: 296, end: 306, value: {case: "time", kind: "date", grain: "day", start: "-3067113600", ambiguous: true, timex: "XXXX-10-22"}},
];
export const LESSON_DATE: DocDate | null = {start: 8, end: 22, year: 1872, month: 10, day: 2, iso: "1872-10-02"};

export const NO_DATE_ANNOTATIONS: Annotation[] = [
  {start: 27, end: 33, value: {case: "number", coefficient: "20000", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "20000"}},
  {start: 81, end: 83, value: {case: "number", coefficient: "80", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "80"}},
  {start: 109, end: 113, value: {case: "number", coefficient: "845", scale: 2, multiplier: "one", marker: "none", notation: "latin-us", plainValue: "8.45"}},
  {start: 136, end: 142, value: {case: "number", coefficient: "20000", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "20000"}},
  {start: 190, end: 195, value: {case: "number", coefficient: "2800", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "2800"}},
  {start: 206, end: 209, value: {case: "number", coefficient: "138", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "138"}},
  {start: 221, end: 226, value: {case: "number", coefficient: "1310", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "1310"}},
  {start: 272, end: 274, value: {case: "number", coefficient: "22", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "22"}},
  {start: 298, end: 303, value: {case: "number", coefficient: "2000", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "2000"}},
  {start: 308, end: 309, value: {case: "number", coefficient: "5", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "5"}},
  {start: 358, end: 364, value: {case: "number", coefficient: "55000", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "55000"}},
  {start: 25, end: 33, value: {case: "money", currency: "GBP", coefficient: "20000", plainAmount: "20000"}},
  {start: 136, end: 149, value: {case: "money", currency: "GBP", coefficient: "20000", plainAmount: "20000"}},
  {start: 296, end: 303, value: {case: "money", currency: "GBP", coefficient: "2000", plainAmount: "2000"}},
  {start: 356, end: 364, value: {case: "money", currency: "GBP", coefficient: "55000", plainAmount: "55000"}},
  {start: 206, end: 212, value: {case: "quantity", unit: "hr", coefficient: "138", plainValue: "138"}},
  {start: 221, end: 229, value: {case: "quantity", unit: "mi", coefficient: "1310", plainValue: "1310"}},
  {start: 308, end: 310, value: {case: "quantity", unit: "%", coefficient: "5", plainValue: "5", isPercent: true}},
  {start: 78, end: 88, value: {case: "time", kind: "date", grain: "day"}},
  {start: 98, end: 118, value: {case: "time", kind: "datetime", grain: "minute"}},
  {start: 206, end: 212, value: {case: "time", kind: "duration", grain: "hour", durationMs: "496800000", timex: "PT138H"}},
  {start: 272, end: 282, value: {case: "time", kind: "date", grain: "day", ambiguous: true}},
];
export const NO_DATE_DATE: DocDate | null = null;

export const TONS_ANNOTATIONS: Annotation[] = [
  {start: 8, end: 9, value: {case: "number", coefficient: "2", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "2"}},
  {start: 18, end: 22, value: {case: "number", coefficient: "1872", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "1872"}},
  {start: 51, end: 57, value: {case: "number", coefficient: "20000", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "20000"}},
  {start: 105, end: 107, value: {case: "number", coefficient: "80", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "80"}},
  {start: 133, end: 137, value: {case: "number", coefficient: "845", scale: 2, multiplier: "one", marker: "none", notation: "latin-us", plainValue: "8.45"}},
  {start: 160, end: 166, value: {case: "number", coefficient: "20000", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "20000"}},
  {start: 214, end: 219, value: {case: "number", coefficient: "2800", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "2800"}},
  {start: 227, end: 230, value: {case: "number", coefficient: "138", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "138"}},
  {start: 242, end: 247, value: {case: "number", coefficient: "1310", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "1310"}},
  {start: 293, end: 295, value: {case: "number", coefficient: "22", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "22"}},
  {start: 319, end: 324, value: {case: "number", coefficient: "2000", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "2000"}},
  {start: 329, end: 330, value: {case: "number", coefficient: "5", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "5"}},
  {start: 379, end: 385, value: {case: "number", coefficient: "55000", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "55000"}},
  {start: 49, end: 57, value: {case: "money", currency: "GBP", coefficient: "20000", plainAmount: "20000"}},
  {start: 160, end: 173, value: {case: "money", currency: "GBP", coefficient: "20000", plainAmount: "20000"}},
  {start: 317, end: 324, value: {case: "money", currency: "GBP", coefficient: "2000", plainAmount: "2000"}},
  {start: 377, end: 385, value: {case: "money", currency: "GBP", coefficient: "55000", plainAmount: "55000"}},
  {start: 214, end: 221, value: {case: "quantity", unit: "t", coefficient: "2800", plainValue: "2800"}},
  {start: 227, end: 233, value: {case: "quantity", unit: "hr", coefficient: "138", plainValue: "138"}},
  {start: 242, end: 250, value: {case: "quantity", unit: "mi", coefficient: "1310", plainValue: "1310"}},
  {start: 329, end: 331, value: {case: "quantity", unit: "%", coefficient: "5", plainValue: "5", isPercent: true}},
  {start: 8, end: 22, value: {case: "temporal", granularity: "DAY", origin: "ABSOLUTE", iso: "1872-10-02", year: 1872, period: 10, day: 2}},
  {start: 102, end: 112, value: {case: "temporal", granularity: "DAY", origin: "RELATIVE", iso: "1872-12-21", year: 1872, period: 12, day: 21}},
  {start: 8, end: 22, value: {case: "time", kind: "date", grain: "day", start: "-3068841600", timex: "1872-10-02"}},
  {start: 102, end: 112, value: {case: "time", kind: "date", grain: "day", start: "-3061929600", timex: "1872-12-21"}},
  {start: 122, end: 142, value: {case: "time", kind: "datetime", grain: "minute", start: "-3068766900", timex: "1872-10-02T20:45"}},
  {start: 227, end: 233, value: {case: "time", kind: "duration", grain: "hour", durationMs: "496800000", timex: "PT138H"}},
  {start: 293, end: 303, value: {case: "time", kind: "date", grain: "day", start: "-3067113600", ambiguous: true, timex: "XXXX-10-22"}},
];
export const TONS_DATE: DocDate | null = {start: 8, end: 22, year: 1872, month: 10, day: 2, iso: "1872-10-02"};

const LESSON: ValueDoc = { text: LINES.join("\n"), annotations: LESSON_ANNOTATIONS, date: LESSON_DATE };
const NO_DATE: ValueDoc = { text: LINES.join("\n").replace("London, 2 October 1872. ", ""), annotations: NO_DATE_ANNOTATIONS, date: NO_DATE_DATE };
const TONS: ValueDoc = { text: LINES.join("\n").replace("2,800 tons", "2,800 t"), annotations: TONS_ANNOTATIONS, date: TONS_DATE };

/** The mentions table of the lesson, as the lesson prints it under "From words to values". */
const TABLE = [
  [1, "8..22", "2 October 1872", "date", "2, 1872", "", "", "1872-10-02", "1872-10-02"],
  [2, "49..57", "£20,000", "money", "20000", "20000 GBP", "", "", ""],
  [3, "102..112", "in 80 days", "date", "80", "", "", "1872-12-21", "1872-12-21"],
  [4, "122..142", "tonight at 8.45 p.m.", "time", "8.45", "", "", "", "1872-10-02T20:45"],
  [5, "160..173", "20,000 pounds", "money", "20000", "20000 GBP", "", "", ""],
  [6, "214..219", "2,800", "number", "2800", "", "", "", ""],
  [7, "230..236", "138 hr", "quantity", "138", "", "138 hr", "", "PT138H"],
  [8, "245..253", "1,310 mi", "quantity", "1310", "", "1310 mi", "", ""],
  [9, "296..306", "22 October", "date", "22", "", "", "", "XXXX-10-22"],
  [10, "320..327", "£2,000", "money", "2000", "2000 GBP", "", "", ""],
  [11, "332..334", "5%", "quantity", "5", "", "5 %", "", ""],
  [12, "380..388", "£55,000", "money", "55000", "55000 GBP", "", "", ""],
];

test("the lesson's text is 414 bytes with 27 annotations, and they make the 12 mentions of the lesson's table", () => {
  assert.equal(new TextEncoder().encode(LESSON.text).length, 414);
  assert.equal(LESSON.annotations.length, 27);
  const ms = mentionsOf(LESSON);
  assert.equal(ms.length, 12);
  ms.forEach((m, k) => {
    const r = mentionRow(m);
    assert.deepEqual([r.n, r.bytes, r.written, m.kind, r.number, r.money, r.quantity, r.date, r.time], TABLE[k], `mention ${k + 1}`);
  });
});

const num = (start: number, end: number, plain: string): Annotation => ({ start, end, value: { case: "number", coefficient: plain, multiplier: "one", marker: "none", notation: "latin-us", plainValue: plain } });

test("a mention is the annotations that overlap: apart they are apart, and two that only touch are two", () => {
  const apart: ValueDoc = { text: "1 and 2", annotations: [num(6, 7, "2"), num(0, 1, "1")], date: null };
  assert.deepEqual(mentionsOf(apart).map((m) => [m.n, m.start, m.end, m.written]), [[1, 0, 1, "1"], [2, 6, 7, "2"]]);
  const touch: ValueDoc = { text: "12", annotations: [num(0, 1, "1"), num(1, 2, "2")], date: null };
  assert.deepEqual(mentionsOf(touch).map((m) => [m.start, m.end]), [[0, 1], [1, 2]]);
  // An annotation that starts inside another and ends past it widens the mention.
  const chain: ValueDoc = { text: "abcdef", annotations: [num(0, 3, "1"), num(2, 5, "2"), num(4, 6, "3")], date: null };
  assert.deepEqual(mentionsOf(chain).map((m) => [m.start, m.end, m.annotations.length]), [[0, 6, 3]]);
});

test("the variants: no dateline makes 11 mentions and 22 annotations with no date, and 2,800 t makes mention 6 a quantity", () => {
  const nd = mentionsOf(NO_DATE);
  assert.equal(nd.length, 11);
  assert.equal(NO_DATE.annotations.length, 22);
  assert.equal(NO_DATE.date, null);
  assert.deepEqual(nd.map((m) => m.kind), ["money", "date", "time", "money", "number", "quantity", "quantity", "date", "money", "quantity", "money"]);
  assert.deepEqual(nd.map(ledgerValue), ["20000 GBP", "no value", "no value", "20000 GBP", "2800", "138 hr and PT138H", "1310 mi", "no value", "2000 GBP", "5 %", "55000 GBP"]);
  const t = mentionsOf(TONS);
  assert.equal(TONS.annotations.length, 28);
  assert.deepEqual([t[5].written, t[5].kind, t[5].start, t[5].end, ledgerValue(t[5])], ["2,800 t", "quantity", 214, 221, "2800 t"]);
  assert.deepEqual(kindsOf(t), ["money", "quantity", "date", "time"]);
});

test("the kinds, in the legend's order, and each mention's ledger value", () => {
  const ms = mentionsOf(LESSON);
  assert.deepEqual(kindsOf(ms), ["number", "money", "quantity", "date", "time"]);
  assert.deepEqual(ms.map(ledgerValue), ["1872-10-02", "20000 GBP", "1872-12-21", "1872-10-02T20:45", "20000 GBP", "2800", "138 hr and PT138H", "1310 mi", "XXXX-10-22", "2000 GBP", "5 %", "55000 GBP"]);
});

test("the annotations table has 28 rows, the layers in order with the document date after the dates", () => {
  const rows = annotationRows(LESSON, mentionsOf(LESSON));
  assert.equal(rows.length, 28);
  assert.deepEqual(rows.map((r) => r.layer), [
    ...Array(13).fill("turbo:numbers"),
    ...Array(4).fill("turbo:money"),
    ...Array(3).fill("turbo:quantities"),
    "turbo:temporal",
    "turbo:temporal",
    "turbo:document-date",
    ...Array(5).fill("turbo:times"),
  ]);
  const want: [string, string, string, number][] = [
    ["8..9", "2", "coefficient 2, multiplier one, marker none, notation latin-us, plain_value 2", 0],
    ["18..22", "1872", "coefficient 1872, multiplier one, marker none, notation latin-us, plain_value 1872", 0],
    ["51..57", "20,000", "coefficient 20000, multiplier one, marker none, notation latin-us, plain_value 20000", 1],
    ["105..107", "80", "coefficient 80, multiplier one, marker none, notation latin-us, plain_value 80", 2],
    ["133..137", "8.45", "coefficient 845, scale 2, multiplier one, marker none, notation latin-us, plain_value 8.45", 3],
    ["160..166", "20,000", "coefficient 20000, multiplier one, marker none, notation latin-us, plain_value 20000", 4],
    ["214..219", "2,800", "coefficient 2800, multiplier one, marker none, notation latin-us, plain_value 2800", 5],
    ["230..233", "138", "coefficient 138, multiplier one, marker none, notation latin-us, plain_value 138", 6],
    ["245..250", "1,310", "coefficient 1310, multiplier one, marker none, notation latin-us, plain_value 1310", 7],
    ["296..298", "22", "coefficient 22, multiplier one, marker none, notation latin-us, plain_value 22", 8],
    ["322..327", "2,000", "coefficient 2000, multiplier one, marker none, notation latin-us, plain_value 2000", 9],
    ["332..333", "5", "coefficient 5, multiplier one, marker none, notation latin-us, plain_value 5", 10],
    ["382..388", "55,000", "coefficient 55000, multiplier one, marker none, notation latin-us, plain_value 55000", 11],
    ["49..57", "£20,000", "currency GBP, coefficient 20000, plain_amount 20000", 1],
    ["160..173", "20,000 pounds", "currency GBP, coefficient 20000, plain_amount 20000", 4],
    ["320..327", "£2,000", "currency GBP, coefficient 2000, plain_amount 2000", 9],
    ["380..388", "£55,000", "currency GBP, coefficient 55000, plain_amount 55000", 11],
    ["230..236", "138 hr", "unit hr, coefficient 138, plain_value 138", 6],
    ["245..253", "1,310 mi", "unit mi, coefficient 1310, plain_value 1310", 7],
    ["332..334", "5%", "unit %, coefficient 5, plain_value 5, is_percent", 10],
    ["8..22", "2 October 1872", "granularity DAY, origin ABSOLUTE, iso 1872-10-02, year 1872, period 10, day 2", 0],
    ["102..112", "in 80 days", "granularity DAY, origin RELATIVE, iso 1872-12-21, year 1872, period 12, day 21", 2],
    ["8..22", "2 October 1872", "year 1872, month 10, day 2, iso 1872-10-02", 0],
    ["8..22", "2 October 1872", "kind date, grain day, start -3068841600, timex 1872-10-02", 0],
    ["102..112", "in 80 days", "kind date, grain day, start -3061929600, timex 1872-12-21", 2],
    ["122..142", "tonight at 8.45 p.m.", "kind datetime, grain minute, start -3068766900, timex 1872-10-02T20:45", 3],
    ["230..236", "138 hr", "kind duration, grain hour, duration_ms 496800000, timex PT138H", 6],
    ["296..306", "22 October", "kind date, grain day, start -3067113600, ambiguous, timex XXXX-10-22", 8],
  ];
  assert.deepEqual(rows.map((r) => [r.bytes, r.written, r.fields, r.mention]), want);
});

const SAYS_LESSON = [
  "The text as it was sent: 414 bytes. To a program these are letters and digits.",
  'The number step found 13 numbers. It looks for digits and removes the thousands separators: "20,000" is 20000.',
  '4 of the mentions are amounts of money. The money step reads the currency this way: "£20,000" is 20000 GBP.',
  '3 are quantities, a number with a unit from the server\'s list: "1,310 mi" is 1310 mi.',
  '"2 October 1872" is the first full date, so it is the document date: 1872-10-02. "in 80 days" is counted from it: 1872-12-21.',
  'The time step made 5 annotations. "tonight at 8.45 p.m." is the moment 1872-10-02T20:45.',
  "12 mentions, each beside its value. Point at one to read what each step found there.",
];

test("every frame's sentence for the lesson's text, and what each frame shows", () => {
  const frames = story(LESSON);
  assert.deepEqual(frames.map((f) => f.says), SAYS_LESSON);
  assert.deepEqual(frames.map((f) => f.step), ["text", "numbers", "money", "quantities", "dates", "times", "all"]);
  assert.deepEqual(frames.map((f) => f.arrived.length), [0, 1, 2, 3, 4, 5, 5]);
  assert.deepEqual(frames.map((f) => f.entering), [null, "number", "money", "quantity", "date", "time", null]);
  assert.deepEqual(frames.map((f) => f.numbers), [false, true, true, true, true, true, true]);
  assert.deepEqual(frames.map((f) => f.stamp), [false, false, false, false, true, true, true]);
  // The times frame lights every mention the times step annotated: 1, 3, 4, 7 and 9.
  assert.deepEqual(frames[5].lit, [0, 2, 3, 6, 8]);
  assert.ok(frames.every((f, k) => k === 5 || f.lit.length === 0));
});

test("every frame's sentence without the dateline", () => {
  assert.deepEqual(story(NO_DATE).map((f) => f.says), [
    "The text as it was sent: 390 bytes. To a program these are letters and digits.",
    'The number step found 11 numbers. It looks for digits and removes the thousands separators: "20,000" is 20000.',
    '4 of the mentions are amounts of money. The money step reads the currency this way: "£20,000" is 20000 GBP.',
    '3 are quantities, a number with a unit from the server\'s list: "1,310 mi" is 1310 mi.',
    "No full date was found to count from.",
    'The time step made 4 annotations. "138 hr" is the length of time PT138H. 3 of them have no value, with no document date to count from.',
    "11 mentions, each beside its value. Point at one to read what each step found there.",
  ]);
  assert.ok(story(NO_DATE).every((f) => !f.stamp));
});

test("every frame's sentence with 2,800 t", () => {
  const says = story(TONS).map((f) => f.says);
  assert.deepEqual(says, [
    "The text as it was sent: 411 bytes. To a program these are letters and digits.",
    SAYS_LESSON[1],
    SAYS_LESSON[2],
    '4 are quantities, a number with a unit from the server\'s list: "2,800 t" is 2800 t.',
    SAYS_LESSON[4],
    SAYS_LESSON[5],
    SAYS_LESSON[6],
  ]);
});

test("an answer with no annotation is one frame, and its lines say so", () => {
  const empty: ValueDoc = { text: "Hello there.", annotations: [], date: null };
  const frames = story(empty);
  assert.equal(frames.length, 1);
  assert.equal(frames[0].says, "The server found no number, amount, quantity, date or time in this text.");
  assert.equal(summaryLine(empty, []), "0 mentions in 12 bytes: 0 numbers, 0 amounts of money, 0 quantities, 0 dates and 0 times. No document date was selected.");
  assert.equal(mentionsCaption(empty, []), "0 mentions in 12 bytes.");
  assert.equal(annotationsCaption(empty), "0 annotations. No document date was selected.");
});

test("the singular and zero forms", () => {
  // "Bet 5": one number, written as its value; nothing else.
  const one: ValueDoc = { text: "Bet 5", annotations: [num(4, 5, "5")], date: null };
  assert.deepEqual(story(one).map((f) => f.says), [
    "The text as it was sent: 5 bytes. To a program these are letters and digits.",
    "The number step found 1 number. It looks only at the digits.",
    "No amount of money was found.",
    "No quantity was found.",
    "No full date was found to count from.",
    "The time step found nothing.",
    "1 mention, beside its value. Point at it to read what each step found there.",
  ]);
  assert.equal(summaryLine(one, mentionsOf(one)), "1 mention in 5 bytes: 1 number, 0 amounts of money, 0 quantities, 0 dates and 0 times. No document date was selected.");
  assert.equal(annotationsCaption(one), "1 annotation. No document date was selected.");
  // "£2 for 3 kg tonight": one of each, the time with no value.
  const text = "£2 for 3 kg tonight";
  const each: ValueDoc = {
    text,
    annotations: [
      num(2, 3, "2"),
      num(8, 9, "3"),
      { start: 0, end: 3, value: { case: "money", currency: "GBP", coefficient: "2", plainAmount: "2" } },
      { start: 8, end: 12, value: { case: "quantity", unit: "kg", coefficient: "3", plainValue: "3" } },
      { start: 13, end: 20, value: { case: "time", kind: "datetime", grain: "day" } },
    ],
    date: null,
  };
  const says = story(each).map((f) => f.says);
  assert.equal(says[1], "The number step found 2 numbers. It looks only at the digits.");
  assert.equal(says[2], '1 of the mentions is an amount of money. The money step reads the currency this way: "£2" is 2 GBP.');
  assert.equal(says[3], '1 is a quantity, a number with a unit from the server\'s list: "3 kg" is 3 kg.');
  assert.equal(says[5], "The time step made 1 annotation. It has no value, with no document date to count from.");
  assert.equal(says[6], "3 mentions, each beside its value. Point at one to read what each step found there.");
  assert.equal(mentionReads(mentionsOf(each)[2]), '"tonight" at bytes 13 to 20: a time with no value.');
});

test("the reading line of mentions 1, 4, 7 and 9, and while nothing is pointed at", () => {
  const ms = mentionsOf(LESSON);
  assert.equal(mentionReads(ms[0]), '"2 October 1872" at bytes 8 to 22: the numbers 2 and 1872, the date 1872-10-02 and the time 1872-10-02.');
  assert.equal(mentionReads(ms[3]), '"tonight at 8.45 p.m." at bytes 122 to 142: the number 8.45 and the time 1872-10-02T20:45.');
  assert.equal(mentionReads(ms[6]), '"138 hr" at bytes 230 to 236: the number 138, the quantity 138 hr and the time PT138H.');
  assert.equal(mentionReads(ms[8]), '"22 October" at bytes 296 to 306: the number 22 and the time XXXX-10-22, marked ambiguous.');
  assert.equal(mentionReads(ms[1]), '"£20,000" at bytes 49 to 57: the number 20000 and the amount 20000 GBP.');
  assert.equal(IDLE, "Point at a mention, or focus the text and use the arrow keys, to see what each step found there.");
});

test("the summary lines and the captions", () => {
  assert.equal(summaryLine(LESSON, mentionsOf(LESSON)), "12 mentions in 414 bytes: 13 numbers, 4 amounts of money, 3 quantities, 2 dates and 5 times. The document date is 1872-10-02.");
  assert.equal(summaryLine(NO_DATE, mentionsOf(NO_DATE)), "11 mentions in 390 bytes: 11 numbers, 4 amounts of money, 3 quantities, 0 dates and 4 times. No document date was selected.");
  assert.equal(summaryLine(TONS, mentionsOf(TONS)), "12 mentions in 411 bytes: 13 numbers, 4 amounts of money, 4 quantities, 2 dates and 5 times. The document date is 1872-10-02.");
  assert.equal(mentionsCaption(LESSON, mentionsOf(LESSON)), "12 mentions in 414 bytes.");
  assert.equal(annotationsCaption(LESSON), "27 annotations and the document date.");
  assert.equal(annotationsCaption(NO_DATE), "22 annotations. No document date was selected.");
});

test("valueDoc reads the typed answer: the layers by id, the 64-bit numbers as text, the flags, and the date", () => {
  const typed = create(TypedDocumentResultSchema, {
    rawText: "London, 2 October 1872. 138 hr",
    layers: [
      { id: "turbo:numbers", annotations: [{ spans: [{ start: 24, end: 27 }], value: { case: "number", value: { coefficient: "138", multiplier: "one", marker: "none", notation: "latin-us", plainValue: "138" } } }] },
      { id: "turbo:money", annotations: [] },
      { id: "turbo:quantities", annotations: [{ spans: [{ start: 24, end: 30 }], value: { case: "quantity", value: { unit: "hr", coefficient: "138", plainValue: "138" } } }] },
      { id: "turbo:temporal", annotations: [{ spans: [{ start: 8, end: 22 }], value: { case: "temporal", value: { granularity: "DAY", origin: "ABSOLUTE", iso: "1872-10-02", year: 1872, period: 10, day: 2 } } }] },
      { id: "turbo:document-date", annotations: [{ spans: [{ start: 8, end: 22 }], value: { case: "documentDate", value: { year: 1872, month: 10, day: 2, iso: "1872-10-02" } } }] },
      {
        id: "turbo:times",
        annotations: [
          { spans: [{ start: 24, end: 30 }], value: { case: "time", value: { kind: "duration", grain: "hour", durationMs: 496800000n, timex: "PT138H" } } },
          { spans: [{ start: 8, end: 22 }], value: { case: "time", value: { kind: "date", grain: "day", start: -3068841600n, ambiguous: true, timex: "" } } },
        ],
      },
    ],
  });
  const doc = valueDoc(typed);
  assert.equal(doc.text, "London, 2 October 1872. 138 hr");
  assert.deepEqual(doc.date, { start: 8, end: 22, year: 1872, month: 10, day: 2, iso: "1872-10-02" });
  assert.deepEqual(doc.annotations.map((r) => r.value.case), ["number", "quantity", "temporal", "time", "time"]);
  // Each layer in text order: the time at 8 comes before the one at 24.
  assert.deepEqual(doc.annotations[3].value, { case: "time", kind: "date", grain: "day", modifier: undefined, start: "-3068841600", end: undefined, durationMs: undefined, ambiguous: true, timex: undefined });
  assert.deepEqual(doc.annotations[4].value, { case: "time", kind: "duration", grain: "hour", modifier: undefined, start: undefined, end: undefined, durationMs: "496800000", ambiguous: undefined, timex: "PT138H" });
  assert.equal(annotationRows(doc, mentionsOf(doc))[3].fields, "year 1872, month 10, day 2, iso 1872-10-02");
  // A layer the answer does not have is read as empty, as the terminal program reads it.
  assert.deepEqual(valueDoc(create(TypedDocumentResultSchema, { rawText: "x" })), { text: "x", annotations: [], date: null });
  const some = valueDoc(create(TypedDocumentResultSchema, { rawText: "138 hr", layers: [typed.layers[2]] }));
  assert.deepEqual(some.annotations.map((r) => [r.value.case, r.start, r.end]), [["quantity", 24, 30]]);
  assert.equal(some.date, null);
});

test("valueDoc takes an annotation of several spans from its first span's start to its last span's end, as the terminal program does", () => {
  const typed = create(TypedDocumentResultSchema, {
    rawText: "from 2 to 5 October",
    layers: [{ id: "turbo:times", annotations: [{ spans: [{ start: 5, end: 6 }, { start: 10, end: 19 }], value: { case: "time", value: { kind: "daterange", grain: "day", timex: "" } } }] }],
  });
  const doc = valueDoc(typed);
  assert.deepEqual(doc.annotations.map((r) => [r.start, r.end]), [[5, 19]]);
  assert.equal(mentionsOf(doc)[0].written, "2 to 5 October");
});

test("movesForward: every step on from one frame to the next draws in, every step back and the first show puts the frame in place", () => {
  const frames = story(LESSON);
  assert.equal(frames.length, 7);
  assert.equal(movesForward(null, frames[0]), false, "the first show has no frame before it");
  for (let k = 0; k + 1 < frames.length; k++) {
    assert.equal(movesForward(frames[k], frames[k + 1]), true, `frame ${k + 1} to ${k + 2} moves forward`);
    assert.equal(movesForward(frames[k + 1], frames[k]), false, `frame ${k + 2} back to ${k + 1} does not`);
  }
  // From the text to the numbers: no kind before, the numbers' marks arrive.
  assert.deepEqual([frames[0].numbers, frames[1].numbers], [false, true]);
});

test("a stretch of the text that starts with U+FEFF keeps it", () => {
  assert.equal(written("\ufeff£5", { start: 0, end: 6 }), "\ufeff£5");
});
