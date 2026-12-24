// The story of `run filters` (viz/calendarstory.ts): the day arithmetic,
// the count cut at the months, the chips, the table, every frame's
// sentence and the reading lines, for the four saved answers of the
// lesson and for the answers a reader gets by changing the boxes.

import { test } from "node:test";
import assert from "node:assert/strict";
import {
  calendarOf,
  charAt,
  clockOf,
  countOf,
  dateOf,
  dayOf,
  dayOfSeconds,
  dayReads,
  daysIn,
  isoOf,
  monthsOf,
  MOST_ROWS,
  momentOf,
  ordinal,
  parseIso,
  story,
  summaryOf,
  weekdayOf,
  WEEKDAYS,
  type AnswerIn,
  type FilterIn,
  type TemporalIn,
} from "../src/viz/calendarstory.js";

const TODAY = dayOf(1872, 10, 2);

/** A value the test needs to be there. */
function need<T>(v: T | null | undefined, what = "a value"): T {
  if (v === null || v === undefined) throw new Error(`${what} is missing`);
  return v;
}

const temporal = (spanStart: number, spanEnd: number, surface: string, comparison: string, t: TemporalIn, value: [number, number] = [spanStart, spanEnd]): FilterIn => ({
  spanStart,
  spanEnd,
  valueSpanStart: value[0],
  valueSpanEnd: value[1],
  surface,
  comparison,
  payload: { case: "temporal", value: t },
});

const MONEY: FilterIn = { spanStart: 5, spanEnd: 18, valueSpanStart: 10, valueSpanEnd: 18, surface: "over £10,000", comparison: "gt", payload: { case: "money", value: { currency: "GBP", decimalText: "10000" } } };
const IN_80: TemporalIn = { startEpochSeconds: -3061929600n, endEpochSeconds: -3061843200n, durationMs: 86400000n, valueText: "1872-12-21", kind: "daterange" };

/** q-default: the lesson's own query and today. */
const DEFAULT: AnswerIn = {
  query: "bets over £10,000 that end in 80 days",
  filters: [MONEY, temporal(28, 38, "in 80 days", "range", IN_80)],
  residualTerms: [
    { spanStart: 0, spanEnd: 4 },
    { spanStart: 24, spanEnd: 27 },
  ],
  freeText: "bets end",
};

/** q-notoday: the same query with the box Today empty. */
const NO_TODAY: AnswerIn = {
  query: "bets over £10,000 that end in 80 days",
  filters: [MONEY],
  residualTerms: [
    { spanStart: 0, spanEnd: 4 },
    { spanStart: 24, spanEnd: 27 },
    { spanStart: 31, spanEnd: 33 },
    { spanStart: 34, spanEnd: 38 },
  ],
  freeText: "bets end 80 days",
};

/** q-between, sent with no today. */
const BETWEEN: AnswerIn = {
  query: "arrivals between 2 October 1872 and 21 December 1872",
  filters: [temporal(9, 52, "between 2 October 1872 and 21 December 1872", "range", { startEpochSeconds: -3068841600n, endEpochSeconds: -3061843200n, durationMs: 6998400000n, valueText: "(1872-10-02,1872-12-21,P80D)", kind: "daterange" })],
  residualTerms: [{ spanStart: 0, spanEnd: 8 }],
  freeText: "arrivals",
};

/** q-spanish, with today. */
const SPANISH: AnswerIn = {
  query: "regreso en 80 días",
  filters: [temporal(8, 19, "en 80 días", "range", { ...IN_80, kind: "date" })],
  residualTerms: [{ spanStart: 0, spanEnd: 7 }],
  freeText: "regreso",
};

test("days are counted from 1970-01-01 on the proleptic Gregorian calendar", () => {
  assert.equal(dayOf(1970, 1, 1), 0);
  assert.equal(dayOf(1872, 10, 2), -35519);
  assert.equal(dayOfSeconds(-3068841600), -35519);
  assert.equal(dayOfSeconds(-3068766900), -35519);
  assert.equal(dayOfSeconds(-1), -1);
  assert.equal(WEEKDAYS[weekdayOf(-35519)], "Wednesday");
  assert.equal(WEEKDAYS[weekdayOf(dayOf(1872, 12, 21))], "Saturday");
  assert.equal(WEEKDAYS[weekdayOf(0)], "Thursday");
  assert.equal(daysIn(1872, 2), 29);
  assert.equal(daysIn(1900, 2), 28);
  assert.equal(daysIn(2000, 2), 29);
  assert.equal(parseIso("1872-02-29"), dayOf(1872, 2, 29));
  assert.equal(parseIso("1900-02-29"), null);
  assert.equal(parseIso("1872-13-02"), null);
  assert.equal(parseIso("2 October 1872"), null);
  assert.equal(isoOf(dayOf(1872, 3, 1) - 1), "1872-02-29");
  assert.equal(isoOf(dayOf(1900, 3, 1) - 1), "1900-02-28");
});

test("every day of 1872 goes to its date and back, one weekday after another", () => {
  let z = dayOf(1872, 1, 1);
  for (let month = 1; month <= 12; month++) {
    for (let day = 1; day <= daysIn(1872, month); day++, z++) {
      assert.deepEqual(dateOf(z), { year: 1872, month, day });
      assert.equal(dayOf(1872, month, day), z);
      assert.equal(parseIso(isoOf(z)), z);
      assert.equal(weekdayOf(z), (weekdayOf(z - 1) + 1) % 7);
    }
  }
  assert.equal(z - dayOf(1872, 1, 1), 366);
});

test("moments, clocks and ordinals read as the reading line writes them", () => {
  assert.equal(momentOf(-3061929600), "1872-12-21T00:00");
  assert.equal(momentOf(-3068766900), "1872-10-02T20:45");
  assert.equal(momentOf(-3068766870), "1872-10-02T20:45:30");
  assert.equal(clockOf(74700), "20:45");
  assert.deepEqual([1, 2, 3, 4, 11, 12, 13, 21, 22, 23, 30, 31].map(ordinal), ["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "23rd", "30th", "31st"]);
  // A byte of the query is a character of it: the pound sign is two bytes.
  assert.equal(charAt(DEFAULT.query, 10), 10);
  assert.equal(charAt(DEFAULT.query, 18), 17);
  assert.equal(charAt(SPANISH.query, 19), 18);
});

const counts = (today: number, first: number): [number, number][] => countOf(monthsOf(today, first), today, first).map((r) => [r.days, r.total]);

test("80 days from 2 October are 29, 30 and 21, and other counts cut at their months", () => {
  assert.deepEqual(counts(TODAY, dayOf(1872, 12, 21)), [
    [29, 29],
    [30, 59],
    [21, 80],
  ]);
  // Inside one month.
  assert.deepEqual(counts(TODAY, dayOf(1872, 10, 21)), [[19, 19]]);
  // Across a year's end.
  assert.deepEqual(counts(dayOf(1872, 12, 20), dayOf(1873, 1, 5)), [
    [11, 11],
    [5, 16],
  ]);
  // Across February of a leap year.
  assert.deepEqual(counts(dayOf(1872, 1, 31), dayOf(1872, 3, 1)), [
    [29, 29],
    [1, 30],
  ]);
  assert.deepEqual(counts(dayOf(1873, 1, 31), dayOf(1873, 3, 1)), [
    [28, 28],
    [1, 29],
  ]);
  // Today the last day of its month: nothing is left in it to count.
  assert.deepEqual(counts(dayOf(1872, 10, 31), dayOf(1872, 11, 3)), [[3, 3]]);
});

test("the calendar draws the months from today to the filter's last day, at most 13 rows", () => {
  const c = need(calendarOf(DEFAULT.filters, TODAY), "the calendar");
  assert.equal(c.filter, 1);
  assert.deepEqual(
    c.rows.map((r) => (r.kind === "month" ? r.name : r.says)),
    ["October 1872", "November 1872", "December 1872"],
  );
  assert.equal(isoOf(c.first ?? 0), "1872-12-21");
  // The bound is the next midnight: the last day is the 21st itself.
  assert.equal(isoOf(c.last ?? 0), "1872-12-21");
  // With no today, the months of the filter alone.
  assert.deepEqual(calendarOf(DEFAULT.filters, null)?.rows.map((r) => (r.kind === "month" ? r.name : "")), ["December 1872"]);
  assert.deepEqual(calendarOf(BETWEEN.filters, null)?.rows.length, 3);
  // Exactly 13 months are drawn whole; 14 keep the first and last six with one row between.
  assert.equal(monthsOf(dayOf(1872, 10, 2), dayOf(1873, 10, 30)).length, MOST_ROWS);
  const long = monthsOf(TODAY, dayOf(1874, 2, 14));
  assert.equal(long.length, MOST_ROWS);
  assert.deepEqual(
    long.map((r) => (r.kind === "month" ? r.name : r.says)),
    ["October 1872", "November 1872", "December 1872", "January 1873", "February 1873", "March 1873", "5 months are left out", "September 1873", "October 1873", "November 1873", "December 1873", "January 1874", "February 1874"],
  );
  // No filter names a day: a clock, a length of time, money.
  const clock = temporal(23, 38, "after 8.45 p.m.", "gt", { startEpochSeconds: 74700n, valueText: "T20:45", kind: "timerange" });
  const length = temporal(8, 20, "under 138 hr", "lt", { durationMs: 496800000n, valueText: "PT138H", kind: "duration" });
  assert.equal(calendarOf([MONEY, clock, length], TODAY), null);
});

const said = (a: AnswerIn, today: number | null): string[] => story(a, today).frames.map((f) => f.says);

test("the lesson's own answer: the summary, the table, the chips and every frame", () => {
  const s = story(DEFAULT, TODAY);
  assert.equal(s.summary, "2 filters. Free text: bets end");
  assert.deepEqual(s.table, [
    ["1", "5..18", "over £10,000", "gt", "money", "10000 GBP", "", ""],
    ["2", "28..38", "in 80 days", "range", "daterange", "1872-12-21", "-3061929600", "-3061843200"],
  ]);
  assert.deepEqual(
    s.filters.map((f) => f.chip),
    ["money > 10000 GBP", "time in 1872-12-21"],
  );
  // The comparison words are the bytes before the value: `over ` of `over £10,000`.
  assert.deepEqual(s.filters[0].words, [5, 10]);
  assert.equal(DEFAULT.query.slice(...(s.filters[0].words ?? [0, 0])), "over ");
  assert.equal(s.filters[1].words, null);
  assert.deepEqual(s.free, [
    [0, 4],
    [23, 26],
  ]);
  assert.deepEqual(said(DEFAULT, TODAY), [
    "The query as it was typed. A search engine could only match these words.",
    '"over £10,000" became a filter on money: more than 10000 GBP.',
    '"in 80 days" became a filter on time: on 1872-12-21.',
    "Today is 1872-10-02, the day sent with the query. The server never looks at the clock.",
    "29 days are left in October after the 2nd.",
    "November has 30 days: 59 so far.",
    "21 days of December make 80: the filter starts on 1872-12-21.",
    'The rest is the free text: "bets end".',
  ]);
  assert.deepEqual(
    s.frames.map((f) => [f.key, f.marks, f.today, f.counted, f.free]),
    [
      ["query", 0, false, 0, false],
      ["filter-1", 1, false, 0, false],
      ["filter-2", 2, false, 0, false],
      ["today", 2, true, 0, false],
      ["count-1", 2, true, 1, false],
      ["count-2", 2, true, 2, false],
      ["count-3", 2, true, 3, false],
      ["words", 2, true, 3, true],
    ],
  );
  assert.deepEqual(
    s.calendar?.count.map((r) => r.total),
    [29, 59, 80],
  );
});

test("the reading lines say each filter's bytes, its value and its bounds", () => {
  const s = story(DEFAULT, TODAY);
  assert.equal(s.filters[0].reads, '"over £10,000" at bytes 5 to 18: a filter on money, more than 10000 GBP. The amount alone is bytes 10 to 18.');
  assert.equal(
    s.filters[1].reads,
    '"in 80 days" at bytes 28 to 38: a filter on time, on 1872-12-21. It runs from -3061929600, which is 1872-12-21T00:00, until -3061843200, which is 1872-12-22T00:00: 86400 seconds.',
  );
  const clock = story({ query: "trains leaving tonight after 8.45 p.m.", filters: [temporal(23, 38, "after 8.45 p.m.", "gt", { startEpochSeconds: 74700n, valueText: "T20:45", kind: "timerange" })], residualTerms: [], freeText: "trains leaving tonight" }, null);
  assert.equal(clock.filters[0].reads, '"after 8.45 p.m." at bytes 23 to 38: a filter on time, after T20:45. It runs from 74700, which is 20:45 after midnight, with no end.');
  assert.equal(clock.filters[0].chip, "time > T20:45");
  const kg: FilterIn = { spanStart: 6, spanEnd: 17, valueSpanStart: 12, valueSpanEnd: 17, surface: "under 80 kg", comparison: "lt", payload: { case: "quantity", value: { writtenUnit: "kg", writtenDecimalText: "80", siBaseUnit: "kg", siPlainValue: "80" } } };
  const q = story({ query: "cargo under 80 kg", filters: [kg], residualTerms: [{ spanStart: 0, spanEnd: 5 }], freeText: "cargo" }, TODAY);
  assert.equal(q.filters[0].reads, '"under 80 kg" at bytes 6 to 17: a filter on a quantity, less than 80 kg.');
  assert.equal(q.filters[0].chip, "quantity < 80 kg");
  assert.equal(q.frames[1].says, '"under 80 kg" became a filter on a quantity: less than 80 kg.');
  assert.deepEqual(q.table[0], ["1", "6..17", "under 80 kg", "lt", "quantity", "80 kg", "", ""]);
  // Another unit than the base unit is said in the base unit too.
  const mi: FilterIn = { spanStart: 5, spanEnd: 19, valueSpanStart: 11, valueSpanEnd: 19, surface: "under 1,310 mi", comparison: "lt", payload: { case: "quantity", value: { writtenUnit: "mi", writtenDecimalText: "1310", siBaseUnit: "m", siPlainValue: "2108240.64" } } };
  const legs = story({ query: "legs under 1,310 mi", filters: [mi], residualTerms: [{ spanStart: 0, spanEnd: 4 }], freeText: "legs" }, TODAY);
  assert.equal(legs.filters[0].reads, '"under 1,310 mi" at bytes 5 to 19: a filter on a quantity, less than 1310 mi, which is 2108240.64 m.');
  // A day whose year the server had to guess says so.
  const due = story({ query: "due on 22 October", filters: [temporal(4, 17, "on 22 October", "range", { startEpochSeconds: -3067113600n, endEpochSeconds: -3067027200n, valueText: "XXXX-10-22", kind: "date", ambiguous: true })], residualTerms: [], freeText: "due" }, TODAY);
  assert.equal(due.filters[0].reads, '"on 22 October" at bytes 4 to 17: a filter on time, on XXXX-10-22. It runs from -3067113600, which is 1872-10-22T00:00, until -3067027200, which is 1872-10-23T00:00: 86400 seconds. It is marked ambiguous.');
  const place: FilterIn = { spanStart: 7, spanEnd: 16, valueSpanStart: 10, valueSpanEnd: 16, surface: "in London", comparison: "eq", payload: { case: "place", value: { canonicalName: "London", countryCode: "GB", latitude: 51.50194, longitude: -0.11867 } } };
  const p = story({ query: "hotels in London", filters: [place], residualTerms: [{ spanStart: 0, spanEnd: 6 }], freeText: "hotels" }, null);
  assert.equal(p.filters[0].chip, "place = London (GB)");
  assert.equal(p.frames[1].says, '"in London" became a filter on a place: London (GB).');
  assert.equal(p.filters[0].reads, '"in London" at bytes 7 to 16: a filter on a place, London (GB). It is at latitude 51.50194 and longitude -0.11867.');
  assert.deepEqual(p.table[0], ["1", "7..16", "in London", "eq", "place", "London (GB)", "", ""]);
  assert.equal(p.calendar, null);
  // A kind of filter this server makes only with a glossary or an entity list loaded.
  const term: FilterIn = { spanStart: 0, spanEnd: 8, valueSpanStart: 0, valueSpanEnd: 8, surface: "Mongolia", comparison: "eq", payload: { case: "glossary", value: { term: "Mongolia" } } };
  const g = story({ query: "Mongolia", filters: [term], residualTerms: [], freeText: "" }, null);
  assert.equal(g.filters[0].chip, "glossary = Mongolia");
  assert.equal(g.frames[1].says, '"Mongolia" became a filter of the kind glossary: Mongolia.');
  assert.equal(g.filters[0].reads, '"Mongolia" at bytes 0 to 8: a filter of the kind glossary, Mongolia.');
  assert.deepEqual(g.table[0], ["1", "0..8", "Mongolia", "eq", "glossary", "Mongolia", "", ""]);
});

test("the day under the calendar's cursor: its weekday, how far from today, and whether the filter holds it", () => {
  const c = need(calendarOf(DEFAULT.filters, TODAY), "the calendar");
  assert.equal(dayReads(c, dayOf(1872, 12, 21)), "Saturday 1872-12-21, 80 days after today, inside the filter.");
  assert.equal(dayReads(c, dayOf(1872, 12, 20)), "Friday 1872-12-20, 79 days after today, outside the filter.");
  assert.equal(dayReads(c, TODAY), "Wednesday 1872-10-02, today, outside the filter.");
  assert.equal(dayReads(c, dayOf(1872, 10, 3)), "Thursday 1872-10-03, 1 day after today, outside the filter.");
  assert.equal(dayReads(c, dayOf(1872, 10, 1)), "Tuesday 1872-10-01, 1 day before today, outside the filter.");
  const none = need(calendarOf(DEFAULT.filters, null), "the calendar");
  assert.equal(dayReads(none, dayOf(1872, 12, 21)), "Saturday 1872-12-21, inside the filter.");
});

test("the three other saved answers: no today, a range between two days, and Spanish", () => {
  const n = story(NO_TODAY, null);
  assert.equal(n.summary, "1 filter. Free text: bets end 80 days");
  assert.deepEqual(n.table, [["1", "5..18", "over £10,000", "gt", "money", "10000 GBP", "", ""]]);
  assert.equal(n.calendar, null);
  // A number and a unit of time that made no filter are not spoken of: the lesson says why.
  assert.deepEqual(said(NO_TODAY, null), [
    "The query as it was typed. A search engine could only match these words.",
    '"over £10,000" became a filter on money: more than 10000 GBP.',
    'The rest is the free text: "bets end 80 days".',
  ]);

  const b = story(BETWEEN, null);
  assert.equal(b.summary, "1 filter. Free text: arrivals");
  assert.deepEqual(b.table, [["1", "9..52", "between 2 October 1872 and 21 December 1872", "range", "daterange", "(1872-10-02,1872-12-21,P80D)", "-3068841600", "-3061843200"]]);
  assert.equal(b.filters[0].chip, "time in (1872-10-02,1872-12-21,P80D)");
  assert.deepEqual(said(BETWEEN, null), [
    "The query as it was typed. A search engine could only match these words.",
    '"between 2 October 1872 and 21 December 1872" became a filter on time: within (1872-10-02,1872-12-21,P80D).',
    "On the calendar the filter runs from 1872-10-02 up to and including 1872-12-21.",
    'The rest is the free text: "arrivals".',
  ]);
  assert.match(b.filters[0].reads, /: 6998400 seconds\.$/);

  const e = story(SPANISH, TODAY);
  assert.equal(e.summary, "1 filter. Free text: regreso");
  assert.deepEqual(e.table, [["1", "8..19", "en 80 días", "range", "date", "1872-12-21", "-3061929600", "-3061843200"]]);
  assert.deepEqual(e.filters[0].chars, [8, 18]);
  assert.deepEqual(said(SPANISH, TODAY).slice(1), [
    '"en 80 días" became a filter on time: on 1872-12-21.',
    "Today is 1872-10-02, the day sent with the query. The server never looks at the clock.",
    "29 days are left in October after the 2nd.",
    "November has 30 days: 59 so far.",
    "21 days of December make 80: the filter starts on 1872-12-21.",
    'The rest is the free text: "regreso".',
  ]);
});

test("a filter today, before today, far ahead, on one day, or with one bound has one calendar frame", () => {
  const day = (iso: string): TemporalIn => {
    const z = parseIso(iso) ?? 0;
    return { startEpochSeconds: BigInt(z * 86400), endEpochSeconds: BigInt((z + 1) * 86400), valueText: iso, kind: "daterange" };
  };
  const one = (t: TemporalIn, comparison = "range"): AnswerIn => ({ query: "bets on the day", filters: [temporal(5, 15, "on the day", comparison, t)], residualTerms: [{ spanStart: 0, spanEnd: 4 }], freeText: "bets" });
  const calendarSays = (a: AnswerIn, today: number | null): string[] => said(a, today).slice(2, -1);
  assert.deepEqual(calendarSays(one(day("1872-10-02")), TODAY), ["The filter starts today, 1872-10-02."]);
  assert.deepEqual(calendarSays(one(day("1872-09-25")), TODAY), ["The filter starts 7 days before today, on 1872-09-25."]);
  assert.deepEqual(calendarSays(one(day("1872-10-01")), TODAY), ["The filter starts 1 day before today, on 1872-10-01."]);
  assert.deepEqual(calendarSays(one(day("1874-02-14")), TODAY), ["On the calendar the filter is the day 1874-02-14."]);
  assert.deepEqual(calendarSays(one(day("1872-12-21")), null), ["On the calendar the filter is the day 1872-12-21."]);
  // 370 days ahead is counted; 371 is not.
  assert.equal(story(one(day(isoOf(TODAY + 370))), TODAY).calendar?.count.length, 13);
  assert.equal(story(one(day(isoOf(TODAY + 371))), TODAY).calendar?.count.length, 0);
  // Only an end: every day before it; only a start: every day from it on.
  const before = one({ endEpochSeconds: -3067113600n, valueText: "1872-10-22", kind: "daterange" }, "lt");
  assert.deepEqual(calendarSays(before, null), ["On the calendar the filter is every day before 1872-10-22."]);
  assert.equal(story(before, null).filters[0].chip, "time < 1872-10-22");
  assert.equal(story(before, null).frames[1].says, '"on the day" became a filter on time: before 1872-10-22.');
  const c = need(story(before, TODAY).calendar, "the calendar");
  assert.equal(c.first, null);
  assert.equal(isoOf(c.last ?? 0), "1872-10-21");
  assert.equal(c.count.length, 0);
  const after = one({ startEpochSeconds: -3067027200n, valueText: "1872-10-22", kind: "daterange" }, "gte");
  assert.deepEqual(calendarSays(after, null), ["On the calendar the filter is every day from 1872-10-23 on."]);
  assert.equal(story(after, null).frames[1].says, '"on the day" became a filter on time: from 1872-10-22 on.');
  // From today on, with a first day the count reaches: it is counted.
  assert.deepEqual(story(after, TODAY).calendar?.count.map((r) => r.says), ["21 days on in October is the 23rd: the filter starts on 1872-10-23."]);
});

test("an answer with no filter has the query and the words, and no calendar", () => {
  const s = story({ query: "bets", filters: [], residualTerms: [{ spanStart: 0, spanEnd: 4 }], freeText: "bets" }, TODAY);
  assert.equal(s.summary, "No filter. Free text: bets");
  assert.deepEqual(s.table, []);
  assert.equal(s.calendar, null);
  assert.deepEqual(
    s.frames.map((f) => [f.key, f.says]),
    [
      ["query", "The query as it was typed. A search engine could only match these words."],
      ["words", 'The rest is the free text: "bets".'],
    ],
  );
  assert.equal(summaryOf(1, ""), "1 filter. No free text.");
  assert.equal(story({ query: "in 80 days", filters: [temporal(0, 10, "in 80 days", "range", IN_80)], residualTerms: [], freeText: "" }, TODAY).frames.at(-1)?.says, "Nothing is left over, so there is no free text.");
});
