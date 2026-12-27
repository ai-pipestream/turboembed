// The lesson "Numbers, dates, money and quantities" held to its numbers,
// section by section. Both blocks call the server with named steps and
// no model, so the runner's small stack gives the numbers a reader's
// server gives, and nothing here is skipped. Every number, table and
// sentence the lesson states about what the reader sees is read off the
// page (or off the blocks' Rust programs), and each is also found in
// the lesson's own text, so neither can change alone: when a number in
// the lesson stops being what the page shows, the test that holds it
// fails and says which.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fromBinary } from "@bufbuild/protobuf";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { AnalyzeQueryRequestSchema } from "../src/gen/turbo_analyze_query_pb.js";
import { boxes, calls, htmlTable, lessonText, lineBoxes, message, open, openLesson, options, pointed, resets, run, shownCall, shownCommand, typedCommand, type Find } from "./lesson-page.js";
import { Stack } from "./stack.js";

const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";
const BIN = process.env.TURBO_E2E_BIN ?? "";
const PATH = "/learn/values/numbers-dates-money";
const LESSON = lessonText(PATH);
const says = LESSON.says;

const TEXT = (LESSON.runs[0].lines.get("text") ?? []).join("\n");
const QUERY = LESSON.runs[1].lines.get("query")?.[0] ?? "";
const TODAY = LESSON.runs[1].lines.get("today")?.[0] ?? "";
const MENTIONS = LESSON.table("From words to values", 1);
const STEPS = LESSON.table("From words to values", 0);
const PRINTED = LESSON.fences("Optional: run it from a terminal", "text");
const enc = new TextEncoder();
const DAY = 86_400;

interface Blocks {
  values: Locator;
  filters: Locator;
}

/** A browser, a page and the lesson on it at `base`; the page records no error by the end of `body`. */
async function onLesson(body: (page: Page, blocks: Blocks) => Promise<void>, base = BASE): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 1280, height: 900, reducedMotion: "reduce" }, errors);
    const find: Find = await openLesson(page, base, PATH, 2);
    await body(page, { values: find("values"), filters: find("filters") });
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

const note = async (block: Locator): Promise<string> => (await block.locator(".turbo-answer .turbo-where").textContent()) ?? "";
const mentionTable = (values: Locator): Locator => values.locator('.vt-tables table[aria-labelledby$="-mentions"]');
const annotationTable = (values: Locator): Locator => values.locator('.vt-tables table[aria-labelledby$="-annotations"]');
const filterTable = (filters: Locator): Locator => filters.locator("table.vc-table");
const query = (filters: Locator): Locator => lineBoxes(filters).nth(0);
const today = (filters: Locator): Locator => lineBoxes(filters).nth(1);

/** One row of the annotations table: its layer, its bytes, what it covers, and its fields by name (a flag maps to ""). */
interface Annotation {
  layer: string;
  bytes: string;
  written: string;
  fields: Map<string, string>;
  text: string;
}

async function annotations(values: Locator): Promise<Annotation[]> {
  return (await htmlTable(annotationTable(values))).map(([layer, bytes, written, text]) => ({
    layer,
    bytes,
    written,
    text,
    fields: new Map(
      text.split(", ").map((f) => {
        const at = f.indexOf(" ");
        return at < 0 ? [f, ""] : [f.slice(0, at), f.slice(at + 1)];
      }),
    ),
  }));
}
const of = (all: Annotation[], layer: string): Annotation[] => all.filter((r) => r.layer === `turbo:${layer}`);
const one = (all: Annotation[], layer: string, written: string): Annotation => {
  const found = of(all, layer).filter((r) => r.written === written);
  assert.equal(found.length, 1, `one ${layer} annotation of "${written}"`);
  return found[0];
};

/** Runs the values block on `text`, and gives its note, its mentions and its annotations. */
async function valuesOn(values: Locator, text: string): Promise<{ note: string; mentions: string[][]; annotations: Annotation[] }> {
  await boxes(values).fill(text);
  await run(values);
  return { note: await note(values), mentions: await htmlTable(mentionTable(values)), annotations: await annotations(values) };
}

/** A count in the summary line, such as the 4 of `4 amounts of money`. */
const counted = (summary: string, noun: string): number => Number(new RegExp(`(\\d+) ${noun}\\b`).exec(summary)?.[1] ?? Number.NaN);

/** Days between two ISO dates, by this test's own arithmetic. */
const daysBetween = (a: string, b: string): number => {
  const at = (iso: string): number => {
    const [y, m, d] = iso.split("-").map(Number);
    return Date.UTC(y, m - 1, d);
  };
  return (at(b) - at(a)) / 86_400_000;
};

// ---------------------------------------------------------------------
// From words to values

test("From words to values: 414 bytes, each step's count as the steps table says, 27 annotations, 12 mentions, and row 3 is 1872-12-21", async () => {
  await onLesson(async (_page, { values }) => {
    await run(values);
    const summary = await note(values);
    const all = await annotations(values);
    assert.equal(enc.encode(TEXT).length, 414);
    says("To a program, the notice is 414 bytes of text.");
    assert.ok(summary.startsWith("12 mentions in 414 bytes: "), summary);
    // The steps table: what each step wrote, as the page counts it.
    const wrote = new Map(STEPS.map((r) => [r[0].replaceAll("`", ""), r[2]]));
    assert.deepEqual([...wrote.keys()], ["turbo-numeric:numbers", "turbo-numeric:money", "turbo-numeric:quantities", "turbo-numeric:temporal", "turbo-numeric:document-date", "turbo-grammar:times"]);
    for (const [step, layer, noun] of [
      ["turbo-numeric:numbers", "numbers", "numbers"],
      ["turbo-numeric:money", "money", "amounts of money"],
      ["turbo-numeric:quantities", "quantities", "quantities"],
      ["turbo-numeric:temporal", "temporal", "dates"],
      ["turbo-grammar:times", "times", "times"],
    ]) {
      const n = of(all, layer).length;
      assert.equal(wrote.get(step), `${n} ${noun}`, `${step} wrote ${n} ${noun}`);
      assert.equal(counted(summary, noun), n, `the summary line counts ${n} ${noun}`);
    }
    const dated = of(all, "document-date");
    assert.equal(dated.length, 1);
    assert.equal(wrote.get("turbo-numeric:document-date"), dated[0].fields.get("iso"));
    assert.ok(summary.endsWith(`The document date is ${dated[0].fields.get("iso")}.`));
    const total = all.length - dated.length;
    assert.equal(total, 27);
    says("That makes 27 annotations and one document date.");
    // Two ways to write an amount are one value, and one mention may have three annotations.
    says("`£20,000` and `20,000 pounds` both become 20000 GBP, and `in 80 days` becomes 1872-12-21.");
    assert.deepEqual([MENTIONS[1][4], MENTIONS[4][4]], ["20000 GBP", "20000 GBP"]);
    says("Several steps can annotate the same words: `in 80 days` has a number, a date and a time.");
    assert.deepEqual(MENTIONS[2].slice(3), ["80", "", "", "1872-12-21", "1872-12-21"]);
    assert.deepEqual(await htmlTable(mentionTable(values)), MENTIONS);
    assert.equal(MENTIONS.length, 12);
    says("This notice has 12:");
    assert.equal(MENTIONS[2][2], "in 80 days");
    assert.equal(MENTIONS[2][6], "1872-12-21");
    says("Row 3 is the answer to the question at the top: Fogg has to be back on 1872-12-21, the 21st of December.");
    // The tag of each mention: money, then a quantity, a date and a time, and a number only where nothing else was found.
    says("Money wins over a quantity, a quantity over a date, and a date over a time. `number` is left for a number that no other step could use, such as the 2,800 in row 6.");
    const tags = await values.locator(".vl-ledger .vl-tag").allTextContents();
    assert.deepEqual(tags, ["date", "money", "date", "time", "money", "number", "quantity", "quantity", "date", "money", "quantity", "money"]);
  });
});

// ---------------------------------------------------------------------
// Numbers

test("Numbers: 13 numbers with no thousands separators, 8.45 as 845 and a scale of 2, latin-us for all 13, in the proto's order of fields", async () => {
  await onLesson(async (_page, { values }) => {
    await run(values);
    const all = await annotations(values);
    const numbers = of(all, "numbers");
    assert.equal(numbers.length, 13);
    says("It found 13 numbers and removed the thousands separators, so `20,000` became 20000 and `1,310` became 1310.");
    assert.deepEqual([...new Set(numbers.filter((r) => r.written === "20,000").map((r) => r.fields.get("plain_value")))], ["20000"]);
    assert.equal(one(all, "numbers", "1,310").fields.get("plain_value"), "1310");
    says("To this step 1872 is a number, not a year, and 8.45 is a number, not a time.");
    assert.equal(one(all, "numbers", "1872").fields.get("plain_value"), "1872");
    const n845 = one(all, "numbers", "8.45");
    says("For `8.45` the `coefficient` is `845` and the `scale` is 2, so the last 2 digits come after the decimal point.");
    says("`plain_value` is the number written out, `8.45`, and `numeral_span` is where its digits are.");
    assert.equal(n845.fields.get("coefficient"), "845");
    assert.equal(n845.fields.get("scale"), "2");
    assert.equal(n845.fields.get("plain_value"), "8.45");
    assert.equal(Number(n845.fields.get("coefficient")) / 10 ** Number(n845.fields.get("scale")), 8.45);
    says("This notice has none of those, so the two fields always say `one` and `none`.");
    for (const r of numbers) assert.deepEqual([r.fields.get("multiplier"), r.fields.get("marker")], ["one", "none"], r.written);
    says("It's `latin-us` for all 13:");
    assert.deepEqual(numbers.map((r) => r.fields.get("notation")), Array(13).fill("latin-us"));
    // The table lists the fields in the order of the message the lesson shows, numeral_span left out.
    const message = LESSON.fences("Numbers: only the digits", "proto source=server/proto/turbo_typed_annotations.proto item=NumberAnnotation")[0];
    const order = [...message.matchAll(/^\s+\w+ (\w+) = \d+;$/gm)].map((m) => m[1]);
    assert.deepEqual(order, ["numeral_span", "negative", "coefficient", "scale", "multiplier", "marker", "notation", "plain_value"]);
    for (const r of numbers) {
      const names = [...r.fields.keys()];
      assert.deepEqual(names, order.filter((f) => names.includes(f)), `the fields of ${r.written} in the proto's order`);
    }
  });
});

test("Numbers: a German 20.000 Euro comes back as 20.000 EUR, which is twenty", async () => {
  await onLesson(async (_page, { values }) => {
    says("A German `20.000 Euro`, which is twenty thousand euros, comes back as 20.000 EUR, which is twenty.");
    const got = await valuesOn(values, "Das Haus kostet 20.000 Euro.");
    const n = one(got.annotations, "numbers", "20.000");
    assert.equal(n.fields.get("plain_value"), "20.000");
    assert.equal(n.fields.get("notation"), "latin-us");
    assert.equal(Number(n.fields.get("coefficient")) / 10 ** Number(n.fields.get("scale") ?? "0"), 20, "twenty");
    assert.deepEqual(got.mentions.map((m) => m.slice(2, 5)), [["20.000 Euro", "20.000", "20.000 EUR"]], "the mentions table says so");
  });
});

// ---------------------------------------------------------------------
// Money

test("Money: 4 amounts, and £20,000 and 20,000 pounds both GBP 20000", async () => {
  await onLesson(async (_page, { values }) => {
    await run(values);
    const all = await annotations(values);
    says("Four of the mentions are amounts of money.");
    assert.equal(of(all, "money").length, 4);
    assert.equal(MENTIONS.filter((m) => m[4] !== "").length, 4);
    says("`£20,000` in the first line and `20,000 pounds` in the second are written differently, but both have the `currency` `GBP` and the `plain_amount` `20000`.");
    for (const written of ["£20,000", "20,000 pounds"]) {
      const r = one(all, "money", written);
      assert.deepEqual([r.fields.get("currency"), r.fields.get("plain_amount")], ["GBP", "20000"], written);
    }
    says("That gives 40000 GBP");
    assert.equal(["£20,000", "20,000 pounds"].reduce((sum, w) => sum + Number(one(all, "money", w).fields.get("plain_amount")), 0), 40000);
  });
});

test("Money: each sign, word and code the lesson lists gives the currency the lesson names, and 3 pounds of flour gives no money", async () => {
  await onLesson(async (_page, { values }) => {
    // The lesson's own list: four signs with their codes, four words in the same order, and a code written before or after.
    const section = LESSON.prose.slice(LESSON.prose.indexOf("## Money"), LESSON.prose.indexOf("## Quantities"));
    const signs = [...section.matchAll(/`(.)`\s+(?:is read )?as ([A-Z]{3})/g)].map((m) => [m[1], m[2]] as [string, string]);
    assert.deepEqual(signs, [["$", "USD"], ["€", "EUR"], ["£", "GBP"], ["¥", "JPY"]]);
    says("**a sign** in front, as in `£20`, or right behind it, as in `20£`.");
    // A dollar of another country, with its letters in front.
    says("Other dollars need their country: `CA$20` is CAD and `A$20` is AUD;");
    const dollars = [...section.matchAll(/`(\w+\$20)`\s+is ([A-Z]{3})/g)].map((m) => [m[1], m[2]] as [string, string]);
    assert.deepEqual(dollars, [["CA$20", "CAD"], ["A$20", "AUD"]]);
    const words = /such as `(\w+)`, `(\w+)`, `(\w+)` or `(\w+)`/.exec(section)?.slice(1) ?? [];
    assert.deepEqual(words, ["dollars", "euros", "pounds", "yen"]);
    const codes = /as in `(EUR 20)` or `(20 EUR)`/.exec(section)?.slice(1) ?? [];
    assert.deepEqual(codes, ["EUR 20", "20 EUR"]);
    const forms: [string, string][] = [
      ...signs.map(([s, c]): [string, string] => [`${s}20`, c]),
      ...signs.map(([s, c]): [string, string] => [`20${s}`, c]),
      ...words.map((w, k): [string, string] => [`20 ${w}`, signs[k][1]]),
      ...codes.map((c): [string, string] => [c, "EUR"]),
      ...dollars,
    ];
    const got = await valuesOn(values, `He paid ${forms.map(([f]) => f).join(", ")} and nothing more.`);
    const money = of(got.annotations, "money");
    assert.deepEqual(
      money.map((r) => [r.written, r.fields.get("currency"), r.fields.get("plain_amount")]),
      forms.map(([f, c]) => [f, c, "20"]),
    );
    // A word is read with care: these pounds are a weight.
    says("In `3 pounds of flour` the pounds are a weight, and the step doesn't take them for money.");
    const flour = await valuesOn(values, "Passepartout bought 3 pounds of flour.");
    assert.equal(of(flour.annotations, "money").length, 0);
    assert.equal(counted(flour.note, "amounts of money"), 0);
    assert.deepEqual(flour.mentions.map((m) => [m[2], m[3], m[4]]), [["3", "3", ""]]);
  });
});

// ---------------------------------------------------------------------
// Quantities

test("Quantities: 138 hr, 1,310 mi and 5%, mi and 1310 apart, % with is_percent, and row 6 none", async () => {
  await onLesson(async (_page, { values }) => {
    await run(values);
    const all = await annotations(values);
    says("Three mentions are quantities: `138 hr`, `1,310 mi` and `5%`.");
    assert.deepEqual(of(all, "quantities").map((r) => r.written), ["138 hr", "1,310 mi", "5%"]);
    says("for `1,310 mi` the `unit` is `mi` and the `plain_value` is `1310`.");
    const mi = one(all, "quantities", "1,310 mi");
    assert.deepEqual([mi.fields.get("unit"), mi.fields.get("plain_value")], ["mi", "1310"]);
    says("A percentage counts as a quantity too. Its unit is `%`, and `is_percent` is set.");
    const pc = one(all, "quantities", "5%");
    assert.equal(pc.fields.get("unit"), "%");
    assert.equal(pc.fields.get("is_percent"), "");
    for (const r of of(all, "quantities")) assert.equal(r.fields.has("is_percent"), r.written === "5%", `${r.written}: is_percent only for the percentage`);
    says("Row 6 has no quantity. You can see that `2,800 tons` is one, but the step only knows the units on its list, and `tons` isn't there:");
    assert.deepEqual(MENTIONS[5].slice(2), ["2,800", "2800", "", "", "", ""]);
    assert.deepEqual((await htmlTable(mentionTable(values)))[5], MENTIONS[5]);
  });
});

test("Quantities: the list of units is 37, t is in it and tons is not, mL is a unit and ML is none, and 5 in the morning is no quantity", async () => {
  const fence = LESSON.fences("Quantities: a number and a unit", "rust source=analysis/layers/src/unit/convert.rs item=DEFAULT_UNITS")[0];
  const units = [...fence.matchAll(/"([^"]+)"/g)].map((m) => m[1]);
  assert.equal(units.length, 37, "the excerpt holds 37 units");
  assert.match(fence, /\[&str; 37\]/);
  assert.equal(new Set(units).size, 37);
  says("`t` is on the list. A unit has to match exactly, capitals included, so `mL` is a unit and `ML` isn't.");
  assert.ok(units.includes("t") && !units.includes("tons"));
  assert.ok(units.includes("mL") && !units.includes("ML"));
  assert.ok(!units.includes("in"), "in is left out");
  says("If the list had `in` for inches, `5 in the morning` would be five inches.");
  await onLesson(async (_page, { values }) => {
    const water = await valuesOn(values, "Add 5 mL and 5 ML of water.");
    assert.deepEqual(of(water.annotations, "quantities").map((r) => [r.written, r.fields.get("unit")]), [["5 mL", "mL"]]);
    const morning = await valuesOn(values, "Fogg rose at 5 in the morning.");
    assert.equal(of(morning.annotations, "quantities").length, 0);
    assert.equal(counted(morning.note, "quantities"), 0);
    const tons = await valuesOn(values, "The steamer carried 2,800 tons and 2,800 t of coal.");
    assert.deepEqual(of(tons.annotations, "quantities").map((r) => [r.written, r.fields.get("unit")]), [["2,800 t", "t"]]);
  });
});

// ---------------------------------------------------------------------
// Dates

test("Dates: the two dates and their fields, the document date, and 80 days as 29, 59 and 21", async () => {
  await onLesson(async (_page, { values }) => {
    await run(values);
    const all = await annotations(values);
    says("The simpler one, `turbo-numeric:temporal`, found two:");
    assert.equal(of(all, "temporal").length, 2);
    says("`2 October 1872` is a full date, so its `origin` is `ABSOLUTE`. The field `iso` has it as `1872-10-02`. `year`, `period` and `day` have it as three numbers: 1872, 10 and 2.");
    const absolute = one(all, "temporal", "2 October 1872");
    assert.deepEqual(["origin", "iso", "year", "period", "day"].map((f) => absolute.fields.get(f)), ["ABSOLUTE", "1872-10-02", "1872", "10", "2"]);
    says("`in 80 days` means nothing until you know which day to count from. Its `origin` is `RELATIVE`.");
    const relative = one(all, "temporal", "in 80 days");
    assert.equal(relative.fields.get("origin"), "RELATIVE");
    // The document date is the first absolute day, in the dateline.
    says("takes the first full date it finds, here the one in `London, 2 October 1872.`, and the picture stamps it on the notice.");
    const dated = of(all, "document-date")[0];
    assert.equal(dated.written, "2 October 1872");
    assert.ok(TEXT.startsWith(`London, ${dated.written}.`));
    assert.equal(dated.fields.get("iso"), "1872-10-02");
    assert.equal(await values.locator(".vl-stamp.on .vl-stamp-date").textContent(), "1872-10-02");
    // 80 days from 2 October, counted here.
    says("October has 31 days, so 29 are left after the 2nd. November has 30, which makes 59. The other 21 are in December.");
    assert.deepEqual([daysBetween("1872-10-02", "1872-10-31"), daysBetween("1872-10-02", "1872-11-30"), daysBetween("1872-11-30", "1872-12-21")], [29, 59, 21]);
    assert.equal(daysBetween("1872-10-02", relative.fields.get("iso") ?? ""), 80);
    says("`in 80 days` is 21 December 1872, and the answer agrees: its `iso` is `1872-12-21`.");
    assert.equal(relative.fields.get("iso"), "1872-12-21");
    assert.equal(new Date(Date.UTC(1872, 11, 21)).getUTCDay(), 6, "a Saturday");
    says("Saturday the 21st of December.");
  });
});

test("Dates: with the dateline deleted the text has no date, the date column is empty and in 80 days is a time with no value; The lesson's own and Run bring the first answer back", async () => {
  await onLesson(async (_page, { values }) => {
    const dateline = /Delete `([^`]+)`\s+from the box, with the space after it/.exec(LESSON.prose)?.[1] ?? "";
    // The lesson writes the dateline with the space after it inside the code.
    assert.equal(dateline, "London, 2 October 1872. ");
    assert.ok(TEXT.startsWith(dateline));
    const got = await valuesOn(values, TEXT.slice(dateline.length));
    says("The line above the picture says that no document date was selected, and the date column is empty.");
    assert.ok(got.note.endsWith(" No document date was selected."), got.note);
    assert.equal(counted(got.note, "dates"), 0);
    assert.deepEqual(got.mentions.map((m) => m[6]), Array(got.mentions.length).fill(""));
    assert.equal(of(got.annotations, "document-date").length, 0);
    says("`in 80 days` is still found, but as a time with no value.");
    const eighty = got.mentions.find((m) => m[2] === "in 80 days");
    assert.equal(eighty?.[7], "no value");
    const time = one(got.annotations, "times", "in 80 days");
    assert.ok(!time.fields.has("timex") && !time.fields.has("start"), `no value and no start: ${time.text}`);
    assert.equal(await values.locator(".vl-stamp").count(), 0, "no stamp");
    says("Click **The lesson's own** above the box and then **Run** to get the date back.");
    await resets(values).click();
    await run(values);
    assert.deepEqual(await htmlTable(mentionTable(values)), MENTIONS);
    assert.equal(await note(values), PRINTED[0].split("\n")[0]);
  });
});

// ---------------------------------------------------------------------
// Times

test("Times: both tables cell for cell, the four starts and the lesson's arithmetic, 138 hr, and 22 October", async () => {
  await onLesson(async (_page, { values }) => {
    await run(values);
    const all = await annotations(values);
    const times = of(all, "times");
    says("such as `tonight at 8.45 p.m.`. It found five:");
    assert.equal(times.length, 5);
    assert.deepEqual(
      times.map((r) => [r.written, r.fields.get("kind"), r.fields.get("grain"), r.fields.get("timex")]),
      LESSON.table("Times: hours, durations and a missing year", 0),
    );
    // The second table: each start, and what the lesson says it is.
    const start = (w: string): number => Number(one(all, "times", w).fields.get("start"));
    const day = start("2 October 1872");
    const starts = LESSON.table("Times: hours, durations and a missing year", 1);
    assert.deepEqual(starts.map((r) => r[0]), ["2 October 1872", "tonight at 8.45 p.m.", "22 October", "in 80 days"]);
    for (const [w, printed] of starts) assert.equal(start(w), Number(printed), w);
    assert.deepEqual(starts.map((r) => r[2]), ["35,519 days of 86,400 seconds before 1970", "74,700 seconds later: 20 hours and 45 minutes", "20 days after 2 October", "80 days after 2 October"]);
    assert.equal(-day / DAY, 35519);
    assert.equal(start("tonight at 8.45 p.m.") - day, 74700);
    assert.equal(20 * 3600 + 45 * 60, 74700);
    assert.equal(start("22 October") - day, 20 * DAY);
    assert.equal(start("in 80 days") - day, 80 * DAY);
    says("Now a program can tell that 22 October comes before the day Fogg has to be back: it's the smaller number.");
    assert.ok(start("22 October") < start("in 80 days"));
    says("`138 hr` is a length of time and not a moment, so it has no `start`. It has a `duration_ms` instead: 496800000, which is 138 × 3,600,000 milliseconds.");
    const hr = one(all, "times", "138 hr");
    assert.equal(hr.fields.has("start"), false);
    assert.equal(hr.fields.get("duration_ms"), "496800000");
    assert.equal(138 * 3_600_000, 496800000);
    says("The quantity step found the same six characters and gave them the unit `hr`.");
    const q = one(all, "quantities", "138 hr");
    assert.equal(q.bytes, hr.bytes);
    assert.equal(q.written.length, 6);
    assert.equal(q.fields.get("unit"), "hr");
    says("`22 October` doesn't say which year, so the simpler step left it out. This one takes the first 22 October on or after the document date, and it tells you that it had to guess: in the `timex` the year stays `XXXX`, and `ambiguous` is set.");
    assert.equal(of(all, "temporal").filter((r) => r.written === "22 October").length, 0, "the simpler step left it out");
    const oct22 = one(all, "times", "22 October");
    assert.equal(oct22.fields.get("timex"), "XXXX-10-22");
    assert.equal(oct22.fields.get("ambiguous"), "");
    for (const r of times) assert.equal(r.fields.has("ambiguous"), r.written === "22 October", `${r.written}: ambiguous only for 22 October`);
  });
});

// ---------------------------------------------------------------------
// Values in a search query

test("Values in a search query: the table, bytes 5 to 18 and 10 to 18, 86,400 seconds, free_text, reference_date_iso, and the cleared Today", async () => {
  await onLesson(async (page, { filters }) => {
    const table = LESSON.table("Values in a search query");
    let call = await shownCall(filters);
    assert.equal(call.get("reference_date_iso"), `"${TODAY}"`);
    says("That's the box **Today**, and in the request it's the field `reference_date_iso`.");
    await run(filters);
    assert.deepEqual(await htmlTable(filterTable(filters)), table);
    says("The server made two filters:");
    says("`over` became the comparison `gt`, which is short for \"greater than\".");
    assert.deepEqual([table[0][2].split(" ")[0], table[0][3]], ["over", "gt"]);
    says("The filter covers the whole phrase, bytes 5 to 18. The amount alone is bytes 10 to 18.");
    await filters.locator(".vc-query").focus();
    await page.keyboard.press("Home");
    const money = (await pointed(filters).textContent()) ?? "";
    assert.ok(money.startsWith(`"over £10,000" at bytes 5 to 18: `), money);
    assert.ok(money.endsWith(" The amount alone is bytes 10 to 18."), money);
    assert.equal(table[0][1], "5..18");
    assert.equal(enc.encode(QUERY).subarray(10, 18).length, 8);
    assert.equal(new TextDecoder().decode(enc.encode(QUERY).subarray(10, 18)), "£10,000");
    says("It runs from -3061929600 until -3061843200, which is 86,400 seconds later. The end is the next midnight, and it isn't part of the range any more.");
    const [from, until] = [Number(table[1][6]), Number(table[1][7])];
    assert.equal(until - from, DAY);
    assert.equal(from, -3061929600);
    await page.keyboard.press("End");
    assert.ok(((await pointed(filters).textContent()) ?? "").endsWith(`: ${DAY} seconds.`));
    says("A day has a beginning and an end, so this filter is a range.");
    assert.equal(table[1][4], "daterange");
    assert.equal(table[1][3], "range");
    says("The other words go into `free_text`: `bets end`.");
    assert.equal(await note(filters), "2 filters. Free text: bets end");
    // Today cleared.
    const sent = calls(page, "turbo.result.v1.AnalysisService/AnalyzeQuery");
    await today(filters).fill("");
    call = await shownCall(filters);
    assert.equal(call.get("reference_date_iso"), "not set");
    await run(filters);
    assert.equal(fromBinary(AnalyzeQueryRequestSchema, message(sent.bodies[0], false)).referenceDateIso, "");
    says("Now only the money filter is left, and `free_text` is `bets end 80 days`. The server doesn't guess what day it is. It gives you the words back.");
    assert.deepEqual(await htmlTable(filterTable(filters)), [table[0]]);
    assert.equal(await note(filters), "1 filter. Free text: bets end 80 days");
  });
});

// ---------------------------------------------------------------------
// Optional: run it from a terminal

test("Optional: run it from a terminal: the values and filters programs print the lesson's two fences, in full, from the commands the blocks show", async () => {
  says("The [values program](../examples/values.rs) makes the first block's call and prints one line for each mention:");
  says("The [filters program](../examples/filters.rs) makes the second block's call:");
  assert.equal(PRINTED.length, 2);
  // The two commands the lesson prints are the commands the blocks show, one line each.
  const COMMANDS = LESSON.fences("Optional: run it from a terminal", "sh").map((c) => c.replace(/\\\n\s*/g, "").trim());
  assert.equal(COMMANDS.length, 2);
  const stack = await Stack.start();
  try {
    await onLesson(async (_page, { values, filters }) => {
      for (const [block, example, k] of [
        [values, "values", 0],
        [filters, "filters", 1],
      ] as [Locator, string, number][]) {
        const shown = await shownCommand(block);
        assert.deepEqual(options(shown), options(COMMANDS[k]), `the ${example} command the lesson prints passes what the block's command passes`);
        assert.ok(COMMANDS[k].startsWith(`cargo run -p turbo-manual-examples --example ${example} -- `), COMMANDS[k]);
        assert.equal(await typedCommand(shown, example, stack.grpc, BIN), PRINTED[k], `the ${example} program prints what the lesson shows`);
      }
      // The block's notes are the programs' first lines.
      await run(values);
      await run(filters);
      assert.equal(await note(values), PRINTED[0].split("\n")[0]);
      assert.equal(await note(filters), PRINTED[1].split("\n")[0]);
    }, stack.url);
  } finally {
    await stack.close();
  }
});

// ---------------------------------------------------------------------
// Where to go next

test("Quantities: 2,800 t gives row 6 a quantity and the summary counts 4", async () => {
  await onLesson(async (_page, { values }) => {
    says("Change `2,800 tons` to `2,800 t` and click **Run**. Row 6 becomes a quantity, and the line above the picture counts 4 of them.");
    assert.ok(TEXT.includes("2,800 tons"));
    const got = await valuesOn(values, TEXT.replace("2,800 tons", "2,800 t"));
    assert.equal(counted(got.note, "quantities"), 4);
    assert.deepEqual(got.mentions[5].slice(2, 6), ["2,800 t", "2800", "", "2800 t"]);
    assert.equal(got.mentions.length, 12);
  });
});

/** The query of the list's entry that starts with it, as the lesson prints it. */
const listed = (start: string): string => new RegExp(` \\d\\. \`(${start}[^\`]*)\``).exec(LESSON.prose)?.[1] ?? "";

test("Where to go next: miles are metres too, the between query is 81 days, the Spanish query is the same day, and a city is a place with its latitude and longitude", async () => {
  await onLesson(async (page, { filters }) => {
    says("Three more queries to try in the second block:");
    assert.deepEqual([...LESSON.prose.slice(LESSON.prose.indexOf("Three more queries to try")).matchAll(/ (\d)\. [A-Z`]/g)].map((m) => m[1]), ["1", "2", "3"]);
    /** Runs the query and gives the filters' rows. */
    const asked = async (text: string): Promise<string[][]> => {
      await query(filters).fill(text);
      await run(filters);
      return htmlTable(filterTable(filters));
    };
    /** What the reading line says of filter `n`, from 1. */
    const reads = async (n: number): Promise<string> => {
      await filters.locator(".vc-query").focus();
      await page.keyboard.press("Home");
      for (let k = 1; k < n; k++) await page.keyboard.press("ArrowRight");
      return (await pointed(filters).textContent()) ?? "";
    };

    says("Try `legs under 1,310 mi`.");
    const legs = await asked("legs under 1,310 mi");
    assert.deepEqual(legs.map((r) => r.slice(2, 6)), [["under 1,310 mi", "lt", "quantity", "1310 mi"]]);
    says("Point at the filter: the server has turned the miles into metres too, 2108240.64 of them.");
    assert.ok((await reads(1)).endsWith(": a filter on a quantity, less than 1310 mi, which is 2108240.64 m."), await reads(1));
    assert.equal((1310 * 1609.344).toFixed(2), "2108240.64", "1310 miles in metres");

    // Today is still the lesson's: the two days are named, so it changes nothing.
    const between = await asked(listed("arrivals"));
    assert.equal(between.length, 1);
    says("The value is `(1872-10-02,1872-12-21,P80D)`, which is how TIMEX3 writes a start, an end and the 80 days between them.");
    assert.equal(between[0][5], "(1872-10-02,1872-12-21,P80D)");
    assert.equal(daysBetween("1872-10-02", "1872-12-21"), 80);
    says("Both days are part of the range, so the calendar shows 81 days.");
    const [from, until] = [Number(between[0][6]), Number(between[0][7])];
    assert.equal(until - from, 81 * DAY);
    assert.equal(from, -3068841600, "from the first second of 2 October");
    assert.equal(until, -3061929600 + DAY, "to the end of 21 December");
    assert.equal(await filters.locator(".vc-day.in").count(), 81);

    const spanish = await asked(listed("regreso"));
    says("which is Spanish for \"back in 80 days\". With 1872-10-02 as **Today** you get the same day, 21 December.");
    assert.equal(await today(filters).inputValue(), TODAY);
    assert.equal(spanish.length, 1);
    assert.equal(spanish[0][5], "1872-12-21");
    assert.deepEqual(spanish[0].slice(6), LESSON.table("Values in a search query")[1].slice(6), "the same bounds as in 80 days");

    const hotels = await asked(listed("hotels"));
    says("The server knows the names of cities too, so one of the two filters is a place, with its latitude and longitude.");
    assert.deepEqual(hotels.map((r) => r.slice(2, 6)), [["in London", "eq", "place", "London (GB)"], ["under £200", "lt", "money", "200 GBP"]]);
    const place = await reads(1);
    const [lat, lon] = (/It is at latitude (-?[\d.]+) and longitude (-?[\d.]+)\.$/.exec(place)?.slice(1) ?? []).map(Number);
    assert.ok(Math.abs(lat - 51.5) < 0.1 && Math.abs(lon + 0.12) < 0.1, place);
    assert.equal(await filters.locator(".vc-cal").count(), 0, "no filter on a day, so no calendar");
  });
});

test("a historical date before the dateline, a month alone and the simple money step's default", async () => {
  await onLesson(async (_page, { values }) => {
    const bet = "The bet was made on 2 October 1872. London, 3 October 1872. The train leaves in 2 days.";
    says(bet);
    const full = await valuesOn(values, bet);
    assert.equal(of(full.annotations, "document-date")[0].written, "2 October 1872");
    assert.equal(full.mentions.find((row) => row[2] === "in 2 days")?.[6], "1872-10-04");
    const fare = "In Sydney the fare is $40.";
    says(fare);
    const partial = await valuesOn(values, "February 2020. In 2 days. " + fare);
    assert.ok(partial.note.endsWith("No document date was selected."), partial.note);
    assert.equal(partial.mentions[0][6], "2020-02");
    assert.equal(partial.mentions[1][7], "no value");
    assert.equal(partial.mentions[2][4], "40 USD");
  });
});
