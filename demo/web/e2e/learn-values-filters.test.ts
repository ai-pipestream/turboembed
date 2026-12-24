// The lesson "Numbers, dates, money and quantities" in a real browser:
// the mechanics of its second block, `run filters`, which sends a query
// and the day it is to AnalyzeQuery and draws the filters on the query's
// words and the days on a calendar. The call needs no model, so
// the runner's small stack answers as a reader's server would, and
// nothing here is skipped.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fromBinary } from "@bufbuild/protobuf";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { AnalyzeQueryRequestSchema } from "../src/gen/turbo_analyze_query_pb.js";
import {
  calls,
  clockButton,
  counter,
  failedWith,
  frameCount,
  htmlTable,
  lessonText,
  lineBoxes,
  litRows,
  message,
  narration,
  narrations,
  oneTableStop,
  open,
  openLesson,
  pointed,
  press,
  resets,
  run,
  scrubber,
  seek,
  shownCall,
  status,
  tabStops,
  ticked,
  type Find,
  type Opened,
} from "./lesson-page.js";

const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";
const PATH = "/learn/values/numbers-dates-money";
const LESSON = lessonText(PATH);
const METHOD = "turbo.result.v1.AnalysisService/AnalyzeQuery";

const QUERY = LESSON.runs[1].lines.get("query")?.[0] ?? "";
const TODAY = LESSON.runs[1].lines.get("today")?.[0] ?? "";
/** The lesson's table of filters, under "Values in a search query". */
const FILTERS = LESSON.table("Values in a search query");
/** The summary line the lesson prints for the filters program, which is the block's note. */
const SUMMARY = LESSON.fences("Optional: run it from a terminal", "text")[1].split("\n")[0];
/**
 * The frames of the story for the lesson's query (viz/calendarstory.ts):
 * the query, one per filter, today, one per month the count passes, and
 * the free text.
 */
const FRAMES = 1 + 2 + 1 + 3 + 1;

/**
 * A browser, a page of `o` and the lesson on it; the page records no error by the end of `body` but the
 * `expected` ones, each of which it records.
 */
async function onLesson(o: Opened, body: (page: Page, filters: Locator) => Promise<void>, expected: string[] = []): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    const find: Find = await openLesson(page, BASE, PATH, 2);
    await body(page, find("filters"));
    for (const e of expected) assert.ok(errors.includes(e), `the page recorded no "${e}": ${errors.join("; ")}`);
    assert.deepEqual(errors.filter((e) => !expected.includes(e)), []);
  } finally {
    await browser.close();
  }
}

const note = async (block: Locator): Promise<string> => (await block.locator(".turbo-answer .turbo-where").textContent()) ?? "";
const query = (filters: Locator): Locator => lineBoxes(filters).nth(0);
const today = (filters: Locator): Locator => lineBoxes(filters).nth(1);
const queryLine = (filters: Locator): Locator => filters.locator(".vc-query");
const calendar = (filters: Locator): Locator => filters.locator("svg.vc-cal");
const table = (filters: Locator): Locator => filters.locator("table.vc-table");
const tableBox = (filters: Locator): Locator => filters.locator('div.turbo-scroll[aria-label="The filters, one per row"]');
const IDLE = "Point at a filter, or focus the query and use the arrow keys, to read about it.";

/** What the calendar shows: its months, their totals, the chips on, and which drawn days (from 0) carry today's ring, the flag, the filter and the count. */
async function drawn(filters: Locator): Promise<{ months: string[]; totals: string[]; chips: string[]; today: number; flag: string; flagged: number; inside: number[]; counted: number; days: number }> {
  return filters.locator(".vc-stage").evaluate((stage) => {
    const svg = stage.querySelector("svg.vc-cal");
    if (!svg) throw new Error("no calendar");
    const days = [...svg.querySelectorAll("g.vc-day")];
    const under = (x: number, y: number): number =>
      days.findIndex((g) => {
        const b = g.getBoundingClientRect();
        return x >= b.left && x <= b.right && y >= b.top && y <= b.bottom;
      });
    const ring = svg.querySelector(".vc-today.on .ring")?.getBoundingClientRect();
    const staff = svg.querySelector(".vc-flag .staff")?.getBoundingClientRect();
    return {
      months: [...svg.querySelectorAll("text.vc-month")].map((t) => [...t.querySelectorAll("tspan")].map((s) => s.textContent).join(" ")),
      totals: [...svg.querySelectorAll("text.vc-total")].map((t) => t.textContent ?? ""),
      chips: [...stage.querySelectorAll(".vc-chip.on")].map((c) => c.textContent ?? ""),
      today: ring ? under(ring.left + ring.width / 2, ring.top + ring.height / 2) : -1,
      flag: svg.querySelector(".vc-flag .label")?.textContent ?? "",
      flagged: staff ? under(staff.left + staff.width / 2, staff.bottom + 2) : -1,
      inside: days.flatMap((g, i) => (g.classList.contains("in") ? [i] : [])),
      counted: days.filter((g) => g.classList.contains("counted")).length,
      days: days.length,
    };
  });
}

/** A day by this test's own arithmetic: its weekday, and its whole days after the lesson's today. */
const WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
function day(iso: string): { weekday: string; after: number } {
  const [y, m, d] = iso.split("-").map(Number);
  const [ty, tm, td] = TODAY.split("-").map(Number);
  const at = Date.UTC(y, m - 1, d);
  return { weekday: WEEKDAYS[new Date(at).getUTCDay()], after: (at - Date.UTC(ty, tm - 1, td)) / 86_400_000 };
}

test("the filters block holds the lesson's query and today, each in a one-line box", async () => {
  await onLesson({ width: 1280, height: 900 }, async (_page, filters) => {
    assert.deepEqual([QUERY, TODAY], ["bets over £10,000 that end in 80 days", "1872-10-02"]);
    assert.equal(await lineBoxes(filters).count(), 2);
    assert.equal(await filters.locator(".turbo-lines textarea").count(), 0, "no box of lines");
    assert.equal(await query(filters).inputValue(), QUERY);
    assert.equal(await today(filters).inputValue(), TODAY);
    assert.deepEqual(await filters.locator(".turbo-lines > span").evaluateAll((ss) => ss.map((s) => (s.firstChild?.textContent ?? "").trim())), ["Query", "Today, as YYYY-MM-DD (may be empty)"]);
  });
});

for (const reducedMotion of ["no-preference", "reduce"] as const) {
  test(`Run on the filters block answers with the lesson's summary line and ${FRAMES} frames, and with reduced motion the count is shown at once (${reducedMotion === "reduce" ? "reduced motion" : "with motion"})`, async () => {
    await onLesson({ width: 1280, height: 800, reducedMotion }, async (_page, filters) => {
      await run(filters);
      assert.match((await status(filters).textContent()) ?? "", /^Answered in \d+(\.\d+)? m?s, measured in this browser: the round trip through the workbench\.$/);
      assert.equal(await note(filters), SUMMARY);
      assert.equal(SUMMARY, "2 filters. Free text: bets end");
      assert.equal(await frameCount(filters), FRAMES);
      if (reducedMotion === "reduce") {
        assert.equal(await counter(filters).textContent(), `Frame ${FRAMES} of ${FRAMES}`);
        assert.equal(await clockButton(filters, "play").isVisible(), false);
        assert.equal(await scrubber(filters).inputValue(), String(FRAMES - 1));
        assert.deepEqual((await drawn(filters)).totals, ["29", "59", "80"], "the count is there at once");
      } else {
        assert.equal(await clockButton(filters, "play").textContent(), "Pause");
        assert.equal(await counter(filters).textContent(), `Frame 1 of ${FRAMES}`);
        assert.deepEqual((await drawn(filters)).totals, ["", "", ""], "the count starts empty");
      }
    });
  });
}

test("the filters figure plays by itself; Pause, Step, Back and the scrubber move it; the narration is a status that changes every frame", async () => {
  await onLesson({ width: 1280, height: 900 }, async (page, filters) => {
    await run(filters);
    const play = clockButton(filters, "play");
    assert.equal(await ticked(filters, `Frame 1 of ${FRAMES}`, 20000), `Frame 2 of ${FRAMES}`);
    await play.click();
    assert.equal(await play.textContent(), "Play");
    const paused = (await counter(filters).textContent()) ?? "";
    await page.waitForTimeout(4000);
    assert.equal(await counter(filters).textContent(), paused, "paused, the clock stays");
    await seek(filters, 3);
    await clockButton(filters, "step").click();
    assert.equal(await counter(filters).textContent(), `Frame 5 of ${FRAMES}`);
    await clockButton(filters, "back").click();
    assert.equal(await counter(filters).textContent(), `Frame 4 of ${FRAMES}`);
    const said = await narrations(filters);
    said.forEach((s, n) => assert.notEqual(s, "", `frame ${n + 1} has no narration`));
    for (let n = 1; n < said.length; n++) assert.notEqual(said[n], said[n - 1], `frames ${n} and ${n + 1} say the same`);
    assert.equal(await narration(filters).count(), 1, "one narration, a status");
    assert.equal(said[0], "The query as it was typed. A search engine could only match these words.");
    assert.equal(said[FRAMES - 1], 'The rest is the free text: "bets end".');
    // The count, month by month, says the lesson's three numbers.
    assert.deepEqual(said.slice(4, 7), ["29 days are left in October after the 2nd.", "November has 30 days: 59 so far.", "21 days of December make 80: the filter starts on 1872-12-21."]);
    await seek(filters, 0);
    assert.equal(await clockButton(filters, "back").isDisabled(), true);
    await seek(filters, FRAMES - 1);
    assert.equal(await clockButton(filters, "step").isDisabled(), true);
  });
});

test("the last frame shows both chips, the three months with the running totals 29, 59 and 80, the flag on 1872-12-21 and today on 2 October", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, filters) => {
    await run(filters);
    LESSON.says("October has 31 days, so 29 are left after the 2nd. November has 30, which makes 59. The other 21 are in December.");
    const shown = await drawn(filters);
    assert.deepEqual(shown.months, ["October 1872", "November 1872", "December 1872"]);
    assert.deepEqual(shown.totals, [String(31 - 2), String(31 - 2 + 30), String(31 - 2 + 30 + 21)]);
    assert.deepEqual(shown.totals, ["29", "59", "80"]);
    assert.deepEqual(shown.chips, ["money > 10000 GBP", "time in 1872-12-21"]);
    assert.equal(shown.days, 31 + 30 + 31, "every day of the three months");
    // Day 0 is 1 October: today is day 1, and the filter's one day is day 1 + 80.
    assert.equal(shown.today, 1, "today's ring is on 2 October");
    assert.equal(shown.flag, "1872-12-21");
    assert.equal(shown.flagged, 1 + 80, "the flag stands on 21 December");
    assert.deepEqual(shown.inside, [81], "the filter is the one day 21 December");
    assert.equal(shown.counted, 80, "80 days are counted");
    // The first frame has neither: the chips drop in with their filters.
    await seek(filters, 0);
    const first = await drawn(filters);
    assert.deepEqual([first.chips, first.today, first.totals], [[], -1, ["", "", ""]]);
  });
});

test("the filters table is the lesson's table cell for cell", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, filters) => {
    await run(filters);
    assert.deepEqual(await htmlTable(table(filters)), FILTERS);
    assert.deepEqual(await table(filters).locator("tr").first().locator("th").allTextContents(), ["#", "bytes", "as written", "comparison", "kind", "value", "from", "until"]);
    assert.equal(await table(filters).locator("caption").textContent(), "The filters, one per row.");
  });
});

test("Show the call lists the method, the query and the day, and a cleared Today is a field not set", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, filters) => {
    let call = await shownCall(filters);
    assert.match((await filters.locator(".turbo-call-body p code").first().textContent()) ?? "", /^turbo\.result\.v1\.AnalysisService\/AnalyzeQuery$/);
    LESSON.says("`AnalyzeQuery` reads the query first, and turns each value into a **filter**");
    assert.equal(call.get("query"), `"${QUERY}"`);
    assert.equal(call.get("reference_date_iso"), `"${TODAY}"`);
    LESSON.says("That's the box **Today**, and in the request it's the field `reference_date_iso`.");
    await today(filters).fill("");
    call = await shownCall(filters);
    assert.equal(call.get("reference_date_iso"), "not set");
    assert.equal(call.get("query"), `"${QUERY}"`);
  });
});

test("a cleared Today leaves Run usable, sends no reference_date_iso, and gives one filter and the lesson's bets end 80 days", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, filters) => {
    const sent = calls(page, METHOD);
    await today(filters).fill("");
    assert.equal(await filters.locator("button.turbo-run").isDisabled(), false, "Today may be left empty");
    assert.equal(await status(filters).textContent(), "Changed. Press Run.");
    assert.equal(await resets(filters).nth(1).isVisible(), true);
    await run(filters);
    assert.equal(sent.count(), 1);
    const request = fromBinary(AnalyzeQueryRequestSchema, message(sent.bodies[0], false));
    assert.equal(request.query, QUERY);
    assert.equal(request.referenceDateIso, "", "no reference_date_iso is sent");
    LESSON.says("Clear that box and click **Run**. Now only the money filter is left, and `free_text` is `bets end 80 days`.");
    assert.equal(await note(filters), "1 filter. Free text: bets end 80 days");
    const rows = await htmlTable(table(filters));
    assert.deepEqual(rows, [FILTERS[0]], "only the money filter");
    assert.equal(await calendar(filters).count(), 0, "no day to count from, so no calendar");
    assert.equal((await narrations(filters)).at(-1), 'The rest is the free text: "bets end 80 days".');
    // The lesson's own day brings the calendar back.
    await resets(filters).nth(1).click();
    assert.equal(await today(filters).inputValue(), TODAY);
    await run(filters);
    const again = fromBinary(AnalyzeQueryRequestSchema, message(sent.bodies[1], false));
    assert.equal(again.referenceDateIso, TODAY);
    assert.equal(await note(filters), SUMMARY);
  });
});

test("a date that is no date shows the server's refusal in the block and leaves Run usable", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, filters) => {
    const sent = calls(page, METHOD);
    await today(filters).fill("1872-13-02");
    await press(filters);
    assert.equal(sent.count(), 1, "the day is the server's to judge, so the call is sent");
    assert.equal(fromBinary(AnalyzeQueryRequestSchema, message(sent.bodies[0], false)).referenceDateIso, "1872-13-02");
    const code = (await failedWith(filters).textContent()) ?? "";
    assert.match(code, /^INVALID_ARGUMENT: .*1872-13-02/, `the call failed with: ${code}`);
    assert.match((await status(filters).getAttribute("class")) ?? "", /turbo-error/);
    const said = (await status(filters).textContent()) ?? "";
    assert.match(said, /^[A-Z].*\.$/, `the status is a sentence: ${said}`);
    assert.equal(await filters.locator(".turbo-answer svg, .turbo-answer table, .turbo-answer .turbo-clock").count(), 0, "nothing is drawn");
    assert.equal(await filters.locator("button.turbo-run").isDisabled(), false, "Run is usable again");
    await today(filters).fill(TODAY);
    await run(filters);
    assert.equal(await note(filters), SUMMARY);
  }, ["console: Failed to load resource: the server responded with a status of 400 (Bad Request)"]);
});

test("Enter in either box runs the block", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, filters) => {
    const sent = calls(page, METHOD);
    for (const [k, box] of [query(filters), today(filters)].entries()) {
      await box.press("Enter");
      await filters.locator(".turbo-answer .turbo-clock").waitFor();
      await page.waitForFunction((b) => !(b as Element).hasAttribute("aria-busy"), await filters.elementHandle());
      assert.equal(sent.count(), k + 1, `Enter in box ${k + 1} sends one call`);
      assert.equal(await note(filters), SUMMARY);
      await query(filters).fill(QUERY);
    }
  });
});

test("an empty query turns Run off, says what is missing, and sends nothing", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, filters) => {
    const sent = calls(page, METHOD);
    for (const empty of ["", "   "]) {
      await query(filters).fill(empty);
      assert.equal(await filters.locator("button.turbo-run").isDisabled(), true);
      assert.equal(await status(filters).textContent(), "Write at least one line to run.");
      await query(filters).press("Enter");
      await filters.locator("button.turbo-run").click({ force: true });
    }
    await page.waitForTimeout(300);
    assert.equal(sent.count(), 0, "nothing is sent");
    await resets(filters).nth(0).click();
    assert.equal(await query(filters).inputValue(), QUERY);
    assert.equal(await filters.locator("button.turbo-run").isDisabled(), false);
  });
});

test("the query is one Tab stop whose arrow keys walk the filters, and pointing at a filter's words, its chip or its row reads the same", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, filters) => {
    await run(filters);
    const line = async (): Promise<string> => (await pointed(filters).textContent()) ?? "";
    assert.equal(await tabStops(queryLine(filters)), 1, "the query holds one Tab stop");
    // The comparison words are set apart only once their filter is marked.
    await seek(filters, 0);
    assert.equal(await filters.locator(".vc-words").first().evaluate((w) => getComputedStyle(w).fontStyle), "normal", "`over` is upright before its filter is marked");
    await seek(filters, 1);
    assert.equal(await filters.locator(".vc-words").first().evaluate((w) => getComputedStyle(w).fontStyle), "italic", "and set apart once it is");
    await seek(filters, FRAMES - 1);
    assert.equal(await line(), IDLE);
    await queryLine(filters).focus();
    const keyed: string[] = [];
    await page.keyboard.press("ArrowRight");
    keyed.push(await line());
    await page.keyboard.press("ArrowRight");
    keyed.push(await line());
    assert.ok(keyed[0].startsWith(`"${FILTERS[0][2]}" at bytes ${FILTERS[0][1].replace("..", " to ")}: `), keyed[0]);
    assert.ok(keyed[1].startsWith(`"${FILTERS[1][2]}" at bytes ${FILTERS[1][1].replace("..", " to ")}: `), keyed[1]);
    assert.equal(await queryLine(filters).getAttribute("aria-valuetext"), keyed[1]);
    await page.keyboard.press("ArrowRight");
    assert.equal(await line(), keyed[1], "Right on the last filter stays there");
    await page.keyboard.press("ArrowLeft");
    assert.equal(await line(), keyed[0]);
    await page.keyboard.press("End");
    assert.equal(await line(), keyed[1]);
    await page.keyboard.press("Home");
    assert.equal(await line(), keyed[0]);
    assert.deepEqual(await litRows(table(filters).locator("tr:has(td)")), [0], "its row is lit with it");
    await page.keyboard.press("Escape");
    assert.equal(await line(), IDLE, "Escape lets go");
    await page.mouse.move(1, 1);
    for (const k of [0, 1]) {
      for (const [what, target] of [
        ["its words", filters.locator(".vc-surface").filter({ hasText: FILTERS[k][2].split(" ").at(-1) ?? "" }).first()],
        ["its chip", filters.locator(".vc-chip").nth(k)],
        ["its row", table(filters).locator("tr:has(td)").nth(k)],
      ] as [string, Locator][]) {
        await target.hover();
        assert.equal(await line(), keyed[k], `pointing at filter ${k + 1}'s ${what.slice(4)}`);
        await page.mouse.move(1, 1);
        assert.equal(await line(), IDLE);
      }
    }
  });
});

test("the filters table is one Tab stop whose arrow keys walk its rows as pointing does", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, filters) => {
    await run(filters);
    const box = tableBox(filters);
    const rows = table(filters).locator("tr:has(td)");
    await oneTableStop(page, box, "filters");
    const line = async (): Promise<string> => (await pointed(filters).textContent()) ?? "";
    const want: string[] = [];
    for (const k of [0, 1]) {
      await rows.nth(k).hover();
      want.push(await line());
      await page.mouse.move(1, 1);
    }
    await box.focus();
    for (const [key, k] of [["ArrowDown", 0], ["ArrowDown", 1], ["ArrowDown", 1], ["ArrowUp", 0], ["End", 1], ["Home", 0]] as [string, number][]) {
      await page.keyboard.press(key);
      assert.deepEqual(await litRows(rows), [k], `${key} lights row ${k + 1} alone`);
      assert.equal(await line(), want[k], `${key} reads row ${k + 1} as pointing at it does`);
    }
    await page.keyboard.press("Escape");
    assert.equal(await line(), IDLE);
    assert.deepEqual(await litRows(rows), []);
  });
});

test("the calendar's day cursor reads a day: its weekday, its date, its days after today and whether it is inside the filter, as counted here", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, filters) => {
    await run(filters);
    const cal = calendar(filters);
    assert.equal(await tabStops(filters.locator(".vc-calendar")), 1, "the calendar is one Tab stop");
    const reads = async (iso: string, inside: boolean): Promise<void> => {
      const d = day(iso);
      const rel = d.after === 0 ? "today" : d.after > 0 ? `${d.after} ${d.after === 1 ? "day" : "days"} after today` : `${-d.after} ${d.after === -1 ? "day" : "days"} before today`;
      const want = `${d.weekday} ${iso}, ${rel}, ${inside ? "inside" : "outside"} the filter.`;
      assert.equal(await pointed(filters).textContent(), want);
      assert.equal(await cal.getAttribute("aria-valuetext"), want);
    };
    // The slider names its range and its place before any key: the 92 days drawn, and the filter's first day.
    assert.deepEqual(
      await cal.evaluate((c) => ["aria-valuemin", "aria-valuemax", "aria-valuenow", "aria-valuetext"].map((a) => c.getAttribute(a))),
      ["0", String(31 + 30 + 31 - 1), String(1 + 80), null],
    );
    // Focus alone moves nothing; the first arrow lands on the filter's first day: day 80, the Saturday the lesson names.
    await cal.focus();
    assert.equal(await pointed(filters).textContent(), IDLE);
    await page.keyboard.press("ArrowRight");
    assert.equal(day("1872-12-21").after, 80);
    assert.equal(day("1872-12-21").weekday, "Saturday");
    LESSON.says("Saturday the 21st of December");
    await reads("1872-12-21", true);
    await page.keyboard.press("ArrowLeft");
    await reads("1872-12-20", false);
    // Up and Down do what Left and Right do.
    await page.keyboard.press("ArrowDown");
    await reads("1872-12-21", true);
    await page.keyboard.press("ArrowUp");
    await reads("1872-12-20", false);
    await page.keyboard.press("Home");
    await reads("1872-10-01", false);
    await page.keyboard.press("ArrowRight");
    await reads("1872-10-02", false);
    await page.keyboard.press("End");
    await reads("1872-12-31", false);
    await page.keyboard.press("Escape");
    assert.equal(await pointed(filters).textContent(), IDLE);
    assert.equal(await cal.getAttribute("aria-valuetext"), null, "Escape clears the slider's words with the line");
    // After Escape the first arrow starts again from the filter's first day, either way.
    await page.keyboard.press("ArrowLeft");
    await reads("1872-12-21", true);
  });
});

test("the query is a slider that names its range before any key, and Up and Down walk the filters as Left and Right do", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, filters) => {
    await run(filters);
    const q = queryLine(filters);
    assert.equal(await q.getAttribute("role"), "slider");
    assert.deepEqual(await q.evaluate((e) => ["aria-valuemin", "aria-valuemax", "aria-valuenow", "aria-valuetext"].map((a) => e.getAttribute(a))), ["1", "2", "1", "No filter chosen"]);
    assert.equal(await filters.locator("p.vc-pointed").getAttribute("aria-live"), "polite", "the reading line is read out as it changes");
    const line = async (): Promise<string> => (await pointed(filters).textContent()) ?? "";
    await q.focus();
    await page.keyboard.press("ArrowRight");
    const first = await line();
    await page.keyboard.press("ArrowRight");
    const second = await line();
    await page.keyboard.press("Escape");
    for (const [key, want] of [["ArrowDown", first], ["ArrowDown", second], ["ArrowDown", second], ["ArrowUp", first], ["ArrowUp", first]] as [string, string][]) {
      await page.keyboard.press(key);
      assert.equal(await line(), want, key);
      assert.equal(await q.getAttribute("aria-valuetext"), want);
    }
    assert.equal(await q.getAttribute("aria-valuenow"), "1");
  });
});

test("a day typed as words into Today is refused with the block's own sentence, and nothing is sent", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, filters) => {
    const sent = calls(page, METHOD);
    await today(filters).fill("2 October 1872");
    await press(filters);
    await page.waitForTimeout(300);
    assert.equal(sent.count(), 0, "nothing is sent");
    assert.equal(await status(filters).textContent(), "This block could not make its call, and nothing was sent: Today must be a day written as YYYY-MM-DD, such as 1872-10-02.");
    assert.match((await status(filters).getAttribute("class")) ?? "", /turbo-error/);
    assert.equal(await filters.locator(".turbo-answer svg, .turbo-answer table, .turbo-answer .turbo-clock").count(), 0, "nothing is drawn");
    assert.equal(await filters.locator("button.turbo-run").isDisabled(), false, "Run is usable again");
    await today(filters).fill(TODAY);
    await run(filters);
    assert.equal(sent.count(), 1);
    assert.equal(await note(filters), SUMMARY);
  });
});

/** How far, in px, the page and the parts of the filters block reach past where they must stay: the page past its window, each chip past the query box, the narration's sentences past the figure. */
async function overflow(page: Page, filters: Locator): Promise<{ page: number; chips: number[]; sentences: number; query: number }> {
  const sideways = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
  const parts = await filters.locator(".vc-run").evaluate((run) => {
    const q = run.querySelector(".vc-query") as HTMLElement;
    const qb = q.getBoundingClientRect();
    const fig = (run.querySelector(".vc-figure") as HTMLElement).getBoundingClientRect();
    const past = (b: DOMRect, box: DOMRect): number => Math.max(0, box.left - b.left, b.right - box.right);
    return {
      chips: [...run.querySelectorAll(".vc-chip.on")].map((c) => Math.round(past(c.getBoundingClientRect(), qb))),
      sentences: Math.max(0, ...[...run.querySelectorAll(".vc-says > p")].map((p) => Math.round(past(p.getBoundingClientRect(), fig)))),
      query: Math.round(Math.max(0, q.scrollWidth - q.clientWidth, past(qb, fig))),
    };
  });
  return { page: sideways, ...parts };
}

test("at 390 px a query with one long unbroken word does not scroll the page sideways: its words and the narration break where they must", async () => {
  await onLesson({ width: 390, height: 844, reducedMotion: "reduce" }, async (page, filters) => {
    await query(filters).fill("bets Supercalifragilisticexpialidocious_and_one_unbroken_word_of_many_letters in 80 days");
    await run(filters);
    assert.equal(await note(filters), "1 filter. Free text: bets Supercalifragilisticexpialidocious_and_one_unbroken_word_of_many_letters");
    const o = await overflow(page, filters);
    assert.deepEqual(o, { page: 0, chips: [0], sentences: 0, query: 0 });
  });
});

test("at 390 px every chip stays inside the query box for the lesson's between query with Today cleared, its text wrapped when it is wider", async () => {
  await onLesson({ width: 390, height: 844, reducedMotion: "reduce" }, async (page, filters) => {
    await today(filters).fill("");
    await query(filters).fill("arrivals between 2 October 1872 and 21 December 1872");
    await run(filters);
    assert.deepEqual(await filters.locator(".vc-chip.on").allTextContents(), ["time in (1872-10-02,1872-12-21,P80D)"]);
    const o = await overflow(page, filters);
    assert.deepEqual(o, { page: 0, chips: [0], sentences: 0, query: 0 });
    // The chip hangs under its words and above the next line of the query, clear of it.
    const [chip, next] = await filters.locator(".vc-query").evaluate((q) => {
      const c = (q.querySelector(".vc-chip.on") as HTMLElement).getBoundingClientRect();
      const lines = [...q.querySelectorAll(".vc-line")].map((l) => l.querySelector(".vc-text")!.getBoundingClientRect());
      return [c.bottom, lines[1]?.top ?? Infinity];
    });
    assert.ok(chip <= next + 0.5, `the chip ends at ${chip} px, the next line starts at ${next} px`);
  });
});

for (const [width, height] of [[1280, 800], [390, 844]] as [number, number][]) {
  test(`the calendar's days can be read at ${width} px: each month's name over its days, one row of them from 560 px of stage and two under it, cells of 17 px or more, numbers of 9 px or more, nothing overlapping`, async () => {
    await onLesson({ width, height, reducedMotion: "reduce" }, async (page, filters) => {
      await run(filters);
      const got = await calendar(filters).evaluate((svg) => {
        const box = (e: Element): DOMRect => e.getBoundingClientRect();
        const days = [...svg.querySelectorAll("g.vc-day")];
        const months = [...svg.querySelectorAll("text.vc-month")].map(box);
        const totals = [...svg.querySelectorAll("text.vc-total")].map(box);
        const labels = [...svg.querySelectorAll(".vc-today .label, .vc-flag .label")].map(box);
        // The rows of days: their tops, the first day's row for each month.
        const tops = [...new Set(days.map((g) => Math.round(box(g).top)))];
        const firsts = days.flatMap((g) => (g.querySelector(".num")?.textContent === "1" ? [box(g)] : []));
        const hits = (a: DOMRect, b: DOMRect): boolean => a.left < b.right - 0.5 && b.left < a.right - 0.5 && a.top < b.bottom - 0.5 && b.top < a.bottom - 0.5;
        const ink = [...months, ...totals, ...labels, ...days.map(box)];
        let overlaps = 0;
        for (let i = 0; i < ink.length; i++) for (let j = i + 1; j < ink.length; j++) if (hits(ink[i], ink[j])) overlaps++;
        return {
          cell: Math.min(...days.map((g) => box(g.querySelector(".box")!).width + 2)),
          face: Math.min(...days.map((g) => parseFloat(getComputedStyle(g.querySelector(".num")!).fontSize))),
          rows: tops.length,
          stage: (svg.parentElement as HTMLElement).clientWidth,
          above: months.every((m, k) => m.bottom <= firsts[k].top + 0.5 && m.left <= firsts[k].left + 0.5),
          beside: totals.every((t) => t.left >= Math.max(...days.filter((g) => Math.abs(box(g).top + box(g).height / 2 - (t.top + t.height / 2)) < 6).map((g) => box(g).right)) - 0.5),
          overlaps,
          scrolls: (svg.parentElement as HTMLElement).scrollWidth - (svg.parentElement as HTMLElement).clientWidth,
        };
      });
      assert.ok(got.cell >= 17, `a day's cell is ${got.cell} px`);
      assert.ok(got.face >= 9, `a day's number is ${got.face} px`);
      assert.equal(got.rows, got.stage >= 560 ? 3 : 6, `${got.rows} rows of days on a stage ${got.stage} px wide`);
      assert.ok(got.above, "each month's name and year stand over its first day");
      assert.ok(got.beside, "each month's total stands at the right of its row");
      assert.equal(got.overlaps, 0, "no name, total, label or day overlaps another");
      assert.equal(got.scrolls, 0, "the calendar fits its box");
      assert.deepEqual((await drawn(filters)).totals, ["29", "59", "80"]);
    });
  });
}
