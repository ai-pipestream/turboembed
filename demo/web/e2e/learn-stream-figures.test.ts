// How the figure of the lesson "Streaming analysis" behaves, on the real
// model the lesson names: a stack of each test's own serves
// potion-base-8M from the folder TURBO_E2E_LESSON_BUNDLES names (the
// runner's tiny stack does not serve it, see learn-stream.test.ts). The
// whole stream drawn as it arrives, the clock that replays it, the
// page's cancel, the deadline, Stop, the keys and the pointer, the call
// the page sends, and a phone's width. The lesson's numbers are held in
// learn-stream-numbers.test.ts. Without the folder these tests are
// skipped.
//
// Times and the order of two steps of one stage vary from run to run,
// and the machine may be busy: no test holds a time or a duration, and
// the order only as far as the stages make it (stream-page.ts).

import assert from "node:assert/strict";
import { test } from "node:test";
import { createClient } from "@connectrpc/connect";
import { createConnectTransport } from "@connectrpc/connect-web";
import { fromBinary } from "@bufbuild/protobuf";
import type { Locator, Page } from "playwright";
import { AnalysisService, AnalyzePipelineRequestSchema } from "../src/gen/turbo_analysis_pb.js";
import { calls, clockButton, counter, firstScreen, frameCount, message, notePresses, oneTableStop, outsideBlocks, pictureLeft, restingPointer, scrolled, scrubber, seek, shownCall, tabStops, walkTable, widths } from "./lesson-page.js";
import {
  agrees,
  CATALOG,
  DEADLINE,
  ended,
  endSentence,
  eventRows,
  eventTable,
  fileBytes,
  filled,
  filling,
  heads,
  inStageOrder,
  numbersAgree,
  rowName,
  legend,
  LESSON,
  menu,
  METHOD,
  MODEL,
  onLesson,
  picture,
  pictureRows,
  PROFILE,
  readingOf,
  reads,
  runStream,
  SAMPLES,
  sampleText,
  says,
  stage,
  stopButton,
  tableBox,
  TERMINAL,
  type EventRow,
} from "./stream-page.js";

// A folder of the real bundles the lessons name, each under its model's name.
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";
const DEVICE = process.env.TURBO_E2E_DEVICE ?? "0";
const SHOTS = process.env.TURBO_E2E_SHOTS ?? "";
const MODELS = [`bundle=${BUNDLES}/potion-base-8M,device=${DEVICE},sessions=2`];

/** The sample the first two blocks name. */
const ALICE = SAMPLES[0];
/** The plan, in its order: the nine steps of the lesson's table of what they wrote. */
const PLAN = LESSON.table("One request, twelve messages", 1).map((r) => r[0].replaceAll("`", ""));
/** The frames of a whole run (viz/streamstory.ts): what was sent, one for each of the 12 events, and the end. */
const WHOLE_FRAMES = 14;
const status = (block: Locator): Locator => block.locator(".turbo-controls .turbo-status");
const run = (block: Locator): Locator => block.locator("button.turbo-run");

/** The narration is never empty and never the same in two frames running. */
function varied(said: string[]): void {
  said.forEach((s, n) => assert.notEqual(s, "", `frame ${n + 1} has no narration`));
  for (let n = 1; n < said.length; n++) assert.notEqual(said[n], said[n - 1], `frames ${n} and ${n + 1} say the same`);
}

/** Holds a whole run as the page shows it at its end: 12 rows filled in the plan's order, the table of 12 in an order the stages allow, the status line. */
async function wholeRun(block: Locator, what: string): Promise<EventRow[]> {
  const rows = await pictureRows(block);
  assert.deepEqual(
    rows.map((r) => r.name),
    ["started", ...PLAN, "complete", "receipt"],
    `${what}: the rows in the plan's order`,
  );
  assert.ok(
    rows.every((r) => r.filled && r.never === ""),
    `${what}: every row filled`,
  );
  const table = await eventRows(block);
  assert.equal(table.length, 12, `${what}: the table's rows`);
  inStageOrder(table, what);
  assert.deepEqual(
    table.slice(-2).map((r) => r.kind),
    ["complete", "receipt"],
  );
  // Every mark but the receipt's carries its number, the place of its event in the table.
  assert.deepEqual(
    rows.filter((r) => r.seq === null).map((r) => r.name),
    ["receipt"],
    `${what}: the marks with no number on them`,
  );
  numbersAgree(rows, table, what);
  assert.match((await status(block).textContent()) ?? "", /^12 events in [\d,]+ ms, measured in this browser/, what);
  return table;
}

/**
 * Records, inside the page, the first moment the block's picture has a
 * size: how many events the table then lists and whether the call is
 * still running. Read it with `firstDrawn`.
 */
function watchFirstDraw(block: Locator): Promise<void> {
  return block.evaluate((b) => {
    const seen = new MutationObserver(() => {
      const svg = b.querySelector("svg.tl-svg");
      if (!svg || Number(svg.getAttribute("height") ?? "0") <= 0) return;
      seen.disconnect();
      b.setAttribute("data-e2e-first", `${b.querySelectorAll("table.tl-table tbody tr").length} ${b.hasAttribute("aria-busy")} ${svg.querySelectorAll("g.tl-row").length} ${b.querySelector(".tl-says:not(.tl-sizer)")?.getAttribute("aria-live") ?? "none"}`);
    });
    seen.observe(b, { subtree: true, childList: true, attributes: true });
  });
}
async function firstDrawn(block: Locator): Promise<{ events: number; busy: boolean; rows: number; live: string }> {
  const [events, busy, rows, live] = ((await block.getAttribute("data-e2e-first")) ?? "").split(" ");
  return { events: Number(events), busy: busy === "true", rows: Number(rows), live };
}

/** Whether a box is wholly inside the window. */
async function onScreen(page: Page, l: Locator, what: string): Promise<void> {
  const box = await l.boundingBox();
  if (!box) throw new Error(`${what} has no box`);
  const [w, h] = await page.evaluate(() => [innerWidth, innerHeight]);
  assert.ok(box.y >= 0 && box.y + box.height <= h && box.x >= 0 && box.x + box.width <= w, `${what} runs from ${Math.round(box.y)} to ${Math.round(box.y + box.height)} px in a window ${h} px high`);
}

// ---------------------------------------------------------------------
// Opening the page.

for (const [width, height] of [[1280, 800], [390, 844]] as const) {
  test(`the first Run button is on the first screen at ${width} by ${height}`, { skip: !BUNDLES }, async () => {
    await onLesson(MODELS, { width, height }, async (page, { whole }) => {
      const at = await firstScreen(page, whole);
      assert.equal(at.scrollY, 0);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, `the first Run button runs from ${at.top} to ${at.bottom} px, with ${at.room} px for the devices' line, in a window ${at.high} px high`);
    });
  });
}

test("each block's Text menu lists the catalog's samples, the block's own first, and only the blocks that ask for one have a Cancel or a Deadline menu", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900 }, async (_page, { whole, cancel, deadline }) => {
    for (const [i, block] of [whole, cancel, deadline].entries()) {
      const own = CATALOG.find((s) => s.file === SAMPLES[i]);
      if (!own) throw new Error(`the catalog has no ${SAMPLES[i]}`);
      const expected = [own, ...CATALOG.filter((s) => s !== own)];
      const options = await menu(block, "Text")
        .locator("option")
        .evaluateAll((os) => os.map((o) => [(o as HTMLOptionElement).value, o.textContent ?? ""]));
      assert.deepEqual(
        options,
        expected.map((s) => [s.file, s.title]),
      );
      assert.equal(await block.locator("label.turbo-pick", { hasText: "Model" }).count(), 0, "the block names its model");
    }
    assert.equal(await menu(whole, "Cancel").count(), 0);
    assert.equal(await menu(whole, "Deadline").count(), 0);
    assert.equal(await menu(cancel, "Cancel").inputValue(), "4");
    assert.equal(await menu(deadline, "Deadline").inputValue(), String(DEADLINE));
  });
});

// ---------------------------------------------------------------------
// The whole stream.

for (const reducedMotion of ["no-preference", "reduce"] as const) {
  const how = reducedMotion === "reduce" ? "reduced motion" : "with motion";
  test(`the whole stream is drawn before its first event, ends with 12 rows filled in the plan's order and a table of 12 in an order the stages allow, and is brought into view (${how})`, { skip: !BUNDLES }, async () => {
    await onLesson(MODELS, { width: 1280, height: 800, reducedMotion }, async (page, { whole }) => {
      await watchFirstDraw(whole);
      await runStream(whole);
      const first = await firstDrawn(whole);
      assert.deepEqual(first, { events: 0, busy: true, rows: first.rows, live: "off" }, "the picture had its size while the call ran, before any event arrived, and its narration was not read aloud as it changed");
      assert.ok(first.rows >= 1, "and its first row");
      await wholeRun(whole, how);
      assert.equal(await says(whole).getAttribute("aria-live"), "polite", "the narration is read once the call has ended");
      assert.equal(await says(whole).getAttribute("role"), "status");
      assert.ok(((await whole.locator(".turbo-answer p.tl-caption").textContent()) ?? "").endsWith(" The column run time is how long each step ran on the server."));
      // The answer is in view, never scrolled past its first line.
      const answer = await whole.locator(".turbo-answer").boundingBox();
      if (!answer) throw new Error("the answer has no box");
      const high = await page.evaluate(() => innerHeight);
      assert.ok(answer.y >= 0, `the answer's top is ${answer.y} px, above the screen`);
      assert.ok(answer.y + answer.height <= high || answer.y <= 40, `the answer runs from ${answer.y} to ${answer.y + answer.height} px in a window ${high} px high`);
      // The clock rests on the last frame, and does not play by itself.
      assert.equal(await frameCount(whole), WHOLE_FRAMES);
      assert.equal(await counter(whole).textContent(), `Frame ${WHOLE_FRAMES} of ${WHOLE_FRAMES}`);
      if (reducedMotion === "reduce") assert.equal(await clockButton(whole, "play").isVisible(), false);
      else assert.equal(await clockButton(whole, "play").textContent(), "Play");
      await page.waitForTimeout(3000);
      assert.equal(await counter(whole).textContent(), `Frame ${WHOLE_FRAMES} of ${WHOLE_FRAMES}`, "autoplay did not start");
    });
  });
}

test("after the whole stream Play replays it from the first frame, and Step, Back and the scrubber show the first k events at frame k, the narration a status that changes every frame", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900 }, async (_page, { whole }) => {
    await runStream(whole);
    const frames = await frameCount(whole);
    assert.equal(frames, WHOLE_FRAMES);
    const play = clockButton(whole, "play");
    await play.click();
    assert.equal(await play.textContent(), "Pause");
    assert.equal(await counter(whole).textContent(), `Frame 1 of ${frames}`, "Play on the last frame starts over");
    assert.equal(await filled(whole), 0, "the first frame shows no event");
    const handle = await counter(whole).elementHandle();
    await whole.page().waitForFunction((c) => c?.textContent === "Frame 2 of 14", handle, { timeout: 30_000 });
    await play.click();
    assert.equal(await play.textContent(), "Play");
    // Each frame k shows the first k events; the end frame shows all 12.
    const table = await eventRows(whole);
    const said: string[] = [];
    for (let k = 0; k < frames; k++) {
      await seek(whole, k);
      assert.equal(await filled(whole), Math.min(k, 12), `frame ${k + 1}`);
      const drawn = await pictureRows(whole);
      assert.deepEqual(
        drawn
          .filter((r) => r.filled)
          .map((r) => r.name)
          .sort(),
        table
          .slice(0, k)
          .map(rowName)
          .sort(),
        `frame ${k + 1}: the rows filled are the first events to arrive`,
      );
      numbersAgree(drawn, table, `frame ${k + 1}`);
      said.push(((await says(whole).textContent()) ?? "").trim());
    }
    varied(said);
    assert.match(said[0], /^The page sent one request with all of /);
    assert.match(said[1], /^Event 1 arrived after [\d,]+ ms: the plan\./);
    assert.match(said[frames - 1], /^All 12 events arrived, the last one after /);
    await seek(whole, 4);
    await clockButton(whole, "step").click();
    assert.equal(await counter(whole).textContent(), `Frame 6 of ${frames}`);
    assert.equal(await filled(whole), 5);
    await clockButton(whole, "back").click();
    await clockButton(whole, "back").click();
    assert.equal(await counter(whole).textContent(), `Frame 4 of ${frames}`);
    assert.equal(await filled(whole), 3);
    assert.equal(await says(whole).count(), 1, "one narration, a status");
  });
});

test("the two-sentence sample sends 12 events too", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { whole }) => {
    await menu(whole, "Text").selectOption("company.txt");
    assert.equal(await status(whole).textContent(), "Changed. Press Run.");
    await runStream(whole);
    await wholeRun(whole, "company.txt");
    assert.match((await whole.locator(".turbo-answer p.tl-note").textContent()) ?? "", new RegExp(` with ${fileBytes("company.txt")} bytes of text\\.`));
  });
});

// ---------------------------------------------------------------------
// The page cancels the call.

test("the cancel block fills exactly 4 rows, leaves 8 that never arrived, says canceled, sends one call, and gives 4 again on a second run", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900 }, async (page, { cancel }) => {
    const sent = calls(page, METHOD);
    for (let round = 1; round <= 2; round++) {
      await runStream(cancel);
      assert.equal(sent.count(), round, "one call a run");
      const rows = await pictureRows(cancel);
      assert.equal(rows.length, 12);
      assert.equal(rows.filter((r) => r.filled).length, 4, `round ${round}: rows filled`);
      assert.equal(rows.filter((r) => !r.filled && r.never === "never arrived").length, 8, `round ${round}: rows that never arrived`);
      assert.equal(await status(cancel).textContent(), "The page cancelled the call after 4 events, as this block asks.");
      const end = await endSentence(cancel);
      assert.match(end, /^The page cancelled the call after event 4, [\d,]+ ms after sending it\. The call ended with the status canceled, and 8 of the 12 events never arrived\.$/);
      const table = await eventRows(cancel);
      inStageOrder(table, `round ${round}`);
      assert.deepEqual(
        table.map((r) => r.seq),
        [1, 2, 3, 4, null, null, null, null, null, null, null, null],
        "4 events, then the 8 that never arrived",
      );
      assert.ok(
        table.slice(4).every((r) => r.arrived === "never arrived"),
        "the 8 say they never arrived",
      );
      assert.equal(await run(cancel).isDisabled(), false, "Run is usable again");
    }
  });
});

for (const after of [2, 8]) {
  test(`a cancel after event ${after} fills ${after} rows`, { skip: !BUNDLES }, async () => {
    await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { cancel }) => {
      const sent = calls(page, METHOD);
      await menu(cancel, "Cancel").selectOption(String(after));
      await runStream(cancel);
      assert.equal(sent.count(), 1);
      assert.equal(await filled(cancel), after);
      assert.equal(await status(cancel).textContent(), `The page cancelled the call after ${after} events, as this block asks.`);
      assert.ok((await endSentence(cancel)).endsWith(`and ${12 - after} of the 12 events never arrived.`));
      inStageOrder(await eventRows(cancel), `cancelled after ${after}`);
    });
  });
}

test("an empty row reads that its event has not reported, once the call has ended", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { cancel }) => {
    await runStream(cancel);
    const rows = await pictureRows(cancel);
    await picture(cancel).focus();
    await page.keyboard.press("End");
    assert.equal(rows[rows.length - 1].filled, false);
    assert.equal(await reads(cancel).textContent(), "The receipt has not arrived: the call ended before it arrived.");
    const empty = rows.findIndex((r) => r.name !== "started" && !r.filled && r.name !== "complete" && r.name !== "receipt");
    await page.keyboard.press("Home");
    for (let i = 0; i < empty; i++) await page.keyboard.press("ArrowDown");
    assert.equal(await reads(cancel).textContent(), `${rows[empty].name} has not reported: the call ended before its event arrived.`);
  });
});

// ---------------------------------------------------------------------
// The deadline.

test("with a deadline of 1 ms the call ends before any event: no row fills, and the figure, not an error, says when the call ended", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900 }, async (_page, { deadline }) => {
    await menu(deadline, "Deadline").selectOption("1");
    await runStream(deadline);
    assert.equal(await filled(deadline), 0);
    assert.match((await status(deadline).textContent()) ?? "", /^The call ended (?:at its deadline of 1 ms|[\d,]+ ms after its deadline of 1 ms), before any event\.$/);
    const end = await endSentence(deadline);
    assert.match(end, /^The call ended at [\d,]+ ms, (?:at its deadline of 1 ms|[\d,]+ ms after its deadline of 1 ms), with no event read\. Its status is deadline_exceeded, and the message "/);
    assert.ok(end.endsWith("No event arrived, so the page never learned the plan."), end);
    assert.equal(await agrees(deadline, 1), 0);
  });
});

// The shorter book and plenty of time, and the block as the lesson gives it.
for (const [ms, sample] of [
  [1000, ALICE],
  [DEADLINE, SAMPLES[2]],
] as const) {
  test(`${sample} with a deadline of ${ms} ms: the rows filled are the first events to arrive, and the picture, the table, the status line and the end sentence agree`, { skip: !BUNDLES }, async () => {
    await onLesson(MODELS, { width: 1280, height: 900 }, async (_page, { deadline }) => {
      if (sample !== SAMPLES[2]) await menu(deadline, "Text").selectOption(sample);
      if (ms !== DEADLINE) await menu(deadline, "Deadline").selectOption(String(ms));
      await runStream(deadline);
      const n = await agrees(deadline, ms);
      assert.ok(n >= 0 && n <= 12);
    });
  });
}

// ---------------------------------------------------------------------
// The reader ends the call.

for (const [width, height] of [
  [1280, 800],
  [390, 844],
] as const) {
  test(`Stop stays on the screen while Pride and Prejudice runs, and ends the call: the rows filled stay, the others never arrived, the status says Stopped after, and Run is usable again (${width} by ${height})`, { skip: !BUNDLES }, async () => {
    await onLesson(MODELS, { width, height }, async (page, { whole }) => {
      await menu(whole, "Text").selectOption("pride_and_prejudice.txt");
      // Where the Stop button is while a whole call runs, read from its box on every frame the browser draws. A click
      // of the test's would scroll it into view, and the reader is to press it while the page brings the answer into view.
      const watch = whole.evaluate(
        (block) =>
          new Promise<{ top: number; bottom: number; left: number; right: number }[]>((done) => {
            const stop = block.querySelector("button.turbo-stop") as HTMLButtonElement;
            const seen: { top: number; bottom: number; left: number; right: number }[] = [];
            let began = false;
            const look = (): void => {
              const busy = block.hasAttribute("aria-busy");
              if (began && !busy) return done(seen);
              began = busy;
              if (busy && !stop.hidden) {
                const { top, bottom, left, right } = stop.getBoundingClientRect();
                seen.push({ top, bottom, left, right });
              }
              requestAnimationFrame(look);
            };
            requestAnimationFrame(look);
          }),
      );
      await run(whole).click();
      const seen = await watch;
      assert.ok(seen.length >= 4, `the Stop button was on the screen for ${seen.length} frames while the call ran`);
      for (const b of seen) assert.ok(b.top >= 0 && b.bottom <= height && b.left >= 0 && b.right <= width, `the Stop button runs from ${b.top} to ${b.bottom} px in a window ${height} px high (${seen.map((s) => Math.round(s.top)).join(", ")})`);
      // Another text and back clears the answer. Then Stop is pressed inside the page, as soon as the second event is
      // drawn: a click sent from here could come after the end of a fast call.
      await menu(whole, "Text").selectOption("company.txt");
      await menu(whole, "Text").selectOption("pride_and_prejudice.txt");
      assert.equal(await whole.locator(".turbo-answer").textContent(), "");
      await whole.evaluate((block) => {
        const events = new MutationObserver(() => {
          if (block.querySelectorAll("svg.tl-svg g.tl-row:not(.tl-empty) .tl-mark").length < 2) return;
          events.disconnect();
          (block.querySelector("button.turbo-stop") as HTMLButtonElement).click();
        });
        events.observe(block, { subtree: true, childList: true, attributes: true });
      });
      await scrolled(page);
      await run(whole).click();
      await ended(whole);
      const n = await filled(whole);
      assert.ok(n >= 2 && n < 12, `${n} rows filled`);
      const rows = await pictureRows(whole);
      assert.equal(rows.length, 12);
      assert.equal(rows.filter((r) => !r.filled && r.never === "never arrived").length, 12 - n);
      assert.equal(await status(whole).textContent(), `Stopped after ${n} events.`);
      assert.match(await endSentence(whole), new RegExp(`^You stopped the call after event ${n}, .*The call ended with the status canceled, and ${12 - n} of the 12 events never arrived\\.$`));
      inStageOrder(await eventRows(whole), "stopped");
      assert.equal(await run(whole).isDisabled(), false);
      assert.equal(await stopButton(whole).isVisible(), false);
    });
  });
}

test("changing the Text menu while a call runs ends it and clears the answer", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900 }, async (_page, { whole }) => {
    await menu(whole, "Text").selectOption("pride_and_prejudice.txt");
    await run(whole).click();
    await filling(whole, 1);
    await menu(whole, "Text").selectOption("company.txt");
    await ended(whole);
    assert.equal(await whole.locator(".turbo-answer").textContent(), "");
    assert.equal(await status(whole).textContent(), "Changed. Press Run.");
    assert.equal(await run(whole).isDisabled(), false);
  });
});

// ---------------------------------------------------------------------
// The keys and the pointer.

test("the picture is one Tab stop whose Down, Up, Home and End walk the rows, and the reading line is true of each row against the table", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { whole }) => {
    await runStream(whole);
    assert.equal(await tabStops(whole.locator(".tl-wrap")), 1);
    const rows = await pictureRows(whole);
    const table = await eventRows(whole);
    await picture(whole).focus();
    await page.keyboard.press("Home");
    const read: string[] = [];
    for (let r = 0; r < rows.length; r++) {
      if (r) await page.keyboard.press("ArrowDown");
      read.push((await reads(whole).textContent()) ?? "");
    }
    read.forEach((line, r) => {
      const at = readingOf(line);
      const row = table.find((t) => rowName(t) === rows[r].name);
      if (!row) throw new Error(`no event of ${rows[r].name} in the table`);
      assert.equal(at.seq, row.seq, `row ${r + 1} reads its own event: ${line}`);
      assert.equal(at.at, row.arrived, `row ${r + 1} reads the time the table shows: ${line}`);
      if (row.kind === "layers_ready") {
        assert.equal(row.step, rows[r].name);
        const [layer, count] = row.wrote.split(" ");
        assert.ok(at.rest.startsWith(`${row.step} has finished. It ran for ${row.ran} and wrote ${count} annotations to ${layer}.`), `row ${r + 1}: ${line} against ${row.wrote}, ${row.ran}`);
      } else if (row.kind === "started") assert.equal(at.rest, "the plan. It names 9 steps, and the server sends it before any of them runs.");
      else if (row.kind === "complete") assert.equal(at.rest, "the finished document, with all 9 layers.");
      else assert.equal(at.rest, "the receipt. Its status is COMPLETE: all 9 steps ran.");
    });
    await page.keyboard.press("ArrowDown");
    assert.equal(await reads(whole).textContent(), read[rows.length - 1], "Down stops on the last row");
    await page.keyboard.press("Home");
    assert.equal(await reads(whole).textContent(), read[0]);
    await page.keyboard.press("End");
    assert.equal(await reads(whole).textContent(), read[rows.length - 1]);
    await page.keyboard.press("ArrowUp");
    assert.equal(await reads(whole).textContent(), read[rows.length - 2]);
    await page.keyboard.press("Tab");
    assert.equal(await whole.locator(".tl-wrap").evaluate((w) => w.contains(document.activeElement)), false, "Tab leaves the picture");
  });
});

test("pointing at a row of the picture and at a row of the table reads what the keys read", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { whole }) => {
    await runStream(whole);
    const rows = await pictureRows(whole);
    await picture(whole).focus();
    await page.keyboard.press("Home");
    const keyed: string[] = [];
    for (let r = 0; r < rows.length; r++) {
      if (r) await page.keyboard.press("ArrowDown");
      keyed.push((await reads(whole).textContent()) ?? "");
    }
    await page.keyboard.press("Escape");
    for (let r = 0; r < rows.length; r++) {
      const lane = picture(whole).locator("g.tl-row").nth(r).locator("line.tl-lane");
      const box = await lane.evaluate((l) => {
        const b = l.getBoundingClientRect();
        return { x: b.left + b.width / 2, y: b.top + b.height / 2 };
      });
      await page.mouse.move(box.x, box.y);
      assert.equal(await reads(whole).textContent(), keyed[r], `pointing at row ${r + 1}`);
    }
    const trs = eventTable(whole).locator("tbody tr");
    const table = await eventRows(whole);
    for (let i = 0; i < table.length; i++) {
      await trs.nth(i).hover();
      const r = rows.findIndex((p) => p.name === rowName(table[i]));
      assert.equal(await reads(whole).textContent(), keyed[r], `pointing at the table's row ${i + 1}`);
    }
  });
});

// ---------------------------------------------------------------------
// The call.

test("Show the call lists the method, the profile, the model and the start of the text, and the request sent holds the whole sample", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { whole }) => {
    const fields = await shownCall(whole);
    assert.equal(await whole.locator(".turbo-call-body p code").first().textContent(), METHOD);
    assert.equal(fields.get("profile"), `"${PROFILE}"`);
    assert.equal(fields.get("model"), `"${MODEL}"`);
    assert.equal(fields.get("doc_id"), '"lesson"');
    const text = sampleText(ALICE);
    const start = text.slice(0, Math.min(20, text.indexOf("\n") < 0 ? 20 : text.indexOf("\n")));
    assert.ok((fields.get("text") ?? "").startsWith(`"${start}`), `the text field: ${fields.get("text")}`);
    const sent = calls(page, METHOD);
    await runStream(whole);
    assert.equal(sent.count(), 1);
    const request = fromBinary(AnalyzePipelineRequestSchema, message(sent.bodies[0], true));
    assert.equal(request.text, text, "the whole sample, as a browser reads it");
    const bytes = new TextEncoder().encode(request.text).length;
    // The lesson's terminal run prints what the page sends: the file less its byte order mark.
    const printed = /: (\d+) bytes, profile /.exec(LESSON.fences(TERMINAL, "text")[0])?.[1];
    assert.equal(String(bytes), printed, "the bytes the lesson's terminal run sent");
    assert.equal(fileBytes(ALICE), bytes + 3, "the file is 3 bytes longer: its byte order mark");
    assert.equal(request.profile, PROFILE);
    assert.equal(request.model, MODEL);
    assert.equal(request.docId, "lesson");
    assert.match((await whole.locator(".turbo-answer p.tl-note").textContent()) ?? "", new RegExp(` with ${bytes.toLocaleString("en-US")} bytes of text\\.`));
  });
});

test("the plan the rows follow is the profile's, as the server's Capabilities lists it", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { whole }, _errors, stack) => {
    const client = createClient(AnalysisService, createConnectTransport({ baseUrl: stack.url, useBinaryFormat: true }));
    const served = await client.capabilities({});
    const profile = served.profiles.find((p) => p.name === PROFILE);
    if (!profile) throw new Error(`the server has no profile ${PROFILE}`);
    assert.deepEqual(profile.steps, PLAN, "the lesson's table lists the steps in the plan's order");
    await runStream(whole);
    assert.deepEqual(
      (await pictureRows(whole)).slice(1, 10).map((r) => r.name),
      profile.steps,
    );
  });
});

// ---------------------------------------------------------------------
// The layout.

test("at 1280 by 800 the table fits its box with no sideways scroll", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 800, reducedMotion: "reduce" }, async (_page, { whole }) => {
    await runStream(whole);
    const [table, box] = await tableBox(whole).evaluate((b) => [b.querySelector("table")?.getBoundingClientRect().width ?? 0, b.clientWidth]);
    assert.ok(table <= box + 0.5, `the table is ${table} px wide in a box of ${box} px; its heads: ${(await heads(whole)).join(" | ")}`);
    const [scroll, client] = await tableBox(whole).evaluate((b) => [b.scrollWidth, b.clientWidth]);
    assert.ok(scroll <= client, `the box scrolls sideways: ${scroll} px in ${client} px`);
  });
});

for (const reducedMotion of ["no-preference", "reduce"] as const) {
  test(`after Run at 1280 by 800 the narration is directly above the picture and on the screen with its top, and the stage keeps its height from frame to frame (${reducedMotion === "reduce" ? "reduced motion" : "with motion"})`, { skip: !BUNDLES }, async () => {
    await onLesson(MODELS, { width: 1280, height: 800, reducedMotion }, async (page, { whole }) => {
      await runStream(whole);
      await scrolled(page);
      // The stage's order: the narration's box first, the picture next, nothing between them.
      const order = await stage(whole).evaluate((st) => [...st.children].map((c) => (c.querySelector(".tl-says:not(.tl-sizer)") ? "says" : c.classList.contains("tl-wrap") ? "picture" : c.classList.contains("turbo-clock") ? "clock" : c.querySelector(".tl-legend") ? "legend" : c.querySelector(".tl-reads") ? "reads" : c.className)));
      assert.deepEqual(order, ["says", "picture", "legend", "clock", "reads"]);
      await onScreen(page, says(whole), "the narration");
      const [said, drawn] = [await says(whole).boundingBox(), await picture(whole).boundingBox()];
      if (!said || !drawn) throw new Error("the narration or the picture has no box");
      assert.ok(said.y + said.height <= drawn.y + 0.5, "the narration ends above the picture");
      const high = await page.evaluate(() => innerHeight);
      assert.ok(drawn.y >= 0 && drawn.y < high, `the picture's top is at ${drawn.y} px in a window ${high} px high`);
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/learn-stream-1280.png` });
      // Frame to frame, nothing under the figure moves: the stage is as high at every frame.
      const heights = new Set<number>();
      const frames = await frameCount(whole);
      for (let k = 0; k < frames; k++) {
        await seek(whole, k);
        heights.add(Math.round(((await stage(whole).boundingBox())?.height ?? 0) * 10) / 10);
      }
      assert.equal(heights.size, 1, `the stage's heights over the frames: ${[...heights].join(", ")}`);
    });
  });
}

test("the legend never names step_failed in a run without one, and shows the empty row only while a row is empty", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { whole, cancel }) => {
    await runStream(whole);
    const table = await eventRows(whole);
    assert.ok(!table.some((r) => r.kind === "step_failed"), "no step failed");
    const frames = await frameCount(whole);
    for (let k = 0; k < frames; k++) {
      await seek(whole, k);
      const items = await legend(whole);
      assert.ok(!items.includes("step_failed"), `frame ${k + 1}'s legend: ${items.join(", ")}`);
      const empty = (await pictureRows(whole)).some((r) => !r.filled);
      assert.equal(items.includes("empty"), empty, `frame ${k + 1}'s legend: ${items.join(", ")}`);
    }
    await runStream(cancel);
    const items = await legend(cancel);
    assert.ok(!items.includes("step_failed"), items.join(", "));
    assert.ok(items.includes("empty"), `eight rows are empty: ${items.join(", ")}`);
  });
});

for (const colorScheme of ["light", "dark"] as const) {
  test(`at 390 px the page does not scroll sideways, every control stays in its block, every row's name is readable and the table scrolls in its own box (${colorScheme})`, { skip: !BUNDLES }, async () => {
    await onLesson(MODELS, { width: 390, height: 844, colorScheme, reducedMotion: "reduce" }, async (page, { whole, cancel }) => {
      for (const block of [whole, cancel]) {
        await runStream(block);
        const [w, window_] = await widths(page);
        assert.ok(w <= window_, `the page is ${w} px wide in a window of ${window_} px`);
        assert.deepEqual(await outsideBlocks(page), []);
        // Every row's name is inside the picture, and no two overlap.
        const names = await picture(block)
          .locator("text.tl-name")
          .evaluateAll((ts) => {
            const svg = ts[0]?.closest("svg")?.getBoundingClientRect();
            return ts.map((t) => {
              const b = t.getBoundingClientRect();
              return { text: t.textContent ?? "", left: b.left - (svg?.left ?? 0), right: (svg?.right ?? 0) - b.right, top: b.top, bottom: b.bottom, size: parseFloat(getComputedStyle(t).fontSize) };
            });
          });
        assert.equal(names.length, 12);
        for (const n of names) {
          assert.ok(n.left >= 0 && n.right >= 0, `${n.text} leaves the picture`);
          assert.ok(n.size >= 10, `${n.text} is drawn at ${n.size} px`);
        }
        for (let i = 1; i < names.length; i++) assert.ok(names[i].top >= names[i - 1].bottom - 0.5, `${names[i - 1].text} and ${names[i].text} overlap`);
        const box = tableBox(block);
        const overflow = await box.evaluate((b) => getComputedStyle(b).overflowX);
        assert.ok(["auto", "scroll"].includes(overflow), `the table's box has overflow-x ${overflow}`);
      }
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/learn-stream-390-${colorScheme}.png`, fullPage: true });
    });
  });
}

/** The boxes of the row names and of the labels' backgrounds in a block's picture, as drawn now; each pair that overlaps, named. */
function labelsOverNames(block: Locator): Promise<string[]> {
  return picture(block).evaluate((svg) => {
    const names = [...svg.querySelectorAll("text.tl-name")].map((t) => ({ text: t.textContent ?? "", b: t.getBoundingClientRect() }));
    const labels = [...svg.querySelectorAll("rect.tl-label-bg")].map((r) => ({ text: r.nextElementSibling?.textContent ?? "", b: r.getBoundingClientRect() }));
    const out: string[] = [];
    for (const l of labels)
      for (const n of names) {
        const x = Math.min(l.b.right, n.b.right) - Math.max(l.b.left, n.b.left);
        const y = Math.min(l.b.bottom, n.b.bottom) - Math.max(l.b.top, n.b.top);
        if (x > 0.5 && y > 0.5) out.push(`the label "${l.text}" covers ${x.toFixed(1)} by ${y.toFixed(1)} px of the name "${n.text}"`);
      }
    return out;
  });
}

test("at 390 by 844 no label of the cancel block's picture covers a row's name, on any frame of six runs", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 390, height: 844, reducedMotion: "reduce" }, async (_page, { cancel }) => {
    const wrong: string[] = [];
    let labels = 0;
    for (let i = 0; i < 6; i++) {
      await runStream(cancel);
      const frames = await frameCount(cancel);
      for (let f = 0; f < frames; f++) {
        await seek(cancel, f);
        labels += await picture(cancel).locator("rect.tl-label-bg").count();
        for (const w of await labelsOverNames(cancel)) wrong.push(`run ${i + 1}, frame ${f + 1}: ${w}`);
      }
    }
    assert.ok(labels > 0, "the picture draws labels");
    assert.deepEqual(wrong, []);
  });
});

test("the events table is one Tab stop whose arrow keys, Home and End walk its rows, lighting the row and its row of the picture, reading it as pointing does, without throwing the page, and Escape gives back the idle line", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { whole }) => {
    await runStream(whole);
    const box = tableBox(whole);
    assert.equal(await box.getAttribute("aria-label"), "Every event of the call");
    await oneTableStop(page, box, "events");
    const trs = eventTable(whole).locator("tbody tr[data-key]");
    await walkTable(page, box, trs, reads(whole), "events");
    await pictureLeft(page, whole.locator("svg.tl-svg"), box, trs, reads(whole), "events");
    const idle = "Point at a row, or choose the picture and use the arrow keys, to read it.";
    assert.equal(await reads(whole).textContent(), idle, "Escape gives back the idle line");
    // The picture's lit row follows the walk: the row of the event walked to.
    const rows = await pictureRows(whole);
    const table = await eventRows(whole);
    const litInPicture = (): Promise<number> =>
      picture(whole).evaluate((svg) => {
        const lit = svg.querySelector("rect.tl-lit");
        if (!lit) return -1;
        const b = lit.getBoundingClientRect();
        const mid = b.top + b.height / 2;
        const lanes = [...svg.querySelectorAll("g.tl-row")].map((g) => {
          const l = (g.querySelector("line.tl-lane") ?? g).getBoundingClientRect();
          return Math.abs(l.top + l.height / 2 - mid);
        });
        return lanes.indexOf(Math.min(...lanes));
      });
    const rowOf = (i: number): number => rows.findIndex((p) => p.name === rowName(table[i]));
    await box.scrollIntoViewIfNeeded();
    await box.focus();
    await scrolled(page);
    const rowHigh = await trs.first().evaluate((r) => r.getBoundingClientRect().height);
    const before = await page.evaluate(() => scrollY);
    await page.keyboard.press("ArrowDown");
    assert.equal(await litInPicture(), rowOf(0), "ArrowDown lights the first event's row of the picture");
    await page.keyboard.press("End");
    await scrolled(page);
    const after = await page.evaluate(() => scrollY);
    assert.ok(Math.abs(after - before) <= rowHigh, `End moved the page from ${before} to ${after} px, more than a row's ${rowHigh} px`);
    assert.equal(await litInPicture(), rowOf(table.length - 1), "End lights the last event's row of the picture");
    await page.keyboard.press("ArrowUp");
    assert.equal(await litInPicture(), rowOf(table.length - 2), "ArrowUp lights the row before");
    await page.keyboard.press("Home");
    assert.equal(await litInPicture(), rowOf(0), "Home lights the first event's row again");
    await page.keyboard.press("Escape");
    assert.equal(await litInPicture(), -1, "Escape lets go of the picture's row");
    assert.equal(await reads(whole).textContent(), idle);
  });
});

test("with the pointer left where Run was clicked, ArrowDown on the events table reads the first event, and a real move onto a row reads that row", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { whole }) => {
    await notePresses(page);
    await runStream(whole);
    await restingPointer(page, tableBox(whole), eventTable(whole).locator("tbody tr[data-key]"), reads(whole), "events");
  });
});

// ---------------------------------------------------------------------
// Runs that overlap.

test("Run pressed twice at once sends one call and draws one figure", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { whole }) => {
    const sent = calls(page, METHOD);
    // Two clicks in one task, as a quick double press lands, before the first has disabled the button.
    await run(whole).evaluate((b) => {
      (b as HTMLButtonElement).click();
      (b as HTMLButtonElement).click();
    });
    await ended(whole);
    await whole.locator(".turbo-answer .turbo-clock:not(.tl-waiting) input[type=range]").waitFor();
    assert.equal(sent.count(), 1, "one call");
    assert.equal(await whole.locator(".turbo-answer svg.tl-svg").count(), 1, "one picture");
    assert.equal(await whole.locator(".turbo-answer table.tl-table").count(), 1, "one table");
    await wholeRun(whole, "after a double press");
  });
});

test("all three blocks run at once each tell their own truth, and the first block completes with 12 events again afterwards", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { whole, cancel, deadline }) => {
    const sent = calls(page, METHOD);
    await page.evaluate(() => {
      for (const b of document.querySelectorAll<HTMLButtonElement>("figure.turbo-block button.turbo-run")) b.click();
    });
    for (const block of [whole, cancel, deadline]) {
      await ended(block);
      await block.locator(".turbo-answer .turbo-clock:not(.tl-waiting) input[type=range]").waitFor();
    }
    assert.equal(sent.count(), 3, "one call for each block");
    await wholeRun(whole, "the first block, beside the other two");
    assert.equal(await filled(cancel), 4);
    assert.equal(await status(cancel).textContent(), "The page cancelled the call after 4 events, as this block asks.");
    inStageOrder(await eventRows(cancel), "the cancelled call, beside the other two");
    await agrees(deadline, DEADLINE);
    await runStream(whole);
    assert.equal(sent.count(), 4);
    await wholeRun(whole, "the first block run again");
  });
});
