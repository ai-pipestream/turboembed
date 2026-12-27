// How the two figures of the lesson "Quantization" behave, on the real
// model the lesson names: this file's stack serves potion-base-8M from
// the folder TURBO_E2E_LESSON_BUNDLES names (the runner's tiny models
// are not the lesson's, so its blocks are off there, see
// learn-quantization.test.ts). The settings, the frames, the clock, the
// tabs, the candidates, the queries, the pointer, the keys and a finger,
// the calls the page sends, what it refuses, a text of two sentences
// and a phone's width. The lesson's numbers are held in
// learn-quantization-numbers.test.ts. Without the folder these tests
// are skipped.

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Locator, Page } from "playwright";
import {
  boxes,
  calls,
  clockButton,
  counter,
  firstScreen,
  frameCount,
  htmlTable,
  lineBoxes,
  litRows,
  narration,
  narrations,
  oneTableStop,
  outsideBlocks,
  press,
  run,
  scrolled,
  seek,
  shownCall,
  status,
  tabStops,
  ticked,
  walkTable,
  widths,
} from "./lesson-page.js";
import { ALICE, ANALYZE, candidates, cat, chips, INFER, leftOut, menu, noteOf, onLesson, places, PRIDE, QUERIES, reading, results, ruler, SAMPLES, tabs, TEXT } from "./quant-page.js";

// A folder of the real bundles the lessons name, each under its model's name.
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";
const DEVICE = process.env.TURBO_E2E_DEVICE ?? "0";
const SHOTS = process.env.TURBO_E2E_SHOTS ?? "";
const MODELS = [`bundle=${BUNDLES}/potion-base-8M,device=${DEVICE},sessions=2`];

const DESK = { width: 1280, height: 900, reducedMotion: "reduce" } as const;
const PHONE = { width: 390, height: 844, reducedMotion: "reduce", touch: true } as const;

/** The frames of the search, and the tab each of them marks: the candidates and their rescoring are one search. */
const SEARCHES = ["float32", "int8", "binary", "rescored"];
const TAB_OF = [0, 1, 2, 3, 3];
/** The frames of the second figure, with how many of the four numbers under the ruler each has. */
const NUMBERS_IN = [1, 1, 2, 3, 3, 3, 4];

const number = (text: string): number => Number(text.replace(/[^\d.-]/g, ""));
const falls = (list: readonly number[]): boolean => list.every((v, i) => i === 0 || v <= list[i - 1]);
const rises = (list: readonly number[]): boolean => list.every((v, i) => i === 0 || v >= list[i - 1]);
const said = async (block: Locator): Promise<string> => (await narration(block).textContent()) ?? "";
const read = async (block: Locator): Promise<string> => (await reading(block).textContent()) ?? "";
/** The place, in the row or the grid, of each part of `all` that is lit. */
const lit = (all: Locator): Promise<number[]> => all.evaluateAll((parts) => parts.flatMap((p, i) => (p.classList.contains("lit") ? [i] : [])));

test("the boxes and the menus start with the lesson's settings, and the first Run button is on the first screen at 1280 by 800", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 800 }, async (page, { recall, quantize }) => {
    assert.equal(await boxes(recall).inputValue(), QUERIES.join("\n"));
    assert.equal(await lineBoxes(quantize).inputValue(), TEXT);
    for (const block of [recall, quantize]) {
      assert.equal(await menu(block, "Text").inputValue(), ALICE);
      assert.deepEqual((await menu(block, "Text").locator("option").evaluateAll((all) => all.map((o) => (o as HTMLOptionElement).value))).sort(), [...SAMPLES].sort());
      assert.equal(await menu(block, "Calibrate int8 on").inputValue(), "100");
      assert.deepEqual(await menu(block, "Calibrate int8 on").locator("option").allTextContents(), ["2 sentences", "10 sentences", "100 sentences", "1,000 sentences"]);
    }
    const at = await firstScreen(page, recall);
    assert.equal(at.scrollY, 0);
    assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, `the first Run button runs from ${at.top} to ${at.bottom} px, with ${at.room} px for the devices' line, in a window ${at.high} px high`);
  });
});

test("each frame of the search marks its tab, colours the squares of the bytes it reads, and has its ten sentences in the list and among the places", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (_page, { recall }) => {
    await run(recall);
    assert.equal(await counter(recall).textContent(), "Frame 5 of 5", "reduced motion opens on the last frame");
    assert.equal(await clockButton(recall, "play").isVisible(), false);
    const each = number((await recall.locator(".rc-unit-key").textContent()) ?? "");
    const board = await tabs(recall);
    assert.deepEqual(board.map((t) => t[0]), SEARCHES);
    const squares = board.map((t) => Math.ceil(number(t[1]) / each));
    const finds = board.map((t) => Number(/^finds (\d+) of 10$/.exec(t[2])?.[1]));
    assert.equal(finds[0], 10);
    for (const [f, tab] of TAB_OF.entries()) {
      await seek(recall, f);
      const what = `frame ${f + 1}`;
      assert.deepEqual((await tabs(recall)).map((t) => t[3]), SEARCHES.map((_, k) => k === tab), `${what} marks one tab`);

      // The cat: the binary index stays in colour while its candidates are rescored.
      const drawn = await cat(recall);
      assert.equal(drawn.all, squares[0]);
      assert.equal(await recall.locator(".rc-cat").getAttribute("aria-label"), `The size of the index: a cat of ${squares[0].toLocaleString("en")} squares, ${drawn.on.toLocaleString("en")} of them in colour`);
      assert.equal(drawn.on, [squares[0], squares[1], squares[2], squares[2], squares[2] + squares[3]][f], `the squares in colour in ${what}`);
      if (f === 2 || f === 3) assert.equal(drawn.grin, drawn.on, `${what} has the grin alone`);
      if (f === 4) assert.equal(drawn.eye + drawn.pupil + drawn.grin, drawn.on, `${what} has the eyes and the grin`);

      // The list: a filled mark is one of the ten to find, and an outlined one is a sentence after them.
      const list = await results(recall);
      const scores = list.map((r) => Number(r[3]));
      assert.equal(list.length, 10);
      for (const [place, wanted, sentence] of list) assert.equal(wanted, place <= 10, `the mark of "${sentence}", place ${place}, in ${what}`);
      assert.equal(list.filter((r) => r[1]).length, f === 3 ? 10 : finds[tab], `the ten of ${what} that are to find`);
      assert.equal(await recall.locator(".rc-list th.rc-score").textContent(), ["cosine", "cosine by int8", "bits that differ", "place by binary", "cosine"][f]);
      assert.ok(f === 2 || f === 3 ? rises(scores) : falls(scores), `the scores of ${what} are in order: ${scores.join(" ")}`);

      // The places: what the search answers with is the first row, and the candidates are four rows.
      const grid = await places(recall);
      assert.deepEqual([grid.cells, grid.shaded, grid.at.length], [100, f < 3 ? 10 : 40, 10], what);
      assert.equal(grid.at.filter((p) => p >= 1 && p <= 10).length, f === 3 ? finds[2] : finds[tab], `the ten in the first row of ${what}`);
      if (f === 3) assert.deepEqual(scores, [...grid.at].sort((a, b) => a - b), "the list says where the places are");
      // A sentence to find that is not among the candidates is set back in the list.
      assert.deepEqual(await leftOut(recall), f === 3 ? scores.flatMap((place, i) => (place > 40 ? [i] : [])) : [], what);
      if (f === 0 || f === 4) assert.deepEqual(grid.at, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], what);

      const line = await said(recall);
      assert.match(line, [/^The float32 vectors of /, /^As int8, each number takes one byte instead of four\. /, /^As binary, each number takes one bit\. /, /^The search now takes 40 candidates instead of 10\. /, /^Rescoring compares the 40 candidates again /][f]);
      assert.ok(f === 0 || line.includes(finds[f === 3 ? 3 : tab] === 10 ? "10" : `${finds[tab]} of the 10`), line);
    }
  });
});

test("the search plays by itself, and Pause, Step, Back and the scrubber move it a frame at a time", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "no-preference" }, async (page, { recall }) => {
    await run(recall);
    assert.equal(await frameCount(recall), 5);
    const play = clockButton(recall, "play");
    assert.equal(await play.textContent(), "Pause");
    assert.equal(await ticked(recall, "Frame 1 of 5", 20_000), "Frame 2 of 5");
    await play.click();
    assert.equal(await play.textContent(), "Play");
    // The squares go one after another, and end where the frame has them.
    const coloured = async (n: number): Promise<void> => {
      for (let i = 0; i < 60 && (await cat(recall)).on !== n; i++) await page.waitForTimeout(50);
      assert.equal((await cat(recall)).on, n);
    };
    const each = number((await recall.locator(".rc-unit-key").textContent()) ?? "");
    const squares = (await tabs(recall)).map((t) => Math.ceil(number(t[1]) / each));
    await coloured(squares[1]);
    await clockButton(recall, "step").click();
    assert.equal(await counter(recall).textContent(), "Frame 3 of 5");
    await coloured(squares[2]);
    await clockButton(recall, "back").click();
    await clockButton(recall, "back").click();
    assert.equal(await counter(recall).textContent(), "Frame 1 of 5");
    await coloured(squares[0]);
    const lines = await narrations(recall);
    assert.equal(new Set(lines).size, 5, "no two frames say the same");
    assert.equal(await clockButton(recall, "step").isDisabled(), true);
  });
});

test("a tab shows its search: by a click, and by the arrow keys from the one stop the four of them are", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (page, { recall }) => {
    await run(recall);
    const [row, all] = [recall.locator(".rc-tabs"), recall.locator(".rc-tab")];
    const frame = async (): Promise<string> => (await counter(recall).textContent()) ?? "";
    for (const [k, want] of [[2, 3], [0, 1], [3, 5], [1, 2]] as [number, number][]) {
      await all.nth(k).click();
      assert.equal(await frame(), `Frame ${want} of 5`, `a click on ${SEARCHES[k]}`);
      assert.equal((await tabs(recall))[k][3], true);
    }
    assert.equal(await tabStops(row), 1);
    for (const [key, k, want] of [["ArrowRight", 2, 3], ["End", 3, 5], ["ArrowLeft", 2, 3], ["Home", 0, 1], ["ArrowLeft", 0, 1]] as [string, number, number][]) {
      await page.keyboard.press(key);
      assert.equal(await frame(), `Frame ${want} of 5`, `${key} goes to ${SEARCHES[k]}`);
      assert.equal(await all.nth(k).evaluate((t) => t === document.activeElement), true, `${key} takes the focus along`);
    }
    // What a screen reader hears of the panel is the tab that shows it.
    const panel = recall.locator(".rc-panel");
    assert.equal(await panel.getAttribute("role"), "tabpanel");
    assert.equal(await panel.getAttribute("aria-labelledby"), await all.nth(0).getAttribute("id"));
    assert.equal(await all.nth(0).getAttribute("aria-controls"), await panel.getAttribute("id"));
  });
});

test("the Candidates slider goes from 10 to 100, shows the candidates among the places and counts again, with no call to the server", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (page, { recall }) => {
    await run(recall);
    const asked = [calls(page, INFER), calls(page, ANALYZE)];
    const slider = recall.locator(".rc-dial input");
    assert.deepEqual([await slider.getAttribute("min"), await slider.getAttribute("max"), await slider.getAttribute("step")], ["10", "100", "10"]);
    const captionOf = async (): Promise<string> => (await recall.locator(".vt-caption").first().textContent()) ?? "";
    const vector = number((await tabs(recall))[3][1]) / 40;
    let before = 0;
    for (const n of [10, 40, 70, 100]) {
      await seek(recall, 1);
      await candidates(recall, n);
      assert.equal(await counter(recall).textContent(), "Frame 4 of 5", "the slider shows what it changes");
      assert.equal(await recall.locator(".rc-dial output").textContent(), String(n));
      assert.equal((await places(recall)).shaded, n);
      assert.equal(await captionOf(), `Recall@10 for the 5 queries, with ${n} candidates.`);
      const [name, bytes, finds] = (await tabs(recall))[3];
      assert.deepEqual([name, number(bytes)], ["rescored", n * vector]);
      const line = await said(recall);
      assert.match(line, n === 10 ? /^The search takes only the 10 candidates it answers with\. / : new RegExp(`^The search now takes ${n} candidates instead of 10\\. `));
      // As many candidates as results: rescoring puts the same ten in another order.
      const [first, average] = await htmlTable(recall.locator(".rc-table").first()).then((rows) => [rows[0], rows[rows.length - 1]]);
      if (n === 10) assert.equal(first[3], first[2]);
      assert.equal(first[3], (Number(/finds (\d+)/.exec(finds)?.[1]) / 10).toFixed(2));
      assert.ok(Number(average[3]) >= before, "more candidates never find less");
      before = Number(average[3]);
      await seek(recall, 4);
      assert.match(await said(recall), new RegExp(`^Rescoring compares the ${n} candidates again by their float32 vectors, `));
    }
    assert.deepEqual(asked.map((c) => c.count()), [0, 0]);
  });
});

test("another query has its own list, places and tables, in the same frame and with no call to the server", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (page, { recall }) => {
    await run(recall);
    const asked = calls(page, INFER);
    const query = menu(recall, "Query");
    assert.deepEqual(await query.locator("option").allTextContents(), QUERIES);
    await seek(recall, 2);
    const seen = new Set<string>();
    for (const [k, text] of QUERIES.entries()) {
      await query.selectOption(String(k));
      assert.equal(await counter(recall).textContent(), "Frame 3 of 5", "the frame stays");
      const list = await results(recall);
      seen.add(list.map((r) => r[2]).join("\n"));
      // The three places that say how many are found agree, and so does the table of recalls.
      const found = list.filter((r) => r[1]).length;
      assert.equal((await tabs(recall))[2][2], `finds ${found} of 10`);
      assert.equal((await places(recall)).at.filter((p) => p >= 1 && p <= 10).length, found);
      assert.match(await said(recall), new RegExp(` finds ${found} of the 10\\.$`));
      const table = recall.locator(".rc-table").first();
      assert.deepEqual((await htmlTable(table))[k].slice(0, 3).filter((_, c) => c !== 1), [text, (found / 10).toFixed(2)]);
      assert.deepEqual(await table.locator("tbody tr").evaluateAll((rows) => rows.flatMap((r, i) => (r.classList.contains("rc-now") ? [i] : []))), [k], "its row is marked in the table of recalls");
      assert.equal(await recall.locator(".vt-caption").nth(1).textContent(), `The 10 sentences nearest to “${text}”, and their places by the smaller vectors.`);
      // The second table has the places of the picture.
      const nearest = await htmlTable(recall.locator(".rc-nearest"));
      assert.deepEqual(nearest.map((r) => r[0]), ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]);
      const shown = nearest.map((r) => (Number(r[5]) > 100 ? 0 : Number(r[5])));
      assert.deepEqual((await places(recall)).at, shown);
      const far = shown.filter((p) => p === 0).length;
      assert.equal(await recall.locator(".rc-further").textContent(), far ? `${far} more after place 100` : "");
    }
    assert.equal(seen.size, QUERIES.length, "every query has another list");
    assert.equal(asked.count(), 0);
  });
});

test("a sentence reads the same in the list, among the places and in the table, under the pointer and by the keys", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (page, { recall }) => {
    await run(recall);
    await seek(recall, 2);
    await page.mouse.move(1, 1);
    const idle = "Point at a sentence, or walk the list with the arrow keys, to see its place in each search.";
    assert.equal(await read(recall), idle);
    const [rows, marks, table] = [recall.locator(".rc-list tbody tr"), recall.locator(".rc-chip"), recall.locator(".rc-nearest tbody tr")];
    const [list, nearest] = [await results(recall), await htmlTable(recall.locator(".rc-nearest"))];

    // A sentence to find, in the list: its mark and its row of the table are lit with it.
    const at = list.findIndex((r) => r[1]);
    const place = list[at][0];
    await rows.nth(at).scrollIntoViewIfNeeded();
    await rows.nth(at).hover();
    const [, sentence, cosine, int8, differ, binary] = nearest[place - 1];
    const line = await read(recall);
    assert.ok(line.startsWith(sentence.slice(0, 40)), line);
    assert.match(line, new RegExp(` Its cosine is ${cosine.replace(".", "\\.")}, place ${place} by float32\\. By int8 it is -?\\d\\.\\d{3}, place ${int8}\\. ${differ} of \\d+ bits differ, place ${binary} by binary\\.$`));
    assert.deepEqual([await lit(rows), await lit(marks), await lit(table)], [[at], [place - 1], [place - 1]]);

    // The same one from its mark among the places, and from the table.
    await page.mouse.move(1, 1);
    assert.equal(await read(recall), idle, "the reading goes when the pointer leaves");
    await marks.nth(place - 1).hover();
    assert.equal(await read(recall), line);
    assert.deepEqual([await lit(rows), await lit(marks), await lit(table)], [[at], [place - 1], [place - 1]]);
    await table.nth(place - 1).scrollIntoViewIfNeeded();
    await table.nth(place - 1).hover();
    assert.equal(await read(recall), line);

    // A sentence that is not one of the ten has no mark among the places, and is read too.
    const other = list.findIndex((r) => !r[1]);
    await rows.nth(other).scrollIntoViewIfNeeded();
    await rows.nth(other).hover();
    assert.match(await read(recall), new RegExp(`, place ${list[other][0]} by float32\\. `));
    assert.deepEqual([await lit(rows), await lit(marks), await lit(table)], [[other], [], []]);
    await page.mouse.move(1, 1);

    // The list and the two tables are one stop of the Tab key each, walked by the arrow keys.
    for (const [box, name] of [[recall.locator(".rc-list"), "results"], [recall.locator(".turbo-scroll").nth(0), "recall"], [recall.locator(".turbo-scroll").nth(1), "nearest"]] as [Locator, string][]) await oneTableStop(page, box, name);
    await walkTable(page, recall.locator(".rc-list"), rows, reading(recall), "results");
    await walkTable(page, recall.locator(".turbo-scroll").nth(1), table, reading(recall), "nearest");
    // The table of recalls has nothing for the line to read, and a row walked to is lit all the same.
    const recalls = recall.locator(".rc-recalls tbody tr");
    await recall.locator(".turbo-scroll").nth(0).focus();
    for (const [key, row] of [["ArrowDown", 0], ["End", QUERIES.length - 1], ["ArrowUp", QUERIES.length - 2]] as [string, number][]) {
      await page.keyboard.press(key);
      assert.deepEqual(await litRows(recalls), [row], `${key} on the recall table`);
    }
    await page.keyboard.press("Escape");
    assert.deepEqual(await litRows(recalls), []);

    // Another query lets go of the sentence that was read.
    await recall.locator(".rc-list").focus();
    await page.keyboard.press("ArrowDown");
    assert.notEqual(await read(recall), idle);
    await menu(recall, "Query").selectOption("1");
    assert.equal(await read(recall), idle);
    assert.deepEqual([await lit(rows), await lit(marks)], [[], []]);
  });
});

test("on a phone a tapped sentence stays read when the finger lifts, and the list has two lines for it", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, PHONE, async (page, { recall }) => {
    await press(recall);
    await recall.locator(".turbo-clock").waitFor();
    await scrolled(page);
    const rows = recall.locator(".rc-list tbody tr");
    const list = await results(recall);
    for (const i of [0, 3]) {
      await rows.nth(i).scrollIntoViewIfNeeded();
      await rows.nth(i).tap();
      await page.waitForTimeout(250);
      assert.ok((await read(recall)).startsWith(list[i][2].slice(0, 30)), `row ${i + 1} is read after the tap`);
      assert.deepEqual(await litRows(rows), [i]);
    }
    // Every row has the room of two lines, and a sentence never hangs out of its cell.
    const boxesOf = await rows.evaluateAll((all) =>
      all.map((r) => {
        const cell = r.children[1];
        return [r.getBoundingClientRect().height, cell.scrollWidth - cell.clientWidth, cell.children[0].getBoundingClientRect().height];
      }),
    );
    assert.equal(new Set(boxesOf.map((b) => Math.round(b[0]))).size, 1, "the rows are equally high");
    for (const [high, over, text] of boxesOf) assert.ok(over <= 1 && text <= high + 0.5, `a row of ${high} px has ${text} px of text, ${over} px too wide`);
    // The names, the bytes and the finds stay inside their tabs.
    const over = await recall.locator(".rc-tab").evaluateAll((all) => all.map((t) => t.scrollWidth - t.clientWidth));
    assert.deepEqual(over.filter((o) => o > 0), []);
  });
});

test("a place over a thousand has its whole mark in its column, on a phone too", { skip: !BUNDLES }, async () => {
  for (const o of [PHONE, DESK]) {
    await onLesson(MODELS, o, async (_page, { recall }) => {
      // The novel has no spaceship, so what binary finds for one is far from what float32 finds.
      await menu(recall, "Text").selectOption(PRIDE);
      await boxes(recall).fill("spaceship");
      await run(recall);
      await seek(recall, 2);
      const marks = await recall.locator(".rc-list tbody .rc-mark").evaluateAll((all) =>
        all.map((m) => {
          const cell = m.closest("td");
          return { place: m.textContent ?? "", over: m.getBoundingClientRect().right - (cell?.getBoundingClientRect().right ?? 0) };
        }),
      );
      assert.ok(marks.some((m) => m.place.length === 5), marks.map((m) => m.place).join(" "));
      for (const m of marks) assert.ok(m.over <= 0, `the place ${m.place} hangs ${m.over} px out of its column at ${o.width} px`);
    });
  }
});

test("a run asks for the sentences, for vectors to calibrate on, and then for three forms at once; the next one only for those", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (page, { recall, quantize }) => {
    const [analyze, infer] = [calls(page, ANALYZE), calls(page, INFER)];
    await run(recall);
    // 1,393 sentences and 5 queries are two calls of at most 1,000 texts, after one for the calibration.
    assert.deepEqual([analyze.count(), infer.count()], [1, 3]);
    await run(recall);
    assert.deepEqual([analyze.count(), infer.count()], [1, 5], "the sentences and the ranges are kept");
    // The second block starts from the same sentences and ranges.
    await run(quantize);
    assert.deepEqual([analyze.count(), infer.count()], [1, 6]);
    await menu(quantize, "Calibrate int8 on").selectOption("10");
    await run(quantize);
    assert.deepEqual([analyze.count(), infer.count()], [1, 8], "other sentences to calibrate on are asked for once");

    for (const block of [recall, quantize]) {
      const call = await shownCall(block);
      const outputs = [...call].filter(([k]) => k.startsWith("outputs")).map(([, v]) => v).join(" ");
      for (const name of ["vectors", "vectors_int8", "vectors_ubinary"]) assert.ok(outputs.includes(name), `the shown call asks for ${name}: ${outputs}`);
      const inputs = [...call].filter(([k]) => k.startsWith("inputs")).map(([, v]) => v).join(" ");
      assert.ok(inputs.includes("texts") && inputs.includes("int8_ranges"), `the shown call sends the texts and the ranges: ${inputs}`);
    }
  });
});

test("an emptied box and too many queries are refused before anything is sent", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (page, { recall, quantize }) => {
    const asked = [calls(page, INFER), calls(page, ANALYZE)];
    await boxes(recall).fill("  \n ");
    assert.equal(await status(recall).textContent(), "Write at least one line to run.");
    assert.equal(await recall.locator("button.turbo-run").isDisabled(), true, "Run is off while there is no query");
    await boxes(recall).fill(Array.from({ length: 21 }, (_, i) => `query ${i + 1}`).join("\n"));
    await press(recall);
    assert.equal(await status(recall).textContent(), "This block could not make its call, and nothing was sent: there are 21 queries, and a run takes at most 20");
    await lineBoxes(quantize).fill("   ");
    assert.equal(await status(quantize).textContent(), "Write at least one line to run.");
    assert.equal(await quantize.locator("button.turbo-run").isDisabled(), true, "Run is off while there is no text");
    assert.deepEqual(asked.map((c) => c.count()), [0, 0]);
    // One query of the reader's own: the menu and the caption follow, and there is nothing to average.
    await boxes(recall).fill("tea with a mad hatter");
    await run(recall);
    assert.deepEqual(await menu(recall, "Query").locator("option").allTextContents(), ["tea with a mad hatter"]);
    assert.equal(await recall.locator(".vt-caption").first().textContent(), "Recall@10 for the query, with 40 candidates.");
    assert.deepEqual((await htmlTable(recall.locator(".rc-table").first())).map((row) => row[0]), ["tea with a mad hatter"]);
    assert.match(await noteOf(recall), / and 1 query, as vectors of /);
  });
});

test("a text of two sentences is searched and drawn as well: the cat is whole again after rescoring, and there is no slider to move", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (_page, { recall, quantize }) => {
    for (const block of [recall, quantize]) {
      await menu(block, "Text").selectOption("company.txt");
      await run(block);
    }
    assert.match(await noteOf(recall), /^Company relationships and 5 queries, .* The int8 ranges come from all the sentences\. The whole text fits in the result list\. Recall does not measure the order\.$/);
    assert.equal(await recall.locator(".rc-dial").isVisible(), false);
    const list = await results(recall);
    assert.deepEqual(list.map((r) => r[0]), [1, 2]);
    const squares = await cat(recall);
    assert.equal(squares.on, squares.all, "both float32 vectors and the bits are more than the index");
    const lines = await narrations(recall);
    assert.equal(lines[3], "The search takes only the 2 candidates it answers with. Both are among them.");
    assert.equal(lines[4], "Rescoring compares the 2 candidates again by their float32 vectors, and finds the same 2 sentences.");
    // Ranges from two sentences are too narrow for most values: each of those has a mark, in the strip and in the table.
    const outside = Number(/^(\d+) of the \d+ values are outside their range\. /.exec((await narrations(quantize))[5])?.[1]);
    assert.ok(outside > 100, `${outside} values are outside`);
    assert.equal(await quantize.locator(".qz-out").count(), outside);
    assert.equal(await quantize.locator(".qz-table .qz-past").count(), outside);
    assert.equal(await quantize.locator(".qz-table td", { hasText: /[▲▼]$/ }).count(), outside);
  });
});

test("the second figure fills its four numbers one after another, and each frame says the numbers it shows", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (_page, { quantize }) => {
    await run(quantize);
    assert.equal(await counter(quantize).textContent(), "Frame 7 of 7", "reduced motion opens on the last frame");
    const rows = await htmlTable(quantize.locator(".qz-table"));
    const lines = await narrations(quantize);
    assert.equal(lines.length, 7);
    for (const [f, want] of NUMBERS_IN.entries()) {
      await seek(quantize, f);
      const now = await chips(quantize);
      assert.deepEqual(now.map((c) => c[0]), ["float32 4 bytes", "int8 1 byte", "read back", "binary 1 bit"]);
      assert.deepEqual(now.map((c) => c[1] !== ""), [0, 1, 2, 3].map((k) => k < want), `the numbers of frame ${f + 1}`);
      const shown = await ruler(quantize);
      assert.equal(shown.title, `Dimension ${shown.now}`);
      // The frame's dimension is a row of the table: the same value, code, value read back and bit.
      const [name, value, low, high, code, back, off, bit] = rows[shown.now - 1];
      assert.equal(name, String(shown.now));
      const [bare, all] = [value.replace(/ [▲▼]$/, ""), [value.replace(/ [▲▼]$/, ""), code, back, bit]];
      assert.deepEqual(now.map((c) => c[1]).slice(0, want), all.slice(0, want));
      if (f === 5) assert.ok(lines[f].includes(`The worst is dimension ${name}: ${bare} is `) && lines[f].endsWith(`, and reads back as ${back}.`), lines[f]);
      if (f === 1) assert.ok(lines[f].includes(`its lowest value is ${low} and its highest is ${high}.`), lines[f]);
      if (f === 3) assert.ok(lines[f].includes(`${back}. The error is ${off}.`), lines[f]);
    }
    // The table's caption, the narration and the marks count the same values outside.
    const outside = Number(/^(\d+) of the /.exec(lines[5])?.[1]);
    assert.equal(rows.filter((r) => /[▲▼]$/.test(r[1])).length, outside);
    assert.equal(await quantize.locator(".vt-caption").textContent(), `Every dimension of the vector. The ${outside} values marked ▲ or ▼ are outside their range.`);
    for (const [, value, low, high] of rows) {
      const v = Number(value.replace(/ [▲▼]$/, ""));
      if (value.endsWith("▲")) assert.ok(v >= Number(high), value);
      else if (value.endsWith("▼")) assert.ok(v <= Number(low), value);
      else assert.ok(v >= Number(low) && v <= Number(high), value);
    }
  });
});

test("the strips of the second figure are one stop that the arrow keys walk, a column at a time, and the ruler follows them and the pointer", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (page, { quantize }) => {
    await run(quantize);
    await page.mouse.move(1, 1);
    const [view, rows] = [quantize.locator(".qz-view"), quantize.locator(".qz-table tbody tr")];
    const idle = await read(quantize);
    assert.equal(idle, "Point at a column of the strips, or walk them with the arrow keys, to see any other dimension.");
    const frames = (await ruler(quantize)).now;
    const wide = Number(await view.getAttribute("aria-valuemax"));
    assert.equal(await rows.count(), wide);

    /** What must hold when the reader is on dimension `d`, counted from 1. */
    const on = async (d: number, how: string): Promise<void> => {
      const now = await ruler(quantize);
      const line = await read(quantize);
      assert.deepEqual([now.now, now.title], [d, `Dimension ${d}`], how);
      assert.ok(line.startsWith(`Dimension ${d}: `), `${how}: ${line}`);
      assert.equal(now.text, line, `${how}: a screen reader hears the line`);
      assert.deepEqual(await litRows(rows), [d - 1], how);
      const [, value, , , code, back, , bit] = (await htmlTable(quantize.locator(".qz-table")))[d - 1];
      assert.deepEqual((await chips(quantize)).map((c) => c[1]), [value.replace(/ [▲▼]$/, ""), code, back, bit], how);
    };
    await view.focus();
    for (const [key, d] of [["ArrowRight", frames + 1], ["ArrowRight", frames + 2], ["ArrowLeft", frames + 1], ["PageUp", frames + 17], ["PageDown", frames + 1], ["End", wide], ["ArrowRight", wide], ["Home", 1]] as [string, number][]) {
      await page.keyboard.press(key);
      await on(d, key);
    }
    await page.keyboard.press("Escape");
    assert.equal(await read(quantize), idle);
    assert.equal((await ruler(quantize)).now, frames, "Escape goes back to the frame's dimension");
    assert.deepEqual(await litRows(rows), []);

    // The pointer: the column under it, in any of the three strips.
    await view.scrollIntoViewIfNeeded();
    const box = await view.boundingBox();
    if (!box) throw new Error("the strips have no box");
    for (const [d, y] of [[105, 40], [200, 120], [43, 195]]) {
      await page.mouse.move(box.x + ((d - 0.5) / wide) * box.width, box.y + y);
      await on(d, `the pointer on column ${d}`);
    }
    await page.mouse.move(1, 1);
    assert.equal(await read(quantize), idle);
    assert.equal((await ruler(quantize)).now, frames);

    // The table: one stop too, and each of its rows puts the ruler on its dimension.
    const scroll = quantize.locator(".qz-scroll");
    await oneTableStop(page, scroll, "dimensions");
    await walkTable(page, scroll, rows, reading(quantize), "dimensions");
    await scroll.focus();
    await page.keyboard.press("End");
    await on(wide, "End on the table");
  });
});

test("another text is quantized with the same ranges, and a value outside its range says on which side", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (page, { quantize }) => {
    await run(quantize);
    const before = await htmlTable(quantize.locator(".qz-table"));
    await lineBoxes(quantize).fill("the queen of hearts");
    await run(quantize);
    const after = await htmlTable(quantize.locator(".qz-table"));
    assert.deepEqual(after.map((r) => [r[2], r[3]]), before.map((r) => [r[2], r[3]]), "the ranges are those of the book");
    assert.notEqual(after.map((r) => r[1]).join(" "), before.map((r) => r[1]).join(" "));
    assert.ok((await narrations(quantize))[0].startsWith("This is the vector of “the queen of hearts”. "));
    const view = quantize.locator(".qz-view");
    await view.focus();
    for (const mark of ["▲", "▼"]) {
      const d = after.findIndex((r) => r[1].endsWith(mark));
      if (d < 0) continue;
      await page.keyboard.press("Home");
      for (let i = 0; i < Math.floor(d / 16); i++) await page.keyboard.press("PageUp");
      for (let i = 0; i < d % 16; i++) await page.keyboard.press("ArrowRight");
      const [, value, low, high, code, back] = after[d];
      const [side, end] = mark === "▲" ? ["above", "127"] : ["below", "-128"];
      assert.equal(code, end);
      assert.ok((await read(quantize)).startsWith(`Dimension ${d + 1}: ${value.slice(0, -2)} is ${side} its range, ${low} to ${high}. Its code is ${end}, which reads back as ${back}.`), await read(quantize));
      assert.equal((await chips(quantize))[1][2], `${side} its range`);
    }
  });
});

test("on a phone a tap on the strips reads the column under the finger, and the reading stays", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, PHONE, async (page, { quantize }) => {
    await press(quantize);
    await quantize.locator(".turbo-clock").waitFor();
    await scrolled(page);
    const view = quantize.locator(".qz-view");
    await view.evaluate((v) => v.scrollIntoView({ block: "center", behavior: "instant" }));
    const box = await view.boundingBox();
    if (!box) throw new Error("the strips have no box");
    for (const share of [0.25, 0.8]) {
      await page.touchscreen.tap(box.x + share * box.width, box.y + 130);
      await page.waitForTimeout(250);
      const { now } = await ruler(quantize);
      assert.ok(Math.abs(now - share * 256) <= 2, `a tap at ${share} of the strips reads dimension ${now}`);
      assert.ok((await read(quantize)).startsWith(`Dimension ${now}: `));
    }
  });
});

for (const width of [1280, 820, 390, 360]) {
  test(`at ${width} px nothing moves up or down from frame to frame, and the page does not scroll sideways`, { skip: !BUNDLES }, async () => {
    await onLesson(MODELS, { width, height: 900, reducedMotion: "reduce", colorScheme: width === 390 ? "dark" : "light", touch: width < 700 }, async (page, { recall, quantize }) => {
      for (const [name, block] of [["recall", recall], ["quantize", quantize]] as [string, Locator][]) {
        await press(block);
        await block.locator(".turbo-clock").waitFor();
        const frames: string[] = [];
        for (let f = 0; f < (await frameCount(block)); f++) {
          await seek(block, f);
          frames.push(
            await block.locator(".turbo-stage").evaluate((stage) => {
              const top = stage.getBoundingClientRect().top;
              const parts = [...stage.querySelectorAll(".rc-tabs, .rc-panel, .rc-list, .rc-places, .rc-cat, .qz-box, .qz-chips, .turbo-clock, .vt-reads-box"), stage];
              return parts.map((p) => `${Math.round(p.getBoundingClientRect().top - top)}+${Math.round(p.getBoundingClientRect().height)}`).join(" ");
            }),
          );
        }
        assert.equal(new Set(frames).size, 1, `run ${name}: ${[...new Set(frames)].join(" | ")}`);
        if (SHOTS) await block.locator(".turbo-stage").screenshot({ path: `${SHOTS}/quantization-${name}-${width}.png` });
      }
      const [wide, inner] = await widths(page);
      assert.ok(wide <= inner, `the page is ${wide} px wide in a window of ${inner} px`);
      assert.deepEqual(await outsideBlocks(page), []);
    });
  });
}

/** Whether every text of a drawing is inside it: the names, the ends of the range and the numbers that move with the value. */
const hanging = (page: Page, view: Locator): Promise<string[]> =>
  view.evaluate((v) => {
    const box = v.getBoundingClientRect();
    return [...v.querySelectorAll("text")].flatMap((t) => {
      const b = t.getBoundingClientRect();
      if (!b.width || getComputedStyle(t).opacity === "0" || (t.closest("g[style*='opacity: 0']") && !t.closest("g[style*='opacity: 0.']"))) return [];
      return b.left < box.left - 1 || b.right > box.right + 1 ? [`${t.textContent} from ${Math.round(b.left - box.left)} to ${Math.round(b.right - box.left)} of ${Math.round(box.width)}`] : [];
    });
  });

for (const width of [1280, 390]) {
  test(`at ${width} px every label of the ruler stays inside the picture, on every dimension`, { skip: !BUNDLES }, async () => {
    await onLesson(MODELS, { width, height: 900, reducedMotion: "reduce" }, async (page, { quantize }) => {
      await run(quantize);
      const view = quantize.locator(".qz-view");
      await view.focus();
      await page.keyboard.press("Home");
      const wrong: string[] = [];
      for (let d = 1; d <= 256; d++) {
        for (const text of await hanging(page, view)) wrong.push(`dimension ${d}: ${text}`);
        await page.keyboard.press("ArrowRight");
      }
      assert.deepEqual(wrong, []);
    });
  });
}

test("the arrow keys hold the story at the row they walk to, and a screen reader is told what it reads", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "no-preference" }, async (page, { recall }) => {
    await run(recall);
    const [list, rows, play] = [recall.locator(".rc-list"), recall.locator(".rc-list > table:not(.turbo-leaving) tbody tr"), clockButton(recall, "play")];
    // Control and End scroll the page: the mouse is where no row comes under it.
    await page.mouse.move(1, 1);
    const idle = await read(recall);
    assert.equal(await play.textContent(), "Pause", "it plays after Run");
    await list.focus();
    for (const row of [0, 1]) {
      await page.keyboard.press("ArrowDown");
      assert.deepEqual(await litRows(rows), [row]);
    }
    assert.equal(await play.textContent(), "Play", "a walk holds the story, as a tap does");
    assert.equal(await reading(recall).getAttribute("aria-live"), "polite", "the row walked to is read aloud");
    // With Alt, Ctrl or the Windows key a key is the browser's own: the walk stays where it is.
    for (const key of ["Control+End", "Alt+ArrowDown", "Meta+Home"]) {
      await page.keyboard.press(key);
      assert.deepEqual(await litRows(rows), [1], key);
    }
    await page.keyboard.press("Escape");
    assert.deepEqual([await litRows(rows), await read(recall)], [[], idle]);
  });
});

test("the rows that leave fade out over the list, and a mouse at rest on a sentence follows it from search to search", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "no-preference" }, async (page, { recall }) => {
    await run(recall);
    const [list, ghost] = [recall.locator(".rc-list"), recall.locator(".turbo-leaving")];
    await clockButton(recall, "play").click();
    await seek(recall, 4);
    await seek(recall, 1);
    assert.deepEqual([await ghost.count(), await list.evaluate((l) => l.classList.contains("moving"))], [0, false], "a jump puts the rows in place");
    // The mouse is put on a sentence that binary finds too, at another place, and stays there.
    const before = (await results(recall)).map((r) => r[2]);
    await seek(recall, 2);
    const next = (await results(recall)).map((r) => r[2]);
    await seek(recall, 1);
    const at = before.findIndex((s, i) => next.includes(s) && next.indexOf(s) !== i);
    assert.ok(at >= 0, "a sentence that moves");
    const rows = list.locator("table:not(.turbo-leaving) tbody tr");
    await rows.nth(at).scrollIntoViewIfNeeded();
    await clockButton(recall, "step").focus();
    await rows.nth(at).hover();
    const line = await read(recall);
    assert.deepEqual([await litRows(rows), line.startsWith(before[at].slice(0, 30))], [[at], true]);
    // One frame on, from int8 to binary: some of the ten leave.
    await page.keyboard.press("Enter");
    assert.equal(await ghost.getAttribute("aria-hidden"), "true");
    const left = await ghost.locator("tbody tr").evaluateAll((all) => all.flatMap((r, i) => ((r as HTMLElement).style.visibility === "hidden" ? [] : [i])));
    await ghost.waitFor({ state: "detached" });
    const after = (await results(recall)).map((r) => r[2]);
    assert.deepEqual(left, before.flatMap((s, i) => (after.includes(s) ? [] : [i])), "the copy has the rows that leave, and no other");
    assert.ok(left.length > 0);
    for (let i = 0; i < 60 && (await list.evaluate((l) => l.classList.contains("moving"))); i++) await page.waitForTimeout(50);
    assert.equal(await list.evaluate((l) => l.classList.contains("moving")), false);
    await page.waitForTimeout(200);
    assert.deepEqual([await litRows(rows), await read(recall)], [[after.indexOf(before[at])], line], "the sentence the mouse was put on is lit at its new place and still read");
    // The mouse moves a little: it reads the row it is over now.
    const box = await rows.nth(at).boundingBox();
    if (!box) throw new Error("the row has no box");
    await page.mouse.move(box.x + box.width / 2 + 5, box.y + box.height / 2 + 2);
    assert.deepEqual(await litRows(rows), [at]);
    assert.ok((await read(recall)).startsWith(after[at].slice(0, 30)));
  });
});

test("the Tab key goes from the searches to the query, the candidates, the list and the clock", { skip: !BUNDLES }, async () => {
  for (const o of [DESK, PHONE]) {
    await onLesson(MODELS, o, async (page, { recall }) => {
      await run(recall);
      await recall.locator('.rc-tab[aria-selected="true"]').focus();
      const seen: string[] = [];
      for (let i = 0; i < 3; i++) {
        await page.keyboard.press("Tab");
        seen.push(await page.evaluate(() => document.activeElement?.closest(".rc-query, .rc-dial, .rc-list")?.className.split(" ")[0] ?? "elsewhere"));
      }
      assert.deepEqual(seen, ["rc-query", "rc-dial", "rc-list"], `at ${o.width} px`);
    });
  }
});

test("a long query without a space leaves the page as wide as the window", { skip: !BUNDLES }, async () => {
  for (const o of [PHONE, DESK]) {
    await onLesson(MODELS, o, async (page, { recall, quantize }) => {
      const long = `https://example.org/${"a".repeat(130)}`;
      await boxes(recall).fill(long);
      await run(recall);
      await lineBoxes(quantize).fill(long);
      await run(quantize);
      const [wide, inner] = await widths(page);
      assert.ok(wide <= inner, `the page is ${wide} px wide in a window of ${inner} px`);
    });
  }
});

test("a query and a text in which the model finds nothing to read are told as such", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (_page, { recall, quantize }) => {
    await boxes(recall).fill("\u{1F431}");
    await press(recall);
    assert.match(await recall.innerText(), /Query 1 has a zero vector. Its cosine is undefined/);
    assert.equal(await recall.locator(".rc-table").count(), 0);
    await boxes(recall).fill("a cat\n😶");
    await press(recall);
    assert.match(await recall.innerText(), /Query 2 has a zero vector/);
    await boxes(recall).fill("a cat");
    await run(recall);
    await lineBoxes(quantize).fill("\u{1F431}");
    await run(quantize);
    assert.ok((await narrations(quantize)).some((line) => line.includes("cosine is undefined")));
    assert.ok((await noteOf(quantize)).endsWith(" The model found nothing to read in the text, so its vector is all zeros."), await noteOf(quantize));
  });
});

test("the number read back says how far it is off", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (page, { quantize }) => {
    await run(quantize);
    const table = await htmlTable(quantize.locator(".qz-table"));
    await quantize.locator(".qz-view").focus();
    await page.keyboard.press("Home");
    for (const d of [0, 1, 2]) {
      assert.equal((await chips(quantize))[2][2], `off by ${table[d][6]}`);
      await page.keyboard.press("ArrowRight");
    }
  });
});

test("nothing moves down when the grid says how many more there are, with the lesson's last query", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, DESK, async (_page, { recall }) => {
    await run(recall);
    await menu(recall, "Query").selectOption(String(QUERIES.length - 1));
    const [tops, more]: [number[], string[]] = [[], []];
    for (let f = 0; f < (await frameCount(recall)); f++) {
      await seek(recall, f);
      tops.push(await recall.locator(".rc-list").evaluate((e) => Math.round(e.getBoundingClientRect().top - (e.closest(".turbo-stage")?.getBoundingClientRect().top ?? 0))));
      more.push((await recall.locator(".rc-further").textContent()) ?? "");
    }
    assert.ok(more.includes("") && more.some((m) => m !== ""), `some frames have more after place 100 and some have not: ${more.join(" | ")}`);
    assert.equal(new Set(tops).size, 1, tops.join(" "));
  });
});

test("the search starts on screen on a phone and reports rows cut by the model", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, PHONE, async (page, { recall, quantize }) => {
    const at = await firstScreen(page, recall);
    assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, String(at.bottom));
    await boxes(recall).fill("one ".repeat(600) + "dog");
    await run(recall);
    assert.match(await noteOf(recall), /cut to the model's token limit/);
    await lineBoxes(quantize).fill("one ".repeat(600) + "dog");
    await run(quantize);
    assert.match(await noteOf(quantize), /cut the text to its token limit/);
  });
});
