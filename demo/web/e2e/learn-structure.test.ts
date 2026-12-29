// The lesson "Document structure" in a real browser against the runner's
// own server (scripts/e2e-web.sh). Its first block needs no model, so
// here it runs. These tests hold the settings of both blocks, how the
// page opens, what the first block sends, its table and its cards against
// the blocks the server gives without the page, and pages of the
// reader's own. How its picture moves is in
// learn-structure-picture.test.ts. The second block names potion-base-8M,
// which the runner does not serve, so here it is off with the reason; the
// real model is in learn-structure-search.test.ts and
// learn-structure-numbers.test.ts.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { fromBinary } from "@bufbuild/protobuf";
import type { Locator, Page } from "playwright";
import { AnalyzePipelineRequestSchema } from "../src/gen/turbo_analysis_pb.js";
import { boxes, calls, firstScreen, htmlTable, message, narration, narrations, openLesson, outsideBlocks, press, resets, run, sent, shownCommand, status, widths, type Opened } from "./lesson-page.js";
import { ANALYZE, card, cards, cardWords, cut, direct, LESSON, MODEL, noteOf, onLesson, PAGE, PATH, read, SAMPLE, STEP, wayTo, type Block, type Blocks } from "./structure-page.js";

const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";
const DESK = { width: 1280, height: 900, reducedMotion: "reduce" } as const;
const lesson = (o: Opened, body: (page: Page, blocks: Blocks) => Promise<void>, known?: RegExp): Promise<void> => onLesson(BASE, o, body, known);

const grouped = (n: number): string => String(n).replace(/\B(?=(\d{3})+$)/g, ",");
const tableOf = (block: Locator): Promise<string[][]> => htmlTable(block.locator(".pl-rows"));

/** A row of the table for block `i` of `text`, as the server gives the block. The first line of each block here is short enough to be there whole. */
function rowOf(text: string, b: Block, i: number): string[] {
  const line = cut(text, b.start, b.end).split("\n")[0].replace(/\s+/g, " ").trim();
  return [String(i), b.kind, b.parent === undefined ? "" : String(b.parent), String(b.depth), `${b.start}..${b.end}`, line];
}

/** Types `text` into the first block's box and runs it. */
async function reads(blocks: Locator, text: string): Promise<void> {
  await boxes(blocks).fill(text);
  await run(blocks);
}

test("the first block reads the sample page and saves its graph, and the second one asks its question of that graph", () => {
  const [blocks, context] = LESSON.runs;
  assert.deepEqual(LESSON.runs.map((r) => r.name), ["blocks", "context"]);
  assert.deepEqual([blocks.lines.get("sample"), blocks.lines.get("save")], [[SAMPLE], ["fogg.graph"]]);
  assert.deepEqual([context.lines.get("graph"), context.lines.get("model"), context.lines.get("query")], [["fogg.graph"], [MODEL], ["What is in Fogg's carpet bag?"]]);
  // The lesson's two commands pass the same settings.
  const [first, second] = LESSON.fences("Optional: run it from a terminal", "sh");
  assert.ok(first.includes(`--sample ${SAMPLE} --save fogg.graph`), first);
  assert.ok(second.includes(`--graph fogg.graph --model ${MODEL}`) && second.includes(`--query "What is in Fogg's carpet bag?"`), second);
});

for (const [name, width, height] of [
  ["desktop", 1280, 800],
  ["phone", 390, 844],
] as [string, number, number][]) {
  for (const colorScheme of ["light", "dark"] as const) {
    test(`the structure lesson opens with its two run blocks set up, no error and no sideways scroll (${name}, ${colorScheme})`, async () => {
      await lesson({ width, height, colorScheme }, async (page, { blocks }) => {
        assert.equal(await page.locator("article.lesson h1").textContent(), "Document structure");
        assert.equal(await page.locator("figure.turbo-block[data-turbo-kind=run]").count(), 2);
        await run(blocks);
        const [wide, inner] = await widths(page);
        assert.ok(wide <= inner, `the page is ${wide} px wide in a window of ${inner} px`);
        assert.deepEqual(await outsideBlocks(page), []);
      });
    });
  }
}

for (const [width, height] of [[1280, 800], [390, 844]] as const) {
  test(`the first Run button is on the first screen at ${width} by ${height}`, async () => {
    await lesson({ width, height }, async (page, { blocks }) => {
      const at = await firstScreen(page, blocks);
      assert.equal(at.scrollY, 0);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, `the first Run button runs from ${at.top} to ${at.bottom} px, with ${at.room} px for the devices' line, in a window ${at.high} px high`);
    });
  });
}

test("the first block can inspect its own Markdown and restore the sample", async () => {
  await lesson(DESK, async (page, { blocks }) => {
    const source = new TextDecoder().decode(readFileSync("manual/structure/blocks-and-tables.md")).trimEnd();
    const asked = calls(page, ANALYZE);
    await blocks.getByRole("button", { name: "Use this lesson’s Markdown" }).click();
    assert.equal(await boxes(blocks).inputValue(), source);
    await run(blocks);
    assert.equal(fromBinary(AnalyzePipelineRequestSchema, message(asked.bodies[0], true)).text, source);
    assert.ok((await tableOf(blocks)).some((r) => r.includes("# Document structure")));
    await resets(blocks).first().click();
    assert.equal(await boxes(blocks).inputValue(), PAGE);
  });
});

test("the box has the whole page, and the block sends it as it stands with the one step", async () => {
  await lesson(DESK, async (page, { blocks }) => {
    assert.equal(await blocks.getAttribute("data-turbo-live"), "on", "this block needs no model");
    assert.equal(await boxes(blocks).inputValue(), PAGE);
    const asked = calls(page, ANALYZE);
    await run(blocks);
    assert.equal(asked.count(), 1);
    const request = fromBinary(AnalyzePipelineRequestSchema, message(asked.bodies[0], true));
    assert.equal(request.text, PAGE);
    assert.deepEqual(request.steps, [STEP]);
    // The command under the block names the file while the page is the lesson's, and passes the lines once it is not.
    assert.equal(await shownCommand(blocks), `cargo run -p turbo-manual-examples --example blocks -- --sample '${SAMPLE}' --save 'fogg.graph'`);
    await boxes(blocks).fill("# Tea\n\n-   no  wine");
    assert.ok((await shownCommand(blocks)).endsWith(" --text '# Tea\\u{A}' --text '-   no  wine'"), `every space is there to copy: ${await shownCommand(blocks)}`);
    assert.equal(await blocks.locator(".turbo-lines label").first().textContent(), "The page, in Markdown. \\u{A} stands for a line break");
  });
});

test("the block runs again after a run, after Stop and after a call that failed", async () => {
  await lesson(DESK, async (page, { blocks }) => {
    const button = blocks.locator("button.turbo-run");
    await run(blocks);
    assert.equal(await button.isEnabled(), true, "the box still has its page");
    await run(blocks);
    assert.equal(await cards(blocks, "top").then((top) => top.length), 1);
    // An answer that does not come, until the reader stops waiting for it.
    let held = true;
    await page.route((url) => url.pathname.endsWith(ANALYZE), (route) => (held ? undefined : route.continue()));
    await button.click();
    await blocks.locator("button.turbo-stop").click();
    await button.waitFor();
    assert.equal(await button.isEnabled(), true, `after Stop: ${await status(blocks).textContent()}`);
    held = false;
    await run(blocks);
    await page.unrouteAll({ behavior: "ignoreErrors" });
    await page.route((url) => url.pathname.endsWith(ANALYZE), (route) => route.abort());
    await press(blocks);
    assert.equal(await blocks.locator(".turbo-clock").count(), 0);
    assert.equal(await button.isEnabled(), true, `after a failure: ${await status(blocks).textContent()}`);
    await page.unrouteAll({ behavior: "ignoreErrors" });
    await run(blocks);
    assert.equal(await card(blocks, 49).textContent(), "two shirts");
  }, /net::ERR_FAILED/);
});

test("the table has every block as the server gives it, and the line over the picture and the caption count them", async () => {
  await lesson(DESK, async (_page, { blocks }) => {
    const { blocks: want, graph } = await direct(BASE).blocks(PAGE);
    await run(blocks);
    assert.deepEqual(await tableOf(blocks), want.map((b, i) => rowOf(PAGE, b, i)));
    const deep = Math.max(...want.map((_, i) => wayTo(want, i).length));
    assert.equal(await noteOf(blocks), `${grouped(new TextEncoder().encode(PAGE).length)} bytes of Markdown, ${want.length} blocks nested ${deep} deep, and a document graph of ${grouped(graph.length)} bytes.`);
    assert.equal(await blocks.locator(".vt-caption").textContent(), "The 56 blocks, one per row, in the order of the text: 3 sections, 3 headings, 6 paragraphs, 2 lists, 5 list items, 1 table, 9 table rows and 27 table cells");
    const count = (kind: string): number => want.filter((b) => b.kind === kind).length;
    assert.deepEqual(["section", "heading", "paragraph", "list", "list_item", "table", "table_row", "table_cell"].map(count), [3, 3, 6, 2, 5, 1, 9, 27]);
    // Every kind on the page has the name of its colour in the key.
    assert.deepEqual(await blocks.locator(".pl-key > span").allTextContents(), ["section", "heading", "paragraph", "list, item", "table, row, cell"]);
  });
});

test("every block with no other in it has its own text on its card, and nothing of the page is missing from the picture", async () => {
  await lesson(DESK, async (_page, { blocks }) => {
    const { blocks: want } = await direct(BASE).blocks(PAGE);
    await run(blocks);
    const leaves = want.flatMap((b, i) => (want.some((o) => o.parent === i) ? [] : [[i, cut(PAGE, b.start, b.end)] as [number, string]]));
    assert.deepEqual((await cardWords(blocks)).sort((a, b) => a[0] - b[0]), leaves);
    // The dashes of the lists and the bars of the table are drawn too, each on the block it is in.
    const drawn = await blocks.locator(".pl-view text").evaluateAll((all) => all.map((t) => t.textContent ?? "").join(""));
    const bare = (s: string): string => [...s.replace(/\s+/g, "")].sort().join("");
    assert.equal(bare(drawn), bare(PAGE));
  });
});

test("a page of the reader's own is read and drawn as well, whatever is in it", async () => {
  const pages: [string, string, string[]][] = [
    ["one line", "Just one line of text.", ["paragraph"]],
    ["two headings and no title", "## One\n\nfirst\n\n## Two\n\nsecond", ["section", "heading", "paragraph", "section", "heading", "paragraph"]],
    ["code, HTML and a quote", "```sh\nls | wc\n```\n\n<div>\nraw\n</div>\n\n> said Fogg", ["code", "html", "quote", "paragraph"]],
    ["other scripts", "# 八十日間世界一周\n\n- 東京 🚂\n- مرحبا", ["section", "heading", "list", "list_item", "paragraph", "list_item", "paragraph"]],
    ["an empty cell", "| a | b |\n|---|---|\n| 1 |   |", ["table", "table_row", "table_cell", "table_cell", "table_row", "table_cell", "table_cell"]],
    ["a first cell with no words", "# Days\n\n| | days |\n|---|---|\n| Suez | 7 |", ["section", "heading", "table", "table_row", "table_cell", "table_cell", "table_row", "table_cell", "table_cell"]],
    ["lines before the first heading", "---\ntitle: The wager\n---\n\n# Fogg\n\nHe set out.", ["section", "heading", "paragraph"]],
    ["nothing but a list", "- a train\n- a boat", ["list", "list_item", "paragraph", "list_item", "paragraph"]],
  ];
  await lesson(DESK, async (page, { blocks }) => {
    for (const [name, text, kinds] of pages) {
      const { blocks: want } = await direct(BASE).blocks(text);
      await reads(blocks, text);
      assert.deepEqual(want.map((b) => b.kind), kinds, name);
      const rows = await tableOf(blocks);
      assert.deepEqual(rows.map((r) => r.slice(0, 5)), want.map((b, i) => rowOf(text, b, i).slice(0, 5)), name);
      assert.equal(await blocks.locator(".pl-block").count(), want.filter((b) => b.end > b.start).length, `${name}: a card for each block that has text`);
      const [wide, inner] = await widths(page);
      assert.ok(wide <= inner, `${name}: the page is ${wide} px wide in a window of ${inner} px`);
      assert.ok((await narrations(blocks)).every((line) => line.endsWith(".")), name);
    }
  });
});

test("the story says what is true of the page: its last sentence and what is in no block", async () => {
  const pages: [string, number, string][] = [
    ["---\ntitle: The wager\n---\n\n# Fogg\n\nHe set out.", 1, "The heading Fogg opens a section: the heading and everything under it. The lines outside it are in no block."],
    ["- a train\n- a boat", 1, "One block is in no other: 1 list."],
    ["- a train\n- a boat", -1, "On top is a train, a paragraph. Behind it are 2 blocks."],
    ["# Days\n\n| | days |\n|---|---|\n| Suez | 7 |", -1, "days is part of Days."],
  ];
  await lesson(DESK, async (_page, { blocks }) => {
    for (const [text, frame, says] of pages) {
      await reads(blocks, text);
      assert.equal((await narrations(blocks)).at(frame), says);
    }
    assert.equal(await narration(blocks).textContent(), "days is part of Days.");
  });
});

test("of a long page the picture has the start, says so, and the table has every block", async () => {
  await lesson(DESK, async (_page, { blocks }) => {
    const text = ["# Stops", "", ...Array.from({ length: 58 }, (_, i) => `- stop ${i + 1}`)].join("\n");
    await reads(blocks, text);
    assert.equal(await blocks.locator(".turbo-answer > .rc-figure > p.turbo-note").textContent(), "The picture has only the start of the page. The table has every block.");
    assert.equal((await narrations(blocks))[0], `The page is a text of 60 lines and ${text.length} bytes. So far that is all a program knows about it. The picture shows the start of it, and the counts are for the whole page.`);
    const rows = await tableOf(blocks);
    assert.equal(rows.length, 3 + 2 * 58);
    assert.equal(rows[rows.length - 1][5], "stop 58");
    const drawn = await cardWords(blocks);
    assert.equal(drawn[drawn.length - 1][1], "stop 38", "line 40");
    // The row of a block that is not in the picture is read all the same.
    const last = blocks.locator(".pl-rows tbody tr").last();
    await last.scrollIntoViewIfNeeded();
    await last.hover();
    assert.ok((await read(blocks)).startsWith("section Stops \u203a list \u203a list item \u203a paragraph stop 58: bytes "), await read(blocks));
    assert.deepEqual(await cards(blocks), [0, 2], "its section and its list are lit");
    // One line of 3,000 characters takes more lines of the picture than it has.
    await reads(blocks, "word ".repeat(600));
    assert.equal(await blocks.locator(".turbo-answer > .rc-figure > p.turbo-note").count(), 1);
    assert.equal(await blocks.locator(".pl-view text").count(), 40);
    // The lesson's own page is there whole, so nothing is said of it.
    await reads(blocks, PAGE);
    assert.equal(await blocks.locator(".turbo-answer > .rc-figure > p.turbo-note").count(), 0);
  });
});

test("an empty box cannot be run, and the button under it brings the lesson's page back", async () => {
  await lesson(DESK, async (page, { blocks }) => {
    const asked = sent(page);
    await boxes(blocks).fill(" \n ");
    assert.equal(await blocks.locator("button.turbo-run").isDisabled(), true);
    assert.equal(await status(blocks).textContent(), "Write at least one line to run.");
    assert.deepEqual(asked, []);
    await resets(blocks).first().click();
    assert.equal(await boxes(blocks).inputValue(), PAGE);
    await run(blocks);
    assert.equal(await card(blocks, 49).textContent(), "two shirts");
  });
});

test("without the lesson's model the second block is off with the reason, and shows its picture and the lesson's own words", async () => {
  await lesson(DESK, async (page, { blocks, context }) => {
    assert.equal(await context.getAttribute("data-turbo-live"), "off");
    assert.equal(await context.locator("button.turbo-run").isDisabled(), true);
    assert.equal(((await context.locator(".turbo-off").textContent()) ?? "").trim(), "Off: The server does not serve the embedding model potion-base-8M. Load it in the workbench's Models tab.");
    const fallback = context.locator(".turbo-fallback");
    assert.equal(await fallback.isVisible(), true);
    assert.ok(((await fallback.textContent()) ?? "").includes(LESSON.captions[1]));
    // The first block runs without it, and the second stays as it is.
    await press(blocks);
    await page.waitForTimeout(200);
    assert.equal(await context.locator(".turbo-answer svg, .turbo-answer table").count(), 0);
  });
});

test("the first block runs even with no embedding model advertised", async () => {
  await lesson(DESK, async (page, { blocks, context }) => {
    await page.route("**/Capabilities", (route) => route.fulfill({ status: 200, contentType: "application/proto", body: "" }));
    await openLesson(page, BASE, PATH, 2);
    assert.equal(await blocks.getAttribute("data-turbo-live"), "on");
    assert.equal(await context.getAttribute("data-turbo-live"), "off");
    await run(blocks);
    assert.equal((await tableOf(blocks)).length, 56);
  });
});
