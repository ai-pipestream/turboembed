// The second figure of the lesson "Document structure" in a real
// browser, on the real model it names: this file's stack serves
// potion-base-8M from the folder TURBO_E2E_LESSON_BUNDLES names. These
// tests hold that the block works on the graph the first one saved, how
// its two rankings are shown and read, and what it does with another
// page and another question. The numbers the lesson states are held in
// learn-structure-numbers.test.ts. Without the folder these tests are
// skipped.

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Locator, Page } from "playwright";
import { boxes, clockButton, counter, frameCount, htmlTable, lineBoxes, litRows, narrations, oneTableStop, press, run, scrolled, seek, sent, status, walkTable, widths, type Opened } from "./lesson-page.js";
import { LESSON, MODEL, noteOf, onLesson, ranking, read, reading, stackFor, underHeadings, type Blocks, type Passage } from "./structure-page.js";

// A folder of the real bundles the lessons name, each under its model's name.
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";
const DEVICE = process.env.TURBO_E2E_DEVICE ?? "0";
const MODELS = [`bundle=${BUNDLES}/potion-base-8M,device=${DEVICE},sessions=2`];
const DESK = { width: 1280, height: 1000, reducedMotion: "reduce" } as const;
const lesson = async (o: Opened, body: (page: Page, blocks: Blocks) => Promise<void>): Promise<void> => onLesson((await stackFor(MODELS)).url, o, body);

const IDLE = "Point at a passage to see the text that is sent to the model for it.";
const BAG = "Around the World in Eighty Days > The luggage > Mr. Fogg's carpet bag > ";
const list = (block: Locator): Locator => block.locator(".cx-list");
/** The rows of the list, without those that are fading out over it. */
const rowsOf = (block: Locator): Locator => block.locator(".cx-list > table:not(.turbo-leaving) tbody tr");
const tableOf = (block: Locator): Promise<string[][]> => htmlTable(block.locator(".cx-table"));
/** The rows of the list that have a passage. */
const passages = async (block: Locator): Promise<Passage[]> => (await ranking(block)).filter((r): r is Passage => r !== "gap");

/** Runs the first block with `text` as its page, and then the second one. */
async function both({ blocks, context }: Blocks, text?: string): Promise<void> {
  if (text !== undefined) await boxes(blocks).fill(text);
  await run(blocks);
  await run(context);
  await context.page().mouse.move(1, 1);
}

test("the second block asks for the first one, and sends nothing before that has run", { skip: !BUNDLES }, async () => {
  await lesson(DESK, async (page, { blocks, context }) => {
    const asked = sent(page);
    await press(context);
    assert.equal(await status(context).textContent(), "This block could not make its call, and nothing was sent: Run the first block of this lesson first. This block sends what that block saves as fogg.graph.");
    assert.deepEqual(asked, []);
    await run(blocks);
    assert.deepEqual(asked, ["AnalyzeDocumentProgressive"]);
    // The graph is read again, and the page is not analyzed a second time.
    LESSON.says("The second block sends the 3,260 bytes of the graph to `InspectDocumentWindow`.");
    asked.length = 0;
    await run(context);
    assert.deepEqual(asked, ["InspectDocumentWindow", "ModelMetadata", "ModelInfer"]);
    assert.match(await noteOf(context), new RegExp(`^14 passages from the graph, embedded by ${MODEL} on .+\\.$`));
  });
});

test("the passages are ranked by themselves, then their context comes in front, and then they are ranked again", { skip: !BUNDLES }, async () => {
  await lesson(DESK, async (_page, blocks) => {
    await both(blocks);
    const { context } = blocks;
    assert.equal(await counter(context).textContent(), "Frame 3 of 3", "reduced motion opens on the last frame");
    assert.equal(await clockButton(context, "play").isVisible(), false);
    assert.equal(await context.locator(".cx-query").textContent(), "Question: What is in Fogg's carpet bag?");
    assert.deepEqual(await narrations(context), [
      "Each passage is embedded by itself. Mr. Fogg's carpet bag comes first, and two shirts comes 12th of 14, with a cosine of 0.023.",
      "Now every passage gets its context in front: the headings of its sections, the list items and quotes it is in, and for a row of a table the names of its columns.",
      "With its context in front, two shirts comes 2nd, with a cosine of 0.677.",
    ]);
    const table = await tableOf(context);
    assert.equal(table.length, 14);
    /** The place and the cosine of a passage in the table: by itself with 2, in context with 4. */
    const inTable = (text: string, at: 2 | 4): string[] => (table.find((r) => r[0] === text) ?? []).slice(at, at + 2);

    // By itself: the first three, and under a gap the end of the ranking, where the four things in the bag are.
    await seek(context, 0);
    const before = await ranking(context);
    assert.deepEqual(before.map((r) => (r === "gap" ? "gap" : r.place)), [1, 2, 3, "gap", 11, 12, 13, 14]);
    const alone = await passages(context);
    for (const p of alone) assert.deepEqual([p.around, [String(p.place), p.cosine]], ["", inTable(p.text, 2)], p.text);
    assert.deepEqual(alone.filter((p) => p.followed).map((p) => p.text), ["two shirts"]);

    // The context comes in front, and nothing else changes: the places and the scores are still the first ones.
    await seek(context, 1);
    const middle = await passages(context);
    assert.deepEqual(middle.map((p) => [p.place, p.cosine]), alone.map((p) => [p.place, p.cosine]));
    assert.equal(await list(context).evaluate((l) => l.classList.contains("old")), true, "the scores are shown as those of before");
    assert.deepEqual(middle.map((p) => p.around), ["Around the World in Eighty Days > The luggage > ", "Around the World in Eighty Days > ", "Around the World in Eighty Days > The route > ", BAG, BAG, BAG, BAG]);
    // A row of the table has the names of its columns, in the colour of the context.
    assert.deepEqual([alone[2].text, middle[2].text], ["| Yokohama | San Francisco | 22 |", "From: Yokohama, To: San Francisco, Days: 22"]);
    const names = rowsOf(context).nth(2).locator(".cx-name");
    assert.deepEqual(await names.allTextContents(), ["From: ", "To: ", "Days: "]);
    const colour = (of: Locator): Promise<string> => of.first().evaluate((e) => getComputedStyle(e).color);
    assert.equal(await colour(names), await colour(rowsOf(context).nth(2).locator(".cx-around span")));

    // In context: the first eight, and the shirts are second.
    await seek(context, 2);
    const after = await passages(context);
    assert.deepEqual(after.map((p) => p.place), [1, 2, 3, 4, 5, 6, 7, 8]);
    assert.equal(await list(context).evaluate((l) => l.classList.contains("old")), false);
    for (const [k, p] of after.entries()) assert.deepEqual([String(p.place), p.cosine], table[k].slice(4), p.text);
    assert.deepEqual(after.filter((p) => p.followed).map((p) => [p.place, p.text]), [[2, "two shirts"]]);
    assert.deepEqual(table.map((r) => Number(r[4])), Array.from({ length: 14 }, (_, i) => i + 1), "the table is in the order of the second ranking");
    // A bar is as long as its cosine, and one below zero has none.
    const bars = await context.locator(".cx-bar > i").evaluateAll((all) => all.map((b) => b.getBoundingClientRect().width / (b.parentElement?.getBoundingClientRect().width ?? 1)));
    for (const [k, p] of after.entries()) assert.ok(Math.abs(bars[k] - Math.max(0, Number(p.cosine))) < 0.02, `the bar of ${p.text} is ${bars[k]} of its room`);
  });
});

test("a passage reads the text that is sent for it, in the list, by the keys and from the table", { skip: !BUNDLES }, async () => {
  await lesson(DESK, async (page, blocks) => {
    await both(blocks);
    const { context } = blocks;
    assert.equal(await read(context), IDLE);
    const shirts = `Sent to the model: ${BAG}two shirts. Its cosine is 0.677, and it comes 2nd of 14. By itself it came 12th, with 0.023.`;
    await rowsOf(context).nth(1).hover();
    assert.equal(await read(context), shirts);
    const table = context.locator(".cx-table tbody tr");
    assert.deepEqual([await litRows(rowsOf(context)), await litRows(table)], [[1], [1]], "its row in the list and in the table");
    await page.mouse.move(1, 1);
    assert.equal(await read(context), IDLE);
    // While the context comes in front, the list has the text that is about to be sent and the scores from before.
    await seek(context, 1);
    await rowsOf(context).nth(5).hover();
    assert.equal(await read(context), `Sent to the model: ${BAG}two shirts. By itself it came 12th of 14, with a cosine of 0.023.`);
    await page.mouse.move(1, 1);
    // In the first ranking the same passage is sent by itself. A text that ends with a full stop gets no second one.
    await seek(context, 0);
    await rowsOf(context).nth(5).hover();
    assert.equal(await read(context), "Sent to the model: two shirts. Its cosine to the question is 0.023, and it comes 12th of 14.");
    await rowsOf(context).nth(1).hover();
    assert.equal(await read(context), "Sent to the model: Phileas Fogg bet £20,000 that he can do it. Its cosine to the question is 0.384, and it comes 2nd of 14.");
    await page.mouse.move(1, 1);
    // The gap is no passage: pointing at it reads nothing, and the keys go over it.
    await rowsOf(context).nth(3).hover();
    assert.equal(await read(context), IDLE);
    await page.mouse.move(1, 1);
    await list(context).focus();
    for (const [key, place] of [["End", "14th"], ["ArrowUp", "13th"], ["ArrowUp", "12th"], ["ArrowUp", "11th"], ["ArrowUp", "3rd"], ["ArrowDown", "11th"]]) {
      await page.keyboard.press(key);
      assert.ok((await read(context)).includes(`it comes ${place} of 14.`), `${key}: ${await read(context)}`);
    }
    await page.keyboard.press("Escape");

    await seek(context, 2);
    for (const [box, rows, name] of [[list(context), rowsOf(context), "ranking"], [context.locator(".cx-scroll"), table, "passages"]] as [Locator, Locator, string][]) {
      await oneTableStop(page, box, name);
      await walkTable(page, box, rows, reading(context), name);
    }
    const { least, over } = await underHeadings(page, context.locator(".cx-scroll"), 13);
    assert.ok(least >= 0 && over < 0, `a row walked to is ${least} px under the headings, which begin ${over} px under the top of their box`);
    // A passage that is not in the list is read from the table.
    await table.last().scrollIntoViewIfNeeded();
    await table.last().hover();
    assert.ok((await read(context)).includes("it comes 14th of 14."), await read(context));
    assert.deepEqual(await litRows(rowsOf(context)), []);
  });
});

test("it plays by itself, and a row goes from its place in the first ranking to its place in the second", { skip: !BUNDLES }, async () => {
  await lesson({ width: 1280, height: 1000, reducedMotion: "no-preference" }, async (page, blocks) => {
    await both(blocks);
    const { context } = blocks;
    assert.equal(await frameCount(context), 3);
    const play = clockButton(context, "play");
    if ((await play.textContent()) === "Pause") await play.click();
    await seek(context, 1);
    await page.waitForTimeout(2200);
    // The move into the last frame, held halfway: the shirts are on their way up.
    await clockButton(context, "step").click();
    const [half, there] = await context.locator(".cx-list > table:not(.turbo-leaving) .cx-followed").evaluate((row) => {
      const top = (): number => row.getBoundingClientRect().top;
      const moves = row.getAnimations();
      if (!moves.length) throw new Error("the row does not move");
      for (const m of moves) {
        m.pause();
        m.currentTime = Number(m.effect?.getComputedTiming().duration) / 2;
      }
      const on = top();
      for (const m of moves) m.finish();
      return [on, top()];
    });
    assert.ok(half > there + 40, `the row is at ${half} px halfway and ends at ${there} px`);
    assert.equal(await counter(context).textContent(), "Frame 3 of 3");
  });
});

test("a row that leaves the list fades out, and a mouse at rest on a passage follows it to its new place", { skip: !BUNDLES }, async () => {
  await lesson({ width: 1280, height: 1000, reducedMotion: "no-preference" }, async (page, blocks) => {
    await run(blocks.blocks);
    await run(blocks.context);
    const { context } = blocks;
    const [ghost, moving] = [context.locator(".turbo-leaving"), (): Promise<boolean> => list(context).evaluate((l) => l.classList.contains("moving"))];
    await clockButton(context, "play").click();
    await seek(context, 0);
    await seek(context, 2);
    assert.deepEqual([await ghost.count(), await moving()], [0, false], "a jump puts the rows in place");
    const after = (await passages(context)).map((p) => p.text);
    await seek(context, 1);
    const before = (await ranking(context)).map((r) => (r === "gap" ? r : r.text));
    // The mouse is put on the shirts, and stays there while they go up.
    await rowsOf(context).nth(5).scrollIntoViewIfNeeded();
    await clockButton(context, "step").focus();
    await rowsOf(context).nth(5).hover();
    assert.deepEqual([await litRows(rowsOf(context)), (await read(context)).includes("> two shirts.")], [[5], true]);
    await page.keyboard.press("Enter");
    assert.equal(await ghost.getAttribute("aria-hidden"), "true");
    const left = await ghost.locator("tbody tr").evaluateAll((all) => all.flatMap((r, i) => ((r as HTMLElement).style.visibility === "hidden" ? [] : [i])));
    assert.deepEqual(left, before.flatMap((p, i) => (after.includes(p) ? [] : [i])), "the copy has the rows that leave, the gap among them, and no other");
    await ghost.waitFor({ state: "detached" });
    for (let i = 0; i < 60 && (await moving()); i++) await page.waitForTimeout(50);
    assert.equal(await moving(), false);
    await page.waitForTimeout(200);
    assert.deepEqual(await litRows(rowsOf(context)), [1], "the shirts are lit at their new place");
    assert.match(await read(context), /> two shirts\. Its cosine is 0\.677, and it comes 2nd of 14\./);
    // The mouse moves a little: it reads the row it is over now.
    const box = await rowsOf(context).nth(5).boundingBox();
    if (!box) throw new Error("the row has no box");
    await page.mouse.move(box.x + box.width / 2 + 5, box.y + box.height / 2 + 2);
    assert.deepEqual(await litRows(rowsOf(context)), [5]);
    assert.ok((await read(context)).includes("it comes 6th of 14."), await read(context));
  });
});

test("when the first block has run again the answer says it is of the old page, and another run reads the new one", { skip: !BUNDLES }, async () => {
  await lesson(DESK, async (_page, blocks) => {
    await both(blocks);
    const { blocks: first, context } = blocks;
    const stale = context.locator(".turbo-answer > .turbo-stale");
    assert.equal(await stale.count(), 0);
    await boxes(first).fill("# Tea\n\nThe Mad Hatter's party.\n\n- wine\n- butter\n\n| guest | seat |\n|---|---|\n| Dormouse | middle |");
    await run(first);
    assert.equal(await stale.textContent(), "The first block has run again since. Run this block again for its new graph.");
    await lineBoxes(context).fill("Who sits in the middle?");
    await run(context);
    assert.equal(await stale.count(), 0);
    assert.equal(await context.locator(".cx-query").textContent(), "Question: Who sits in the middle?");
    assert.match(await noteOf(context), /^4 passages from the graph, /);
    const table = await tableOf(context);
    assert.deepEqual(table.map((r) => r.slice(0, 2)).sort(), [["The Mad Hatter's party.", "Tea"], ["butter", "Tea"], ["wine", "Tea"], ["| Dormouse | middle |", "Tea"]].sort());
    assert.ok((await passages(context)).some((p) => p.text === "guest: Dormouse, seat: middle"), "the row is sent with the names of its columns");
    // Fewer passages than the list has room for: there is no gap.
    assert.equal((await ranking(context)).length, 4);
  });
});

test("a page with nothing around its passages has one ranking, and says why", { skip: !BUNDLES }, async () => {
  await lesson(DESK, async (_page, blocks) => {
    await both(blocks, "Tea is ready.\n\nThere is no wine.");
    const { context } = blocks;
    assert.equal(await frameCount(context), 1);
    assert.match((await narrations(context))[0], /^Each passage is embedded by itself\. .+ comes first\. Nothing on this page goes in front of a passage, so there is only one ranking\. Put a heading over the text and run both blocks again to see the second\.$/);
    assert.ok((await tableOf(context)).every((r) => r[1] === "" && r[2] === r[4] && r[3] === r[5]), "both rankings are the same");
  });
});

test("a passage in a quote has what is quoted around it in front, and a row with no words is no passage", { skip: !BUNDLES }, async () => {
  await lesson(DESK, async (_page, blocks) => {
    const text = "# The club\n\n> Mr. Fogg said:\n>\n> - in eighty days\n> - or sooner\n\n| | days |\n|---|---|\n| Suez | 7 |\n|  |  |";
    await both(blocks, text);
    const { context } = blocks;
    assert.deepEqual((await tableOf(context)).map((r) => r.slice(0, 2)).sort(), [
      ["Mr. Fogg said:", "The club"],
      ["in eighty days", "The club > Mr. Fogg said:"],
      ["or sooner", "The club > Mr. Fogg said:"],
      ["| Suez | 7 |", "The club"],
    ].sort());
    // A column whose heading has no words puts nothing in front of its cell.
    assert.ok((await passages(context)).some((p) => p.text === "Suez, days: 7"), JSON.stringify((await passages(context)).map((p) => p.text)));
  });
});

test("matching words in a heading and a passage are still two blocks", { skip: !BUNDLES }, async () => {
  await lesson(DESK, async (_page, blocks) => {
    await both(blocks, "# Shirts\n\nShirts\n\n#Laundry\n========\n\nSocks");
    assert.deepEqual((await tableOf(blocks.context)).map((r) => r.slice(0, 2)).sort(), [["Shirts", "Shirts"], ["Socks", "#Laundry"]]);
  });
});

for (const text of ["# Nothing but a title", "| Ship | Days |\n|---|---|"]) test("no passage to search in " + text, { skip: !BUNDLES }, async () => {
  await lesson(DESK, async (page, { blocks, context }) => {
    await boxes(blocks).fill(text);
    await run(blocks);
    const asked = sent(page);
    await press(context);
    assert.equal(await noteOf(context), "The page has no paragraph, nonempty data row or code, so there is nothing to search.");
    assert.equal(await context.locator(".cx-list").count(), 0);
    assert.equal(asked.includes("ModelInfer"), false, "nothing is embedded");
  });
});

test("a long page comes back in more than one window, and every line of it is ranked", { skip: !BUNDLES }, async () => {
  await lesson(DESK, async (page, blocks) => {
    LESSON.says("For a long document it returns one window of the text at a time, 16,000 bytes unless you ask for another size.");
    const items = Array.from({ length: 700 }, (_, i) => `- a cupboard with ${i + 1} jars of orange marmalade`);
    const text = ["# The well", "", ...items].join("\n");
    const bytes = new TextEncoder().encode(text).length;
    await boxes(blocks.blocks).fill(text);
    await run(blocks.blocks);
    const asked = sent(page);
    await run(blocks.context);
    await page.mouse.move(1, 1);
    assert.equal(asked.filter((c) => c === "InspectDocumentWindow").length, Math.ceil(bytes / 16_000), `${bytes} bytes`);
    assert.equal(asked.includes("AnalyzeDocumentProgressive"), false);
    assert.match(await noteOf(blocks.context), /^700 passages from the graph, /);
    const table = await tableOf(blocks.context);
    assert.equal(table.length, 700);
    assert.deepEqual(table.map((r) => r[0]).sort(), items.map((i) => i.slice(2)).sort(), "no line is cut where a window ends");
    assert.ok(table.every((r) => r[1] === "The well"));
  });
});

test("a zero vector cannot win a ranking, and the reader can correct the question or page", { skip: !BUNDLES }, async () => {
  await lesson(DESK, async (_page, blocks) => {
    const { context } = blocks;
    await both(blocks);
    await lineBoxes(context).fill("😶");
    await press(context);
    assert.match((await status(context).textContent()) ?? "", /vector for the question has no usable direction. Its cosine is undefined/);
    assert.equal(await context.locator(".cx-table").count(), 0);
    await lineBoxes(context).fill("Tea");
    await run(context);
    assert.ok((await passages(context)).length > 0);
    await boxes(blocks.blocks).fill("# Tea\n\n😶");
    await run(blocks.blocks);
    await press(context);
    assert.match((await status(context).textContent()) ?? "", /vector for passage 1 by itself has no usable direction/);
    assert.equal(await context.locator(".cx-table").count(), 0);
    await both(blocks, "# Tea\n\nTea and cake.");
    assert.equal((await passages(context))[0].text, "Tea and cake.");
  });
});

test("the question can be changed, and an empty one cannot be run", { skip: !BUNDLES }, async () => {
  await lesson(DESK, async (page, blocks) => {
    await both(blocks);
    const { context } = blocks;
    assert.equal(await lineBoxes(context).inputValue(), LESSON.runs[1].lines.get("query")?.[0]);
    const asked = sent(page);
    await lineBoxes(context).fill("  ");
    assert.equal(await context.locator("button.turbo-run").isDisabled(), true);
    assert.equal(await status(context).textContent(), "Write at least one line to run.");
    assert.deepEqual(asked, []);
    await lineBoxes(context).fill("How long does it take from Yokohama to San Francisco?");
    await run(context);
    assert.equal((await passages(context))[0].text, "From: Yokohama, To: San Francisco, Days: 22");
    // The first block still has its graph, so nothing is analyzed again.
    assert.deepEqual(asked, ["InspectDocumentWindow", "ModelInfer"]);
  });
});

test("on a phone the list and its context stay inside the block, and a tapped passage stays read", { skip: !BUNDLES }, async () => {
  await lesson({ width: 390, height: 844, reducedMotion: "reduce", touch: true }, async (page, { blocks, context }) => {
    for (const block of [blocks, context]) {
      await press(block);
      await block.locator(".turbo-clock").waitFor();
      await scrolled(page);
    }
    const [wide, inner] = await widths(page);
    assert.ok(wide <= inner, `the page is ${wide} px wide in a window of ${inner} px`);
    const row = rowsOf(context).nth(1);
    await row.scrollIntoViewIfNeeded();
    await row.tap();
    await page.waitForTimeout(300);
    assert.match(await read(context), /> two shirts\. Its cosine is 0\.677, /);
    assert.deepEqual(await litRows(rowsOf(context)), [1]);
    // The context of the shirts takes two lines. The parts that are left out are at its start, and the item is there whole.
    const shown = await row.locator(".cx-around").evaluate((around) => {
      const box = around.getBoundingClientRect();
      const parts = [...around.querySelectorAll(":scope > span > span")].map((s) => s.getBoundingClientRect());
      const inside = parts.map((p) => p.width > 0 && p.top > box.top - 2 && p.bottom < box.bottom + 2);
      return { lines: Math.round(box.height / Number.parseFloat(getComputedStyle(around).lineHeight)), inside };
    });
    assert.deepEqual(shown, { lines: 2, inside: [false, true, true] });
    // Nothing under the list moves from frame to frame, and no text hangs out of its row.
    const seen = new Set<string>();
    for (let f = 0; f < 3; f++) {
      await seek(context, f);
      seen.add(
        await context.locator(".cx-stage").evaluate((s) => {
          const top = s.getBoundingClientRect().top;
          return [".cx-list", ".turbo-clock", ".vt-reads-box"].map((c) => Math.round((s.querySelector(c)?.getBoundingClientRect().top ?? 0) - top)).join(" ") + ` ${Math.round(s.getBoundingClientRect().height)}`;
        }),
      );
      const over = await rowsOf(context).evaluateAll((all) => all.flatMap((r) => [...r.children]).filter((c) => c.scrollWidth > c.clientWidth + 1).length);
      assert.equal(over, 0, `cells whose text hangs out in frame ${f + 1}`);
    }
    assert.equal(seen.size, 1, [...seen].join(" | "));
  });
});

test("a graph replaced during a search marks the late ranking as stale", { skip: !BUNDLES }, async () => {
  await lesson(DESK, async (page, { blocks, context }) => {
    await run(blocks);
    await page.route("**/InspectDocumentWindow", async (route) => {
      await boxes(blocks).fill("# Tea\n\nThe Mad Hatter's party.");
      await run(blocks);
      await route.continue();
    }, { times: 1 });
    await run(context);
    assert.match(await noteOf(context), /^14 passages /);
    assert.equal(await context.locator(".turbo-stale").count(), 1);
    await run(context);
    assert.equal(await context.locator(".turbo-stale").count(), 0);
  });
});
