// The lesson "Dependency parsing", its `run parse` blocks, in a real
// browser: what is sent, the table of heads and relations, the arcs and
// the tree they make, at any width, and what a reader can point at. The
// server has the small test model with the lesson's kind of head; what
// its answers are replaced by, and why, is in trees-page.ts.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fromBinary } from "@bufbuild/protobuf";
import type { Locator, Page } from "playwright";
import { AnalyzePipelineRequestSchema } from "../src/gen/turbo_analysis_pb.js";
import { meaningOf } from "../src/viz/deptree.js";
import { CAUGHT, DETECTIVE, JACK, MARRIED, MASTS, OLD, STORY, TELESCOPE, WAS_CAUGHT, WON, type Written } from "../test/treefixture.js";
import { boxes, calls, changed, clockButton, counter, firstScreen, frameCount, htmlTable, litRows, message, narrations, oneTableStop, outsideBlocks, pictureLeft, press, run, seek, status, tabStops, ticked, walkTable, widths, type Opened } from "./lesson-page.js";
import { ANALYZE, LESSON, NAME, onLesson, parsed, picture, read, reading, rowsOf, seen, SMALL, stackOf, STEPS, tableBox, textOf, withTrees, type Blocks } from "./trees-page.js";

const DESK = { width: 1280, height: 1000, reducedMotion: "reduce" } as const;
const PHONE = { width: 390, height: 844, reducedMotion: "reduce" } as const;
const TREES: readonly Written[] = [DETECTIVE, TELESCOPE, MASTS, OLD, ...STORY];

const stack = () => stackOf({ models: [SMALL] });
/** The lesson with the answers of the small model, or with the trees of the lesson's parser in their place. */
const lesson = async (o: Opened, trees: readonly Written[] | null, body: (page: Page, blocks: Blocks) => Promise<void>): Promise<void> =>
  onLesson((await stack()).url, o, async (page, blocks) => {
    if (trees) await withTrees(page, trees);
    await body(page, blocks);
  });

const words = (block: Locator): Locator => picture(block).locator(".dp-word");
const label = (block: Locator, i: number): Locator => picture(block).locator(`.dp-label[data-word="${i}"]`);
const word = (block: Locator, i: number): Locator => picture(block).locator(`.dp-word[data-word="${i}"]`);
/** The words that have the class `cls`: `main`, `in` or `head`. */
const marked = (block: Locator, cls: string): Promise<number[]> => words(block).evaluateAll((all, c) => all.flatMap((w, i) => (w.classList.contains(c) ? [i] : [])), cls);

interface Put {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

/** Where each part `what` of the picture is, in px from the picture's own corner. */
const places = async (block: Locator, what: string): Promise<Put[]> => {
  // The picture finds everything its place once it knows how much room it has.
  await picture(block).locator(".dp-field[style]").waitFor();
  return picture(block).evaluate((p, part) => {
    const { left, top } = p.getBoundingClientRect();
    return [...p.querySelectorAll(part)].filter((e) => e.checkVisibility()).map((e) => {
      const b = e.getBoundingClientRect();
      return { left: b.left - left, top: b.top - top, right: b.right - left, bottom: b.bottom - top };
    });
  }, what);
};
/** The first `a` over `b`, or null when no two of these places overlap. */
function overlap(all: readonly Put[]): string | null {
  for (const [i, a] of all.entries()) for (const [k, b] of all.entries()) if (i < k && Math.min(a.right, b.right) - Math.max(a.left, b.left) > 0.5 && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 0.5) return `${i} over ${k}`;
  return null;
}
/** The words that the box `what` goes round: those with their middle in it. */
const inside = async (block: Locator, what: string): Promise<number[]> => {
  const [box] = await places(block, what);
  if (!box) return [];
  return (await places(block, ".dp-name")).flatMap((w, i) => ((w.left + w.right) / 2 > box.left && (w.left + w.right) / 2 < box.right && (w.top + w.bottom) / 2 > box.top && (w.top + w.bottom) / 2 < box.bottom ? [i] : []));
};
const heads = ([, arcs]: Written): (number | null)[] => arcs.split(" ").map((a) => Number(a.split("/")[0]) - 1).map((h) => (h < 0 ? null : h));
/** How many arcs lead from each word up to the root. */
const depths = (its: readonly (number | null)[]): number[] => its.map((_, i) => {
  let deep = 0;
  for (let at = its[i]; at !== null; at = its[at]) deep++;
  return deep;
});

for (const [name, size] of [["desktop", { width: 1280, height: 800 }], ["phone", PHONE]] as [string, Opened][])
  for (const colorScheme of ["light", "dark"] as const)
    test(`the lesson opens with its four run blocks, no error and no sideways scroll (${name}, ${colorScheme})`, async () => {
      await lesson({ ...size, colorScheme, reducedMotion: "reduce" }, TREES, async (page, blocks) => {
        if (name === "desktop") {
          const { top, bottom, room, scrollY, high } = await firstScreen(page, blocks.detective);
          assert.equal(scrollY, 0);
          assert.ok(top > 0 && bottom + room <= high, `the first Run button ends at ${bottom} px, with ${room} px for the line about the devices, in a window of ${high} px`);
        }
        for (const block of [blocks.detective, blocks.telescope, blocks.story, blocks.old]) {
          assert.equal(await block.getAttribute("data-turbo-live"), "on");
          await run(block);
          assert.equal(await clockButton(block, "step").isDisabled(), true, "reduced motion opens on the last frame");
        }
        const [wide, inner] = await widths(page);
        assert.ok(wide <= inner, `the page is ${wide} px wide in a window of ${inner} px`);
        assert.deepEqual(await outsideBlocks(page), []);
      });
    });

test("a run sends the text once, its lines joined, with the steps that end in the parser's", async () => {
  await lesson(DESK, null, async (page, { detective, telescope, story }) => {
    const asked = calls(page, ANALYZE);
    for (const [k, block] of [detective, telescope].entries()) {
      await run(block);
      assert.equal(asked.count(), k + 1);
      const request = fromBinary(AnalyzePipelineRequestSchema, message(asked.bodies[k], true));
      assert.deepEqual([request.text, request.model], [textOf(k), NAME]);
      // The small model gives the parts of speech too, so they are asked for.
      assert.deepEqual(request.steps, [...STEPS, "turbo-tagger:pos"]);
    }
    // Its trees mean nothing, and the story may have no triple in them: the call is made all the same.
    await press(story);
    assert.equal(fromBinary(AnalyzePipelineRequestSchema, message(asked.bodies[2], true)).text, textOf(2));
  });
});

test("the table has each word of the answer with its own head and relation", async () => {
  await lesson(DESK, null, async (_page, { detective }) => {
    for (const text of [textOf(0), "Two geese crossed the wide Danube at dawn, and a small boat followed them home."]) {
      await boxes(detective).fill(text);
      await run(detective);
      const want = await parsed((await stack()).url, NAME, text, [...STEPS, "turbo-tagger:pos"]);
      const rows = await htmlTable(detective.locator(".dp-table"));
      assert.deepEqual(rows.map((r) => [r[0], r[1], r[3], r[4], r[5]]), want.map((w) => [String(w.word + 1), w.written, w.head === null ? "none" : `${want[w.head].written} (${w.head + 1})`, w.relation, meaningOf(w.relation)]));
      assert.ok(rows.every((r) => r[2] !== ""), "a part of speech for each word");
      assert.deepEqual(await picture(detective).locator(".dp-name").allTextContents(), want.map((w) => w.written));
      assert.deepEqual(await picture(detective).locator(".dp-label").allTextContents(), want.map((w) => w.relation));
    }
  });
});

test("the arcs come nearest first, then the sentence hangs from its root, and the words only go down", async () => {
  await lesson(DESK, TREES, async (_page, { detective }) => {
    await run(detective);
    assert.deepEqual(await narrations(detective), [
      "The sentence has 9 words. For each one the parser looks for its head, the word it belongs to.",
      "An arc goes from each head to the word that belongs to it. Here 5 words belong to a neighbour, such as “The” to “detective” and “who” to “followed”.",
      "The other 3 arcs are longer. The longest joins “arrested” and “detective”, with 3 words in between.",
      "Only “arrested” has no head. It is the root of the sentence.",
      "Pick the sentence up by its root, and every other word hangs from its head.",
      "The subject of “arrested” hangs on the arc nsubj: “The detective who followed Fogg”. Its object hangs on obj: “him”.",
    ]);
    const its = heads(DETECTIVE);
    const near = its.flatMap((h, i) => (h !== null && Math.abs(h - i) === 1 ? [i] : []));
    const far = its.flatMap((h, i) => (h !== null && Math.abs(h - i) > 1 ? [i] : []));
    const all = its.map((_, i) => i);
    const shown = [[], near, [...near, ...far].sort((a, b) => a - b), all, all, all];
    const rows: Put[][] = [];
    const sizes = new Set<string>();
    for (let f = 0; f < 6; f++) {
      await seek(detective, f);
      assert.deepEqual([await seen(detective, ".dp-label"), await seen(detective, ".dp-arc")], [shown[f], shown[f]], `the arcs of frame ${f + 1}`);
      rows.push(await places(detective, ".dp-word"));
      const box = await picture(detective).boundingBox();
      sizes.add(`${box?.width} by ${box?.height}`);
    }
    assert.equal(sizes.size, 1, `the picture keeps its size: ${[...sizes].join(", ")}`);
    // In a line, the words have one height and the order of the sentence.
    assert.equal(new Set(rows[0].map((w) => Math.round(w.top))).size, 1);
    assert.ok(rows[0].every((w, i) => i === 0 || w.left > rows[0][i - 1].right - 1), "the words are in the order of the sentence");
    for (const f of [1, 2, 3]) assert.deepEqual(rows[f], rows[0], `no word moves in frame ${f + 1}`);
    // As a tree, each word is under the word it stood at, on the level of its depth.
    const tree = rows[4];
    assert.deepEqual(rows[5], tree);
    tree.forEach((w, i) => assert.ok(Math.abs(w.left - rows[0][i].left) < 1, `word ${i + 1} stays where it is along the sentence`));
    const deep = depths(its);
    const levels = [...new Set(deep)].sort((a, b) => a - b).map((d) => tree.filter((_, i) => deep[i] === d).map((w) => Math.round(w.top)));
    levels.forEach((tops, d) => assert.equal(new Set(tops).size, 1, `the words ${d} arcs from the root have one height`));
    assert.ok(levels.every((tops, d) => d === 0 || tops[0] > levels[d - 1][0] + 30), "a word is lower than its head");
  });
});

test("the last frame has a box round the subject and one round the object", async () => {
  await lesson(DESK, TREES, async (_page, { detective, telescope, old }) => {
    await run(detective);
    assert.deepEqual([await inside(detective, ".dp-box[data-role=subject]"), await inside(detective, ".dp-box[data-role=object]")], [[0, 1, 2, 3, 4], [6]]);
    assert.deepEqual(await picture(detective).locator(".dp-boxes .dp-box").allTextContents(), ["subject", "object"]);
    await seek(detective, 4);
    assert.equal(await picture(detective).locator(".dp-boxes .dp-box").count(), 0);
    await run(telescope);
    assert.deepEqual([await inside(telescope, ".dp-box[data-role=subject]"), await inside(telescope, ".dp-box[data-role=object]")], [[0], [2, 3]]);
    // The old man has no subject and no object under it, only a phrase.
    await run(old);
    assert.deepEqual(await picture(old).locator(".dp-boxes .dp-box").allTextContents(), ["phrase"]);
    assert.deepEqual(await inside(old, ".dp-box[data-role=phrase]"), [3, 4]);
  });
});

test("in a passive sentence the boxes have the names of its own relations, and the one who did it has the colour of a subject", async () => {
  await lesson(DESK, [CAUGHT, WAS_CAUGHT], async (_page, { detective }) => {
    const colour = (role: string): Promise<string> => picture(detective).locator(`.dp-boxes .dp-box[data-role="${role}"]`).evaluate((b) => getComputedStyle(b).borderTopColor);
    const active: Record<string, string> = {};
    await boxes(detective).fill(CAUGHT[0]);
    await run(detective);
    for (const role of ["subject", "object"]) active[role] = await colour(role);
    await boxes(detective).fill(WAS_CAUGHT[0]);
    await run(detective);
    assert.deepEqual(await picture(detective).locator(".dp-boxes .dp-box").allTextContents(), ["passive subject", "agent"]);
    assert.deepEqual([await inside(detective, `.dp-box[data-role="passive subject"]`), await inside(detective, ".dp-box[data-role=agent]")], [[0, 1], [4, 5, 6]]);
    // Each of the two has the colour it has when the police caught the robber.
    assert.notEqual(active.subject, active.object);
    assert.deepEqual([await colour("agent"), await colour("passive subject")], [active.subject, active.object]);
  });
});

test("a small tree starts where a big one does, right under the sentence that is said of it", async () => {
  await lesson(DESK, [DETECTIVE, WON], async (_page, { detective }) => {
    const top = async (text: string, root: number): Promise<number> => {
      await boxes(detective).fill(text);
      await run(detective);
      return Math.round((await places(detective, ".dp-word"))[root].top);
    };
    assert.equal(await top(WON[0], 1), await top(DETECTIVE[0], 5));
  });
});

test("the frame of the tree says how it stands: hanging in a row, and growing to the right in a column", async () => {
  const [ROW, COLUMN] = ["Pick the sentence up by its root, and every other word hangs from its head.", "Each word moves to the right of its head, and the root stays at the left."];
  await lesson(DESK, TREES, async (page, { detective }) => {
    await run(detective);
    const says = async (): Promise<string> => (await narrations(detective))[4];
    assert.equal(await says(), ROW);
    await seek(detective, 4);
    // The window is made narrow while the frame is shown, and wide again.
    for (const [width, column, want] of [[390, true, COLUMN], [1280, false, ROW]] as const) {
      await page.setViewportSize({ width, height: 1000 });
      await picture(detective).and(page.locator(column ? ".dp-column" : ":not(.dp-column)")).waitFor();
      await page.waitForFunction(([b, text]) => (b as Element).querySelector(".turbo-stage")?.textContent?.includes(text as string), [await detective.elementHandle(), want] as const, { timeout: 10_000 });
      assert.equal(await says(), want);
      await seek(detective, 4);
    }
  });
});

/** The 20 words that a sentence of the lesson's own story and one more clause have. */
const LONG: Written = [
  "The detective who followed Fogg around the world arrested him in Liverpool because he took him for a bank robber.",
  "2/det 9/nsubj 4/nsubj 2/acl:relcl 4/obj 8/case 8/det 4/obl 0/root 9/obj 12/case 9/obl 15/mark 15/nsubj 9/advcl 15/obj 20/case 20/det 20/compound 15/obl",
];

test("at any width the words are apart, their arcs end at them and nothing leaves the picture", async () => {
  for (const sentence of [DETECTIVE, LONG, JACK, WON, MARRIED]) {
    await lesson(DESK, [sentence], async (page, { detective }) => {
      await boxes(detective).fill(sentence[0]);
      await run(detective);
      const its = heads(sentence);
      const columns: boolean[] = [];
      for (const width of [1280, 700, 390]) {
        await page.setViewportSize({ width, height: 1000 });
        await page.waitForTimeout(250);
        const column = await picture(detective).evaluate((p) => p.classList.contains("dp-column"));
        columns.push(column);
        for (let f = 0; f < (await frameCount(detective)); f++) {
          await seek(detective, f);
          const at = `${sentence[0].split(" ").length} words, ${width} px, frame ${f + 1}`;
          const names = await places(detective, ".dp-word");
          assert.equal(overlap(names), null, `${at}: words`);
          assert.equal(overlap([...names, ...(await places(detective, ".dp-label"))]), null, `${at}: words and labels`);
          const room = await picture(detective).evaluate((p) => [p.clientWidth, p.clientHeight]);
          for (const [i, w] of names.entries()) assert.ok(w.left > -1 && w.right < room[0] + 1 && w.top > -1 && w.bottom < room[1] + 1, `${at}: word ${i + 1} is in the picture`);
          // Each arc's line starts at the head and its tip is at the word, or at the name of the relation over it.
          const off = await picture(detective).evaluate(
            (p, heads) => {
              const near = (part: string, i: number, { x, y }: DOMPoint): number => {
                const b = (p.querySelector(`.${part}[data-word="${i}"]`) as Element).getBoundingClientRect();
                return Math.hypot(Math.max(b.left - x, 0, x - b.right), Math.max(b.top - y, 0, y - b.bottom));
              };
              return Math.max(
                ...[...p.querySelectorAll<SVGPathElement>(".dp-line")].map((line, i) => {
                  const m = line.getScreenCTM() as DOMMatrix;
                  const point = (n: number): DOMPoint => line.getPointAtLength(n).matrixTransform(m);
                  const [from, to] = [point(0), point(line.getTotalLength())];
                  const head = heads[i];
                  return Math.max(Math.min(near("dp-word", i, to), near("dp-label", i, to)), head === null ? 0 : near("dp-word", head, from));
                }),
              );
            },
            its,
          );
          assert.ok(off < 6, `${at}: an arc ends ${off} px from its word`);
        }
        const [wide, inner] = await widths(page);
        assert.ok(wide <= inner, `the page is ${wide} px wide in a window of ${inner} px`);
      }
      assert.deepEqual([columns[0], columns[2]], [sentence === LONG || sentence === JACK, sentence !== WON && sentence !== MARRIED], "a sentence that fits is a row, and a longer one has one word to a line");
    });
  }
});

test("a word of 200 letters is cut in the picture and in the tabs, and the page keeps its width", async () => {
  const long = "a".repeat(200);
  await lesson(DESK, null, async (page, { detective, telescope }) => {
    await boxes(detective).fill(`Fogg saw ${long} there.`);
    await run(detective);
    await boxes(telescope).fill(`Fogg saw ${long} there.\nHe left.`);
    await run(telescope);
    for (const width of [1280, 390]) {
      await page.setViewportSize({ width, height: 1000 });
      await page.waitForTimeout(250);
      const room = await picture(detective).evaluate((p) => p.clientWidth);
      for (const part of [".dp-word", ".dp-label"]) for (const { left, right } of await places(detective, part)) assert.ok(left > -1 && right < room + 1, `${width} px: from ${left} to ${right} px in a picture of ${room} px`);
      const [wide, inner] = await widths(page);
      assert.ok(wide <= inner, `the page is ${wide} px wide in a window of ${inner} px`);
    }
    await word(detective, 2).hover();
    assert.ok((await read(detective)).startsWith(`“${long}”`), "the reading line has the whole word");
  });
});

test("each sentence has a tab, and turning to one shows its tree at once", async () => {
  await lesson({ ...DESK, reducedMotion: "no-preference" }, TREES, async (page, { telescope }) => {
    await run(telescope);
    const tabs = telescope.getByRole("tab");
    assert.deepEqual(await tabs.allTextContents(), ["Fogg saw the ship with his telescope.", "Fogg saw the ship with two masts."]);
    const chosen = (): Promise<(string | null)[]> => tabs.evaluateAll((all) => all.map((t) => t.getAttribute("aria-selected")));
    assert.deepEqual(await chosen(), ["true", "false"]);
    await tabs.nth(1).click();
    assert.deepEqual(await chosen(), ["false", "true"]);
    assert.equal(await counter(telescope).textContent(), "Frame 6 of 6");
    assert.equal(await picture(telescope).getAttribute("data-stage"), "phrases");
    assert.deepEqual(await picture(telescope).locator(".dp-name").allTextContents(), ["Fogg", "saw", "the", "ship", "with", "two", "masts"]);
    assert.deepEqual(await inside(telescope, ".dp-box[data-role=object]"), [2, 3, 4, 5, 6], "the masts are the ship's");
    assert.deepEqual((await htmlTable(telescope.locator(".dp-table"))).map((r) => r[2]), ["saw (2)", "none", "ship (4)", "saw (2)", "masts (7)", "masts (7)", "ship (4)"]);
    // A click on the tab that is chosen leaves the figure as it is.
    await seek(telescope, 2);
    await tabs.nth(1).click();
    assert.equal(await counter(telescope).textContent(), "Frame 3 of 6");
    // The tabs are one stop of the Tab key, and the arrow keys turn them.
    assert.equal(await tabStops(telescope.getByRole("tablist")), 1);
    await page.keyboard.press("ArrowLeft");
    assert.deepEqual(await chosen(), ["true", "false"]);
    assert.deepEqual(await inside(telescope, ".dp-box[data-role=object]"), [2, 3], "and the telescope is not");
    const panel = telescope.getByRole("tabpanel");
    assert.equal(await panel.getAttribute("aria-labelledby"), await tabs.nth(0).getAttribute("id"));
  });
});

test("a word reads its head, its relation and its phrase, under the pointer, by the keys and from the table", async () => {
  await lesson(DESK, TREES, async (page, { detective }) => {
    await run(detective);
    await page.mouse.move(1, 1);
    const idle = await read(detective);
    assert.equal(idle, "Point at a word to see its head and the words under it.");
    await word(detective, 1).hover();
    const ofDetective = await read(detective);
    assert.equal(ofDetective, "“detective” belongs to “arrested” by the relation nsubj: the subject. With the words under it: “The detective who followed Fogg”.");
    assert.deepEqual([await marked(detective, "main"), await marked(detective, "in"), await marked(detective, "head"), await litRows(rowsOf(detective))], [[1], [0, 1, 2, 3, 4], [5], [1]]);
    assert.deepEqual(await inside(detective, ".dp-under"), [0, 1, 2, 3, 4], "a dashed line goes round the phrase, outside of the box that the frame has there");
    // Its label reads the same, and a phrase with no box gets a dashed one.
    await page.mouse.move(1, 1);
    await label(detective, 1).hover();
    assert.equal(await read(detective), ofDetective);
    await word(detective, 8).hover();
    assert.equal(await read(detective), "“Liverpool” belongs to “arrested” by the relation obl: a further detail, such as when, where, how, why or with whom. With the words under it: “in Liverpool”.");
    assert.deepEqual(await inside(detective, ".dp-under"), [7, 8]);
    await page.mouse.move(1, 1);
    assert.deepEqual([await read(detective), await litRows(rowsOf(detective))], [idle, []]);

    // The keys: one Tab stop; Left and Right along the sentence, Up to the head and Down to the first word under it.
    assert.equal(await tabStops(picture(detective)), 1);
    await picture(detective).focus();
    const at = async (key: string): Promise<number[]> => (await page.keyboard.press(key), marked(detective, "main"));
    for (const [key, want] of [["ArrowRight", 0], ["ArrowRight", 1], ["ArrowUp", 5], ["ArrowUp", 5], ["ArrowDown", 1], ["ArrowDown", 0], ["End", 8], ["ArrowRight", 8], ["ArrowDown", 7], ["ArrowLeft", 6], ["Home", 0], ["ArrowRight", 1]] as [string, number][]) assert.deepEqual(await at(key), [want], key);
    assert.equal(await read(detective), ofDetective);
    assert.deepEqual([await at("Escape"), await read(detective)], [[], idle]);

    await walkTable(page, tableBox(detective), rowsOf(detective), reading(detective), "words");
    await oneTableStop(page, tableBox(detective), "words");
    await pictureLeft(page, picture(detective), tableBox(detective), rowsOf(detective), reading(detective), "words");
  });
  await lesson(PHONE, TREES, async (page, { detective }) => {
    await run(detective);
    // One word to a line: Up and Down walk the sentence, Left goes to the head and Right to the first word under it.
    await picture(detective).focus();
    for (const [key, want] of [["ArrowDown", 0], ["ArrowDown", 1], ["ArrowLeft", 5], ["ArrowRight", 1], ["ArrowUp", 0]] as [string, number][]) {
      await page.keyboard.press(key);
      assert.deepEqual(await marked(detective, "main"), [want], key);
    }
  });
});

test("a word that a finger tapped is still read after Back, and Escape lets go of it", async () => {
  await lesson({ ...PHONE, touch: true }, TREES, async (page, { detective }) => {
    await run(detective);
    const idle = await read(detective);
    await word(detective, 4).tap();
    const reads = await read(detective);
    assert.ok(reads.startsWith("“Fogg”"), reads);
    await clockButton(detective, "back").tap();
    assert.deepEqual([await read(detective), await marked(detective, "main")], [reads, [4]]);
    // A tap goes over what the keys had walked to, and the keys go on from it.
    await picture(detective).focus();
    await page.keyboard.press("Home");
    await word(detective, 4).tap();
    await clockButton(detective, "step").tap();
    assert.equal(await read(detective), reads);
    await word(detective, 4).tap();
    await page.keyboard.press("ArrowDown");
    assert.deepEqual(await marked(detective, "main"), [5]);
    await word(detective, 4).tap();
    await page.keyboard.press("Escape");
    assert.deepEqual([await read(detective), await marked(detective, "main")], [idle, []]);
  });
});

test("the story plays by itself, and a move cut short leaves every word in its place", async () => {
  await lesson({ ...DESK, reducedMotion: "no-preference" }, TREES, async (page, { detective }) => {
    await run(detective);
    assert.equal(await frameCount(detective), 6);
    const play = clockButton(detective, "play");
    assert.equal(await play.textContent(), "Pause");
    if ((await counter(detective).textContent()) === "Frame 1 of 6") await ticked(detective, "Frame 1 of 6", 20_000);
    await play.click();
    await seek(detective, 4);
    const tree = await places(detective, ".dp-word");
    await seek(detective, 3);
    const line = await places(detective, ".dp-word");
    // The sentence is picked up: the root is on its way before the words that hang from it.
    await clockButton(detective, "step").click();
    await page.waitForFunction(([p, top]) => {
      const y = (i: number): number => (p as Element).querySelector(`.dp-word[data-word="${i}"]`)!.getBoundingClientRect().top - (p as Element).getBoundingClientRect().top;
      return Math.abs(y(5) - (top as number)) > 2;
    }, [await picture(detective).elementHandle(), line[5].top] as const, { polling: "raf", timeout: 10_000 });
    await clockButton(detective, "back").click();
    assert.deepEqual(await places(detective, ".dp-word"), line, "Back puts the sentence down at once");
    await clockButton(detective, "step").click();
    await seek(detective, 5);
    assert.deepEqual(await places(detective, ".dp-word"), tree);
    assert.deepEqual(await seen(detective, ".dp-label"), [0, 1, 2, 3, 4, 5, 6, 7, 8]);
    assert.ok((await picture(detective).locator(".dp-label").evaluateAll((all) => all.map((l) => getComputedStyle(l).opacity))).every((o) => o === "1"));
  });
});

test("a word held while the sentence is picked up has its box when it is there, and pointing leaves the boxes of the last frame open", async () => {
  await lesson({ ...DESK, reducedMotion: "no-preference" }, TREES, async (page, { detective }) => {
    await run(detective);
    if ((await clockButton(detective, "play").textContent()) === "Pause") await clockButton(detective, "play").click();
    await seek(detective, 3);
    await picture(detective).focus();
    await page.keyboard.press("ArrowRight");
    await page.keyboard.press("ArrowRight");
    assert.deepEqual([await marked(detective, "main"), await inside(detective, ".dp-under")], [[1], [0, 1, 2, 3, 4]]);
    const hidden = await detective.evaluate((b) => {
      b.querySelector<HTMLButtonElement>(".turbo-step")?.click();
      return (b.querySelector(".dp-under") as HTMLElement).hidden;
    });
    assert.equal(hidden, true, "no box stands where the phrase was");
    await picture(detective).locator(".dp-under:not([hidden])").waitFor();
    const tree = await inside(detective, ".dp-under");
    assert.deepEqual([tree, await marked(detective, "main")], [[0, 1, 2, 3, 4], [1]]);
    // The boxes of the subject and the object open, and the keys walk on meanwhile.
    const open = await detective.evaluate((b) => {
      b.querySelector<HTMLButtonElement>(".turbo-step")?.click();
      const box = b.querySelector(".dp-boxes .dp-box") as HTMLElement;
      const moves = box.getAnimations();
      for (const m of moves) m.pause();
      b.querySelector(".dp-picture")?.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
      return [box.isConnected, moves.length, box.getAnimations().length];
    });
    assert.deepEqual([open, await marked(detective, "main")], [[true, 1, 1], [2]]);
  });
});

test("a text that is too long, one with no word, and an answer that is no tree are refused in words", async () => {
  await lesson(DESK, null, async (_page, { detective }) => {
    for (const [text, says] of [
      ["so ".repeat(33).trim(), "a sentence has 33 words, and this block draws at most 32"],
      [Array.from({ length: 9 }, (_, i) => `Fogg saw ship ${i + 1}.`).join("\n"), "the text has 9 sentences, and this block draws at most 8"],
      ["?!", "the text has no word in it"],
    ]) {
      await boxes(detective).fill(text);
      await press(detective);
      assert.ok(((await status(detective).textContent()) ?? "").includes(says), (await status(detective).textContent()) ?? "");
    }
    await boxes(detective).fill("so ".repeat(32).trim());
    await run(detective);
    assert.equal(await words(detective).count(), 32);
  });
  await lesson(DESK, null, async (page, { detective }) => {
    // Two words that are each other's heads.
    await changed(page, (typed) => {
      for (const a of typed.layers.find((l) => l.id === "turbo:dependencies")?.annotations ?? []) if (a.value.case === "dependency" && a.value.value.targetIndex < 2) a.value.value.headIndex = 1 - a.value.value.targetIndex;
    });
    await press(detective);
    assert.ok(((await status(detective).textContent()) ?? "").includes("the heads of a sentence do not make a tree"), (await status(detective).textContent()) ?? "");
  });
});

test("without a parser on the server the blocks are off with the reason, and show their pictures", async () => {
  await onLesson(process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080", DESK, async (_page, blocks) => {
    for (const [k, block] of [blocks.detective, blocks.telescope, blocks.story, blocks.old].entries()) {
      assert.equal(await block.getAttribute("data-turbo-live"), "off");
      assert.equal(await block.locator("button.turbo-run").isDisabled(), true);
      assert.ok(await block.locator("img").evaluate((i) => (i as HTMLImageElement).complete && (i as HTMLImageElement).naturalWidth > 600), "the picture is there");
      assert.ok(((await block.textContent()) ?? "").includes(LESSON.captions[k]));
    }
  });
});
