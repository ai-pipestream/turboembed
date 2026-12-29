// The lesson "Dependency parsing", its `run triples` block, in a real
// browser: the rows that the trees of a story make, how the figure fills
// them from the text, and what a reader can point at. The server has the
// small test model, whose answers get the trees of the lesson's own
// parser (trees-page.ts says why).

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Locator, Page } from "playwright";
import { CAUGHT, STORY, WAS_CAUGHT, type Written } from "../test/treefixture.js";
import { boxes, clockButton, counter, frameCount, htmlTable, litRows, narrations, oneTableStop, pictureLeft, press, run, seek, status, tabStops, walkTable, widths, type Opened } from "./lesson-page.js";
import { onLesson, picture, read, reading, rowsOf, SMALL, stackOf, tableBox, withTrees } from "./trees-page.js";

const DESK = { width: 1280, height: 1000, reducedMotion: "reduce" } as const;
const PHONE = { width: 390, height: 844, reducedMotion: "reduce" } as const;
const IDLE = "Point at a row to see the arcs it was made from.";

/** The block of the story, with `trees` as the server's answer. */
const lesson = async (o: Opened, trees: readonly Written[], body: (page: Page, story: Locator) => Promise<void>): Promise<void> =>
  onLesson((await stackOf({ models: [SMALL] })).url, o, async (page, { story }) => {
    await withTrees(page, trees);
    await body(page, story);
  });

/** The rows of the story as the lesson states them, and what kind of verb makes each. */
const ROWS: readonly (readonly [string, string, string, string])[] = [
  ["Phileas Fogg", "bet", "half his fortune", "own"],
  ["A detective", "took", "him", "own"],
  ["A detective", "followed", "him", "shared"],
  ["Passepartout", "rescued", "a young widow, Aouda", "own"],
  ["The detective", "arrested", "Fogg", "own"],
  ["the police", "caught", "The real robber", "passive"],
  ["Aouda", "married", "Fogg", "own"],
];
/** The words of the story that belong to each of them, by their numbers in the text: who, the verb and what. */
const WORDS: readonly (readonly [number[], number, number[]])[] = [
  [[0, 1], 2, [3, 4, 5]],
  [[12, 13], 14, [15]],
  [[12, 13], 21, [22]],
  [[25], 26, [27, 28, 29, 30]],
  [[31, 32], 33, [34]],
  [[44, 45], 42, [37, 38, 39]],
  [[48], 49, [50]],
];
/** The rows that have their phrases in each of the six frames, and before those only the verbs. */
const FILLED: readonly (readonly string[])[] = [[], [], ["own"], ["own", "shared"], ["own", "shared", "passive"], ["own", "shared", "passive"]];

const row = (block: Locator, k: number): Locator => picture(block).locator(`.svo-row[data-row="${k}"]`);
const word = (block: Locator, i: number): Locator => picture(block).locator(`.svo-w[data-word="${i}"]`);
const sorted = (all: Iterable<number>): number[] => [...new Set(all)].sort((a, b) => a - b);
/** The words of the text marked as `part`, by their numbers. */
const marked = (block: Locator, part: string): Promise<number[]> => picture(block).locator(`.svo-w[data-word][data-part="${part}"]`).evaluateAll((all) => all.map((w) => Number(w.getAttribute("data-word"))));
/** The words of the text that are lit, and the rows of the picture. */
const lit = (block: Locator): Promise<[number[], number[]]> =>
  picture(block).evaluate((p) => {
    const numbers = (what: string, key: string): number[] => [...p.querySelectorAll(what)].map((e) => Number(e.getAttribute(key)));
    return [numbers(".svo-w[data-word].lit", "data-word"), numbers(".svo-row.lit", "data-row")];
  });
const wordsOf = (k: number): number[] => sorted([...WORDS[k][0], WORDS[k][1], ...WORDS[k][2]]);
/** The cells of the picture that can be seen, row by row: `null` for one that is still empty. */
const cells = (block: Locator): Promise<(string | null)[][]> =>
  picture(block).locator(".svo-row[data-row]").evaluateAll((rows) => rows.map((r) => [...r.children].map((c) => (getComputedStyle(c).visibility === "visible" ? c.textContent : null))));

test("each verb with a subject and an object is a row, in the picture and in the table", async () => {
  await lesson(DESK, STORY, async (_page, story) => {
    await run(story);
    assert.deepEqual(await picture(story).locator(".svo-heads > *").allTextContents(), ["who", "did", "what"]);
    assert.deepEqual(await cells(story), ROWS.map((r) => r.slice(0, 3)));
    assert.deepEqual(await htmlTable(story.locator(".svo-numbers")), [
      ["1", "Phileas Fogg", "nsubj", "bet", "half his fortune", "obj"],
      ["2", "A detective", "nsubj", "took", "him", "obj"],
      ["2", "A detective", "nsubj, shared", "followed", "him", "obj"],
      ["3", "Passepartout", "nsubj", "rescued", "a young widow, Aouda", "obj"],
      ["4", "The detective", "nsubj", "arrested", "Fogg", "obj"],
      ["5", "the police", "obl:agent", "caught", "The real robber", "nsubj:pass"],
      ["6", "Aouda", "nsubj", "married", "Fogg", "obj"],
    ]);
  });
});

test("the verbs come first, then the phrases of one kind of verb after the other, and at the end the rows of the detective", async () => {
  await lesson(DESK, STORY, async (_page, story) => {
    await run(story);
    assert.deepEqual(await narrations(story), [
      "The text has 6 sentences, and the parser has a tree for each. Which verbs say who did what?",
      "There are 7 of them, and each gets a row.",
      "The subject hangs on the arc nsubj and goes under “who”. The object hangs on obj and goes under “what”.",
      "“followed” has no subject of its own. The arc conj joins it to “took”, so its row gets the subject of “took”.",
      "“caught” is passive, so its two phrases change places. “The real robber”, on the arc nsubj:pass, goes under “what”, and “the police”, on obl:agent, goes under “who”.",
      "Now the text can be searched like a table. “detective” is under “who” in 3 rows: took him, followed him and arrested Fogg.",
    ]);
    const sizes = new Set<string>();
    for (const [f, kinds] of FILLED.entries()) {
      await seek(story, f);
      const has = (k: number): boolean => kinds.includes(ROWS[k][3]);
      assert.deepEqual(await cells(story), ROWS.map(([who, verb, what], k) => [has(k) ? who : null, f > 0 ? verb : null, has(k) ? what : null]), `the rows in frame ${f + 1}`);
      // What is in the table is marked in the text, in the colour of its column.
      const its = WORDS.filter((_, k) => has(k));
      assert.deepEqual([await marked(story, "who"), await marked(story, "verb"), await marked(story, "what")], [sorted(its.flatMap((w) => w[0])), f > 0 ? sorted(WORDS.map((w) => w[1])) : [], sorted(its.flatMap((w) => w[2]))], `the text in frame ${f + 1}`);
      assert.deepEqual(await lit(story), f < 5 ? [[], []] : [sorted([1, 2, 4].flatMap(wordsOf)), [1, 2, 4]], `what is lit in frame ${f + 1}`);
      const box = await picture(story).boundingBox();
      sizes.add(`${box?.width} by ${box?.height}`);
    }
    assert.equal(sizes.size, 1, `the picture keeps its size: ${[...sizes].join(", ")}`);
  });
});

test("each phrase sets off from its own words in the text, and in a passive sentence the two change sides", async () => {
  await lesson({ ...DESK, reducedMotion: "no-preference" }, STORY, async (_page, story) => {
    await run(story);
    if ((await clockButton(story, "play").textContent()) === "Pause") await clockButton(story, "play").click();
    /** Takes the step into the next frame and holds its move at its start, in one go. Gives how far each phrase that moves is from the first of its words, and where across the page it ends. */
    const setOff = (): Promise<{ at: string; far: number; ends: number }[]> =>
      story.evaluate((b, first) => {
        b.querySelector<HTMLButtonElement>(".turbo-step")?.click();
        const all = b.querySelector(".svo-picture")?.getAnimations({ subtree: true }) ?? [];
        const letters = (e: Element): DOMRect => {
          const range = document.createRange();
          range.selectNodeContents(e.firstElementChild ?? e);
          return range.getBoundingClientRect();
        };
        const pieces = [...b.querySelectorAll(".svo-cell")].filter((c) => all.some((a) => c.contains((a.effect as KeyframeEffect).target)));
        const hold = (share: number): DOMRect[] => {
          for (const a of all) {
            const { delay = 0, duration = 0 } = a.effect?.getComputedTiming() ?? {};
            a.pause();
            a.currentTime = delay + Number(duration) * share;
          }
          return pieces.map(letters);
        };
        const [from, to] = [hold(0), hold(1)];
        const out = pieces.map((c, i) => {
          const k = Number(c.parentElement?.getAttribute("data-row"));
          const part = ["who", "verb", "what"].findIndex((p) => c.classList.contains(`svo-${p}`));
          const word = letters(b.querySelector(`.svo-w[data-word="${first[k][part]}"]`) as Element);
          return { at: `${k} ${part}`, far: Math.hypot(from[i].left - word.left, from[i].top - word.top), ends: to[i].left };
        });
        for (const a of all) a.finish();
        return out;
      }, WORDS.map(([who, verb, what]) => [who[0], verb, what[0]]));
    await seek(story, 0);
    const kinds: string[][] = [ROWS.map((_, k) => `${k} 1`)];
    for (const kind of ["own", "shared", "passive"]) kinds.push(ROWS.flatMap((r, k) => (r[3] === kind ? [`${k} 0`, `${k} 2`] : [])));
    for (const want of kinds) {
      const moved = await setOff();
      assert.deepEqual(moved.map((m) => m.at).sort(), [...want].sort());
      for (const { at, far } of moved) assert.ok(far < 1.5, `row and part ${at} sets off ${far} px from its words`);
      const ends = (at: string): number => moved.find((m) => m.at === at)?.ends ?? NaN;
      // The text has the robber before the police, and the row has them the other way round.
      if (want.includes("5 0")) assert.ok(WORDS[5][2][0] < WORDS[5][0][0] && ends("5 0") < ends("5 2"), "the police end at the left, the robber at the right");
    }
    // A move that is cut short leaves every phrase in its cell.
    await seek(story, 1);
    await clockButton(story, "step").click();
    assert.ok((await picture(story).evaluate((p) => p.getAnimations({ subtree: true }).length)) > 0);
    await clockButton(story, "back").click();
    assert.deepEqual([await picture(story).evaluate((p) => p.getAnimations({ subtree: true }).filter((a) => !(a instanceof CSSTransition)).length), await counter(story).textContent()], [0, "Frame 2 of 6"]);
    assert.deepEqual((await cells(story)).map((r) => r[0]), ROWS.map(() => null));
  });
});

test("a phrase sets off as large as the text, no verb covers another, and the page keeps its width meanwhile", async () => {
  await lesson({ ...DESK, reducedMotion: "no-preference" }, STORY, async (page, story) => {
    await run(story);
    if ((await clockButton(story, "play").textContent()) === "Pause") await clockButton(story, "play").click();
    for (const width of [360, 412, 768, 1024, 1280]) {
      await page.setViewportSize({ width, height: 1000 });
      for (let f = 0; f < 4; f++) {
        await seek(story, f);
        const { sizes, wide, covered } = await story.evaluate((b) => {
          b.querySelector<HTMLButtonElement>(".turbo-step")?.click();
          const p = b.querySelector(".svo-picture") as HTMLElement;
          const moves = p.getAnimations({ subtree: true }).filter((a) => !(a instanceof CSSTransition));
          const pieces = moves.map((a) => (a.effect as KeyframeEffect).target as Element);
          const lines = (e: Element): DOMRect[] => {
            const range = document.createRange();
            range.selectNodeContents(e);
            return [...range.getClientRects()];
          };
          const text = lines(p.querySelector(".svo-w[data-word]") as Element)[0].height;
          const sizes: [string, number][] = [];
          const covered = new Set<string>();
          let wide = 0;
          // Each piece where it sets off, then all of them along the way.
          for (const a of moves) {
            a.pause();
            a.currentTime = a.effect?.getComputedTiming().delay ?? 0;
          }
          pieces.forEach((e) => sizes.push([e.textContent ?? "", lines(e)[0].height / text]));
          const end = Math.max(...moves.map((a) => Number(a.effect?.getComputedTiming().endTime)));
          for (let step = 0; step <= 40; step++) {
            for (const a of moves) a.currentTime = (end * step) / 40;
            wide = Math.max(wide, document.documentElement.scrollWidth - document.documentElement.clientWidth);
            const seen = pieces.filter((e) => Number(getComputedStyle(e).opacity) > 0.3).map((e) => [e.textContent ?? "", lines(e)] as const);
            seen.forEach(([one, its], i) => seen.slice(i + 1).forEach(([other, theirs]) => {
              if (its.some((a) => theirs.some((c) => Math.min(a.right, c.right) - Math.max(a.left, c.left) > 1 && Math.min(a.bottom, c.bottom) - Math.max(a.top, c.top) > 3))) covered.add(`${one} and ${other}`);
            }));
          }
          for (const a of moves) a.finish();
          return { sizes, wide, covered: [...covered] };
        });
        const at = `${width} px, frame ${f + 2}`;
        assert.ok(sizes.length > 0, `${at}: something moves`);
        for (const [phrase, size] of sizes) assert.ok(Math.abs(size - 1) < 0.05, `${at}: ${phrase} sets off at ${size.toFixed(2)} of the size of the text`);
        assert.equal(wide, 0, `${at}: the page is ${wide} px wider than the window`);
        if (f === 0) assert.deepEqual(covered, [], `${at}: verbs that cover each other`);
      }
    }
  });
});

test("a row reads the arcs it was made from, under the pointer, in the text, by the keys and from the table", async () => {
  await lesson(DESK, STORY, async (page, story) => {
    await run(story);
    await page.mouse.move(1, 1);
    assert.equal(await read(story), IDLE);
    const says = [
      "Sentence 1. The row comes from two arcs of “bet”: nsubj goes to “Phileas Fogg”, and obj to “half his fortune”.",
      "Sentence 2. “followed” is joined to “took” and shares its subject, “A detective”. Its own arc obj goes to “him”.",
      "Sentence 5. “caught” is passive: nsubj:pass goes to “The real robber”, the one it was done to, and obl:agent to “the police”, after “by”.",
    ];
    for (const [i, k] of [0, 2, 5].entries()) {
      await row(story, k).hover();
      assert.deepEqual([await read(story), await lit(story), await litRows(rowsOf(story))], [says[i], [wordsOf(k), [k]], [k]]);
    }
    // So does the space between two of its words.
    for (const [i, want] of [[4, [0]], [13, [1]], [5, []]] as [number, number[]][]) {
      await picture(story).locator(`.svo-w[data-gap="${i}"]`).hover();
      assert.deepEqual(await litRows(rowsOf(story)), want, `after word ${i + 1}`);
    }
    // A word of the text reads its row, the first one when it is in two, and a word with no row reads nothing.
    for (const [i, want] of [[45, 5], [21, 2], [13, 1], [8, null], [35, null]] as [number, number | null][]) {
      await word(story, i).hover();
      assert.deepEqual(await litRows(rowsOf(story)), want === null ? [] : [want], `word ${i + 1}`);
      if (want === null) assert.equal(await read(story), IDLE);
    }
    await page.mouse.move(1, 1);
    // The keys: one Tab stop, and Up and Down walk the rows.
    assert.equal(await tabStops(picture(story)), 1);
    await picture(story).focus();
    for (const [key, want] of [["ArrowDown", [0]], ["ArrowDown", [1]], ["End", [6]], ["ArrowDown", [6]], ["ArrowUp", [5]], ["Home", [0]], ["Escape", []]] as [string, number[]][]) {
      await page.keyboard.press(key);
      assert.deepEqual(await litRows(rowsOf(story)), want, key);
    }
    assert.equal(await read(story), IDLE);
    await walkTable(page, tableBox(story), rowsOf(story), reading(story), "who did what");
    await oneTableStop(page, tableBox(story), "who did what");
    await pictureLeft(page, picture(story), tableBox(story), rowsOf(story), reading(story), "who did what");
  });
});

test("a row that a finger tapped is still read after Back", async () => {
  await lesson({ ...PHONE, touch: true }, STORY, async (page, story) => {
    await run(story);
    await row(story, 3).tap();
    const reads = await read(story);
    assert.ok(reads.startsWith("Sentence 3."), reads);
    await clockButton(story, "back").tap();
    assert.deepEqual([await read(story), (await lit(story))[1]], [reads, [3]]);
    await row(story, 3).tap();
    await page.keyboard.press("ArrowDown");
    assert.deepEqual((await lit(story))[1], [4]);
  });
});

test("the two orders of one event make the same row, a text with no row says so, and one with too many is refused in words", async () => {
  const SAW: Written = ["Fogg saw a ship.", "2/nsubj 0/root 4/det 2/obj"];
  const LEFT: Written = ["Fogg left.", "2/nsubj 0/root"];
  await lesson(DESK, [CAUGHT, WAS_CAUGHT, SAW, LEFT], async (_page, story) => {
    const send = async (...sentences: Written[]): Promise<string> => {
      await boxes(story).fill(sentences.map(([text]) => text).join("\n"));
      await press(story);
      return (await status(story).textContent()) ?? "";
    };
    await send(CAUGHT, WAS_CAUGHT);
    assert.deepEqual((await cells(story)).map((r) => r.join(" ").toLowerCase()), ["the police caught the robber", "the police caught the robber"]);
    assert.equal(await frameCount(story), 5, "no verb shares a subject here, so there is no frame for it");
    const none = await send(LEFT, LEFT);
    assert.ok(none.startsWith("Answered in "), none);
    assert.equal(await story.locator(".turbo-answer").textContent(), "No verb here has both a subject and an object, so the table stays empty.");
    const many = await send(...Array<Written>(17).fill(SAW));
    assert.ok(many.includes("the text has 17 verbs with a subject and an object, and this block draws at most 16"), many);
    await send(...Array<Written>(16).fill(SAW));
    assert.equal(await picture(story).locator(".svo-row[data-row]").count(), 16);
  });
});

test("on a phone the three columns fit, and no phrase leaves its cell", async () => {
  for (const colorScheme of ["light", "dark"] as const) {
    await lesson({ ...PHONE, colorScheme }, STORY, async (page, story) => {
      await run(story);
      const [wide, inner] = await widths(page);
      assert.ok(wide <= inner, `the page is ${wide} px wide in a window of ${inner} px`);
      const out = await picture(story).evaluate((p) => {
        const box = p.getBoundingClientRect();
        const cells = [...p.querySelectorAll(".svo-cell, .svo-heads > *")].map((c) => [c, c.getBoundingClientRect(), (c.firstElementChild ?? c).getBoundingClientRect()] as const);
        return [
          ...cells.filter(([, cell, phrase]) => phrase.left < cell.left - 1 || phrase.right > cell.right + 1).map(([c]) => `${c.textContent} is wider than its cell`),
          ...[...p.querySelectorAll(".svo-w")].filter((w) => w.getBoundingClientRect().right > box.right + 1).map((w) => `${w.textContent} leaves the picture`),
        ];
      });
      assert.deepEqual(out, []);
    });
  }
});
