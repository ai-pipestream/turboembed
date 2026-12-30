// The clicks of the block `run models` in the lesson "Loading models":
// the agreement and what it records, a second Run with every model
// loaded, a server started again on what is installed, and the keyboard
// alone. Each test starts a server of its own on the test catalog
// (models-page.ts), so no agreement is recorded anywhere else and nothing
// can be fetched.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { after, test } from "node:test";
import type { Locator, Page } from "playwright";
import { sent, tabOrder } from "./lesson-page.js";
import {
  acceptances,
  agreeButton,
  agreeCard,
  built,
  card,
  cards,
  catalogAnswers,
  DESK,
  drop,
  folded,
  goButton,
  goButtons,
  IDS,
  installAll,
  installCard,
  legal,
  LESSON,
  logRows,
  notNowButton,
  onFresh,
  reaches,
  READS,
  runBlock,
  says,
  states,
  terms,
  testCatalog,
  USER,
} from "./models-page.js";

const CATALOG_FILE = testCatalog();
after(() => drop(CATALOG_FILE));

/** The licence the third and fourth cards ask for, and its text as the repository holds it. */
const ASKED = "CC-BY-SA-4.0";
const NAME = "CC BY-SA 4.0";
const LICENCE_FILE = "analysis/depparse/tests/data/UD-English-LICENSE.txt";

/** The lines of a licence file as the scroll box flows them: blocks cut at empty lines, rule lines apart, white space made one space. */
function flowed(text: string): { paragraphs: string; rules: number } {
  const lines = text.split("\n");
  const rule = (l: string): boolean => /^\s*(={3,}|-{3,})\s*$/.test(l);
  return { paragraphs: lines.filter((l) => !rule(l)).join(" ").replace(/\s+/g, " ").trim(), rules: lines.filter(rule).length };
}

const focused = (l: Locator): Promise<boolean> => l.evaluate((e) => e === document.activeElement);
const holdsFocus = (l: Locator): Promise<boolean> => l.evaluate((e) => e.contains(document.activeElement));
const line = (block: Locator): Promise<string> => folded(says(block).locator("span").first());

test("the agreement: Read the terms sends nothing and opens what to know, the licence's text in a box that scrolls, its link and what a click records; Not now and Escape close it, with nothing recorded", async () => {
  await onFresh(CATALOG_FILE, DESK, async (page, block, stack) => {
    const catalog = catalogAnswers(page);
    await runBlock(block);
    const entry = (await catalog.read()).find((e) => e.id === IDS[2]);
    if (!entry) throw new Error(`the catalog has no ${IDS[2]}`);
    const third = card(block, IDS[2]);
    const names = sent(page);
    LESSON.says("Click **Read the terms**. The card opens three lines under **What to know**, then the text of CC BY-SA 4.0 in a box that scrolls, with a link to the same text at Creative Commons.");
    LESSON.says("Under the box, one sentence says what your click records and under which name. Click **I agree: install**, or **Not now** to close it again with nothing recorded.");
    assert.equal(await goButton(third).textContent(), "Read the terms");
    assert.equal(await terms(third).count(), 0);
    await goButton(third).click();
    await terms(third).waitFor();
    assert.equal(await goButton(third).getAttribute("aria-expanded"), "true");
    const heading = terms(third).locator("h4");
    assert.equal(await heading.textContent(), "What to know");
    assert.equal(await focused(heading), true, "the focus is on the agreement's heading");
    assert.equal(await line(block), "Dependencies: the terms are open. Nothing is sent until you agree.");
    assert.deepEqual(await terms(third).locator(".ms-know-lines li").allTextContents(), [
      "Use it for anything, at work too. If you pass on the model, or something you built from it, that goes out under the same licence, names its source and says what you changed.",
      "This is our reading. The licence's own text is what counts.",
      `It learned from Universal Dependencies English Web Treebank r2.18, which is under ${NAME}.`,
    ]);
    LESSON.says("It learned from the English Web Treebank, which is under CC BY-SA 4.0, so the catalog asks you to agree to CC BY-SA 4.0 before it fetches the model.");

    const box = legal(third);
    assert.equal(await box.getAttribute("role"), "region");
    assert.equal(await box.getAttribute("tabindex"), "0");
    assert.equal(await box.getAttribute("aria-label"), `The text of ${NAME}`);
    const want = flowed(new TextDecoder().decode(readFileSync(LICENCE_FILE)));
    assert.equal(want.rules, 3);
    const got = await box.evaluate((b) => ({
      paragraphs: [...b.querySelectorAll("p")].map((p) => p.textContent ?? "").join(" ").replace(/\s+/g, " ").trim(),
      rules: b.querySelectorAll("hr").length,
    }));
    assert.equal(got.rules, want.rules, "the box draws a rule for each rule line of the file");
    assert.equal(got.paragraphs, want.paragraphs, "the box's paragraphs are the file's words, in order");
    const [high, room] = await box.evaluate((b) => [b.scrollHeight, b.clientHeight]);
    assert.ok(high > room, `the text (${high} px) is taller than its box (${room} px)`);
    await box.evaluate((b) => b.scrollBy(0, 120));
    assert.ok((await box.evaluate((b) => b.scrollTop)) > 0, "the box scrolls");

    const address = entry.terms[0].text;
    assert.match(address, /^https:\/\/creativecommons\.org\//);
    assert.equal(await folded(terms(third).locator("p.ms-read")), `The text of ${NAME}. The same text at its publisher: ${address}`);
    const link = terms(third).locator("p.ms-read a");
    assert.equal(await link.getAttribute("href"), address);
    assert.equal(await link.getAttribute("target"), "_blank");
    assert.equal(await link.getAttribute("rel"), "noopener noreferrer");
    assert.equal(await folded(terms(third).locator("p.ms-records")), `Clicking "I agree: install" records on this server that ${USER} agreed to ${NAME}, with the time and the name of this model.`);
    assert.equal(await agreeButton(third).textContent(), "I agree: install");
    assert.equal(await notNowButton(third).textContent(), "Not now");

    const closed = async (how: string): Promise<void> => {
      assert.equal(await terms(third).count(), 0, `${how} closes the agreement`);
      assert.equal(await focused(goButton(third)), true, `${how} gives the focus back to the button`);
      assert.equal(await goButton(third).getAttribute("aria-expanded"), "false");
      assert.equal(await line(block), "Dependencies: the terms are closed again, and nothing was recorded.");
    };
    await notNowButton(third).click();
    await closed("Not now");
    await goButton(third).click();
    await terms(third).waitFor();
    await page.keyboard.press("Escape");
    await closed("Escape");
    assert.deepEqual(names, [], "nothing was sent");
    assert.equal(acceptances(stack), null, "nothing is recorded");
  });
});

test("I agree: install sends the agreement, the install, the load and the try, records one entry, and the Lemmas card then says when the reader agreed and has a plain Install", async () => {
  await onFresh(CATALOG_FILE, DESK, async (page, block, stack) => {
    const catalog = catalogAnswers(page);
    await runBlock(block);
    const address = (await catalog.read()).find((e) => e.id === IDS[2])?.terms[0].text ?? "";
    const fourth = card(block, IDS[3]);
    assert.equal(await goButton(fourth).textContent(), "Read the terms");
    const names = sent(page);
    const t0 = Math.floor(Date.now() / 1000);
    await agreeCard(block, IDS[2]);
    assert.deepEqual(names, ["RecordLicenceAcceptance", "InstallModel", "LoadBundle", "AnalyzeDocumentProgressive"]);
    const rows = (await logRows(block)).slice(-4);
    assert.deepEqual(rows.map((r) => r[2]), names.map(() => "Dependencies"));
    assert.equal(rows[0][3], `recorded for ${USER}`);
    LESSON.says("**`RecordLicenceAcceptance`** is sent only when you click **I agree**. It names the licence and the card.");

    const file = acceptances(stack) as { accepted: Record<string, unknown>[] };
    assert.equal(file.accepted.length, 1, JSON.stringify(file));
    const [entry] = file.accepted;
    assert.equal(entry.user, USER);
    assert.equal(entry.license, ASKED);
    assert.equal(entry.license_text, address);
    assert.equal(entry.artifact, IDS[2]);
    assert.ok(typeof entry.accepted_at === "number" && entry.accepted_at >= t0 - 1 && entry.accepted_at <= Date.now() / 1000 + 1, `the time of the agreement: ${entry.accepted_at}`);
    LESSON.says("writes one entry into the file `acceptances.json` in its catalog folder: the user, the licence, the address of its terms, the time and the card.");
    assert.equal(await terms(card(block, IDS[2])).count(), 0, "the agreement is gone from the card");

    LESSON.says("so once you have agreed on one of the two cards, the other says when you agreed and has a plain **Install** button.");
    assert.match(await folded(fourth.locator(".ms-facts")), /\u00b7 you agreed to CC BY-SA 4\.0 on \d{1,2} [A-Z][a-z]+ \d{4} at \d{2}:\d{2}$/);
    assert.equal(await goButton(fourth).textContent(), "Install");
    const after_ = sent(page);
    await installCard(block, IDS[3]);
    assert.deepEqual(after_, ["InstallModel", "LoadBundle", "AnalyzeDocumentProgressive"]);
    assert.equal((acceptances(stack) as { accepted: unknown[] }).accepted.length, 1);
  });
});

test("Run again with all four loaded: the four calls and one try for each model, four results, and no button left on a card", async () => {
  await onFresh(CATALOG_FILE, DESK, async (page, block) => {
    await runBlock(block);
    await installAll(block);
    const names = sent(page);
    await runBlock(block);
    for (const id of IDS) await card(block, id).locator("section.ms-result").waitFor();
    for (const id of IDS) await reaches(block, id, "loaded");
    const tries = ["ModelInfer", "AnalyzeDocumentProgressive", "AnalyzeDocumentProgressive", "AnalyzeDocumentProgressive"];
    assert.deepEqual(names, [...READS, ...tries]);
    assert.equal(await cards(block).locator("section.ms-result").count(), 4);
    assert.equal(await goButtons(cards(block)).count(), 0);
  });
});

test("a server started again on the same catalog folder: every card Installed with Load, and a click loads it from its folder with nothing fetched", async () => {
  await onFresh(CATALOG_FILE, DESK, async (page, block, stack) => {
    await runBlock(block);
    await installAll(block);
    await stack.stopServer();
    await stack.startServer();
    await runBlock(block);
    assert.deepEqual(await states(block), IDS.map(() => "installed"));
    assert.deepEqual(await goButtons(cards(block)).allTextContents(), IDS.map(() => "Load"));
    LESSON.says("After a restart a card reads **Installed** and its button reads **Load**: one click, and nothing is fetched again.");
    const names = sent(page);
    for (const [i, id] of IDS.entries()) {
      const before = names.length;
      await installCard(block, id);
      assert.deepEqual(names.slice(before), ["ListInstalledModels", "LoadBundle", i === 0 ? "ModelInfer" : "AnalyzeDocumentProgressive"]);
    }
    const found = (await logRows(block)).filter((r) => r[1] === "ListInstalledModels");
    assert.deepEqual(found.map((r) => r[3]), IDS.map(() => "found its folder"));
    LESSON.says("The table then shows one more call, `ListInstalledModels`, which asks the server where the model's folder is.");
  });
});

/** Which data-m values are lit in the sample and in the first card's table. */
async function lit(block: Locator): Promise<{ text: string[]; table: string[] }> {
  const of = (l: Locator): Promise<string[]> => l.locator("[data-m].lit").evaluateAll((es) => [...new Set(es.map((e) => e.getAttribute("data-m") ?? ""))]);
  return { text: await of(block.locator("p.ms-text")), table: await of(built(block)) };
}

/** Walks `area` with the arrow keys and holds that each step lights one item in both places and reads it. */
async function walk(page: Page, block: Locator, area: Locator, reads: string[]): Promise<void> {
  await area.focus();
  const heard: string[] = [];
  const seen: string[] = [];
  for (let i = 0; i < reads.length; i++) {
    await page.keyboard.press("ArrowRight");
    const now = await lit(block);
    assert.equal(now.text.length, 1, `one mark is lit in the sample: ${now.text.join()}`);
    assert.deepEqual(now.table, now.text, "the same item is lit in the table");
    seen.push(now.text[0]);
    heard.push(await folded(built(block).locator("p.ms-sr[role=status]")));
  }
  assert.deepEqual(heard, reads);
  assert.equal(new Set(seen).size, reads.length, "every step lights another item");
  await page.keyboard.press("Escape");
  assert.deepEqual(await lit(block), { text: [], table: [] });
}

test("the keyboard alone: Tab reaches every control, the arrow keys walk the sample's marks and the first card's items and light both, Enter does what a click does, and the focus stays on the card when its button goes", async () => {
  await onFresh(CATALOG_FILE, DESK, async (page, block) => {
    await runBlock(block);
    const stops = await tabOrder(page, block, 80);
    const controls = await block.evaluate((b) => [...b.querySelectorAll("button, summary, textarea, input, [tabindex='0']")].filter((e) => e.checkVisibility() && !(e as HTMLButtonElement).disabled).length);
    assert.equal(stops.length, controls, `Tab reaches every control: ${stops.join(" | ")}`);
    const count = (start: string): number => stops.filter((s) => s.startsWith(start)).length;
    assert.equal(count("button Install"), 2);
    assert.equal(count("button Read the terms"), 2);
    assert.equal(count("summary Where it comes from"), 4);
    assert.equal(count("p The sample"), 1, "the sample is one stop");
    assert.equal(count("div What the server finds with no model"), 1, "the first card's table is one stop");
    assert.equal(count("summary What the page sent"), 1);

    const places = ["London: a place.", "Bombay: a place.", "Calcutta: a place."];
    const dates = ["2 October 1872 (1872-10-02): a date.", "in eighty days (no day of the calendar): a date."];
    const money = "\u00a320,000 (20,000 GBP): an amount of money.";
    const sentences = "3 sentences, each with its number before it.";
    await walk(page, block, block.locator("p.ms-text"), [sentences, places[0], dates[0], money, dates[1], places[1], places[2]]);
    await walk(page, block, built(block).locator(".ms-found-box"), [sentences, ...places, ...dates, money]);

    const [first, third] = [card(block, IDS[0]), card(block, IDS[2])];
    const names = sent(page);
    await goButton(first).focus();
    await page.keyboard.press("Enter");
    await reaches(block, IDS[0], "loaded");
    assert.deepEqual(names, ["InstallModel", "LoadBundle", "ModelInfer"], "Enter sends what a click sends");
    assert.equal(await focused(first), true, "the focus stays on the card once its button is gone");

    await goButton(third).focus();
    await page.keyboard.press("Enter");
    await terms(third).waitFor();
    const inside = await tabOrder(page, terms(third), 20);
    assert.ok(inside.includes(`div The text of ${NAME}`), `Tab reaches the licence's box: ${inside.join(" | ")}`);
    await legal(third).focus();
    await page.keyboard.press("ArrowDown");
    await page.waitForFunction((e) => (e as Element).scrollTop > 0, await legal(third).elementHandle());
    await agreeButton(third).focus();
    const before = names.length;
    await page.keyboard.press("Enter");
    await reaches(block, IDS[2], "loaded");
    assert.deepEqual(names.slice(before), ["RecordLicenceAcceptance", "InstallModel", "LoadBundle", "AnalyzeDocumentProgressive"]);
    assert.equal(await holdsFocus(third), true, "the focus stays on the card once its agreement is gone");
  });
});
