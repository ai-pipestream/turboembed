// The lesson "Loading models" in a real browser: servers that allow less,
// and failures. A server with no catalog, one that will not install, one
// that forwards only some of the calls the buttons send, one with no
// user, the cards the lesson does not have (a model for research only, a
// word list that is not loaded, an id the catalog lacks), an install
// refused because the server is busy, a server killed under an install,
// an agreement taken back and a model unloaded behind the page's back.
// Each test starts a server of its own on the test catalog
// (models-page.ts), whose files are in a file:// store of the test's own
// and whose addresses lead nowhere; a card the lesson does not have is on
// a copy of the manual the test serves in place of the tree's.

import assert from "node:assert/strict";
import { rmSync } from "node:fs";
import { after, test } from "node:test";
import { ConnectError } from "@connectrpc/connect";
import type { Locator, Page } from "playwright";
import { AnalysisService } from "../src/gen/turbo_analysis_pb.js";
import { TurboCatalogService } from "../src/gen/turbo_training_pb.js";
import { sent } from "./lesson-page.js";
import {
  acceptances,
  agreeButton,
  agreeCard,
  ALLOWED,
  ANALYSIS,
  built,
  card,
  cards,
  CATALOG,
  catalogStack,
  clientOf,
  DESK,
  drop,
  folded,
  goButton,
  goButtons,
  hold,
  IDS,
  installCard,
  LESSON,
  logRows,
  manualWith,
  MODELS,
  NO_PROXY,
  notices,
  onLesson,
  reaches,
  refusedLines,
  REFUSED_LINE,
  runBlock,
  says,
  sentence,
  serving,
  states,
  terms,
  testCatalog,
  USER,
} from "./models-page.js";
import { Stack, type StackOptions } from "./stack.js";

const DEVICE = process.env.TURBO_E2E_DEVICE ?? "0";
/** The test catalog, with one large file that takes the server a few seconds to check. */
const CATALOG_FILE = testCatalog({ large: 64 * 1024 * 1024 });
after(() => drop(CATALOG_FILE));
const WHERE = 'The section "Start a server with a catalog" below has the command.';
const RECORD = ALLOWED.find((p) => p.endsWith("/RecordLicenceAcceptance")) ?? "";
const INSTALL = ALLOWED.find((p) => p.endsWith("/InstallModel")) ?? "";
const NAME = "CC BY-SA 4.0";

/** The cards the lesson does not have, as model lines of a copy of the manual. */
const EXTRA = {
  local: "tiny-research-only embeddings A test model under terms that allow research only.",
  words: "tiny-word-list lemmas A test word list, which is not loaded as a model.",
  none: "no-such-id pos An id the catalog does not have.",
  large: "tiny-large pos A large test file, which takes the server a while to check.",
};

/** A stack of `o`, the lesson open on it, closed after `body`. */
async function on(o: StackOptions | (() => Promise<Stack>), body: (page: Page, block: Locator, stack: Stack, errors: string[]) => Promise<void>): Promise<void> {
  const stack = typeof o === "function" ? await o() : await Stack.start(o);
  try {
    await onLesson(stack, DESK, (page, block, errors) => body(page, block, stack, errors));
  } finally {
    await stack.close();
  }
}

/** Every model card's buttons in sight, by card id: their words and whether each is off. */
function buttons(block: Locator): Promise<[string, string, boolean][]> {
  return cards(block).evaluateAll((cs) =>
    cs.flatMap((c) => [...c.querySelectorAll("button.ms-go")].filter((b) => b.checkVisibility()).map((b) => [c.getAttribute("data-id") ?? "", (b.textContent ?? "").trim(), (b as HTMLButtonElement).disabled] as [string, string, boolean])),
  );
}

/** The server's message when the test asks it, through the bridge of `stack`, to install `id`: the install must be refused. */
async function refusal(stack: Stack, id: string): Promise<string> {
  try {
    for await (const _ of clientOf(TurboCatalogService, stack.url).installModel({ artifactId: id })) {
      // An install that is refused ends before its first message or after its first.
    }
  } catch (e) {
    if (e instanceof ConnectError) return e.rawMessage;
    throw e;
  }
  throw new Error(`the server installed ${id} for the test`);
}

test("a server with no catalog: the notice that says how to start one, no model card, the first card still filled, the failed call in the table, and Run on", async () => {
  await on({ catalog: false }, async (page, block, _stack, errors) => {
    const before = errors.length;
    await runBlock(block);
    // The browser logs the refused catalog call; it is the only line.
    await refusedLines(page, errors, before, 1);
    assert.deepEqual(await notices(block).allTextContents(), ['This server has no model catalog, so there is nothing to install from this page. Start it as "Start a server with a catalog" below shows, then click Run again.']);
    assert.ok(LESSON.headings.includes("Start a server with a catalog"), "the section the notice names is a heading of the lesson");
    LESSON.says("To install models, [start a server with a catalog](#start-a-server-with-a-catalog).");
    LESSON.says("A server can show its catalog with the **Install** button switched off.");
    assert.equal(await cards(block).count(), 0);
    const found = await built(block).locator("table.ms-found tr").evaluateAll((rs) => rs.map((r) => [...r.children].map((c) => c.textContent ?? "")));
    assert.deepEqual(found, LESSON.table("Before any download", 0).map((r) => r.slice(0, 2)));
    const rows = await logRows(block);
    assert.deepEqual(rows.map((r) => r[1]), ["ListModelCatalog", "Capabilities", "AnalyzeDocumentProgressive"]);
    assert.match(rows[0][3], /UNIMPLEMENTED/);
    assert.equal(await block.locator("details.ms-log tr.ms-failed").count(), 1);
    assert.equal(await block.locator("button.turbo-run").isDisabled(), false, "Run is on");
  });
});

test("a catalog on a server started without --zoo: the one notice, a model served from the start reads Loaded and is tried, and every button that would send something is off", async () => {
  await on(
    {
      models: [`name=${MODELS[0].name},bundle=testdata/tiny-bert-bundle,device=${DEVICE},sessions=1`],
      catalogIndex: CATALOG_FILE.index,
      catalogStore: `file://${CATALOG_FILE.store}`,
      user: USER,
      allow: ALLOWED,
      env: NO_PROXY,
    },
    async (page, block) => {
      await runBlock(block);
      assert.deepEqual(await notices(block).allTextContents(), [`This server lists its catalog and will not install from it: it was started without --zoo. The cards show what there is. ${WHERE}`]);
      // A model served under the first card's name already: Loaded from the start, with nothing to install.
      const first = card(block, IDS[0]);
      await first.locator("section.ms-result table.ms-scores").waitFor();
      await reaches(block, IDS[0], "loaded");
      assert.deepEqual(await states(block), ["loaded", "absent", "absent", "absent"]);
      assert.ok((await folded(first.locator(".ms-now"))).startsWith(`Loaded as ${MODELS[0].name} on `));
      LESSON.says("If you add the `--model` line from \"Your first call\" to this command, the **Embeddings** card reads **Loaded** from the start.");
      assert.deepEqual(await buttons(block), [[IDS[1], "Install", true], [IDS[2], "Read the terms", false], [IDS[3], "Read the terms", false]]);
      // Reading the terms sends nothing; agreeing would, and is off.
      const names = sent(page);
      await goButton(card(block, IDS[2])).click();
      assert.equal(await agreeButton(card(block, IDS[2])).isDisabled(), true);
      assert.deepEqual(names, []);
    },
  );
});

for (const [allow, off] of [
  [[RECORD, INSTALL], "LoadBundle: the server was started without --workbench-allow for it."],
  [[RECORD], "InstallModel and LoadBundle: the server was started without --workbench-allow for them."],
] as [string[], string][]) {
  test(`a page that may send only ${allow.map((p) => p.split("/").pop()).join(" and ")}: the notice names exactly the calls that are off, and every button that needs one is off`, async () => {
    await on(() => catalogStack(CATALOG_FILE, { allow }), async (page, block) => {
      await runBlock(block);
      assert.deepEqual(await notices(block).allTextContents(), [`This page may not send ${off} ${WHERE}`]);
      // Installing and loading a model each take LoadBundle, so both Install buttons are off.
      assert.deepEqual(await buttons(block), [[IDS[0], "Install", true], [IDS[1], "Install", true], [IDS[2], "Read the terms", false], [IDS[3], "Read the terms", false]]);
      assert.equal(await goButton(card(block, IDS[0])).getAttribute("aria-describedby"), await notices(block).getAttribute("id"));
      await goButton(card(block, IDS[2])).click();
      assert.equal(await agreeButton(card(block, IDS[2])).isDisabled(), true);
    });
  });
}

test("a server started without --workbench-user: the notice, no user named, the buttons off, and the terms open with an agree button that is off and says why", async () => {
  await on(() => catalogStack(CATALOG_FILE, { user: undefined }), async (page, block, stack) => {
    await runBlock(block);
    assert.deepEqual(await notices(block).allTextContents(), [`This server was started without --workbench-user, so it cannot record who agrees or installs. ${WHERE}`]);
    assert.equal((await logRows(block))[1][3], "no user named");
    assert.deepEqual(await buttons(block), [[IDS[0], "Install", true], [IDS[1], "Install", true], [IDS[2], "Read the terms", false], [IDS[3], "Read the terms", false]]);
    const third = card(block, IDS[2]);
    await goButton(third).click();
    await terms(third).waitFor();
    assert.equal(await agreeButton(third).isDisabled(), true);
    assert.equal(await folded(terms(third).locator("p.ms-records")), "This server does not know who you are, so it cannot record an agreement.");
    assert.equal(acceptances(stack), null);
  });
});

test("the cards the lesson does not have: a model for research only, whose install fails with one sentence while the queue goes on; a word list that installs and is not loaded; an id the catalog lacks", async () => {
  const dir = manualWith([EXTRA.local, EXTRA.words, EXTRA.none]);
  try {
    await on(() => catalogStack(CATALOG_FILE, { manualDir: dir }), async (page, block, stack) => {
      await runBlock(block);
      assert.equal(await cards(block).count(), IDS.length + 3);
      const local = card(block, "tiny-research-only");
      await goButton(local).click();
      assert.deepEqual(await terms(local).locator(".ms-know-lines li").allTextContents(), [
        "Local only. Check the publisher's terms or the non-commercial licence below. Keep the files and any model you train on them on your machine.",
        "This is our reading. The licence's own text is what counts.",
        "It learned from A test corpus under research-only terms, which is under LicenseRef-RestrictedPublic.",
      ]);
      LESSON.says("TurboEmbed keeps them on your machine and does not ship models you train on them.");
      // The page has no copy of these terms: their address stands in the text's place.
      assert.equal(await terms(local).locator(".ms-legal").count(), 0);
      const address = "https://127.0.0.1:9/tiny-research-only/terms";
      assert.equal(await folded(terms(local).locator("p.ms-read")), `The text of LicenseRef-RestrictedPublic. This page has no copy of it. Before you agree, read it at ${address}`);
      assert.equal(await terms(local).locator("p.ms-read a").getAttribute("href"), address);

      const words = card(block, "tiny-word-list");
      assert.equal(await goButton(words).textContent(), "Install");
      const none = card(block, "no-such-id");
      assert.equal(await folded(none.locator(".ms-now")), "The catalog has no entry named no-such-id.");
      assert.equal(await goButtons(none).count(), 0);

      // The research model's install fails; the word list, clicked meanwhile, waits and then goes on.
      const release = await hold(page, "InstallModel");
      await agreeButton(local).click();
      await reaches(block, "tiny-research-only", "installing");
      await goButton(words).click();
      await reaches(block, "tiny-word-list", "waiting");
      release();
      await reaches(block, "tiny-research-only", "failed");
      await reaches(block, "tiny-word-list", "installed");
      assert.equal(await local.locator(".ms-error").textContent(), "The server could not reach the address of manifest.json. Check that this machine is online. The model is not installed.");
      assert.equal(await local.locator("details.ms-said summary").textContent(), "What the server said");
      // The server's own words: what it answers the same install asked again by the test.
      const error = await refusal(stack, "tiny-research-only");
      const said = (await local.locator("details.ms-said p").textContent()) ?? "";
      assert.ok(said.endsWith(`: ${error}`), `the server's words: ${said}`);
      assert.equal(await local.locator("button.ms-again").textContent(), "Try again");
      assert.equal(await local.locator("button.ms-again").isEnabled(), true);
      assert.equal(await folded(words.locator(".ms-now")), "The files are on the server. An entry of this kind is not loaded as a model.");
      assert.equal(await goButtons(words).count(), 0, "a word list has no button once installed");
      const rows = (await logRows(block)).slice(-3);
      assert.deepEqual(rows.map((r) => r[1]), ["RecordLicenceAcceptance", "InstallModel", "InstallModel"]);
      assert.match(rows[1][3], /^\u2715 Failed: /);
    });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("an install while the server is busy with another: the card's busy sentence, and Try again then installs it", async () => {
  await on(() => catalogStack(CATALOG_FILE), async (page, block, stack, errors) => {
    await runBlock(block);
    // An install of the test's own, through the same bridge, holds the server's one slot.
    const it = clientOf(TurboCatalogService, stack.url).installModel({ artifactId: "tiny-large" })[Symbol.asyncIterator]();
    assert.equal((await it.next()).done, false, "the test's own install was admitted");
    const busy = await refusal(stack, IDS[0]);
    assert.match(busy, /BUSY/, "the server refuses a second install as busy");
    const before = errors.length;
    const first = card(block, IDS[0]);
    await goButton(first).click();
    await reaches(block, IDS[0], "failed");
    let left = await it.next();
    let late = 0;
    while (!left.done) {
      late += 1;
      left = await it.next();
    }
    assert.ok(late > 0, "the test's own install was still running when the page's click was refused");
    const words = "The server is busy with another install, and it takes one at a time. Try again when that one has ended. The model is not installed.";
    assert.equal(await first.locator(".ms-error").textContent(), words);
    assert.ok(((await first.locator("details.ms-said p").textContent()) ?? "").includes(sentence(busy)));
    assert.equal(await folded(says(block).locator("span").first()), `Embeddings: the${words.slice(3)}`);
    // A refused stream may leave the browser's own line, and nothing else.
    for (const line of errors.splice(before)) assert.match(line, REFUSED_LINE);
    await first.locator("button.ms-again").click();
    await reaches(block, IDS[0], "loaded");
    assert.equal(await folded(serving(block)), `Serving now: ${MODELS[0].name}.`);
  });
});

// A server stopped with SIGTERM drains, and may finish the install first; one that dies finishes nothing.
test("the server killed under an install: the card ends Failed with one sentence and Try again, and the page throws nothing", async () => {
  const dir = manualWith([EXTRA.large]);
  try {
    await on(() => catalogStack(CATALOG_FILE, { manualDir: dir }), async (page, block, stack, errors) => {
      await runBlock(block);
      const large = card(block, "tiny-large");
      await goButton(large).click();
      // The file is asked for: the server holds the install while it copies and checks the file.
      await large.locator('.ms-file[data-bar="asked"]').waitFor();
      const before = errors.length;
      await stack.killServer();
      await reaches(block, "tiny-large", "failed", 30_000);
      assert.equal(await large.locator(".ms-error").textContent(), "The server stopped answering before it said that the model is installed. Look at its terminal, then click Run.");
      assert.equal(await large.locator("button.ms-again").textContent(), "Try again");
      const fresh = errors.splice(before);
      assert.deepEqual(fresh.filter((e) => !/^console: Failed to load resource\b/.test(e)), [], `the page threw nothing: ${fresh.join(" | ")}`);
    });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("an agreement taken back on the server while the page is open: Load on an installed card is refused, and the card asks again", async () => {
  await on(() => catalogStack(CATALOG_FILE), async (page, block, stack, errors) => {
    await runBlock(block);
    await agreeCard(block, IDS[2]);
    await stack.stopServer();
    await stack.startServer();
    await runBlock(block);
    const third = card(block, IDS[2]);
    assert.equal(await goButton(third).textContent(), "Load");
    const other = await stack.addDemo({ user: USER, allow: [`/${CATALOG}/RevokeLicenceAcceptance`] });
    // The licence has one text for every publisher, so no address goes with it.
    await clientOf(TurboCatalogService, other).revokeLicenceAcceptance({ user: USER, licence: "CC-BY-SA-4.0" });
    const before = errors.length;
    await goButton(third).click();
    await reaches(block, IDS[2], "failed");
    for (const line of errors.splice(before)) assert.match(line, REFUSED_LINE);
    assert.equal(await third.locator(".ms-error").textContent(), `The server has no agreement from ${USER} to ${NAME}, and it needs one before it loads the model. The model's files are installed, and the model is not loaded.`);
    assert.ok((await folded(third.locator(".ms-facts"))).endsWith(`asks you to agree to ${NAME}`));
    // The other card under the same terms asks again too.
    assert.equal(await goButton(card(block, IDS[3])).textContent(), "Read the terms");
    await third.locator("button.ms-again").click();
    await terms(third).waitFor();
    assert.equal(await agreeButton(third).textContent(), "I agree: load");
    await agreeButton(third).click();
    await reaches(block, IDS[2], "loaded");
  });
});

for (const [k, method, call] of [[0, "ModelInfer", "ModelInfer"], [1, "AnalyzeDocumentProgressive", "AnalyzeDocumentProgressive"]] as const) {
  test(`a model unloaded behind the page's back before ${call}: the card says that the server does not serve it any more and has its Load button back`, async () => {
    await on(() => catalogStack(CATALOG_FILE), async (page, block, stack, errors) => {
      await runBlock(block);
      await installCard(block, IDS[k]);
      const other = await stack.addDemo({ allow: [`/${ANALYSIS}/UnloadBundle`] });
      let unloaded = false;
      await page.route(
        (url) => url.pathname.endsWith(`/${method}`),
        async (route) => {
          // The run's own analysis, of the steps with no model, goes through; the try of the model waits for the unload.
          const body = new TextDecoder().decode(new Uint8Array(route.request().postDataBuffer() ?? new Uint8Array()));
          if (!unloaded && body.includes(MODELS[k].name)) {
            unloaded = true;
            await clientOf(AnalysisService, other).unloadBundle({ name: MODELS[k].name });
          }
          await route.continue();
        },
      );
      const before = errors.length;
      await runBlock(block);
      const one = card(block, IDS[k]);
      await one.locator(".ms-error").waitFor();
      assert.equal(unloaded, true, "the test unloaded the model before the try");
      for (const line of errors.splice(before)) assert.match(line, REFUSED_LINE);
      assert.equal(await one.locator(".ms-error").textContent(), "The server does not serve this model any more: it was unloaded, or the server was started again.");
      assert.equal(await one.getAttribute("data-state"), "installed");
      assert.equal(await goButton(one).textContent(), "Load");
      assert.equal(await goButton(one).isVisible(), true);
      assert.equal(await folded(serving(block)), "Serving now: nothing yet.");
      await goButton(one).click();
      await reaches(block, IDS[k], "loaded");
      await one.locator("section.ms-result").waitFor();
    });
  });
}
