// What the browser tests of the lesson "Loading models" share
// (learn-models*.test.ts): the lesson's own settings and start
// command, the catalogs a test builds for itself, a stack that serves
// one, the page with the lesson open on it, the parts of the block
// `run models`, what the page sent and what it got back.
//
// No catalog here can reach the network. The test catalog gives the
// lesson's four ids the repository's tiny test bundles as their files,
// in a file:// store of the test's own; the real index keeps every entry
// and size of the tree's index, with every address rewritten to one on
// this machine that nothing answers, and its store holds only the four
// real files of the embedding model. A file that is in no store fails
// at once, offline. What any lesson's tests share is in lesson-page.ts.

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { fromBinary } from "@bufbuild/protobuf";
import type { DescService } from "@bufbuild/protobuf";
import { createClient, type Client } from "@connectrpc/connect";
import { createConnectTransport } from "@connectrpc/connect-web";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { AnalyzeProgressiveEventSchema } from "../src/gen/turbo_analysis_pb.js";
import type { TypedDocumentResult } from "../src/gen/turbo_typed_annotations_pb.js";
import { InstallModelUpdateSchema, ListModelCatalogResponseSchema, type CatalogEntry, type InstallModelUpdate } from "../src/gen/turbo_training_pb.js";
import { answers, envelopes, htmlTable, lessonText, open, openLesson, press, scrolled, type Opened } from "./lesson-page.js";
import { Stack, type StackOptions } from "./stack.js";

// The little more of Node these tests use, beside test/node.d.ts.
declare module "node:fs" {
  export function cpSync(from: string, to: string, options: { recursive: boolean }): void;
  export function existsSync(path: string): boolean;
  export function readdirSync(path: string): string[];
  export function statSync(path: string): { isDirectory(): boolean };
  export function mkdirSync(path: string, options: { recursive: boolean }): void;
  export function writeFileSync(path: string, data: Uint8Array): void;
}
declare module "node:test" {
  export function after(fn: () => void | Promise<void>): void;
}

/** Paths joined with `/`. */
const join = (...parts: string[]): string => parts.join("/");

export const PATH = "/learn/start/loading-models";
export const LESSON = lessonText(PATH);
/** The user every stack here acts for, as the lesson's `--workbench-user "$USER"` does for a reader. */
export const USER = "reader";
export const CATALOG = "turbo.training.v1.TurboCatalogService";
export const ANALYSIS = "turbo.result.v1.AnalysisService";
/** Where nothing answers: every file address of every catalog here points under it. */
export const NOWHERE = "https://127.0.0.1:9/";
/** A proxy nothing answers, as a second lock on the server that holds the real index. */
export const NO_PROXY = { HTTPS_PROXY: "http://127.0.0.1:9", HTTP_PROXY: "http://127.0.0.1:9", ALL_PROXY: "http://127.0.0.1:9" };

/** The lesson's start command, under "Start a server with a catalog". */
export const START = LESSON.fences("Start a server with a catalog", "sh")[0] ?? "";
/** The paths of the command's `--workbench-allow`, in order. */
export const ALLOWED = [...START.matchAll(/--workbench-allow (\S+)/g)].map((m) => m[1]);

/** One `model` setting of the block, `ID[=NAME] KIND SENTENCE`, read by this test's own rule. */
export interface Model {
  id: string;
  name: string;
  kind: string;
  sentence: string;
}
export const MODELS: Model[] = (LESSON.runs.find((r) => r.name === "models")?.lines.get("model") ?? []).map((line) => {
  const m = /^([^ =]+)(?:=([^ ]+))? (embeddings|pos|dependencies|lemmas) (.+)$/.exec(line);
  if (!m) throw new Error(`a model line of the lesson is not ID[=NAME] KIND SENTENCE: ${line}`);
  return { id: m[1], name: m[2] ?? m[1], kind: m[3], sentence: m[4] };
});
export const IDS = MODELS.map((m) => m.id);

/** A file of an index entry, as `analysis/zoo/index/zoo.json` writes it. */
export interface IndexFile {
  path: string;
  url: string;
  size: number;
  sha256: string;
  sha512: string;
  also?: string[];
}
/** An entry of an index, the fields these tests read. */
export interface IndexEntry {
  id: string;
  license: string;
  license_terms: string;
  class: string;
  trained_on: { name: string; license: string; license_terms: string }[];
  files: IndexFile[];
  origin?: string;
  type?: string;
  bundle?: unknown;
  [key: string]: unknown;
}

/** The tree's own index. */
export function zooIndex(): { zoo_version: number; artifacts: IndexEntry[] } {
  return JSON.parse(new TextDecoder().decode(readFileSync("analysis/zoo/index/zoo.json")));
}

/** A catalog a test built: its folder, its index file, its file:// store and its entries. Remove it with `drop`. */
export interface Catalog {
  dir: string;
  index: string;
  store: string;
  entries: IndexEntry[];
  entry(id: string): IndexEntry;
}

const sha = (kind: "sha256" | "sha512", b: Uint8Array): string => createHash(kind).update(b).digest("hex");

function catalogOf(dir: string, artifacts: IndexEntry[]): Catalog {
  const index = join(dir, "index.json");
  writeFileSync(index, JSON.stringify({ zoo_version: 1, artifacts }));
  return {
    dir,
    index,
    store: join(dir, "store"),
    entries: artifacts,
    entry(id) {
      const e = artifacts.find((a) => a.id === id);
      if (!e) throw new Error(`the catalog has no ${id}`);
      return e;
    },
  };
}

/** The files under `dir`, each by its path from there with `/`, in sorted order. */
function walk(dir: string): string[] {
  const out: string[] = [];
  (function go(d: string): void {
    for (const n of readdirSync(d).sort()) {
      const p = join(d, n);
      if (statSync(p).isDirectory()) go(p);
      else out.push(p.slice(dir.length + 1));
    }
  })(dir);
  return out;
}

export interface TestCatalogOptions {
  /** Adds `tiny-large`: one file of this many bytes, which takes the server a while to check; no manifest, so it installs and is not loaded. */
  large?: number;
}

/**
 * The test catalog: the lesson's four ids, each with the fields of its
 * entry in the tree's index (licence, class, terms, what it learned
 * from) and a tiny test bundle as its files: the plain one for the
 * embeddings card, the one with the part-of-speech, dependency and lemma
 * heads for the other three. Each manifest names the licence the entry
 * asks for and ends with line ends of its own, so that no two entries
 * share a manifest. Then `tiny-research-only` (class local-only, its
 * files in no store, so its install fails at once) and `tiny-word-list`
 * (one file, no manifest: it installs and is not loaded). Every address
 * is under `NOWHERE`.
 */
export function testCatalog(o: TestCatalogOptions = {}): Catalog {
  const dir = mkdtempSync(`${tmpdir()}/turbo-e2e-models-`);
  const blobs = join(dir, "store", "blobs", "sha256");
  mkdirSync(blobs, { recursive: true });
  const real = zooIndex().artifacts;
  const files = (bundle: string, id: string, licence: string, keep: boolean, only?: string[], ends = 0): IndexFile[] =>
    walk(bundle)
      .filter((f) => !only || only.includes(f))
      .map((f) => {
        let b = new Uint8Array(readFileSync(join(bundle, f)));
        if (f === "manifest.json") b = new TextEncoder().encode(new TextDecoder().decode(b).replace('"license": "Apache-2.0"', `"license": "${licence}"`) + "\n".repeat(ends));
        const sha256 = sha("sha256", b);
        if (keep) writeFileSync(join(blobs, sha256), b);
        return { path: f, url: `${NOWHERE}${id}/${f}`, size: b.length, sha256, sha512: sha("sha512", b) };
      });
  const bert = "testdata/tiny-bert-bundle";
  const heads = "testdata/tiny-bert-heads-bundle";
  const like = (id: string, bundle: string, ends: number): IndexEntry => {
    const r = real.find((a) => a.id === id);
    if (!r) throw new Error(`the tree's index has no ${id}`);
    const { type: _t, bundle: _b, origin: _o, files: _f, ...rest } = r;
    // The manifest names the licence the entry's terms ask for, so the share-alike card's bundle is share-alike too.
    const asked = r.class === "CLASS_SHARE_ALIKE" ? (r.trained_on.find((s) => s.license.startsWith("CC-BY-SA"))?.license ?? r.license) : r.license;
    return { ...rest, files: files(bundle, id, asked, true, undefined, ends) } as IndexEntry;
  };
  const artifacts: IndexEntry[] = IDS.map((id, k) => like(id, id === POTION ? bert : heads, k));
  artifacts.push(
    {
      id: "tiny-research-only", kind: "KIND_MODEL", component: "COMPONENT_RERANKER", language: "en", format: "FORMAT_SAFETENSORS", version: "1", license: "MIT",
      license_terms: `${NOWHERE}tiny-research-only/README.md`, origin: `${NOWHERE}tiny-research-only/`,
      trained_on: [{ name: "A test corpus under research-only terms", license: "LicenseRef-RestrictedPublic", license_terms: `${NOWHERE}tiny-research-only/terms` }],
      class: "CLASS_LOCAL_ONLY", attribution: "A test entry under terms that allow research only.", files: files(bert, "tiny-research-only", "MIT", false),
    },
    {
      id: "tiny-word-list", kind: "KIND_LEXICON", language: "en", format: "FORMAT_TEXT", version: "1", license: "MIT", license_terms: `${NOWHERE}tiny-word-list/LICENSE`,
      trained_on: [], class: "CLASS_PERMISSIVE", attribution: "A test word list.", files: files(bert, "tiny-word-list", "MIT", true, ["tokenizer.json"]),
    },
  );
  if (o.large) {
    // Bytes of a pattern, so the file is the same on every run and checking it takes the server a while.
    const b = new Uint8Array(o.large);
    for (let i = 0; i < b.length; i++) b[i] = (i * 2654435761) >>> 24;
    const sha256 = sha("sha256", b);
    writeFileSync(join(blobs, sha256), b);
    artifacts.push({
      id: "tiny-large", kind: "KIND_LEXICON", language: "en", format: "FORMAT_TEXT", version: "1", license: "MIT", license_terms: `${NOWHERE}tiny-large/LICENSE`,
      trained_on: [], class: "CLASS_PERMISSIVE", attribution: "A large test file.",
      files: [{ path: "large.bin", url: `${NOWHERE}tiny-large/large.bin`, size: b.length, sha256, sha512: sha("sha512", b) }],
    });
  }
  return catalogOf(dir, artifacts);
}

/**
 * The tree's own index with no way to the network left: every file's
 * address rewritten to `NOWHERE/<id>/<path>`, every file's other
 * addresses (`also`) deleted, every entry's `origin` rewritten to
 * `NOWHERE/<id>/`, and every entry's recipe (`type`, `bundle`) deleted.
 * Throws if any address but one under `NOWHERE` is left.
 */
export function offlineIndex(): { zoo_version: number; artifacts: IndexEntry[] } {
  const idx = zooIndex();
  for (const a of idx.artifacts) {
    for (const f of a.files ?? []) {
      f.url = `${NOWHERE}${a.id}/${f.path}`;
      delete f.also;
    }
    if (a.origin !== undefined) a.origin = `${NOWHERE}${a.id}/`;
    delete a.type;
    delete a.bundle;
  }
  for (const a of idx.artifacts) {
    for (const f of a.files ?? []) {
      for (const address of [f.url, ...(f.also ?? [])]) if (!address.startsWith(NOWHERE)) throw new Error(`the offline index still has the address ${address}`);
    }
    if (a.origin !== undefined && !a.origin.startsWith(NOWHERE)) throw new Error(`the offline index still has the origin ${a.origin}`);
  }
  const text = JSON.stringify(idx);
  for (const m of text.matchAll(/"(url|origin)":"([^"]*)"/g)) if (!m[2].startsWith(NOWHERE)) throw new Error(`the offline index still has the address ${m[2]}`);
  if (/"also"|"bundle"|"type"/.test(text)) throw new Error("the offline index still has another way to the network");
  return idx;
}

/** The id of the embedding model whose real files the lessons' bundle holds. */
export const POTION = "minishlab-potion-base-8m";

/**
 * The real index offline (`offlineIndex`), and a file:// store that holds
 * the four files of `${bundle}` (the lessons' potion-base-8M), each
 * checked first against the size and the SHA-256 the index lists.
 */
export function realCatalog(bundle: string): Catalog {
  const idx = offlineIndex();
  const dir = mkdtempSync(`${tmpdir()}/turbo-e2e-models-real-`);
  const blobs = join(dir, "store", "blobs", "sha256");
  mkdirSync(blobs, { recursive: true });
  const potion = idx.artifacts.find((a) => a.id === POTION);
  if (!potion) throw new Error(`the tree's index has no ${POTION}`);
  for (const f of potion.files) {
    const b = new Uint8Array(readFileSync(join(bundle, f.path)));
    const sum = sha("sha256", b);
    assert.ok(b.length === f.size && sum === f.sha256, `The lesson's bundle is no longer the catalog's model: ${f.path} in ${bundle} is ${b.length} bytes with SHA-256 ${sum}, and the index lists ${f.size} bytes with ${f.sha256}.`);
    writeFileSync(join(blobs, sum), b);
  }
  return catalogOf(dir, idx.artifacts);
}

/** Removes a catalog's folder. */
export function drop(c: Catalog | null): void {
  if (c) rmSync(c.dir, { recursive: true, force: true });
}

/**
 * A stack on `c` that may do everything the lesson's start command lets
 * it: `--zoo --admin`, no model of its own, a catalog folder of its own,
 * the test's user and the command's three calls forwarded. `o` adds to
 * or overrides that.
 */
export function catalogStack(c: Catalog, o: StackOptions = {}): Promise<Stack> {
  return Stack.start({ models: [], zoo: true, admin: true, catalogIndex: c.index, catalogStore: `file://${c.store}`, user: USER, allow: ALLOWED, env: NO_PROXY, ...o });
}

/** A copy of the manual whose lesson block has `extra` model lines after its own, for a card the lesson does not have. Remove it with `rmSync`. */
export function manualWith(extra: string[]): string {
  const dir = mkdtempSync(`${tmpdir()}/turbo-e2e-manual-`);
  cpSync("manual", dir, { recursive: true });
  const file = join(dir, "start/loading-models.md");
  const text = new TextDecoder().decode(readFileSync(file));
  const last = MODELS.length ? `model: ${(LESSON.runs[0].lines.get("model") ?? []).at(-1)}\n` : "";
  assert.ok(text.includes(last), "the lesson's last model line is in the copy");
  writeFileSync(file, text.replace(last, `${last}${extra.map((l) => `model: ${l}\n`).join("")}`));
  return dir;
}

/**
 * A browser, a page of `o` and the lesson open on `stack`; closed after
 * `body`. The page records no error by the end, but for the lines a test
 * takes away itself (`refusedLines`).
 */
export async function onLesson(stack: Stack, o: Opened, body: (page: Page, block: Locator, errors: string[]) => Promise<void>): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    const find = await openLesson(page, stack.url, PATH, 1);
    await body(page, find("models"), errors);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

/** The line the browser itself logs when the server refuses a call with an HTTP status. */
export const REFUSED_LINE = /^console: Failed to load resource: the server responded with a status of \d{3}\b/;

/** Waits up to 2 s for `n` more lines in `errors` after `before`, takes them away, and holds that they are `n` and each the browser's refused line. */
export async function refusedLines(page: Page, errors: string[], before: number, n: number): Promise<void> {
  for (let i = 0; i < 20 && errors.length < before + n; i++) await page.waitForTimeout(100);
  const fresh = errors.splice(before);
  assert.equal(fresh.length, n, `${n} refused line(s) logged: ${fresh.join(" | ")}`);
  for (const line of fresh) assert.match(line, REFUSED_LINE);
}

/** The calls Run makes, in order. */
export const READS = ["ListModelCatalog", "ListLicenceAcceptances", "Capabilities", "AnalyzeDocumentProgressive"];

/** A desktop window with reduced motion, so that nothing is waited for that only moves. */
export const DESK: Opened = { width: 1280, height: 900, reducedMotion: "reduce" };

/** A fresh stack on `c`, with no model installed, and the lesson open on it at `o`; all closed after `body`. */
export async function onFresh(c: Catalog, o: Opened, body: (page: Page, block: Locator, stack: Stack, errors: string[]) => Promise<void>, options: StackOptions = {}): Promise<void> {
  const stack = await catalogStack(c, options);
  try {
    await onLesson(stack, o, (page, block, errors) => body(page, block, stack, errors));
  } finally {
    await stack.close();
  }
}

// ---------------------------------------------------------------------
// The block's parts

/** The answer of the block: what Run drew. */
export const drawn = (block: Locator): Locator => block.locator(".turbo-answer .ms-run");
/** The cards of the `model` lines; the card of what the server finds with no model is `built`. */
export const cards = (block: Locator): Locator => block.locator("article.ms-card[data-id]");
export const card = (block: Locator, id: string): Locator => block.locator(`article.ms-card[data-id="${id}"]`);
export const built = (block: Locator): Locator => block.locator("article.ms-built");
/** The button in a card's head. */
export const goButton = (c: Locator): Locator => c.locator(".ms-head button.ms-go");
/** Every button in sight that changes something or leads to a change: install, load, the agreement, try again. */
export const goButtons = (where: Locator): Locator => where.locator("button.ms-go:visible");
export const agreeButton = (c: Locator): Locator => c.locator(".ms-terms button.ms-agree");
export const notNowButton = (c: Locator): Locator => c.locator(".ms-terms button.ms-not-now");
export const terms = (c: Locator): Locator => c.locator("section.ms-terms");
export const notices = (block: Locator): Locator => block.locator("p.ms-note");
export const says = (block: Locator): Locator => block.locator("p.turbo-says.ms-says[role=status]");
export const why = (block: Locator): Locator => block.locator("p.ms-says .ms-why");
export const serving = (block: Locator): Locator => block.locator("p.ms-serving");
export const legal = (c: Locator): Locator => c.locator(".ms-legal");
export const logBox = (block: Locator): Locator => block.locator("details.ms-log .turbo-scroll");
export const bars = (c: Locator): Locator => c.locator("li.ms-file");

/** A text with its white space folded. */
export const folded = async (l: Locator): Promise<string> => ((await l.textContent()) ?? "").replace(/\s+/g, " ").trim();

/** Presses Run and waits until the block has drawn its answer and the page has stopped scrolling. */
export async function runBlock(block: Locator): Promise<void> {
  await press(block);
  await drawn(block).waitFor();
  await scrolled(block.page());
}

/** The rows of "What the page sent": `#`, call, for, answer, took. */
export const logRows = (block: Locator): Promise<string[][]> => htmlTable(block.locator("details.ms-log table"));

/** Each model card's `data-state`, in card order. */
export const states = (block: Locator): Promise<string[]> => cards(block).evaluateAll((cs) => cs.map((c) => c.getAttribute("data-state") ?? ""));

/** Waits until card `id` reads `state`. */
export async function reaches(block: Locator, id: string, state: string, timeout = 60_000): Promise<void> {
  await card(block, id).and(block.page().locator(`[data-state="${state}"]`)).waitFor({ timeout });
}

/** Clicks the button of card `id` and waits until the card is loaded, its model tried. */
export async function installCard(block: Locator, id: string): Promise<void> {
  await goButton(card(block, id)).click();
  await reaches(block, id, "loaded");
}

/** Reads the terms of card `id`, agrees, and waits until the card is loaded. */
export async function agreeCard(block: Locator, id: string): Promise<void> {
  await goButton(card(block, id)).click();
  await agreeButton(card(block, id)).click();
  await reaches(block, id, "loaded");
}

/** Installs and loads the lesson's four models: the third card asks for an agreement, which serves the fourth too. */
export async function installAll(block: Locator): Promise<void> {
  await installCard(block, IDS[0]);
  await installCard(block, IDS[1]);
  await agreeCard(block, IDS[2]);
  await installCard(block, IDS[3]);
}

/** Holds every call to `method` from now on until the function it gives is called. */
export async function hold(page: Page, method: string): Promise<() => void> {
  let release = (): void => undefined;
  const gate = new Promise<void>((resolve) => (release = resolve));
  await page.route(
    (url) => url.pathname.endsWith(`/${method}`),
    async (route) => {
      await gate;
      await route.continue();
    },
  );
  return release;
}

// ---------------------------------------------------------------------
// What the page did, watched from inside it

/** What `watch` saw: each card's states in order, every sentence written into the reading line, and each card's bars at every redraw. */
export interface Watched {
  states: Record<string, string[]>;
  says: string[];
  bars: Record<string, string[][]>;
}

/**
 * Watches the block's answer from now on: every `data-state` a card
 * takes (each change's old value is the value the change before it set,
 * so none set and replaced within one task is missed), every sentence
 * written into the reading line, and the bars each time they are drawn.
 * Read it with `watched`.
 */
export async function watch(block: Locator): Promise<void> {
  await block.evaluate((b) => {
    const w = { olds: {} as Record<string, string[]>, says: [] as string[], bars: {} as Record<string, string[][]> };
    (window as unknown as { e2eWatch: typeof w }).e2eWatch = w;
    const box = b.querySelector(".turbo-answer") as Element;
    new MutationObserver((records) => {
      for (const r of records) {
        const t = r.target as Element;
        if (r.type === "attributes" && t.matches("article.ms-card[data-id]")) (w.olds[t.getAttribute("data-id") ?? ""] ??= []).push(r.oldValue ?? "");
        if (r.type !== "childList") continue;
        // The reading line's first part holds what the page is doing.
        if (t.parentElement?.matches("p.ms-says") && !t.matches(".ms-why")) w.says.push([...r.addedNodes].map((n) => n.textContent ?? "").join(""));
        for (const n of r.addedNodes) {
          if (!(n instanceof Element) || !n.matches("ul.ms-bars")) continue;
          const id = t.closest("article.ms-card")?.getAttribute("data-id") ?? "";
          (w.bars[id] ??= []).push([...n.querySelectorAll("li.ms-file")].map((li) => li.getAttribute("data-bar") ?? ""));
        }
      }
    }).observe(box, { subtree: true, childList: true, attributes: true, attributeFilter: ["data-state"], attributeOldValue: true });
  });
}

/** What `watch` has seen so far; a card's states run from its first old value to its state now, a repeat run together. */
export function watched(block: Locator): Promise<Watched> {
  return block.evaluate((b) => {
    const w = (window as unknown as { e2eWatch: { olds: Record<string, string[]>; says: string[]; bars: Record<string, string[][]> } }).e2eWatch;
    const states: Record<string, string[]> = {};
    for (const c of b.querySelectorAll("article.ms-card[data-id]")) {
      const id = c.getAttribute("data-id") ?? "";
      const all = [...(w.olds[id] ?? []), c.getAttribute("data-state") ?? ""];
      states[id] = all.filter((s, i) => i === 0 || s !== all[i - 1]);
    }
    return { states, says: [...w.says], bars: w.bars };
  });
}

// ---------------------------------------------------------------------
// What the page sent and got

/** Counts the calls to `method` open at once from now on: `most` is the largest number seen. */
export function overlap(page: Page, method: string): { open: () => number; most: () => number; count: () => number } {
  let now = 0;
  let most = 0;
  let count = 0;
  const ours = (r: { method(): string; url(): string }): boolean => r.method() === "POST" && r.url().endsWith(`/${method}`);
  page.on("request", (r) => {
    if (!ours(r)) return;
    now += 1;
    count += 1;
    most = Math.max(most, now);
  });
  const done = (r: { method(): string; url(): string }): void => void (ours(r) && (now -= 1));
  page.on("requestfinished", done);
  page.on("requestfailed", done);
  return { open: () => now, most: () => most, count: () => count };
}

/** The catalog as the page got it from `ListModelCatalog`, from now on: call `read()` after Run. */
export function catalogAnswers(page: Page): { read: () => Promise<CatalogEntry[]> } {
  const got = answers(page, `${CATALOG}/ListModelCatalog`);
  return {
    async read() {
      assert.ok(got.length > 0, "the page got an answer from ListModelCatalog");
      return fromBinary(ListModelCatalogResponseSchema, await got[got.length - 1]).entries;
    },
  };
}

/** Every `InstallModel` stream the page gets from now on, each as its messages decoded. */
export function installStreams(page: Page): { read: () => Promise<InstallModelUpdate[][]> } {
  const got = answers(page, `${CATALOG}/InstallModel`);
  return { read: async () => Promise.all(got.map(async (b) => envelopes(await b).map((m) => fromBinary(InstallModelUpdateSchema, m)))) };
}

/** The typed result of the final event of every `AnalyzeDocumentProgressive` answer the page gets from now on, in order. */
export function analyses(page: Page): { read: () => Promise<TypedDocumentResult[]> } {
  const got = answers(page, `${ANALYSIS}/AnalyzeDocumentProgressive`);
  return {
    read: async () =>
      Promise.all(
        got.map(async (b) => {
          const done = envelopes(await b).map((m) => fromBinary(AnalyzeProgressiveEventSchema, m)).find((e) => e.event.case === "complete");
          if (done?.event.case !== "complete" || !done.event.value.typed) throw new Error("an analysis ended with no typed result");
          return done.event.value.typed;
        }),
      ),
  };
}

/** A client that is not the page, through the address `url`. */
export function clientOf<S extends DescService>(service: S, url: string): Client<S> {
  return createClient(service, createConnectTransport({ baseUrl: url, useBinaryFormat: true }));
}

/** Holds every file of `entry` in `dir` to the size, the SHA-256 and the SHA-512 the catalog lists. */
export function holdFiles(dir: string, entry: { files: { path: string; size: number | bigint; sha256: string; sha512: string }[] }): void {
  for (const f of entry.files) {
    const b = readFileSync(join(dir, f.path));
    assert.equal(b.length, Number(f.size), `${f.path} on disk has the catalog's size`);
    assert.equal(sha("sha256", b), f.sha256, `${f.path} on disk has the catalog's SHA-256`);
    assert.equal(sha("sha512", b), f.sha512, `${f.path} on disk has the catalog's SHA-512`);
  }
}

/** What `acceptances.json` in a stack's catalog folder holds now: null when the file does not exist. */
export function acceptances(stack: Stack): unknown {
  const file = join(stack.catalogDir, "acceptances.json");
  return existsSync(file) ? JSON.parse(new TextDecoder().decode(readFileSync(file))) : null;
}

/** Each `n,nnn` of a string as a number. */
export const num = (s: string): number => Number(s.replaceAll(",", ""));

/** The server's sentence in a status message: the message without its machine code (`TURBO_E_BUSY: `) in front. */
export const sentence = (message: string): string => message.replace(/^TURBO_E_[A-Z_]+: /, "");
