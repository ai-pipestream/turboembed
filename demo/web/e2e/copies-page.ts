// What the browser tests of the lesson "Precision tiers and GPU
// acceleration" share. learn-tiers.test.ts and learn-trips.test.ts hold
// its two figures. They serve the small test model under the lesson's
// two names and change the answers on their way to the page: the test
// says which devices the server has, how far apart the vectors are and
// how long each round trip took. The page's clock stands still but for
// that, so no test depends on how fast the machine is.
// learn-copies-numbers.test.ts holds what the lesson says to the models
// themselves. What any lesson's tests share is in lesson-page.ts.

import assert from "node:assert/strict";
import * as nodeTest from "node:test";
import { create, fromBinary, toBinary } from "@bufbuild/protobuf";
import { chromium, type Browser, type Locator, type Page, type Route } from "playwright";
import { ModelInferRequestSchema, ModelInferResponseSchema, type ModelInferRequest } from "../src/gen/open_inference_grpc_pb.js";
import { BackendStatusSchema, CapabilitiesResponseSchema, DetectedDeviceSchema, DeviceBackend, DeviceKind, Dtype, type CapabilitiesResponse } from "../src/gen/turbo_analysis_pb.js";
import { lessonText, open, openLesson, type Opened } from "./lesson-page.js";
import { Stack, type StackOptions } from "./stack.js";

export const PATH = "/learn/devices/precision-and-devices";
export const LESSON = lessonText(PATH);

export const DESK = { width: 1280, height: 1000, reducedMotion: "reduce" } as const;
export const PHONE = { width: 390, height: 844, reducedMotion: "reduce" } as const;

/** The names of the lesson's two CPU copies, and of its three with a GPU. */
export const [MODEL, FAST] = ["potion-base-8M", "potion-base-8M-fast"];
export const TAGGERS = ["tagger-cpu", "tagger-gpu", "tagger-gpu-fast"];

const DEVICE = process.env.TURBO_E2E_DEVICE ?? "0";
/** The small test model under the lesson's two names. */
export const SMALL = [`name=${MODEL}`, `name=${FAST},precision=PRECISION_FASTEST`].map((as) => `${as},bundle=testdata/tiny-bert-bundle,device=${DEVICE},sessions=1`);

/** The lesson's blocks: the two for the CPU, then the same two for a GPU. */
export interface Blocks {
  tiers: Locator;
  trips: Locator;
  gpuTiers: Locator;
  gpuTrips: Locator;
}

/** The stack that a test file shares: started by the first test that asks, closed when the file's tests end. */
let shared: Promise<Stack> | null = null;
// `after` is node:test's own; the type file the tests share names `test` only.
(nodeTest as unknown as { after(fn: () => Promise<void>): void }).after(async () => {
  await (await shared)?.close();
});
export const stackOf = (o: StackOptions): Promise<Stack> => (shared ??= Stack.start(o));

/** A browser, a page of `o` and the lesson at `base` opened on it, after `before`; the page records no error by the end of `body`, but for those that `wanted` is about. */
export async function onLesson(base: string, o: Opened, body: (page: Page, blocks: Blocks) => Promise<void>, before: (page: Page) => Promise<void> = async () => {}, wanted?: RegExp): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    await before(page);
    const find = await openLesson(page, base, PATH, 4);
    await body(page, { tiers: find("tiers"), trips: find("trips"), gpuTiers: find("tiers", 1), gpuTrips: find("trips", 1) });
    assert.deepEqual(errors.filter((e) => !wanted?.test(e)), []);
  } finally {
    await browser.close();
  }
}

/** Bytes as Playwright takes them. */
const buffer = (bytes: Uint8Array): string => Buffer.from(bytes) as unknown as string;

/** Lets the server say what it has, and `change` that before the page gets it. */
export async function capable(page: Page, change: (served: CapabilitiesResponse) => void): Promise<void> {
  await page.route(
    (url) => url.pathname.endsWith("AnalysisService/Capabilities"),
    async (route) => {
      const response = await route.fetch();
      const served = fromBinary(CapabilitiesResponseSchema, new Uint8Array(await response.body()));
      change(served);
      await route.fulfill({ response, body: buffer(toBinary(CapabilitiesResponseSchema, served)) });
    },
  );
}

/** Makes the copy for `PRECISION_FASTEST` one that computes in int8, as the lesson's own model does. */
export function int8(served: CapabilitiesResponse): void {
  const run = served.bundles.find((b) => b.name === FAST)?.execution;
  if (run) run.computeDtype = Dtype.I8;
}

/** Gives the server a GPU, and the lesson's three names for one model on it. */
export function withGpu(served: CapabilitiesResponse): void {
  int8(served);
  const [backend, kind, deviceName] = [DeviceBackend.CUDA, DeviceKind.GPU, "Test GPU"];
  served.backends = [...served.backends.filter((b) => b.backend !== backend), create(BackendStatusSchema, { backend, linked: true, devices: 1 })];
  served.devices.push(create(DetectedDeviceSchema, { backend, kind, deviceName }));
  const plain = served.bundles.find((b) => b.name === MODEL);
  if (!plain?.execution || !plain.model) throw new Error(`the server does not serve ${MODEL}`);
  for (const [i, name] of TAGGERS.entries()) {
    const execution = i ? { ...plain.execution, backend, kind, deviceName, computeDtype: i > 1 ? Dtype.F16 : Dtype.F32 } : plain.execution;
    served.bundles.push({ ...plain, name, model: { ...plain.model, id: "org/tagger", sha256: "a tagger" }, execution });
  }
}

/** What a test makes of a call: the angles of the two vectors in degrees, how long the trip took, or that the server is busy. */
export interface Answer {
  /** The direction of the first text's vector, and how much further the second's is. */
  at?: [first: number, further: number];
  ms?: number;
  busy?: boolean;
}

/** The calls that a page made: the served name and the texts of each. */
export type Called = [name: string, texts: string[]][];

const textsOf = (request: ModelInferRequest): string[] => (request.inputs[0]?.contents?.bytesContents ?? []).map((b) => new TextDecoder().decode(b));

/**
 * Answers the page's calls for vectors with those that `answer` gives
 * for the `n`th call of a name, counted from 0. The server makes each
 * answer, for the name it knows, and only the numbers in it are
 * changed. The page's clock moves on by `ms` when the answer comes and
 * stands still otherwise.
 */
export async function answered(page: Page, answer: (name: string, n: number) => Answer): Promise<Called> {
  const [called, count]: [Called, Map<string, number>] = [[], new Map()];
  await page.addInitScript(() => {
    let now = 1000;
    performance.now = () => now;
    (window as unknown as { later(ms: number): void }).later = (ms) => void (now += ms);
  });
  await page.route((url) => url.pathname.endsWith("GRPCInferenceService/ModelInfer"), async (route: Route) => {
    const request = fromBinary(ModelInferRequestSchema, new Uint8Array(route.request().postDataBuffer() ?? new Uint8Array()));
    const name = request.modelName;
    const n = count.get(name) ?? 0;
    count.set(name, n + 1);
    called.push([name, textsOf(request)]);
    const { at = [0, 0], ms = 1, busy } = answer(name, n);
    await page.evaluate((ms) => (window as unknown as { later(ms: number): void }).later(ms), ms);
    if (busy) return route.fulfill({ status: 503, json: { code: "unavailable", message: "TURBO_E_BUSY: every session of the model is in use" } });
    const response = await route.fetch({ postData: buffer(toBinary(ModelInferRequestSchema, { ...request, modelName: MODEL })) });
    if (!response.ok()) return route.fulfill({ response });
    const reply = fromBinary(ModelInferResponseSchema, new Uint8Array(await response.body()));
    const [rows, dim] = (reply.outputs[0]?.shape ?? []).map(Number);
    const vectors = new Float32Array(rows * dim);
    for (let row = 0; row < rows; row++) {
      const angle = ((at[0] + (row ? at[1] : 0)) * Math.PI) / 180;
      vectors.set([Math.cos(angle), Math.sin(angle)], row * dim);
    }
    reply.rawOutputContents[0] = new Uint8Array(vectors.buffer);
    await route.fulfill({ response, body: buffer(toBinary(ModelInferResponseSchema, reply)) });
  });
  return called;
}

/**
 * The lesson on the small test model under its two names, with the
 * answers that `usual` gives when a test gives none of its own. `served`
 * says what the server has, and `wanted` is an error that the test
 * is about.
 */
export function lessonWith(usual: (name: string, n: number) => Answer) {
  return async (o: Opened, body: (page: Page, blocks: Blocks, called: Called) => Promise<void>, answer = usual, served = int8, wanted?: RegExp): Promise<void> => {
    let called: Called = [];
    const { url } = await stackOf({ models: SMALL });
    await onLesson(url, o, (page, blocks) => body(page, blocks, called), async (page) => {
      await capable(page, served);
      called = await answered(page, answer);
    }, wanted);
  };
}

/**
 * Steps into the next frame, and from then on nothing on the page moves
 * by itself: what comes back puts everything where it is `ms` after the
 * step.
 */
export async function byHand(block: Locator): Promise<(ms: number) => Promise<void>> {
  await block.evaluate((b) => {
    const page = window as unknown as { toTime(ms: number): void };
    let [now, id, waiting] = [0, 0, new Map<number, FrameRequestCallback>()];
    window.requestAnimationFrame = (f) => (waiting.set(++id, f), id);
    window.cancelAnimationFrame = (i) => void waiting.delete(i);
    const refresh = (): void => {
      const all = [...waiting.values()];
      waiting = new Map();
      for (const f of all) f(now);
    };
    b.querySelector<HTMLButtonElement>(".turbo-step")?.click();
    refresh();
    page.toTime = (ms) => {
      while (now < ms) {
        now = Math.min(ms, now + 16);
        refresh();
      }
    };
  });
  return (ms) => block.evaluate((_, ms) => (window as unknown as { toTime(ms: number): void }).toTime(ms), ms);
}

/** The picture of a drawn block, its reading line, the rows of its table and the box they scroll in. */
export const picture = (block: Locator): Locator => block.locator(".turbo-answer :is(.tw-picture, .tr-picture)");
export const reading = (block: Locator): Locator => block.locator(".turbo-answer .turbo-pointed:not([aria-hidden])");
export const read = async (block: Locator): Promise<string> => (await reading(block).textContent()) ?? "";
export const rowsOf = (block: Locator): Locator => block.locator(".turbo-answer table tbody tr:has(td)");
export const tableBox = (block: Locator): Locator => block.locator(".turbo-answer .st-scroll");
/** The devices that a run names over its picture. */
export const whereOf = async (block: Locator): Promise<string> => (await block.locator(".turbo-answer .turbo-where").textContent()) ?? "";
/** What a block says when it is off. */
export const whyOff = async (block: Locator): Promise<string> => ((await block.locator(".turbo-off").textContent()) ?? "").trim();
