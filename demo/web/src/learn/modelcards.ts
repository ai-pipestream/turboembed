// The cards of `run models` (docs/manual.md, "A block that changes the
// server"): what the server serves now, the sample with what the server
// finds in it with no model, one card for each `model` setting with its
// facts, its licences and its one button, the reading line, and the
// table of every call the page sent. A card installs its model, loads
// it, tries it on the sample and shows what it found. Every sentence
// and every decision comes from viz/modelstory.ts and the modules
// beside it; here they are drawn and the buttons worked.
//
// The page works on one card at a time. A click while another card is
// at work queues the card, and a failure ends that card only. While
// anything is at work the block's Run button is off, because a run draws
// the cards anew. A block drawn again stops the one before it.

import { create } from "@bufbuild/protobuf";
import { ConnectError } from "@connectrpc/connect";
import { el } from "../dom.js";
import { cancelled } from "../errors.js";
import { AnalyzePipelineRequestSchema, DeviceBackend, type CapabilitiesResponse } from "../gen/turbo_analysis_pb.js";
import type { CatalogEntry, ListLicenceAcceptancesResponse, ListModelCatalogResponse } from "../gen/turbo_training_pb.js";
import { InstallStage } from "../gen/turbo_training_pb.js";
import { OffsetMode } from "../gen/turbo_typed_annotations_pb.js";
import { NO_DIR, agreeFault, alreadyServed, installFault, loadFault, noFolder, notServed, tryFault, wantsAgreement, type About, type Fault } from "../viz/modelfaults.js";
import { lemmaWords, notTried, parsedWords, scored, stepsOf, taggedWords, widthOf, type Found, type Result } from "../viz/modelfinds.js";
import {
  CANNOT_LOAD,
  FROM,
  NO_CATALOG,
  SERVING,
  TITLES,
  TRY_AGAIN,
  agreeLabel,
  agreementsOf,
  answers,
  buttonOf,
  canLoad,
  deviceAsk,
  deviceOf,
  factsOf,
  failBars,
  filesLine,
  foldBars,
  lineOf,
  loadingLine,
  mayWork,
  missingOf,
  noticesOf,
  recorded,
  retryOnCpu,
  runOff,
  says,
  servingLine,
  stateOf,
  tryingLine,
  without,
  type Agreement,
  type Allowed,
  type Bar,
  type Card,
  type LogRow,
  type ModelSetting,
} from "../viz/modelstory.js";
import { analyzed, annotationsOf, typedOf } from "./analysis.js";
import type { Context } from "./contract.js";
import { callLog, timed, type AddRow } from "./modellog.js";
import { barsPart, chipParts, factsParts, faultPart, fromParts, named, termsPart, whole, type Terms } from "./modelparts.js";
import { drawResult } from "./modelresults.js";
import { drawSample } from "./modelsample.js";

/** What `run models` read on Run, for the cards to draw. */
export interface ModelsRead {
  models: ModelSetting[];
  sample: string;
  /** Empty when the reader's box is: the embeddings card then asks for a question. */
  question: string;
  /** Null when the server has no catalog. */
  catalog: ListModelCatalogResponse | null;
  /** Null for a recorded answer, which sends nothing. */
  acceptances: ListLicenceAcceptancesResponse | null;
  capabilities: CapabilitiesResponse | null;
  /** What the server found in the sample with no model; null for a recorded answer. */
  found: Found | null;
  /** The writes the bridge does not forward, by method name. */
  off: string[];
  /** Every call of this page so far. The cards add theirs. */
  log: LogRow[];
}

/** What each block has at work, so that a block drawn again stops it, and whether its table of calls was left open. */
const working = new WeakMap<HTMLElement, { stop: AbortController; log: HTMLDetailsElement }>();

/** The parts of a card that change. */
interface View {
  root: HTMLElement;
  chip: HTMLElement;
  button: HTMLButtonElement;
  facts: HTMLElement;
  from: HTMLElement | null;
  /** Whether `from` was last drawn for a card that asks, null before the first time. */
  asked: boolean | null;
  bars: HTMLElement;
  /** What the card is doing, with its seconds, or how it is loaded. */
  now: HTMLElement;
  fault: HTMLElement;
  terms: HTMLElement;
  result: HTMLElement;
  /** The agreement while it is open. */
  open: Terms | null;
}

/** How often the seconds of the card at work are looked at. */
const TICK_MS = 250;

/** Draws the block into `box` from what Run read. */
export function drawModels(box: HTMLElement, read: ModelsRead, ctx: Context): void {
  const before = working.get(box);
  before?.stop.abort();
  const stop = new AbortController();
  ctx.signal.addEventListener("abort", () => stop.abort(), { once: true });
  const signal = stop.signal;

  const log = callLog(read.log);
  log.root.open = before?.log.open ?? false;
  working.set(box, { stop, log: log.root });
  const add: AddRow = (row) => {
    // A block that was drawn anew sends nothing more from the old drawing.
    if (signal.aborted) return () => undefined;
    read.log.push(row);
    return log.add(row);
  };

  // The reading line: what the page is doing, then why Run is off while it is. Only the part that changed is read out.
  const saying = el("span");
  const why = named(el("span", { class: "ms-why" }));
  const line = el("p", { class: "turbo-says ms-says", role: "status", "aria-atomic": "false" }, saying, " ", why);
  const say = (text: string): void => void (saying.textContent = text);

  const live = ctx.source.kind === "live";
  const user = read.acceptances?.user ?? "";
  const allowed: Allowed = { user, admin: read.acceptances?.admin ?? false, off: read.off, live: live && read.acceptances !== null };
  const notes = (read.catalog ? (read.acceptances ? noticesOf(read.acceptances, read.off) : []) : [NO_CATALOG]).map((text) => named(el("p", { class: "ms-note", text })));
  const because = notes.map((n) => n.id).join(" ");

  const bundles = read.capabilities?.bundles ?? [];
  const served = bundles.map((b) => b.name);
  const serving = el("p", { class: "ms-serving" });
  const drawServing = (): void => {
    // Each name a pill, with its comma or the closing full stop beside it: the text reads as servingLine does.
    const pills = served.map((name, i) => el("span", { class: "ms-item" }, el("span", { class: "ms-pill", text: name }), i === served.length - 1 ? "." : ", "));
    serving.replaceChildren(...(served.length ? [el("span", { class: "ms-label", text: `${SERVING} ` }), ...pills] : [servingLine([])]));
  };

  const entries = new Map((read.catalog?.entries ?? []).map((e) => [e.id, e]));
  let agreed = agreementsOf(read.acceptances);
  const cards: Card[] = (read.catalog ? read.models : []).map((model) => {
    const entry = entries.get(model.id);
    const device = deviceOf(bundles.find((b) => b.name === model.name)?.execution);
    return { model, entry, missing: missingOf(entry, agreed), installed: entry?.installed ?? false, doing: { kind: "idle" }, device };
  });
  /** Takes in what is agreed to now: every card under the same terms asks for them, or no longer does. */
  const agreedNow = (all: Agreement[]): void => {
    agreed = all;
    for (const c of cards) c.missing = missingOf(c.entry, agreed);
  };
  const views = new Map<Card, View>();
  const view = (c: Card): View => views.get(c)!;
  const title = (c: Card): string => TITLES[c.model.kind];
  /** The folders the installs on this page reported, by catalog id. */
  const dirs = new Map<string, string>();

  // The jobs: one at a time, in the order of the clicks.
  const queue: (() => Promise<void>)[] = [];
  let busy = false;
  const drain = async (): Promise<void> => {
    if (busy) return;
    busy = true;
    for (let job = queue.shift(); job && !signal.aborted; job = queue.shift()) await job();
    busy = false;
    lock();
  };
  let locked = false;
  const lock = (): void => {
    const reason = signal.aborted ? "" : runOff(cards, queue.length);
    why.textContent = reason;
    const block = box.closest<HTMLElement>(".turbo-block");
    if (!block || locked === (reason !== "")) return;
    locked = reason !== "";
    const run = block.querySelector<HTMLButtonElement>(".turbo-run");
    if (run) {
      run.disabled = locked;
      if (locked) run.setAttribute("aria-describedby", why.id);
      else run.removeAttribute("aria-describedby");
    }
    for (const b of block.querySelectorAll<HTMLTextAreaElement | HTMLInputElement>(".turbo-lines textarea, .turbo-lines input")) b.readOnly = locked;
    for (const b of block.querySelectorAll<HTMLButtonElement>(".turbo-reset")) b.disabled = locked;
  };

  // The seconds of the card at work, counted from `t0` in words that `line` makes. No live region holds them.
  let counting: { c: Card; t0: number; line: (ms: number) => string } | null = null;
  let timer: ReturnType<typeof setInterval> | undefined;
  const tick = (): void => {
    if (!counting || signal.aborted) {
      clearInterval(timer);
      timer = undefined;
      return;
    }
    const text = counting.line(performance.now() - counting.t0);
    const now = view(counting.c).now;
    if (now.textContent !== text) now.replaceChildren(...whole(text));
  };
  const count = (c: Card, text: (ms: number) => string): void => {
    counting = { c, t0: performance.now(), line: text };
    tick();
    timer ??= setInterval(tick, TICK_MS);
  };

  const drawCard = (c: Card): void => {
    const v = view(c);
    const inside = v.root.contains(document.activeElement);
    const state = stateOf(c, served);
    v.root.dataset.state = state;
    v.chip.dataset.state = state;
    v.chip.replaceChildren(...chipParts(state));
    v.facts.replaceChildren(...factsParts(factsOf(c, agreed)));
    const asks = c.missing.length > 0;
    if (c.entry && v.from && v.asked !== asks) v.from.replaceChildren(...fromParts(c.entry, asks));
    v.asked = asks;
    const button = buttonOf(c, served, allowed);
    const again = button && c.doing.kind === "failed" ? el("button", { type: "button", class: "ms-go ms-again" }) : null;
    v.button.hidden = !button || again !== null;
    const on = again ?? v.button;
    if (button) {
      on.textContent = button.label;
      on.disabled = !button.enabled;
      if (!button.enabled && because) on.setAttribute("aria-describedby", because);
      else on.removeAttribute("aria-describedby");
      on.onclick = () => (button.does === "terms" ? (v.open ? closeTerms(c) : openTerms(c)) : start(c));
      if (button.does === "terms") on.setAttribute("aria-expanded", String(v.open !== null));
      else on.removeAttribute("aria-expanded");
      if (v.open) on.setAttribute("aria-controls", v.open.root.id);
      else on.removeAttribute("aria-controls");
    }
    v.fault.replaceChildren(...(c.doing.kind === "failed" ? [faultPart(c.doing.fault, again)] : []));
    if (counting?.c !== c) v.now.textContent = lineOf(c, served);
    // A reader whose button went keeps the keyboard on this card: on the button that came for it, else on the card.
    const lost = inside && (!v.root.contains(document.activeElement) || (v.button.hidden && document.activeElement === v.button));
    if (again && !again.disabled && (lost || document.activeElement === v.root)) again.focus({ preventScroll: true });
    else if (lost) v.root.focus({ preventScroll: true });
  };
  const refresh = (...only: Card[]): void => {
    for (const c of only.length ? only : cards) drawCard(c);
    lock();
  };
  const drawBars = (c: Card, bars: readonly Bar[], ticking = false): void => {
    view(c).bars.replaceChildren(...(c.entry && bars.length ? [barsPart(c.entry, bars, ticking)] : []));
  };

  // The agreement, which sends nothing until its button is pressed.
  const closeTerms = (c: Card): void => {
    const v = view(c);
    if (!v.open) return;
    v.open = null;
    v.terms.replaceChildren();
    say(says.closed(title(c)));
    drawCard(c);
    (v.button.hidden ? v.fault.querySelector<HTMLElement>(".ms-again") : v.button)?.focus();
  };
  const openTerms = (c: Card): void => {
    const v = view(c);
    if (!c.entry) return;
    const t = termsPart(c.entry, c.missing, user, agreeLabel(c));
    v.open = t;
    t.agree.disabled = !mayWork(c, allowed);
    if (t.agree.disabled && because) t.agree.setAttribute("aria-describedby", because);
    t.agree.addEventListener("click", () => void agree(c));
    t.notNow.addEventListener("click", () => closeTerms(c));
    t.root.addEventListener("keydown", (e) => {
      if (e.key !== "Escape") return;
      e.preventDefault();
      closeTerms(c);
    });
    v.terms.replaceChildren(t.root);
    say(says.opened(title(c)));
    drawCard(c);
    t.heading.focus();
  };

  const fail = (c: Card, fault: Fault): void => {
    c.doing = { kind: "failed", fault };
    say(says.ended(title(c), fault.sentence));
    refresh(c);
  };
  /** Whether a call ended because the page stopped it: the card is then left as it was. */
  const halted = (c: Card, e: unknown): boolean => {
    if (!signal.aborted && !cancelled(e)) return false;
    counting = null;
    c.doing = { kind: "idle" };
    if (!signal.aborted) refresh(c);
    return true;
  };

  const agree = async (c: Card): Promise<void> => {
    const e = c.entry;
    const v = view(c);
    if (!e || !v.open) return;
    const asked = [...c.missing];
    v.open = null;
    c.doing = { kind: "waiting" };
    // The card is drawn before the agreement goes, so that the focus moves from its button to the card.
    v.root.focus({ preventScroll: true });
    v.terms.replaceChildren();
    refresh(c);
    // The agreement can be taller than a phone's window: with it gone the card would be above it.
    v.root.scrollIntoView({ block: "nearest" });
    let licence = "";
    try {
      // The request as the Models tab makes it. That module reaches the page's own clients when it is
      // loaded, so it is loaded at the click: the rest of the block stays testable under Node.
      const { acceptance } = await import("../tabs/licences.js");
      for (const t of asked) {
        licence = t.licence;
        say(says.agreeing(title(c), user, licence));
        const r = await timed(add, "RecordLicenceAcceptance", title(c), () => ctx.clients.catalog.recordLicenceAcceptance(acceptance(e, t), { signal }), (x) => answers.recorded(x.user));
        agreedNow(recorded(agreed, t, r.acceptedAt));
        // An agreement that stands open on a card with nothing left to ask closes.
        for (const other of cards.filter((x) => view(x).open && !x.missing.length)) {
          view(other).open = null;
          view(other).terms.replaceChildren();
        }
      }
    } catch (err) {
      if (!halted(c, err)) fail(c, agreeFault(err, licence, c.installed));
      return refresh();
    }
    refresh();
    start(c);
  };

  const install = async (c: Card, e: CatalogEntry, about: About): Promise<void> => {
    let bars: Bar[] = e.files.map(() => "empty");
    let messages = 0;
    let bytes = 0n;
    const moved = (): void => {
      drawBars(c, bars, about.verified);
      count(c, (ms) => filesLine(bars, e.files, ms));
    };
    moved();
    try {
      await timed(
        add,
        "InstallModel",
        title(c),
        async () => {
          for await (const u of ctx.clients.catalog.installModel({ artifactId: c.model.id }, { signal })) {
            messages++;
            if (u.update.case === "installed") dirs.set(c.model.id, u.update.value.dir);
            if (u.update.case !== "progress") continue;
            const p = u.update.value;
            const k = p.fileCount || e.files.length;
            const path = e.files[p.fileIndex]?.path ?? p.path;
            bars = foldBars(bars, p.stage, p.fileIndex);
            if (p.stage === InstallStage.ADMITTED) say(says.admitted(title(c), p.bytes, e));
            if (p.stage === InstallStage.DOWNLOADING) {
              about.file = path;
              say(says.asked(title(c), p.fileIndex + 1, k, path));
            }
            if (p.stage === InstallStage.DOWNLOADED) say(says.arrived(title(c), p.fileIndex + 1, k, path));
            if (p.stage === InstallStage.VERIFIED) {
              about.verified = true;
              bytes = p.bytes;
              say(says.verified(title(c), k, p.bytes));
            }
            moved();
          }
          if (!dirs.has(c.model.id)) throw new Error(NO_DIR);
        },
        () => answers.installed(messages, bytes),
      );
    } catch (err) {
      drawBars(c, failBars(bars));
      throw err;
    }
  };

  const load = async (c: Card): Promise<void> => {
    const id = c.model.id;
    let dir = dirs.get(id);
    if (!dir) {
      // Installed before this page was opened: the server says where.
      const r = await timed(add, "ListInstalledModels", title(c), () => ctx.clients.catalog.listInstalledModels({}, { signal }), (x) => answers.folder(x.models.some((m) => m.id === id)));
      dir = r.models.find((m) => m.id === id)?.dir;
      if (!dir) throw new Error(noFolder(id));
    }
    const bundle = dir;
    const send = async (how: "select" | "cpu"): Promise<void> => {
      const device = how === "select" ? { selectDevice: true } : { deviceName: { backend: DeviceBackend.CPU, ordinal: 0 } };
      const r = await timed(
        add,
        "LoadBundle",
        title(c),
        () => ctx.clients.analysis.loadBundle({ name: c.model.name, bundle, sessions: 1, ...device }, { signal }),
        (x) => answers.loaded(c.model.name, deviceOf(x.capabilities?.execution)),
      );
      c.device = deviceOf(r.capabilities?.execution);
    };
    const how = deviceAsk(read.capabilities?.devices ?? []);
    try {
      await send(how);
    } catch (e) {
      if (how === "select" && e instanceof ConnectError && retryOnCpu(e.rawMessage)) await send("cpu");
      else if (!alreadyServed(e)) throw e;
    }
  };

  /** What a card's model finds in the sample: one call to the model it serves. */
  const ask = async (c: Card, found: Found): Promise<Result> => {
    const { kind, name } = c.model;
    if (kind === "embeddings") {
      const texts = [read.question, ...found.sentences.map((s) => s.text)];
      const enc = new TextEncoder();
      const r = await timed(
        add,
        "ModelInfer",
        title(c),
        () => ctx.clients.inference.modelInfer({ modelName: name, inputs: [{ name: "texts", datatype: "BYTES", shape: [BigInt(texts.length)], contents: { bytesContents: texts.map((t) => enc.encode(t)) } }] }, { signal }),
        (x) => answers.vectors(texts.length, widthOf(x)),
      );
      return scored(read.question, found.sentences, r);
    }
    const request = create(AnalyzePipelineRequestSchema, { docId: "lesson", text: read.sample, model: name, steps: stepsOf(kind), typedResult: { view: 0, offsets: OffsetMode.UTF8 } });
    const typed = typedOf(await timed(add, "AnalyzeDocumentProgressive", title(c), () => analyzed(request, { ...ctx, signal }), (x) => answers.words(annotationsOf(typedOf(x), "turbo:tokens").length, kind)));
    return { pos: taggedWords, dependencies: parsedWords, lemmas: lemmaWords }[kind](typed);
  };

  /** Runs a loaded model on the sample. A try that fails leaves the model loaded, unless the server serves it no more. */
  const attempt = async (c: Card, found: Found, first: boolean): Promise<void> => {
    const v = view(c);
    const nothing = notTried(c.model.kind, read.question, found);
    if (nothing) {
      c.doing = { kind: "idle" };
      counting = null;
      v.result.replaceChildren(el("p", { class: "ms-line", text: nothing }));
      say(says.ended(title(c), nothing));
      return refresh(c);
    }
    c.doing = { kind: "trying" };
    v.result.replaceChildren();
    count(c, (ms) => tryingLine(ms, first));
    say(says.trying(title(c)));
    refresh(c);
    let ended: string;
    try {
      const result = await ask(c, found);
      ended = result.says;
      v.result.replaceChildren(drawResult(result));
    } catch (err) {
      if (halted(c, err)) return;
      const fault = tryFault(err);
      const at = notServed(err) ? served.indexOf(c.model.name) : -1;
      let again: HTMLButtonElement | null = null;
      if (at >= 0) {
        // The card has its own button back, which loads the model again.
        served.splice(at, 1);
        drawServing();
      } else {
        again = el("button", { type: "button", class: "ms-go ms-again", text: TRY_AGAIN });
        again.addEventListener("click", () => {
          v.root.focus({ preventScroll: true });
          v.result.replaceChildren();
          queue.push(() => attempt(c, found, false));
          void drain();
        });
      }
      ended = fault.sentence;
      v.result.replaceChildren(faultPart(fault, again));
    }
    counting = null;
    c.doing = { kind: "idle" };
    say(says.ended(title(c), ended));
    refresh(c);
  };

  /** Installs what is not installed, loads it and tries it: the whole of one click. */
  const work = async (c: Card): Promise<void> => {
    const e = c.entry;
    if (!e) return;
    const about: About = { id: c.model.id, name: c.model.name, user, licences: e.terms.map((t) => t.licence), file: "", verified: false };
    view(c).result.replaceChildren();
    try {
      if (!c.installed) {
        c.doing = { kind: "installing" };
        say(says.asking(title(c), c.model.id));
        refresh(c);
        await install(c, e, about);
        c.installed = true;
      }
      if (!canLoad(e)) {
        counting = null;
        c.doing = { kind: "idle" };
        say(says.ended(title(c), CANNOT_LOAD));
        return refresh(c);
      }
      c.doing = { kind: "loading" };
      count(c, loadingLine);
      say(says.loading(title(c), c.model.name));
      refresh(c);
      await load(c);
      if (!served.includes(c.model.name)) served.push(c.model.name);
      drawServing();
    } catch (err) {
      if (halted(c, err)) return;
      counting = null;
      c.installed ||= about.verified;
      // Taken back since the page read it, on the terminal for one.
      if (wantsAgreement(err)) agreedNow(without(agreed, e.terms));
      fail(c, c.doing.kind === "loading" ? loadFault(err, about) : installFault(err, about));
      return refresh();
    }
    if (read.found) await attempt(c, read.found, true);
  };

  const start = (c: Card): void => {
    if (signal.aborted) return;
    if (busy) {
      c.doing = { kind: "waiting" };
      say(says.waiting(title(c)));
      refresh(c);
    }
    queue.push(() => work(c));
    void drain();
  };

  for (const c of cards) {
    const heading = named(el("h3", { class: "ms-title", text: title(c) }));
    const v: View = {
      root: el("article", { class: "ms-card", "data-id": c.model.id, "data-kind": c.model.kind, tabindex: "-1", "aria-labelledby": heading.id }),
      chip: el("span", { class: "ms-state" }),
      button: el("button", { type: "button", class: "ms-go" }),
      facts: el("p", { class: "ms-facts" }),
      from: c.entry ? el("div", { class: "ms-from-body" }) : null,
      asked: null,
      bars: el("div", { class: "ms-slot" }),
      now: el("p", { class: "ms-now" }),
      fault: el("div", { class: "ms-slot" }),
      terms: el("div", { class: "ms-slot" }),
      result: el("div", { class: "ms-slot" }),
      open: null,
    };
    v.root.append(
      el("div", { class: "ms-head" }, heading, v.chip, v.button),
      el("p", { class: "ms-what", text: c.model.sentence }),
      v.facts,
      ...(v.from ? [el("details", { class: "ms-from" }, el("summary", { text: FROM }), v.from)] : []),
      v.bars,
      v.now,
      v.fault,
      v.terms,
      v.result,
    );
    views.set(c, v);
  }
  const sample = read.found ? drawSample(read.found) : null;
  drawServing();
  box.replaceChildren(
    el("div", { class: "ms-run" }, notes, serving, sample ? [sample.text, sample.card] : null, cards.map((c) => view(c).root), line, log.root),
  );
  for (const c of cards) drawCard(c);
  log.newest();

  // The marks come in first, and then each model that is served already is tried on the sample.
  if (!sample || !live) return;
  const found = read.found!;
  void sample
    .play((text) => void (busy || say(text)), signal)
    .then(() => {
      if (signal.aborted) return;
      for (const c of cards) if (served.includes(c.model.name) && c.doing.kind === "idle" && !view(c).result.childElementCount) queue.push(() => attempt(c, found, false));
      lock();
      return drain();
    });
}
