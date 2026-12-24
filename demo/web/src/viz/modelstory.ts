// What a card of `run models` says and offers, apart from any drawing:
// the block's settings read, each card's state, its button and its
// facts, when Run is off, the notices above the cards, every sentence of
// the reading line, the answer of each row of "What the page sent", the
// device rule for `LoadBundle` and the file bars as an `InstallModel`
// stream moves them. learn/modelcards.ts only draws what this module
// decides, so every sentence a reader sees is made here and a test can
// hold it. The licences are in viz/modelterms.ts, what a model finds in
// the sample in viz/modelfinds.ts and a refused call in
// viz/modelfaults.ts.

import type { CatalogEntry, LicenceTerms, ListLicenceAcceptancesResponse } from "../gen/turbo_training_pb.js";
import { InstallStage } from "../gen/turbo_training_pb.js";
import { DeviceKind, type DetectedDevice } from "../gen/turbo_analysis_pb.js";
import { size } from "../dom.js";
import type { Fault } from "./modelfaults.js";
import type { Found, MarkKind } from "./modelfinds.js";
import { licenceName, namesOf, sameTerms } from "./modelterms.js";
import { counted, listed } from "./streamstory.js";

/** What a card's model does, which decides the card's title and how it is tried on the sample. */
export type Kind = "embeddings" | "pos" | "dependencies" | "lemmas";

/** The cards' titles. */
export const TITLES: Record<Kind, string> = { embeddings: "Embeddings", pos: "Part of speech", dependencies: "Dependencies", lemmas: "Lemmas" };

/** One `model` setting: the catalog id, the name it is served under, its kind, and what the card says it does. */
export interface ModelSetting {
  id: string;
  name: string;
  kind: Kind;
  sentence: string;
}

const KIND_LIST = "embeddings, pos, dependencies or lemmas";

/**
 * Reads `model: ID[=NAME] KIND SENTENCE`, the block's `line`-th, from 1.
 * The id runs to the first space, or to the first `=` before it; the
 * name, when given, from that `=` to the space; the kind is the next
 * word and the sentence is the rest. A line it cannot read throws a
 * sentence that says which line and why.
 */
export function readModel(value: string, line: number): ModelSetting {
  const [head, kind, ...rest] = value.trim().split(/\s+/);
  const eq = head.indexOf("=");
  const id = eq < 0 ? head : head.slice(0, eq);
  const name = eq < 0 ? id : head.slice(eq + 1) || id;
  if (!id) throw new Error(`Model line ${line} has no catalog id. A model line is an id, a kind and a sentence.`);
  if (!kind) throw new Error(`Model line ${line}, ${id}, has no kind. Write ${KIND_LIST} after the id.`);
  if (!Object.hasOwn(TITLES, kind)) throw new Error(`Model line ${line}, ${id}, has the kind ${kind}, which this block does not know. A kind is ${KIND_LIST}.`);
  const sentence = rest.join(" ");
  if (!sentence) throw new Error(`Model line ${line}, ${id}, has no sentence after its kind that says what the model does.`);
  return { id, name, kind: kind as Kind, sentence };
}

/** Every `model` setting read; the first it cannot read is thrown, so a run sends nothing. */
export function readModels(values: readonly string[]): ModelSetting[] {
  if (!values.length) throw new Error("This block has no model line. It needs one for each card.");
  const models: ModelSetting[] = [];
  values.forEach((v, i) => {
    const model = readModel(v, i + 1);
    const before = models.findIndex((m) => m.id === model.id);
    if (before >= 0) throw new Error(`Model line ${i + 1} names ${model.id} again. Model line ${before + 1} has it already: name each model once.`);
    models.push(model);
  });
  return models;
}

/** The sample: the lines of its box joined by a space, one text as the terminal program's `--text` is. */
export function sampleOf(lines: readonly string[]): string {
  const said = lines.map((l) => l.trim()).filter(Boolean);
  if (!said.length) throw new Error("There is no sample. Write a sentence or more in the first box.");
  return said.join(" ");
}

/** Terms this user has agreed to, and when, in seconds since 1970. */
export interface Agreement {
  terms: LicenceTerms;
  at: bigint;
}

/** What `ListLicenceAcceptances` says this user has agreed to. */
export function agreementsOf(r: ListLicenceAcceptancesResponse | null): Agreement[] {
  return (r?.accepted ?? []).flatMap((a) => (a.terms ? [{ terms: a.terms, at: a.acceptedAt }] : []));
}

/** What is agreed to without `terms`, which the server has no agreement to any more. */
export function without(agreed: readonly Agreement[], terms: readonly LicenceTerms[]): Agreement[] {
  return agreed.filter((a) => !terms.some((t) => sameTerms(a.terms, t)));
}

/** What is agreed to once `terms` are recorded at `at`, in place of an earlier agreement to them. */
export function recorded(agreed: readonly Agreement[], terms: LicenceTerms, at: bigint): Agreement[] {
  return [...without(agreed, [terms]), { terms, at }];
}

/**
 * The terms of an entry that this user has still to agree to: those not
 * among the agreements. So one agreement serves every card under the
 * same terms. The entry's own `missing_terms` is not read: it is empty
 * on a server that was told no user, where nobody has agreed to anything.
 */
export function missingOf(entry: CatalogEntry | undefined, agreed: readonly Agreement[]): LicenceTerms[] {
  return (entry?.terms ?? []).filter((t) => !agreed.some((a) => sameTerms(a.terms, t)));
}

/** A time in the reader's own zone: `23 December 2026 at 14:52`. A test names the zone. */
export function timeOf(seconds: bigint, zone?: string): string {
  const parts = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "long", year: "numeric", hour: "2-digit", minute: "2-digit", hourCycle: "h23", timeZone: zone }).formatToParts(new Date(Number(seconds) * 1000));
  const of = (type: string): string => parts.find((p) => p.type === type)?.value ?? "";
  return `${of("day")} ${of("month")} ${of("year")} at ${of("hour")}:${of("minute")}`;
}

/** What the page is doing with a card. */
export type Doing = { kind: "idle" | "waiting" | "installing" | "loading" | "trying" } | { kind: "failed"; fault: Fault };

/** The device a model was loaded on: whether it is a CPU, and its name as the server gives it. */
export interface Device {
  cpu: boolean;
  name: string;
}

/** One card as the page holds it: its setting, its entry (undefined when the catalog lacks it), and what is known of it. */
export interface Card {
  model: ModelSetting;
  entry: CatalogEntry | undefined;
  /** The terms this user has still to agree to, by `missingOf`. */
  missing: LicenceTerms[];
  installed: boolean;
  doing: Doing;
  /** The device the server runs it on, or null when the server did not say. */
  device: Device | null;
}

/** A card's state, its `data-state`. */
export type CardState = "absent" | "waiting" | "installing" | "installed" | "loading" | "trying" | "loaded" | "failed";

export const STATE_WORDS: Record<CardState, string> = {
  absent: "Not installed",
  waiting: "Waiting",
  installing: "Installing",
  installed: "Installed",
  loading: "Loading",
  trying: "Trying it on the sample",
  loaded: "Loaded",
  failed: "Failed",
};

/** The word of the first card, which has no model and is always there. */
export const READY = "Ready";

/** The glyph before a state's word: a tick for a model that answers, a cross for a failure, none for the rest. */
export function stateGlyph(state: CardState | "ready"): string {
  return state === "loaded" || state === "ready" ? "\u2713" : state === "failed" ? "\u2715" : "";
}

/** A card's state from what the page is doing with it, the names served now and whether its files are there. */
export function stateOf(card: Card, served: readonly string[]): CardState {
  if (card.doing.kind !== "idle") return card.doing.kind;
  if (served.includes(card.model.name)) return "loaded";
  return card.installed ? "installed" : "absent";
}

/** Whether a card is at work: in the queue, or in one of its calls. */
export function atWork(card: Card): boolean {
  return ["waiting", "installing", "loading", "trying"].includes(card.doing.kind);
}

/**
 * Why the block's Run button is off, or "" when it is on: a run would
 * take the cards, and an install with them, off the page. `queued` is
 * how many jobs wait for the one at work, such as the tries after a run.
 */
export function runOff(cards: readonly Card[], queued: number): string {
  return queued > 0 || cards.some(atWork) ? "Run and the two boxes are off while a card is at work." : "";
}

/** Whether a card's files include `manifest.json`, so that it loads as a model. */
export function canLoad(entry: CatalogEntry): boolean {
  return entry.files.some((f) => f.path === "manifest.json");
}

/** What the page may do: who it acts for, whether the server records and installs, and the calls the bridge does not forward. */
export interface Allowed {
  user: string;
  admin: boolean;
  /** Method names (`InstallModel`) the page may not send. */
  off: readonly string[];
  /** False for a recorded answer: nothing may be sent. */
  live: boolean;
}

/** What a button does: open the agreement, install (and then load), or load. */
export type Act = "terms" | "install" | "load";

/** What a card that is idle or failed has left to do, or null when that is nothing. */
export function nextOf(card: Card, served: readonly string[]): Act | null {
  const e = card.entry;
  if (!e || served.includes(card.model.name)) return null;
  if (card.installed && !canLoad(e)) return null;
  if (card.missing.length) return "terms";
  return card.installed ? "load" : "install";
}

/** Whether every call that installing or loading a card takes may be sent, the agreement with it when one is missing. */
export function mayWork(card: Card, a: Allowed): boolean {
  const e = card.entry;
  if (!e || !a.live || !a.user || !a.admin) return false;
  if (card.missing.length && a.off.includes("RecordLicenceAcceptance")) return false;
  if (!card.installed && a.off.includes("InstallModel")) return false;
  return !canLoad(e) || !a.off.includes("LoadBundle");
}

/** A card's button: what it says, what it does, and whether it may be pressed. */
export interface Button {
  label: string;
  does: Act;
  enabled: boolean;
}

const LABELS: Record<Act, string> = { terms: "Read the terms", install: "Install", load: "Load" };

/** The button of a card, or null: a card at work and a loaded one have none. Opening the agreement sends nothing, so that is never off. */
export function buttonOf(card: Card, served: readonly string[], a: Allowed): Button | null {
  if (atWork(card)) return null;
  const does = nextOf(card, served);
  if (!does) return null;
  return { label: card.doing.kind === "failed" ? "Try again" : LABELS[does], does, enabled: does === "terms" || mayWork(card, a) };
}

/** The agreement's two buttons: the one that records and goes on, and the one that closes it with nothing recorded. */
export const agreeLabel = (card: Card): string => (card.installed ? "I agree: load" : "I agree: install");
export const NOT_NOW = "Not now";

/** The button under a try that failed. */
export const TRY_AGAIN = "Try it again";

/** What a card asks this user to agree to, or when they agreed. */
export function asksOf(card: Card, agreed: readonly Agreement[], zone?: string): string {
  const terms = card.entry?.terms ?? [];
  if (!terms.length) return "nothing to agree to";
  if (card.missing.length) return `asks you to agree to ${listed(namesOf(card.missing))}`;
  const said = agreed.filter((a) => terms.some((t) => sameTerms(a.terms, t))).map((a) => `${licenceName(a.terms.licence)} on ${timeOf(a.at, zone)}`);
  return `you agreed to ${listed(said)}`;
}

/** A card's facts, in the order its line has them: the id, the size, the model's own licence, and what it asks. */
export function factsOf(card: Card, agreed: readonly Agreement[], zone?: string): string[] {
  const e = card.entry;
  if (!e) return [card.model.id, "not in the catalog"];
  return [card.model.id, `${size(e.totalBytes)} in ${counted(e.files.length, "file")}`, `its own licence: ${licenceName(e.licence)}`, asksOf(card, agreed, zone)];
}

/** What stands between two facts. */
export const FACT_DOT = " \u00b7 ";

/** The files of a card as "Where it comes from" lists them: `weights/model.safetensors, 583.7 MiB (612,061,000 bytes)`. */
export function fileFact(bytes: bigint): string {
  const exact = counted(Number(bytes), "byte");
  return bytes < 1024n ? exact : `${size(bytes)} (${exact})`;
}

export const FROM = "Where it comes from";
export const NO_ENTRY = (id: string): string => `The catalog has no entry named ${id}.`;
export const CANNOT_LOAD = "The files are on the server. An entry of this kind is not loaded as a model.";

/** A device from a model's `execution`: a CPU by its kind, any other by its name alone. */
export function deviceOf(execution: { kind: DeviceKind; deviceName: string } | undefined): Device | null {
  if (!execution) return null;
  return { cpu: execution.kind === DeviceKind.CPU, name: execution.deviceName };
}

/** What a loaded card says: the name the model answers under and the device it runs on, a CPU's own name in brackets. */
export function loadedLine(name: string, device: Device | null): string {
  if (!device) return `Loaded as ${name}.`;
  if (device.cpu) return device.name ? `Loaded as ${name} on the CPU (${device.name}).` : `Loaded as ${name} on the CPU.`;
  return device.name ? `Loaded as ${name} on ${device.name}.` : `Loaded as ${name}.`;
}

/** The line under a card's facts that needs no clock: how it is loaded, or why it cannot be. */
export function lineOf(card: Card, served: readonly string[]): string {
  if (card.doing.kind !== "idle") return "";
  if (served.includes(card.model.name)) return loadedLine(card.model.name, card.device);
  if (!card.entry) return NO_ENTRY(card.model.id);
  return card.installed && !canLoad(card.entry) ? CANNOT_LOAD : "";
}

/** How long something has taken so far: `42 s`, `2 min 05 s`. */
export function soFar(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000));
  return s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s`;
}

/** What a card says while the server loads its model, and while the model runs on the sample. */
export const loadingLine = (ms: number): string => `The server is loading the model: ${soFar(ms)} so far.`;
export function tryingLine(ms: number, first: boolean): string {
  return `The model is running on the sample: ${soFar(ms)} so far.${first ? " The first call to a model that was just loaded is slow." : ""}`;
}

/** A file bar: not asked for yet, asked for, arrived, checked, or the file an install failed on. */
export type Bar = "empty" | "asked" | "arrived" | "checked" | "failed";

export const BAR_GLYPH: Record<Bar, string> = { empty: "\u25cb", asked: "\u2193", arrived: "\u25cf", checked: "\u2713", failed: "\u2715" };
export const BAR_WORDS: Record<Bar, string> = { empty: "not asked for yet", asked: "on its way", arrived: "arrived", checked: "checked", failed: "failed" };

/** Folds one `InstallModel` progress message into the bars, one a file in the catalog's order; a stage of no file's changes none. */
export function foldBars(bars: readonly Bar[], stage: InstallStage, fileIndex: number): Bar[] {
  const next = [...bars];
  if (stage === InstallStage.VERIFIED) return next.map(() => "checked");
  if (fileIndex < 0 || fileIndex >= next.length) return next;
  if (stage === InstallStage.DOWNLOADING) next[fileIndex] = "asked";
  if (stage === InstallStage.DOWNLOADED) next[fileIndex] = "arrived";
  return next;
}

/** The bars of an install that failed: the file it was at is marked, and an install refused before its first file has no bars. */
export function failBars(bars: readonly Bar[]): Bar[] {
  const at = bars.includes("asked") ? bars.lastIndexOf("asked") : bars.lastIndexOf("arrived");
  if (at < 0) return bars.every((b) => b === "checked") ? [...bars] : [];
  return bars.map((b, i) => (i === at ? "failed" : b));
}

/**
 * The line under the file bars: the file on its way with the time since
 * it was asked for, the last one to arrive, or that all are checked.
 * `ms` is the time since the page last heard of the install.
 */
export function filesLine(bars: readonly Bar[], of: readonly { path: string; size: bigint }[], ms: number): string {
  const k = of.length;
  const named = (i: number): string => `File ${i + 1} of ${k}, ${of[i].path}`;
  const asked = bars.lastIndexOf("asked");
  if (asked >= 0) return `${named(asked)}, ${size(of[asked].size)}: requested ${soFar(ms)} ago. The server reports a file when all of it has arrived.`;
  const arrived = bars.lastIndexOf("arrived");
  if (arrived >= 0) return `${named(arrived)}, has arrived. The server is checking it: ${soFar(ms)} so far.`;
  if (bars.every((b) => b === "checked")) return k === 1 ? "The file is checked." : `All ${counted(k, "file")} are checked.`;
  return `Asked the server to install the model ${soFar(ms)} ago.`;
}

/** The path of a file, or an address, cut where it may break: after each `/`, and after both of a `//`. */
export function pathParts(path: string): string[] {
  return path.match(/[^/]*\/+|[^/]+$/g) ?? [path];
}

/**
 * `text` cut so that every second part is one to keep on one line: the
 * name of a Creative Commons licence, which has a hyphen it would break
 * at, or a number with its unit, such as `12 s` and `559.0 MiB`.
 */
export function wholeParts(text: string): string[] {
  return text.split(/(CC BY[A-Z-]* \d\.\d(?: US)?|\d[\d.,]* (?:s|[KMG]iB)\b)/);
}

/** `Serving now:`, then each name; the whole line as text is `servingLine`. */
export const SERVING = "Serving now:";
export function servingLine(names: readonly string[]): string {
  return names.length ? `${SERVING} ${names.join(", ")}.` : `${SERVING} nothing yet.`;
}

/** A sentence that goes on after a card's title: its first letter small, when its first word is no name. */
function onward(sentence: string): string {
  return /^(?:The|This|There|It|A) /.test(sentence) ? sentence[0].toLowerCase() + sentence.slice(1) : sentence;
}

/** The reading line while the cards work, one sentence for each change; every one starts with the card's title. */
export const says = {
  asking: (title: string, id: string): string => `${title}: asking the server to install ${id}.`,
  /** `bytes` is what is still to fetch: less than the whole when an earlier install left files that are checked. */
  admitted: (title: string, bytes: bigint, entry: CatalogEntry): string => {
    if (bytes === 0n) return `${title}: nothing to fetch, the files are already there.`;
    if (bytes < entry.totalBytes) return `${title}: the server will fetch the ${size(bytes)} that are not there yet.`;
    return `${title}: the server will fetch ${size(bytes)} in ${counted(entry.files.length, "file")}.`;
  },
  asked: (title: string, f: number, k: number, path: string): string => `${title}: file ${f} of ${k}, ${path}, is on its way.`,
  arrived: (title: string, f: number, k: number, path: string): string => `${title}: file ${f} of ${k}, ${path}, has arrived.`,
  verified: (title: string, k: number, bytes: bigint): string => (k === 1 ? `${title}: the file is checked, ${size(bytes)}.` : `${title}: all ${counted(k, "file")} are checked, ${size(bytes)} in all.`),
  loading: (title: string, name: string): string => `${title}: the server is loading the model as ${name}.`,
  trying: (title: string): string => `${title}: the model is running on the sample.`,
  waiting: (title: string): string => `${title}: this card waits its turn. The page works on one card at a time.`,
  opened: (title: string): string => `${title}: the terms are open. Nothing is sent until you agree.`,
  closed: (title: string): string => `${title}: the terms are closed again, and nothing was recorded.`,
  agreeing: (title: string, user: string, licence: string): string => `${title}: asking the server to record that ${user} agrees to ${licenceName(licence)}.`,
  /** What a card came to in the end, in the words the card has: a result, a failure, files that are not loaded. */
  ended: (title: string, sentence: string): string => `${title}: ${onward(sentence)}`,
};

/** The notices above the cards. */
export const NO_CATALOG = 'This server has no model catalog, so there is nothing to install from this page. Start it as "Start a server with a catalog" below shows, then click Run again.';
export const WHERE_TO_GO = 'The section "Start a server with a catalog" below has the command.';
export const NO_ZOO = `This server lists its catalog and will not install from it: it was started without --zoo. The cards show what there is. ${WHERE_TO_GO}`;
export const NO_USER = `This server was started without --workbench-user, so it cannot record who agrees or installs. ${WHERE_TO_GO}`;
export function offNotice(off: readonly string[]): string {
  return `This page may not send ${listed([...off])}: the server was started without --workbench-allow for ${off.length === 1 ? "it" : "them"}. ${WHERE_TO_GO}`;
}

/**
 * The notices above the cards. A server that will not install gets that
 * one notice alone: which calls are off is beside the point there.
 */
export function noticesOf(acc: { user: string; admin: boolean } | null, off: readonly string[]): string[] {
  if (!acc) return off.length ? [offNotice(off)] : [];
  if (!acc.admin) return [NO_ZOO];
  const out: string[] = [];
  if (!acc.user) out.push(NO_USER);
  if (off.length) out.push(offNotice(off));
  return out;
}

/** The calls a button may make that change the server, in the order a click makes them. */
export const WRITES = ["RecordLicenceAcceptance", "InstallModel", "LoadBundle"] as const;

/**
 * The writes of `WRITES` the bridge does not forward, by method name.
 * `forwarded` is the bridge's list of paths (`Describe`); null when it
 * did not say, and then nothing is taken to be off.
 */
export function offCalls(forwarded: readonly string[] | null, paths: Record<string, string>): string[] {
  if (!forwarded) return [];
  return WRITES.filter((m) => paths[m] && !forwarded.includes(paths[m]));
}

/** The answers in "What the page sent". */
export const answers = {
  catalog: (n: number): string => counted(n, "entry", "entries"),
  agreements: (r: ListLicenceAcceptancesResponse): string => {
    if (!r.user) return "no user named";
    const licences = [...new Set(agreementsOf(r).map((a) => licenceName(a.terms.licence)))];
    return licences.length ? `${r.user} has agreed to ${listed(licences)}` : `${r.user} has agreed to nothing yet`;
  },
  capabilities: (n: number): string => (n === 0 ? "serving no model" : `serving ${counted(n, "model")}`),
  sample: (found: Found): string => {
    const n = (kind: MarkKind): number => found.marks.filter((m) => m.kind === kind).length;
    return [counted(found.sentences.length, "sentence"), counted(n("place"), "place"), counted(n("date"), "date"), counted(n("money"), "amount of money", "amounts of money")].join(", ");
  },
  recorded: (user: string): string => `recorded for ${user}`,
  installed: (messages: number, bytes: bigint): string => `${counted(messages, "message")}, ${counted(Number(bytes), "byte")} verified`,
  folder: (there: boolean): string => (there ? "found its folder" : "has no folder for it"),
  loaded: (name: string, device: Device | null): string => {
    if (device?.cpu) return `serves as ${name} on the CPU`;
    return device?.name ? `serves as ${name} on ${device.name}` : `serves as ${name}`;
  },
  vectors: (n: number, width: number): string => `${n} vectors of ${width} numbers`,
  words: (n: number, kind: Exclude<Kind, "embeddings">): string => {
    const with_ = { pos: "a tag", dependencies: "the word it depends on", lemmas: "a lemma" }[kind];
    return `${counted(n, "word")}, each with ${with_}`;
  },
};

/** One row of "What the page sent": the call, the card it was for (or Run), the answer, how long it took. */
export interface LogRow {
  call: string;
  for: string;
  answer: string;
  /** Null while the call is still running: `answer` is `RUNNING` then. */
  ms: number | null;
  failed: boolean;
}

/** What stands in the answer's place while a call is still running, and after the page stopped one itself. */
export const RUNNING = "still running";
export const STOPPED = "stopped before the answer came";

/** Who a read of the whole server was for. */
export const FOR_RUN = "Run";

/** What a screen reader hears before the answer of a call that failed; the eye has a cross. */
export const FAILED_CALL = "Failed: ";

/** The columns of "What the page sent". */
export const LOG_HEAD = ["#", "Call", "For", "Answer", "Took"];
export const LOG_TITLE = "What the page sent";
export const logSummary = (n: number): string => `${LOG_TITLE}: ${counted(n, "call")}`;

/** How long a call took, as the browser measured it: `12 ms`, `1.4 s`. Nothing for one that is still running. */
export function took(ms: number | null): string {
  if (ms === null) return "";
  const whole = Math.max(1, Math.round(ms));
  return whole < 1000 ? `${whole} ms` : `${(ms / 1000).toFixed(1)} s`;
}

/**
 * How `LoadBundle` asks for a device: `select` (the fastest the server
 * has) when it lists one that is not a CPU, else the CPU by name. A
 * `select` refused with `TURBO_E_DEVICE_NOT_FOUND` is sent again for the CPU.
 */
export function deviceAsk(devices: readonly DetectedDevice[]): "select" | "cpu" {
  return devices.some((d) => d.kind !== DeviceKind.CPU && d.kind !== DeviceKind.UNSPECIFIED) ? "select" : "cpu";
}

/** Whether a refused `LoadBundle` with `select_device` is to be sent again for the CPU. */
export function retryOnCpu(message: string): boolean {
  return message.includes("TURBO_E_DEVICE_NOT_FOUND");
}
